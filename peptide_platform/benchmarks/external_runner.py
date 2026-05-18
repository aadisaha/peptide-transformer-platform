from __future__ import annotations

import csv
import json
import random
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from peptide_platform.benchmarks.baseline_features import (
    composition_features,
    kmer_features,
    length_features,
    physicochemical_features,
    scale_fit_transform,
)
from peptide_platform.benchmarks.split_utils import (
    group_shuffle_train_test_mask,
    split_note_grouped,
    stratified_group_train_test_mask,
)
from peptide_platform.benchmarks.target_embedding import embed_target_symbol
from peptide_platform.core.embedding import EMBEDDING_VERSION, embed_peptide
from peptide_platform.core.features import InvalidPeptide
from peptide_platform.core.heads import ConstantHeadModel, MultiHeadBundle


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_csv_rows(path: Path, *, limit: int | None = None) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if limit is None:
            return list(reader)
        out: list[dict[str, str]] = []
        for i, row in enumerate(reader):
            if i >= limit:
                break
            out.append(row)
        return out


def _stack_embeddings(
    rows: list[dict[str, str]], seq_key: str, helm_key: str | None, max_rows: int
) -> tuple[np.ndarray, list[int], list[str]]:
    """Return X (n, d), row indices kept, and raw sequence strings for those rows (for grouping / baselines)."""
    X_list: list[np.ndarray] = []
    kept: list[int] = []
    seqs: list[str] = []
    for i, r in enumerate(rows[:max_rows]):
        seq = (r.get(seq_key) or "").strip()
        helm = (r.get(helm_key) or "").strip() if helm_key else ""
        try:
            emb = embed_peptide(seq, dim=256, helm=helm or None).combined
        except (InvalidPeptide, ValueError):
            continue
        X_list.append(emb)
        kept.append(i)
        seqs.append(seq)
    if not X_list:
        return np.zeros((0, 0), dtype=np.float32), [], []
    return np.stack(X_list, axis=0), kept, seqs


def _group_keys_from_rows(
    rows: list[dict[str, str]], kept: list[int], seq_key: str, helm_key: str | None
) -> np.ndarray:
    keys: list[str] = []
    for i in kept:
        r = rows[i]
        s = (r.get(seq_key) or "").strip().upper()
        if s:
            keys.append(f"seq:{s}")
            continue
        h = (r.get(helm_key) or "").strip() if helm_key else ""
        keys.append(f"helm:{h}" if h else f"row:{i}")
    return np.asarray(keys, dtype=object)


def _train_test_masks(
    y: np.ndarray,
    groups: np.ndarray,
    *,
    split_mode: str,
    test_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, bool, str]:
    """Returns train_mask, test_mask, grouped_fallback_random, split_tag."""
    n = len(y)
    idx = np.arange(n, dtype=int)
    if split_mode == "random_stratified":
        tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=y)
        train_m = np.zeros(n, dtype=bool)
        test_m = np.zeros(n, dtype=bool)
        train_m[tr] = True
        test_m[te] = True
        return train_m, test_m, False, "random_stratified"
    train_m, test_m, fb = stratified_group_train_test_mask(y, groups, test_size=test_size, seed=seed)
    tag = "grouped_sequence" + (";random_fallback" if fb else "")
    return train_m, test_m, fb, tag


def _train_test_masks_regression(
    groups: np.ndarray,
    *,
    split_mode: str,
    test_size: float,
    seed: int,
    n: int,
) -> tuple[np.ndarray, np.ndarray, bool, str]:
    idx = np.arange(n, dtype=int)
    if split_mode == "random_stratified":
        tr, te = train_test_split(idx, test_size=test_size, random_state=seed)
        train_m = np.zeros(n, dtype=bool)
        test_m = np.zeros(n, dtype=bool)
        train_m[tr] = True
        test_m[te] = True
        return train_m, test_m, False, "random_stratified"
    train_m, test_m, fb = group_shuffle_train_test_mask(n, groups, test_size=test_size, seed=seed)
    tag = "grouped_sequence" + (";random_fallback" if fb else "")
    return train_m, test_m, fb, tag


def _ridge_spearman(
    Z_train: np.ndarray, Z_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray
) -> float | None:
    if Z_train.shape[0] < 4 or Z_test.shape[0] < 2 or Z_train.shape[1] < 1:
        return None
    Ztr_s, Zte_s = scale_fit_transform(Z_train, Z_test)
    ridge = Ridge(alpha=1.0)
    ridge.fit(Ztr_s, y_train)
    pred = ridge.predict(Zte_s)
    from scipy.stats import spearmanr

    rho, _ = spearmanr(pred, y_test)
    return float(rho) if rho == rho else None


def _auroc_lr_binary(Z_train: np.ndarray, Z_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray) -> float | None:
    if Z_train.shape[0] < 4 or Z_test.shape[0] < 2 or len(np.unique(y_train)) < 2:
        return None
    clf = LogisticRegression(max_iter=2000, solver="lbfgs")
    clf.fit(Z_train, y_train)
    prob = clf.predict_proba(Z_test)[:, 1]
    try:
        return float(roc_auc_score(y_test, prob))
    except ValueError:
        return None


def _binary_baselines_aurocs(
    sequences: list[str], y: np.ndarray, train_m: np.ndarray, test_m: np.ndarray
) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    builders = [
        ("length_lr", lambda: length_features(sequences)),
        ("aa_comp_lr", lambda: composition_features(sequences)),
        ("physio_lr", lambda: physicochemical_features(sequences)),
        ("k3mer_lr", lambda: kmer_features(sequences, k=3)),
    ]
    y_tr, y_te = y[train_m], y[test_m]
    for name, build in builders:
        Z = build()
        Ztr, Zte = Z[train_m], Z[test_m]
        if Z.shape[1] < 1:
            out[name] = None
            continue
        Ztr_s, Zte_s = scale_fit_transform(Ztr, Zte)
        out[name] = _auroc_lr_binary(Ztr_s, Zte_s, y_tr, y_te)
    return out


@dataclass
class BinaryCsvEvalResult:
    n_used: int
    n_pos: int
    n_neg: int
    auroc_embed_lr: float | None
    auroc_head_high: float | None
    note: str
    split_mode: str = ""
    n_groups: int = 0
    baseline_aurocs: dict[str, float | None] | None = None


def eval_binary_csv(
    csv_path: Path,
    *,
    seq_key: str = "sequence",
    label_key: str = "label",
    helm_key: str | None = None,
    max_rows: int = 10_000,
    csv_row_limit: int | None = None,
    seed: int = 42,
    test_size: float = 0.25,
    head_high_field: str | None = "cell_entry_likelihood",
    heads_path: Path | None = None,
    split_mode: str = "grouped_sequence",
    run_baselines: bool = True,
) -> BinaryCsvEvalResult:
    """
    Train logistic regression on frozen embedding for AUROC; optional zero-shot head AUROC.
    Default split: stratified **grouped by sequence** (no duplicate sequence in train and test).
    Also reports trivial baselines on the **same** train/test masks (length, AA composition, physio, k-mer LR).
    """
    rows = load_csv_rows(csv_path, limit=csv_row_limit)
    X, kept, seqs_embed = _stack_embeddings(rows, seq_key, helm_key, max_rows=max_rows)
    y_list: list[int] = []
    for idx in kept:
        try:
            y_list.append(int(float(rows[idx][label_key])))
        except (KeyError, ValueError):
            continue
    if len(y_list) != X.shape[0]:
        y_list = [int(float(rows[kept[i]][label_key])) for i in range(X.shape[0])]
    y = np.array(y_list, dtype=int)
    if X.shape[0] < 8 or len(np.unique(y)) < 2:
        return BinaryCsvEvalResult(
            n_used=int(X.shape[0]),
            n_pos=int((y == 1).sum()) if y.size else 0,
            n_neg=int((y == 0).sum()) if y.size else 0,
            auroc_embed_lr=None,
            auroc_head_high=None,
            note="Too few rows or single class after filtering.",
            split_mode=split_mode,
            n_groups=0,
            baseline_aurocs=None,
        )

    groups = _group_keys_from_rows(rows, kept, seq_key, helm_key)
    train_m, test_m, fb, split_tag = _train_test_masks(
        y, groups, split_mode=split_mode, test_size=test_size, seed=seed
    )
    n_groups = int(len(np.unique(groups)))

    clf = LogisticRegression(max_iter=2000, solver="lbfgs")
    clf.fit(X[train_m], y[train_m])
    prob_lr = clf.predict_proba(X[test_m])[:, 1]
    try:
        a_lr = float(roc_auc_score(y[test_m], prob_lr))
    except ValueError:
        a_lr = None

    a_head: float | None = None
    if head_high_field and heads_path and heads_path.exists():
        bundle = MultiHeadBundle.load(heads_path)
        head = getattr(bundle, head_high_field, None)
        if head is not None:
            scores = []
            for i in range(X.shape[0]):
                dist = head.predict_proba(X[i : i + 1])
                scores.append(float(dist.get("high", 0.0)))
            scores = np.array(scores, dtype=np.float64)
            try:
                a_head = float(roc_auc_score(y[test_m], scores[test_m]))
            except ValueError:
                a_head = None

    baselines: dict[str, float | None] | None = None
    if run_baselines:
        baselines = _binary_baselines_aurocs(seqs_embed, y, train_m, test_m)

    if split_tag == "random_stratified":
        split_detail = f"random_stratified (identity groups n={n_groups}, not used to separate folds)"
    else:
        split_detail = split_note_grouped(groups, used_fallback=fb)
    note = (
        f"label=1 positive. split={split_tag}; {split_detail}. "
        "LR on frozen embedding; head=zero-shot P(high). Baselines=same split."
    )
    if X.shape[0] < 40:
        note += " Very small n: AUROC unstable."

    return BinaryCsvEvalResult(
        n_used=int(X.shape[0]),
        n_pos=int((y == 1).sum()),
        n_neg=int((y == 0).sum()),
        auroc_embed_lr=a_lr,
        auroc_head_high=a_head,
        note=note,
        split_mode=split_tag,
        n_groups=n_groups,
        baseline_aurocs=baselines,
    )


def summarize_peppcbench_dockq_csv(csv_path: Path) -> dict[str, Any]:
    """
    Aggregate DockQ from PepPCBench `evaluate/cal_dockq.py` output
    (e.g. results/af3_dockq.csv). Column name matched case-insensitively (DockQ).
    """
    if not csv_path.is_file():
        return {"skipped": True, "reason": f"not a file: {csv_path}"}
    rows = load_csv_rows(csv_path, limit=500_000)
    if not rows:
        return {"skipped": True, "reason": "empty CSV"}
    header_map = {k.lower(): k for k in rows[0].keys()}
    dq_col = header_map.get("dockq")
    if not dq_col:
        return {"skipped": True, "reason": "no DockQ column (expected DockQ, case-insensitive)"}
    vals: list[float] = []
    for r in rows:
        raw = (r.get(dq_col) or "").strip()
        if not raw:
            continue
        try:
            vals.append(float(raw))
        except ValueError:
            continue
    if len(vals) < 1:
        return {"skipped": True, "reason": "no numeric DockQ values"}
    return {
        "skipped": False,
        "n": len(vals),
        "mean_dockq": float(sum(vals) / len(vals)),
        "source": str(csv_path),
    }


@dataclass
class MechanismCsvEvalResult:
    n_used: int
    n_classes: int
    macro_f1_embed_lr: float | None
    accuracy_head: float | None
    note: str
    split_mode: str = ""
    n_groups: int = 0
    macro_f1_baseline_aa_comp: float | None = None


def eval_mechanism_csv(
    csv_path: Path,
    *,
    seq_key: str = "sequence",
    label_key: str = "mechanism_class",
    helm_key: str = "helm",
    max_rows: int = 2000,
    seed: int = 42,
    test_size: float = 0.25,
    heads_path: Path | None = None,
    split_mode: str = "grouped_sequence",
    run_baselines: bool = True,
) -> MechanismCsvEvalResult:
    """
    Multiclass mechanism labels: train logistic regression on frozen embedding (macro-F1 on test),
    and optionally accuracy of zero-shot predictions from the trained `mechanism_class` head.
    """
    rows = load_csv_rows(csv_path)
    use_helm = any((r.get(helm_key) or "").strip() for r in rows[: min(len(rows), 500)])
    hk: str | None = helm_key if use_helm else None
    x_list: list[np.ndarray] = []
    y_list: list[str] = []
    group_keys: list[str] = []
    seqs_row: list[str] = []
    for r in rows[:max_rows]:
        seq = (r.get(seq_key) or "").strip()
        helm = (r.get(hk) or "").strip() if hk else ""
        lab = (r.get(label_key) or "").strip()
        if not lab:
            continue
        try:
            emb = embed_peptide(seq, dim=256, helm=helm or None).combined
        except (InvalidPeptide, ValueError):
            continue
        x_list.append(emb)
        y_list.append(lab)
        seqs_row.append(seq)
        su = seq.upper() if seq else ""
        if su:
            group_keys.append(f"seq:{su}|helm:{helm}")
        else:
            group_keys.append(f"helm:{helm}" if helm else f"row:{len(group_keys)}")
    if not x_list:
        return MechanismCsvEvalResult(
            n_used=0,
            n_classes=0,
            macro_f1_embed_lr=None,
            accuracy_head=None,
            note="No rows with valid embedding and non-empty mechanism label.",
            split_mode=split_mode,
            n_groups=0,
            macro_f1_baseline_aa_comp=None,
        )
    X = np.stack(x_list, axis=0)
    y = np.array(y_list, dtype=object)
    groups = np.asarray(group_keys, dtype=object)
    n_used = int(X.shape[0])
    n_cls = int(len(np.unique(y)))
    if n_used < 10 or n_cls < 2:
        return MechanismCsvEvalResult(
            n_used=n_used,
            n_classes=n_cls,
            macro_f1_embed_lr=None,
            accuracy_head=None,
            note="Too few rows or fewer than 2 mechanism classes after filtering.",
            split_mode=split_mode,
            n_groups=int(len(np.unique(groups))) if n_used else 0,
            macro_f1_baseline_aa_comp=None,
        )

    from sklearn.preprocessing import LabelEncoder

    y_int = LabelEncoder().fit_transform(np.asarray(y, dtype=object))
    train_m, test_m, fb, split_tag = _train_test_masks(
        y_int, groups, split_mode=split_mode, test_size=test_size, seed=seed
    )
    tr_idx = np.where(train_m)[0]
    te_idx = np.where(test_m)[0]

    clf = LogisticRegression(max_iter=4000, solver="lbfgs")
    clf.fit(X[tr_idx], y[tr_idx])
    pred_lr = clf.predict(X[te_idx])
    try:
        f1_lr = float(f1_score(y[te_idx], pred_lr, average="macro", zero_division=0))
    except ValueError:
        f1_lr = None

    f1_comp: float | None = None
    if run_baselines and n_used >= 10:
        Z = composition_features(seqs_row)
        Ztr, Zte = Z[train_m], Z[test_m]
        Ztr_s, Zte_s = scale_fit_transform(Ztr, Zte)
        if Ztr_s.shape[0] >= 4 and len(np.unique(y[train_m])) >= 2:
            clf_b = LogisticRegression(max_iter=4000, solver="lbfgs")
            clf_b.fit(Ztr_s, y[train_m])
            pred_b = clf_b.predict(Zte_s)
            try:
                f1_comp = float(f1_score(y[test_m], pred_b, average="macro", zero_division=0))
            except ValueError:
                f1_comp = None

    acc_head: float | None = None
    head_is_constant = False
    if heads_path and heads_path.exists():
        bundle = MultiHeadBundle.load(heads_path)
        head = bundle.mechanism_class
        if isinstance(head, ConstantHeadModel):
            head_is_constant = True
            acc_head = None
        else:
            preds: list[str] = []
            for i in range(n_used):
                dist = head.predict_proba(X[i : i + 1])
                preds.append(str(max(dist.items(), key=lambda kv: kv[1])[0]))
            preds = np.array(preds, dtype=object)
            acc_head = float(accuracy_score(y[te_idx], preds[te_idx]))

    if split_tag == "random_stratified":
        split_detail = f"random_stratified (identity groups n={int(len(np.unique(groups)))}, not used)"
    else:
        split_detail = split_note_grouped(groups, used_fallback=fb)
    note = (
        f"macro-F1 held-out; split={split_tag}; {split_detail}. "
        "LR on embedding; zero-shot accuracy same test."
    )
    if head_is_constant:
        note += " mechanism_class head constant; zero-shot skipped."
    if n_used < 40:
        note += " Small n: smoke benchmark."

    return MechanismCsvEvalResult(
        n_used=n_used,
        n_classes=n_cls,
        macro_f1_embed_lr=f1_lr,
        accuracy_head=acc_head,
        note=note,
        split_mode=split_tag,
        n_groups=int(len(np.unique(groups))),
        macro_f1_baseline_aa_comp=f1_comp,
    )


def eval_tdc_peptide_dataset(
    *,
    dataset_name: str | None,
    tdc_label: str | None = None,
    max_rows: int = 3000,
    seed: int = 42,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """
    TDC evaluation using PyTDC 1.x **Develop / tap** (antibody developability; downloads ~70KB).

    This is a **real public TDC split** (train/valid/test) scored with our frozen `embed_peptide` + Ridge/LR,
    not the same task as protein–peptide binding — see `benchmarks/state.json` caveats. Legacy `Peptide` task
    was removed in PyTDC 1.0; protein–peptide benchmark *files* require a separate offline bundle.

    `dataset_name` / `tdc_label`: pick a label from `tdc.utils.retrieve_label_name_list('tap')`
    (default first label, usually `CDR_Length`).
    """
    try:
        from tdc import utils
        from tdc.single_pred.develop import Develop
    except ImportError as e:
        return {
            "skipped": True,
            "reason": f"PyTDC not installed ({e}). pip install -r requirements-benchmarks.txt",
        }

    cache_dir = cache_dir or (repo_root() / "benchmarks" / ".cache" / "tdc")
    cache_dir.mkdir(parents=True, exist_ok=True)
    subdir = cache_dir / "develop_tap"
    subdir.mkdir(parents=True, exist_ok=True)

    labels = list(utils.retrieve_label_name_list("tap"))
    if not labels:
        return {"skipped": True, "reason": "TDC Develop tap returned no label names."}
    preferred = tdc_label or dataset_name
    lab = preferred if preferred in labels else labels[0]

    try:
        data = Develop(name="tap", label_name=lab, path=str(subdir))
        split = data.get_split(seed=seed)
    except Exception as e:
        return {"skipped": True, "reason": repr(e), "label_name": lab}

    train_df = split.get("train")
    test_df = split.get("test")
    if train_df is None or test_df is None:
        return {"skipped": True, "reason": f"Unexpected split keys: {list(split.keys())}", "label_name": lab}

    seq_col = "Antibody"
    y_col = "Y"

    def df_to_xy(frame: Any, cap: int) -> tuple[np.ndarray, np.ndarray]:
        Xs: list[np.ndarray] = []
        ys: list[float] = []
        count = 0
        for _, row in frame.iterrows():
            if count >= cap:
                break
            seq = str(row.get(seq_col, "")).strip()
            if not seq:
                continue
            try:
                xv = embed_peptide(seq, dim=256, helm=None).combined
            except (InvalidPeptide, ValueError):
                continue
            yv = row[y_col]
            try:
                yf = float(yv)
            except (TypeError, ValueError):
                continue
            Xs.append(xv)
            ys.append(yf)
            count += 1
        if not Xs:
            return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.float64)
        return np.stack(Xs, axis=0), np.asarray(ys, dtype=np.float64)

    X_train, y_train = df_to_xy(train_df, max_rows)
    X_test, y_test = df_to_xy(test_df, max(max_rows // 4, 80))

    if X_train.shape[0] < 24 or X_test.shape[0] < 8:
        return {
            "skipped": True,
            "tdc_bundle": "Develop_tap",
            "label_name": lab,
            "reason": "Too few valid rows after sequence filtering.",
            "train_n": int(X_train.shape[0]),
            "test_n": int(X_test.shape[0]),
        }

    from scipy.stats import spearmanr

    nuniq_tr = len(np.unique(y_train))
    int_like = bool(np.allclose(y_train, np.round(y_train))) and bool(np.allclose(y_test, np.round(y_test)))
    use_regression = (not int_like) or (nuniq_tr > 16)

    if use_regression:
        ridge = Ridge(alpha=1.0)
        ridge.fit(X_train, y_train)
        pred = ridge.predict(X_test)
        rho, _ = spearmanr(pred, y_test)
        return {
            "skipped": False,
            "tdc_bundle": "Develop_tap",
            "label_name": lab,
            "dataset": f"Develop:tap:{lab}",
            "task": "regression_ridge_on_embedding",
            "train_n": int(X_train.shape[0]),
            "test_n": int(X_test.shape[0]),
            "spearman_rho": float(rho) if rho == rho else None,
            "embedding_version": EMBEDDING_VERSION,
        }

    from sklearn.preprocessing import LabelEncoder

    yi_tr = y_train.astype(np.int64)
    yi_te = y_test.astype(np.int64)
    if len(np.unique(yi_tr)) < 2:
        return {"skipped": True, "label_name": lab, "reason": "Single class in train after coercion."}
    le = LabelEncoder()
    y_enc_tr = le.fit_transform(yi_tr)
    train_classes = np.unique(yi_tr)
    mask = np.isin(yi_te, train_classes)
    if int(mask.sum()) < 8:
        return {
            "skipped": True,
            "label_name": lab,
            "reason": "Too few test rows with labels seen in train.",
            "train_n": int(X_train.shape[0]),
            "test_n": int(mask.sum()),
        }
    X_te2 = X_test[mask]
    y_enc_te = le.transform(yi_te[mask])
    clf = LogisticRegression(max_iter=2000, solver="lbfgs")
    clf.fit(X_train, y_enc_tr)
    acc = float(accuracy_score(y_enc_te, clf.predict(X_te2)))
    return {
        "skipped": False,
        "tdc_bundle": "Develop_tap",
        "label_name": lab,
        "dataset": f"Develop:tap:{lab}",
        "task": "classification_embedding_lr",
        "train_n": int(X_train.shape[0]),
        "test_n": int(X_te2.shape[0]),
        "accuracy": acc,
        "embedding_version": EMBEDDING_VERSION,
    }


def eval_tdc_protein_peptide_brown(
    *,
    max_rows_train: int = 3000,
    max_rows_test: int = 1200,
    seed: int = 42,
    cache_dir: Path | None = None,
    split_mode: str = "grouped_sequence",
    run_baselines: bool = True,
) -> dict[str, Any]:
    """
    TDC multi_pred **ProteinPeptide** benchmark: Brown et al. MDM2 / ACE2 / 12ca5 peptide binding.

    The bundled split is dominated by \"Putative binder\" rows without numeric KD; only a few dozen rows
    have measured affinity in `expected`. We **pool train/valid/test**, take **median KD (nM)** per
    (peptide `Sequence`, `Protein Target`), then **random 75/25** train/test on that labeled subset
    (peptide-only embedding; target log10(KD nM)). This is **not** the official TDC leaderboard split
    for full-matrix binding prediction; it is a small affinity-labeled probe.
    """
    try:
        import pandas as pd
        from tdc.multi_pred.proteinpeptide import ProteinPeptide
    except ImportError as e:
        return {
            "skipped": True,
            "reason": f"PyTDC / pandas not available ({e}). pip install -r requirements-benchmarks.txt",
        }

    cache_dir = cache_dir or (repo_root() / "benchmarks" / ".cache" / "tdc" / "protein_peptide_brown")
    cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        data = ProteinPeptide(name="brown_mdm2_ace2_12ca5", path=str(cache_dir))
        sp = data.get_split(seed=seed)
    except Exception as e:
        return {"skipped": True, "reason": repr(e), "dataset": "ProteinPeptide:brown_mdm2_ace2_12ca5"}

    parts: list[Any] = []
    for key in ("train", "valid", "test"):
        df = sp.get(key)
        if df is not None and len(df):
            parts.append(df)
    if not parts:
        return {"skipped": True, "reason": "Missing frames in ProteinPeptide split."}

    full = pd.concat(parts, ignore_index=True)
    full["expected_num"] = pd.to_numeric(full.get("expected"), errors="coerce")
    labeled = full[full["expected_num"] > 0].copy()
    if labeled.empty:
        return {
            "skipped": True,
            "reason": "No rows with numeric expected KD > 0.",
            "dataset": "ProteinPeptide:brown_mdm2_ace2_12ca5",
        }

    agg = (
        labeled.groupby(["Sequence", "Protein Target"], as_index=False)["expected_num"]
        .median()
        .rename(columns={"expected_num": "kd_nm"})
    )
    cap = max(int(max_rows_train) + int(max_rows_test), 1)
    if len(agg) > cap:
        agg = agg.sample(n=cap, random_state=seed).reset_index(drop=True)

    xs: list[np.ndarray] = []
    ys: list[float] = []
    seqs: list[str] = []
    for _, row in agg.iterrows():
        seq = str(row.get("Sequence", "")).strip()
        if not seq:
            continue
        kd = float(row["kd_nm"])
        if kd <= 0:
            continue
        try:
            xs.append(embed_peptide(seq, dim=256, helm=None).combined)
        except (InvalidPeptide, ValueError):
            continue
        ys.append(float(np.log10(kd)))
        seqs.append(seq)

    if len(xs) < 20:
        return {
            "skipped": True,
            "reason": "Too few embeddable peptide–target rows after KD filtering / aggregation.",
            "n_labeled_pairs": len(agg),
            "n_embedded": len(xs),
            "dataset": "ProteinPeptide:brown_mdm2_ace2_12ca5",
        }

    X = np.stack(xs, axis=0)
    y = np.asarray(ys, dtype=np.float64)
    groups = np.asarray([f"seq:{s.upper()}" for s in seqs], dtype=object)
    train_m, test_m, fb, split_tag = _train_test_masks_regression(
        groups, split_mode=split_mode, test_size=0.25, seed=seed, n=X.shape[0]
    )
    tr_idx = np.where(train_m)[0]
    te_idx = np.where(test_m)[0]
    if tr_idx.shape[0] < 12 or te_idx.shape[0] < 4:
        return {
            "skipped": True,
            "reason": "Train/test too small after split.",
            "train_n": int(tr_idx.shape[0]),
            "test_n": int(te_idx.shape[0]),
            "dataset": "ProteinPeptide:brown_mdm2_ace2_12ca5",
        }

    from scipy.stats import spearmanr

    ridge = Ridge(alpha=1.0)
    ridge.fit(X[tr_idx], y[tr_idx])
    pred = ridge.predict(X[te_idx])
    rho, _ = spearmanr(pred, y[te_idx])
    baselines: dict[str, float | None] = {}
    if run_baselines:
        Lf = length_features(seqs)
        Cf = composition_features(seqs)
        Pf = physicochemical_features(seqs)
        baselines["length_ridge"] = _ridge_spearman(Lf[train_m], Lf[test_m], y[train_m], y[test_m])
        baselines["aa_comp_ridge"] = _ridge_spearman(Cf[train_m], Cf[test_m], y[train_m], y[test_m])
        baselines["physio_ridge"] = _ridge_spearman(Pf[train_m], Pf[test_m], y[train_m], y[test_m])
    if split_tag == "random_stratified":
        split_detail = f"random_stratified n_groups={len(np.unique(groups))}"
    else:
        split_detail = split_note_grouped(groups, used_fallback=fb)
    return {
        "skipped": False,
        "tdc_bundle": "ProteinPeptide",
        "dataset": "brown_mdm2_ace2_12ca5",
        "task": "regression_ridge_log10_KD_nm_peptide_embed_only",
        "split_mode": f"pooled_median_kd_per_peptide_target;{split_tag};{split_detail}",
        "n_labeled_pairs": int(len(agg)),
        "train_n": int(tr_idx.shape[0]),
        "test_n": int(te_idx.shape[0]),
        "spearman_rho": float(rho) if rho == rho else None,
        "baseline_spearman": baselines if run_baselines else None,
        "embedding_version": EMBEDDING_VERSION,
    }


def eval_ppb_ibm_binding_csv(
    csv_path: Path,
    *,
    max_rows: int = 2000,
    seed: int = 42,
    test_size: float = 0.25,
    split_mode: str = "grouped_sequence",
    run_baselines: bool = True,
) -> dict[str, Any]:
    """
    IBM PeptideGeneralizationBenchmarks `c-binding.csv`: Ridge on frozen peptide embedding vs `labels` (continuous).
    Default split: group by sequence (GroupShuffleSplit) unless split_mode=random_stratified.
    """
    rows = load_csv_rows(csv_path)
    xs: list[np.ndarray] = []
    ys: list[float] = []
    seqs: list[str] = []
    for r in rows:
        if len(xs) >= max_rows:
            break
        seq = (r.get("sequence") or "").strip()
        if not seq:
            continue
        try:
            yv = float(r.get("labels", ""))
        except (TypeError, ValueError):
            continue
        try:
            xv = embed_peptide(seq, dim=256, helm=None).combined
        except (InvalidPeptide, ValueError):
            continue
        xs.append(xv)
        ys.append(yv)
        seqs.append(seq)

    if len(xs) < 40:
        return {
            "skipped": True,
            "reason": "Too few valid peptide rows after filtering.",
            "n_used": len(xs),
        }

    X = np.stack(xs, axis=0)
    y = np.asarray(ys, dtype=np.float64)
    groups = np.asarray([f"seq:{s.upper()}" for s in seqs], dtype=object)
    train_m, test_m, fb, split_tag = _train_test_masks_regression(
        groups, split_mode=split_mode, test_size=test_size, seed=seed, n=X.shape[0]
    )
    tr_idx = np.where(train_m)[0]
    te_idx = np.where(test_m)[0]
    from scipy.stats import spearmanr

    ridge = Ridge(alpha=1.0)
    ridge.fit(X[tr_idx], y[tr_idx])
    pred = ridge.predict(X[te_idx])
    rho, _ = spearmanr(pred, y[te_idx])
    baselines: dict[str, float | None] = {}
    if run_baselines:
        Lf = length_features(seqs)
        Cf = composition_features(seqs)
        Pf = physicochemical_features(seqs)
        baselines["length_ridge"] = _ridge_spearman(Lf[train_m], Lf[test_m], y[train_m], y[test_m])
        baselines["aa_comp_ridge"] = _ridge_spearman(Cf[train_m], Cf[test_m], y[train_m], y[test_m])
        baselines["physio_ridge"] = _ridge_spearman(Pf[train_m], Pf[test_m], y[train_m], y[test_m])
    if split_tag == "random_stratified":
        split_detail = f"random_stratified n_groups={len(np.unique(groups))}"
    else:
        split_detail = split_note_grouped(groups, used_fallback=fb)
    return {
        "skipped": False,
        "source": "IBM_PeptideGeneralizationBenchmarks/downstream_data/c-binding.csv",
        "task": "regression_ridge_on_embedding",
        "train_n": int(tr_idx.shape[0]),
        "test_n": int(te_idx.shape[0]),
        "spearman_rho": float(rho) if rho == rho else None,
        "split_mode": f"{split_tag};{split_detail}",
        "baseline_spearman": baselines if run_baselines else None,
        "embedding_version": EMBEDDING_VERSION,
    }


def _group_holdout_masks(
    groups: np.ndarray, *, test_size: float, seed: int
) -> tuple[np.ndarray, np.ndarray, str]:
    uniq = np.unique(groups)
    if uniq.size < 2:
        n = int(groups.shape[0])
        train_m = np.ones(n, dtype=bool)
        test_m = np.zeros(n, dtype=bool)
        return train_m, test_m, "degenerate_single_group"
    rng = np.random.default_rng(int(seed))
    rng.shuffle(uniq)
    cut = int(max(1, round((1.0 - float(test_size)) * float(len(uniq)))))
    train_g = set(str(x) for x in uniq[:cut].tolist())
    train_m = np.asarray([str(g) in train_g for g in groups.tolist()], dtype=bool)
    test_m = ~train_m
    return train_m, test_m, f"group_holdout test_size={float(test_size):.2f} n_groups={int(len(uniq))}"


def eval_gtopdb_pairwise_binding_from_sqlite(
    sqlite_path: Path,
    *,
    split_mode: str = "target_heldout",
    negatives_per_positive: int = 1,
    seed: int = 42,
    test_size: float = 0.25,
    target_dim: int = 64,
    target_ngram: int = 3,
) -> dict[str, Any]:
    """
    Pairwise peptide–target benchmark derived from the local SQLite DB.

    Positives: rows in peptide_target_pairs.
    Negatives: sampled unknown (peptide_id, target_symbol) pairs (not observed positives).

    split_mode:
      - target_heldout: hold out target_symbol groups
      - peptide_heldout: hold out peptide_id groups
    """
    split_mode = (split_mode or "").strip().lower()
    if split_mode not in {"target_heldout", "peptide_heldout"}:
        raise ValueError("split_mode must be target_heldout or peptide_heldout")

    npp = int(negatives_per_positive)
    if npp < 1:
        npp = 1

    con = sqlite3.connect(str(sqlite_path))
    cur = con.cursor()
    cur.execute("select peptide_id, target_symbol from peptide_target_pairs")
    pos_pairs = [(str(pid), str(sym)) for pid, sym in cur.fetchall()]
    if len(pos_pairs) < 20:
        return {
            "skipped": True,
            "reason": "Too few positive pairs in peptide_target_pairs.",
            "n_pos": int(len(pos_pairs)),
        }

    cur.execute("select peptide_id, sequence, helm from peptides")
    pep = {str(pid): (str(seq or ""), str(helm or "")) for pid, seq, helm in cur.fetchall()}
    con.close()

    # Build helper sets for negative sampling.
    pos_set = set((pid, sym) for pid, sym in pos_pairs)
    by_pep: dict[str, set[str]] = {}
    all_targets: set[str] = set()
    for pid, sym in pos_pairs:
        all_targets.add(sym)
        by_pep.setdefault(pid, set()).add(sym)
    targets_list = sorted(all_targets)
    if len(targets_list) < 2:
        return {
            "skipped": True,
            "reason": "Need at least 2 distinct targets to sample negatives.",
            "n_targets": int(len(targets_list)),
        }

    rng = random.Random(int(seed))

    neg_pairs: list[tuple[str, str]] = []
    for pid, sym in pos_pairs:
        banned = by_pep.get(pid, set())
        for _ in range(npp):
            for _attempt in range(50):
                t2 = targets_list[rng.randrange(len(targets_list))]
                if t2 in banned:
                    continue
                if (pid, t2) in pos_set:
                    continue
                neg_pairs.append((pid, t2))
                break

    if not neg_pairs:
        return {"skipped": True, "reason": "Failed to sample any negatives."}

    pairs = [(pid, sym, 1) for pid, sym in pos_pairs] + [(pid, sym, 0) for pid, sym in neg_pairs]
    rng.shuffle(pairs)

    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    groups: list[str] = []
    kept = 0
    for pid, sym, lab in pairs:
        row = pep.get(pid)
        if row is None:
            continue
        seq, helm = row
        try:
            pep_x = embed_peptide(seq, dim=256, helm=helm or None).combined
        except (InvalidPeptide, ValueError):
            continue
        tgt_x = embed_target_symbol(sym, dim=target_dim, ngram=target_ngram)
        X_list.append(np.concatenate([pep_x, tgt_x], axis=0).astype(np.float32))
        y_list.append(int(lab))
        groups.append(sym if split_mode == "target_heldout" else pid)
        kept += 1

    if kept < 80 or len(set(y_list)) < 2:
        return {"skipped": True, "reason": "Too few valid rows after featurization.", "n_used": kept}

    X = np.stack(X_list, axis=0)
    y = np.asarray(y_list, dtype=int)
    g = np.asarray(groups, dtype=object)
    train_m, test_m, split_tag = _group_holdout_masks(g, test_size=float(test_size), seed=int(seed))
    if int(train_m.sum()) < 20 or int(test_m.sum()) < 10 or len(np.unique(y[train_m])) < 2:
        return {
            "skipped": True,
            "reason": "Train/test too small after group holdout split.",
            "train_n": int(train_m.sum()),
            "test_n": int(test_m.sum()),
        }

    clf = LogisticRegression(max_iter=2000, solver="lbfgs")
    clf.fit(X[train_m], y[train_m])
    prob = clf.predict_proba(X[test_m])[:, 1]
    pred = (prob >= 0.5).astype(int)

    try:
        auroc = float(roc_auc_score(y[test_m], prob))
    except ValueError:
        auroc = None
    try:
        auprc = float(average_precision_score(y[test_m], prob))
    except ValueError:
        auprc = None

    return {
        "skipped": False,
        "source": f"sqlite:{sqlite_path.name}",
        "task": "pairwise_peptide_target_lr_on_concat_embed",
        "split_mode": f"{split_mode};{split_tag}",
        "n_used": int(X.shape[0]),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "train_n": int(train_m.sum()),
        "test_n": int(test_m.sum()),
        "auroc": auroc,
        "auprc": auprc,
        "accuracy": float(accuracy_score(y[test_m], pred)),
        "embedding_version": EMBEDDING_VERSION,
        "target_embed": {"kind": "hashed_char_ngrams", "dim": int(target_dim), "ngram": int(target_ngram)},
    }


def merge_into_state_json(state_path: Path, patches: dict[str, dict[str, Any]]) -> None:
    """patches: benchmark_id -> {status, metrics: [{value, baseline_or_ref}] }"""
    data = json.loads(state_path.read_text(encoding="utf-8"))
    data["updated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for b in data.get("benchmarks", []):
        bid = b.get("id")
        if bid not in patches:
            continue
        p = patches[bid]
        if "status" in p:
            b["status"] = p["status"]
        if "metrics" in p:
            b["metrics"] = p["metrics"]
        elif "metric_strings" in p:
            # list of (idx, value, baseline)
            for upd in p["metric_strings"]:
                idx, val, base = upd
                while len(b.get("metrics", [])) <= idx:
                    b.setdefault("metrics", []).append({"name": "", "value": None, "baseline_or_ref": None, "comment": ""})
                b["metrics"][idx]["value"] = val
                if base is not None:
                    b["metrics"][idx]["baseline_or_ref"] = base
    state_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
