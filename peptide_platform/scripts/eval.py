from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, hamming_loss
from sklearn.model_selection import train_test_split
from sqlalchemy import select
from sqlalchemy.orm import Session

from peptide_platform.core.db import get_engine
from peptide_platform.core.embedding import embed_peptide
from peptide_platform.core.heads import ConstantHeadModel, MultiHeadBundle, train_multitask_heads
from peptide_platform.core.schema import Peptide


def _predict_label(head: Any, x: np.ndarray) -> str:
    dist = head.predict_proba(x.reshape(1, -1))
    return str(max(dist.items(), key=lambda kv: kv[1])[0])


def _eval_single_label(head: Any, X: np.ndarray, y: list[str]) -> dict[str, Any]:
    if isinstance(head, ConstantHeadModel):
        return {"skipped": True, "reason": "single_class_or_constant_head", "n_test": len(y)}
    preds = [_predict_label(head, X[i]) for i in range(X.shape[0])]
    return {
        "skipped": False,
        "n_test": len(y),
        "accuracy": float(accuracy_score(y, preds)),
    }


def _eval_multilabel(mlt: Any, X: np.ndarray, y: list[list[str]]) -> dict[str, Any]:
    Y_true = mlt.mlb.transform(y)
    if Y_true.size == 0 or Y_true.shape[1] == 0:
        return {"skipped": True, "reason": "no_labels_in_binarizer", "n_test": len(y)}
    probs = mlt.clf.predict_proba(X)
    Y_pred = (probs >= 0.5).astype(int)
    return {
        "skipped": False,
        "n_test": len(y),
        "hamming_loss": float(hamming_loss(Y_true, Y_pred)),
        "f1_micro": float(f1_score(Y_true, Y_pred, average="micro", zero_division=0)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Holdout evaluation for multitask heads (same family as train_heads).")
    p.add_argument("--test-fraction", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dim", type=int, default=256)
    args = p.parse_args()

    engine = get_engine(echo=False)
    with Session(engine) as session:
        peptides = list(session.scalars(select(Peptide)).all())
    if len(peptides) < 5:
        raise SystemExit("Need at least 5 DB rows for a simple holdout evaluation.")

    dim = int(args.dim)
    X_list: list[np.ndarray] = []
    y_class: list[str] = []
    y_target: list[str] = []
    y_mech: list[str] = []
    y_stab: list[str] = []
    y_entry: list[str] = []
    y_imm: list[str] = []
    y_targets: list[list[str]] = []

    for p_row in peptides:
        X_list.append(embed_peptide(p_row.sequence, dim=dim, helm=p_row.helm or None).combined)
        y_class.append(p_row.peptide_class)
        y_target.append(p_row.target_family)
        y_mech.append(p_row.mechanism_class)
        y_stab.append(p_row.serum_stability_risk)
        y_entry.append(p_row.cell_entry_likelihood)
        y_imm.append(p_row.immunogenicity_warning)
        y_targets.append(list(p_row.targets or []))

    X = np.stack(X_list, axis=0)
    n = X.shape[0]
    idx = np.arange(n)
    y_pc = np.array(y_class)
    uniq, counts = np.unique(y_pc, return_counts=True)
    strat = y_pc if len(uniq) >= 2 and int(counts.min()) >= 2 else None
    try:
        train_idx, test_idx = train_test_split(
            idx,
            test_size=float(args.test_fraction),
            random_state=int(args.seed),
            stratify=strat,
        )
    except ValueError:
        train_idx, test_idx = train_test_split(
            idx,
            test_size=float(args.test_fraction),
            random_state=int(args.seed),
            stratify=None,
        )

    def take(lst: list[Any], indices: np.ndarray) -> list[Any]:
        return [lst[int(i)] for i in indices]

    bundle: MultiHeadBundle = train_multitask_heads(
        X=X[train_idx],
        peptide_class=take(y_class, train_idx),
        target_family=take(y_target, train_idx),
        mechanism_class=take(y_mech, train_idx),
        serum_stability_risk=take(y_stab, train_idx),
        cell_entry_likelihood=take(y_entry, train_idx),
        immunogenicity_warning=take(y_imm, train_idx),
        targets=take(y_targets, train_idx),
        dim=dim,
    )

    X_te = X[test_idx]
    out: dict[str, Any] = {
        "n_total": n,
        "n_train": int(train_idx.shape[0]),
        "n_test": int(test_idx.shape[0]),
        "test_fraction": float(args.test_fraction),
        "seed": int(args.seed),
        "dim": dim,
        "single_label": {},
    }

    heads_map = {
        "peptide_class": bundle.peptide_class,
        "target_family": bundle.target_family,
        "mechanism_class": bundle.mechanism_class,
        "serum_stability_risk": bundle.serum_stability_risk,
        "cell_entry_likelihood": bundle.cell_entry_likelihood,
        "immunogenicity_warning": bundle.immunogenicity_warning,
    }
    ys_map = {
        "peptide_class": y_class,
        "target_family": y_target,
        "mechanism_class": y_mech,
        "serum_stability_risk": y_stab,
        "cell_entry_likelihood": y_entry,
        "immunogenicity_warning": y_imm,
    }
    for name, head in heads_map.items():
        y_te = take(ys_map[name], test_idx)
        out["single_label"][name] = _eval_single_label(head, X_te, y_te)

    if bundle.target_multilabel is not None:
        y_te_t = take(y_targets, test_idx)
        out["multilabel_targets"] = _eval_multilabel(bundle.target_multilabel, X_te, y_te_t)
    else:
        out["multilabel_targets"] = {"skipped": True, "reason": "no_multilabel_head"}

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
