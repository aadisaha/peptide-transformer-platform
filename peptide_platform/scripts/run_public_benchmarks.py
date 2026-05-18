"""
Run public / proxy benchmark evaluations and optionally update benchmarks/state.json.

Examples:
  python -m peptide_platform.scripts.run_public_benchmarks --suite cpp,tox,pepmsnd --write-state
  python -m peptide_platform.scripts.run_public_benchmarks --suite cpp --split-mode random_stratified  # legacy iid-style split
  python -m peptide_platform.scripts.run_public_benchmarks --suite tox --no-baselines
  python -m peptide_platform.scripts.run_public_benchmarks --suite peppcbench --write-state
  python -m peptide_platform.scripts.run_public_benchmarks --suite peppcbench --peppcbench-dockq-csv results/af3_dockq.csv --write-state
  python -m peptide_platform.scripts.run_public_benchmarks --suite cpp --cpp-site3-csv path/to.csv --write-state
  python -m peptide_platform.scripts.run_public_benchmarks --suite tdc --tdc-label CDR_Length
  python -m peptide_platform.scripts.render_benchmarks   # refresh HTML after --write-state

Public CSVs cache under benchmarks/data/public/*.csv (see SOURCES.txt).
Requires scipy for TDC Spearman paths. Optional: pip install -r requirements-benchmarks.txt (PyTDC, pandas, openpyxl).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from peptide_platform.benchmarks.datasets_public import (
    ensure_cpp_benchmark_csv,
    ensure_cppsite3_natural_vs_plm4neg_csv,
    ensure_cppsite3_non_natural_vs_plm4neg_csv,
    ensure_pepmsnd_stability_csv,
    ensure_peppcbench_vs_plm4neg_csv,
    ensure_ppb_ibm_c_binding_csv,
    ensure_ppb_ibm_classification_csvs,
    ensure_toxipep_train_csv,
)
from peptide_platform.benchmarks.external_runner import (
    eval_binary_csv,
    eval_gtopdb_pairwise_binding_from_sqlite,
    eval_mechanism_csv,
    eval_ppb_ibm_binding_csv,
    eval_tdc_peptide_dataset,
    eval_tdc_protein_peptide_brown,
    merge_into_state_json,
    repo_root,
    summarize_peppcbench_dockq_csv,
)
from peptide_platform.core.embedding import EMBEDDING_VERSION

_SUITE_ALLOWED = frozenset(
    {"all", "tdc", "cpp", "tox", "pepmsnd", "mechanism", "ppb", "peppcbench", "gtopdb_pairs", "local"}
)


def _fmt_auroc_baselines(res: object) -> str:
    d = getattr(res, "baseline_aurocs", None)
    if not d:
        return ""
    parts = [f"{k}={float(v):.4f}" for k, v in sorted(d.items()) if v is not None and v == v]
    return " | baselines_AUROC " + ", ".join(parts) if parts else ""


def _fmt_spearman_baselines(d: dict | None) -> str:
    if not d:
        return ""
    parts = [f"{k}={float(v):.4f}" for k, v in sorted(d.items()) if v is not None and v == v]
    return " | baselines_Spearman " + ", ".join(parts) if parts else ""


def _fmt_mechanism_baseline(res: object) -> str:
    v = getattr(res, "macro_f1_baseline_aa_comp", None)
    if v is None or v != v:
        return ""
    return f" | baseline_aaComp_macroF1={float(v):.4f}"


def _parse_suites(spec: str) -> list[str]:
    parts = [x.strip().lower() for x in spec.split(",") if x.strip()]
    bad = [x for x in parts if x not in _SUITE_ALLOWED]
    if bad:
        raise argparse.ArgumentTypeError(f"Unknown suite(s) {bad}. Allowed: {sorted(_SUITE_ALLOWED)}")
    return parts if parts else ["all"]


def main() -> None:
    root = repo_root()
    p = argparse.ArgumentParser(description="Evaluate frozen embedding + heads on public/proxy benchmarks.")
    p.add_argument(
        "--suite",
        type=str,
        default="all",
        help="Comma-separated: all | tdc | cpp | tox | pepmsnd | mechanism | ppb | peppcbench | gtopdb_pairs | local (local = cpp+tox only).",
    )
    p.add_argument("--write-state", action="store_true", help="Merge metrics into benchmarks/state.json")
    p.add_argument(
        "--tdc-label",
        default=None,
        help="TDC Develop/tap label_name (e.g. CDR_Length, PSH). Default: first label from TDC.",
    )
    p.add_argument(
        "--tdc-dataset",
        default=None,
        help="Deprecated alias for --tdc-label (kept for older CLI examples).",
    )
    p.add_argument("--max-rows", type=int, default=4000, help="Cap rows per TDC split for speed.")
    p.add_argument(
        "--max-binary-rows",
        type=int,
        default=12000,
        help="Max peptide rows to embed for CPP / toxicity / PepMSND CSV eval (after download).",
    )
    p.add_argument(
        "--refresh-data",
        action="store_true",
        help="Re-download public CPP / ToxiPep / PepMSND / CPPsite3 (natural+non-natural) / PepPCBench / PPB IBM CSV "
        "(and rebuild fused proxy files).",
    )
    p.add_argument(
        "--cpp-source",
        choices=["full", "kelm"],
        default="full",
        help="pLM4CPPs CPP benchmark file: full XLSX merge (~5.4k rows, needs openpyxl) or small Kelm CSVs.",
    )
    p.add_argument(
        "--cpp-site3-csv",
        default=None,
        metavar="PATH",
        help="Optional sequence,label CSV (CPP positive=1 vs control=0) to score the cppsite3_cpp registry row. "
        "If set, overrides the automatic CPPsite3↔pLM4CPPs-negative proxy for benchmarks/state.json id cppsite3_cpp.",
    )
    p.add_argument(
        "--peppcbench-dockq-csv",
        default=None,
        metavar="PATH",
        help="Optional PepPCBench DockQ CSV (e.g. results/af3_dockq.csv from evaluate/cal_dockq.py). "
        "Updates the structure metric slot on id peppcbench_structure. Env: PEPPCBENCH_DOCKQ_CSV.",
    )
    p.add_argument(
        "--mechanism-csv",
        default=None,
        metavar="PATH",
        help="CSV with columns sequence,mechanism_class[,helm] for custom_mechanism benchmark. "
        "Default: benchmarks/data/mechanism_benchmark_seed.csv under the repo root.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--split-mode",
        choices=["grouped_sequence", "random_stratified"],
        default="grouped_sequence",
        help="CSV evals: group by exact sequence so duplicates cannot span train+test (default). "
        "random_stratified reproduces legacy iid-style splits.",
    )
    p.add_argument(
        "--no-baselines",
        action="store_true",
        help="Skip trivial baseline metrics (length / composition / physio / k-mer LR, or Ridge for regression).",
    )
    p.add_argument(
        "--pair-split-mode",
        choices=["target_heldout", "peptide_heldout"],
        default="target_heldout",
        help="GtoPdb pairwise benchmark: hold out targets or hold out peptides.",
    )
    p.add_argument(
        "--negatives-per-positive",
        type=int,
        default=1,
        help="GtoPdb pairwise benchmark: sampled unknown negatives per positive (default 1).",
    )
    args = p.parse_args()

    suite = _parse_suites(args.suite)
    run_tdc = "all" in suite or "tdc" in suite
    run_cpp = "all" in suite or "cpp" in suite or "local" in suite
    run_tox = "all" in suite or "tox" in suite or "local" in suite
    run_pepmsnd = "all" in suite or "pepmsnd" in suite
    run_mechanism = "all" in suite or "mechanism" in suite
    run_ppb = "all" in suite or "ppb" in suite
    run_peppcbench = "all" in suite or "peppcbench" in suite
    run_gtopdb_pairs = "all" in suite or "gtopdb_pairs" in suite

    heads_path = root / "peptide_platform" / "models" / "heads.pkl"
    state_path = root / "benchmarks" / "state.json"
    last_run_path = root / "benchmarks" / "last_run.json"

    report: dict = {
        "embedding_version": EMBEDDING_VERSION,
        "eval_config": {"split_mode": args.split_mode, "baselines": not args.no_baselines},
        "suites": {},
    }
    patches: dict = {}

    cpp_csv_path: Path | None = None
    tox_csv_path: Path | None = None
    if run_tox:
        tox_csv_path = ensure_toxipep_train_csv(force=bool(args.refresh_data))
    if run_cpp:
        cpp_csv_path = ensure_cpp_benchmark_csv(
            source=str(args.cpp_source),
            force_refresh=bool(args.refresh_data),
        )

    if run_gtopdb_pairs:
        db_path = root / "peptide_platform" / "data" / "peptides.sqlite"
        gtop_res = eval_gtopdb_pairwise_binding_from_sqlite(
            db_path,
            split_mode=str(args.pair_split_mode),
            negatives_per_positive=int(args.negatives_per_positive),
            seed=int(args.seed),
        )
        report["suites"]["gtopdb_pairwise_binding"] = gtop_res
        if args.write_state:
            bid = (
                "gtopdb_pair_binding_target_heldout"
                if str(args.pair_split_mode) == "target_heldout"
                else "gtopdb_pair_binding_peptide_heldout"
            )
            if gtop_res.get("skipped"):
                patches[bid] = {
                    "status": "skipped",
                    "metric_strings": [
                        (0, f"skipped: {gtop_res.get('reason', 'unknown')}", None),
                    ],
                }
            else:
                parts = [
                    "GtoPdb_pairs",
                    gtop_res.get("task", ""),
                    f"split={gtop_res.get('split_mode', '')}",
                    f"n={gtop_res.get('n_used')}",
                    f"train_n={gtop_res.get('train_n')}",
                    f"test_n={gtop_res.get('test_n')}",
                ]
                if gtop_res.get("auroc") is not None:
                    parts.append(f"AUROC={float(gtop_res['auroc']):.4f}")
                if gtop_res.get("auprc") is not None:
                    parts.append(f"AUPRC={float(gtop_res['auprc']):.4f}")
                if gtop_res.get("accuracy") is not None:
                    parts.append(f"acc@0.5={float(gtop_res['accuracy']):.4f}")
                patches[bid] = {"status": "evaluated", "metric_strings": [(0, "; ".join(parts), None)]}

    if run_tdc:
        tdc_label = args.tdc_label or args.tdc_dataset
        tap_res = eval_tdc_peptide_dataset(
            dataset_name=tdc_label,
            tdc_label=tdc_label,
            max_rows=int(args.max_rows),
            seed=int(args.seed),
        )
        brown_res = eval_tdc_protein_peptide_brown(
            max_rows_train=int(args.max_rows),
            max_rows_test=max(int(args.max_rows) // 3, 200),
            seed=int(args.seed),
            split_mode=str(args.split_mode),
            run_baselines=not args.no_baselines,
        )
        report["suites"]["tdc_develop_tap"] = tap_res
        report["suites"]["tdc_protein_peptide_brown"] = brown_res
        if args.write_state:
            if tap_res.get("skipped"):
                patches["tdc_develop_tap"] = {
                    "status": "skipped",
                    "metric_strings": [
                        (
                            0,
                            f"skipped: {tap_res.get('reason', 'unknown')} "
                            f"(dataset={tap_res.get('dataset', '')})",
                            None,
                        )
                    ],
                }
            else:
                parts = [
                    tap_res.get("tdc_bundle", "TDC"),
                    tap_res.get("task", ""),
                    f"target={tap_res.get('label_name')}",
                    f"dataset={tap_res.get('dataset')}",
                    f"train_n={tap_res.get('train_n')}",
                    f"test_n={tap_res.get('test_n')}",
                ]
                if tap_res.get("spearman_rho") is not None:
                    parts.append(f"Spearman_rho={tap_res['spearman_rho']:.4f}")
                if tap_res.get("accuracy") is not None:
                    parts.append(f"accuracy={tap_res['accuracy']:.4f}")
                patches["tdc_develop_tap"] = {
                    "status": "evaluated",
                    "metric_strings": [(0, "; ".join(parts), None)],
                }

            if brown_res.get("skipped"):
                patches["tdc_peptide_protein_binding"] = {
                    "status": "skipped",
                    "metric_strings": [
                        (
                            0,
                            f"skipped: {brown_res.get('reason', 'unknown')} "
                            f"({brown_res.get('dataset', '')})",
                            None,
                        )
                    ],
                }
            else:
                bp = [
                    brown_res.get("tdc_bundle", "TDC"),
                    brown_res.get("task", ""),
                    f"dataset={brown_res.get('dataset')}",
                    f"split={brown_res.get('split_mode', '')}",
                    f"n_pairs={brown_res.get('n_labeled_pairs', '')}",
                    f"train_n={brown_res.get('train_n')}",
                    f"test_n={brown_res.get('test_n')}",
                ]
                if brown_res.get("spearman_rho") is not None:
                    bp.append(f"Spearman_rho={brown_res['spearman_rho']:.4f}")
                bp_str = "; ".join(bp) + _fmt_spearman_baselines(brown_res.get("baseline_spearman"))
                patches["tdc_peptide_protein_binding"] = {
                    "status": "evaluated",
                    "metric_strings": [(0, bp_str, None)],
                }

    if run_cpp:
        assert cpp_csv_path is not None
        cpp_res = eval_binary_csv(
            cpp_csv_path,
            head_high_field="cell_entry_likelihood",
            heads_path=heads_path if heads_path.exists() else None,
            seed=int(args.seed),
            max_rows=int(args.max_binary_rows),
            split_mode=str(args.split_mode),
            run_baselines=not args.no_baselines,
        )
        cpp_src = "pLM4CPPs full XLSX (CPP + Non-CPP)" if "full" in cpp_csv_path.name else "pLM4CPPs Kelm CSVs"
        cpp_key = "cpp_plm4cpps_full" if "full" in cpp_csv_path.name else "cpp_plm4cpps_kelm"
        report["suites"][cpp_key] = {
            "source": cpp_src,
            "path": str(cpp_csv_path.relative_to(root)),
            "n_used": cpp_res.n_used,
            "auroc_embed_lr": cpp_res.auroc_embed_lr,
            "auroc_head_high": cpp_res.auroc_head_high,
            "note": cpp_res.note,
        }
        if args.write_state:
            v0 = (
                (
                    f"AUROC={cpp_res.auroc_embed_lr:.4f} (embed+LR) n={cpp_res.n_used} pos={cpp_res.n_pos} neg={cpp_res.n_neg}"
                    if cpp_res.auroc_embed_lr is not None
                    else "AUROC_LR unavailable (single class or too few rows)"
                )
                + _fmt_auroc_baselines(cpp_res)
            )
            v1 = (
                f"AUROC={cpp_res.auroc_head_high:.4f} (zero-shot cell_entry P(high))"
                if cpp_res.auroc_head_high is not None
                else "AUROC_head unavailable"
            )
            patches["plm4cpps_kelm_cpp"] = {
                "status": "evaluated",
                "metric_strings": [(0, v0, None), (1, v1, None)],
            }

        if args.cpp_site3_csv:
            site3 = Path(args.cpp_site3_csv).expanduser()
            if not site3.is_file():
                raise SystemExit(f"--cpp-site3-csv not a file: {site3}")
            site3 = site3.resolve()
            s3_res = eval_binary_csv(
                site3,
                head_high_field="cell_entry_likelihood",
                heads_path=heads_path if heads_path.exists() else None,
                seed=int(args.seed),
                max_rows=int(args.max_binary_rows),
                split_mode=str(args.split_mode),
                run_baselines=not args.no_baselines,
            )
            try:
                rel = site3.relative_to(root)
            except ValueError:
                rel = site3
            report["suites"]["cpp_cppsite3_pinned"] = {
                "source": "User-pinned CPP vs non-CPP CSV (CPPsite3-scale export)",
                "path": str(rel),
                "n_used": s3_res.n_used,
                "auroc_embed_lr": s3_res.auroc_embed_lr,
                "auroc_head_high": s3_res.auroc_head_high,
                "note": s3_res.note,
            }
            if args.write_state:
                u0 = (
                    (
                        f"AUROC={s3_res.auroc_embed_lr:.4f} (embed+LR) n={s3_res.n_used} pos={s3_res.n_pos} neg={s3_res.n_neg}"
                        if s3_res.auroc_embed_lr is not None
                        else "AUROC_LR unavailable"
                    )
                    + _fmt_auroc_baselines(s3_res)
                )
                u1 = (
                    f"AUROC={s3_res.auroc_head_high:.4f} (zero-shot cell_entry P(high))"
                    if s3_res.auroc_head_high is not None
                    else "AUROC_head unavailable"
                )
                patches["cppsite3_cpp"] = {
                    "status": "evaluated",
                    "metric_strings": [(0, u0, None), (1, u1, None)],
                }
        else:
            try:
                site3_path = ensure_cppsite3_natural_vs_plm4neg_csv(
                    plm4_combined_csv=cpp_csv_path,
                    force_refresh=bool(args.refresh_data),
                    seed=int(args.seed),
                )
            except Exception as err:
                report["suites"]["cpp_cppsite3_natural_proxy"] = {"skipped": True, "reason": repr(err)}
                if args.write_state:
                    patches["cppsite3_cpp"] = {
                        "status": "skipped",
                        "metric_strings": [(0, f"skipped: {err}", None), (1, "—", None)],
                    }
            else:
                s3_auto = eval_binary_csv(
                    site3_path,
                    head_high_field="cell_entry_likelihood",
                    heads_path=heads_path if heads_path.exists() else None,
                    seed=int(args.seed),
                    max_rows=int(args.max_binary_rows),
                    split_mode=str(args.split_mode),
                    run_baselines=not args.no_baselines,
                )
                report["suites"]["cpp_cppsite3_natural_proxy"] = {
                    "source": "CPPsite3 Natural_CPP3_download.csv (CPP=1) vs pLM4CPPs non-CPP (0)",
                    "path": str(site3_path.relative_to(root)),
                    "n_used": s3_auto.n_used,
                    "auroc_embed_lr": s3_auto.auroc_embed_lr,
                    "auroc_head_high": s3_auto.auroc_head_high,
                    "note": s3_auto.note,
                }
                if args.write_state:
                    a0 = (
                        (
                            f"AUROC={s3_auto.auroc_embed_lr:.4f} (embed+LR) n={s3_auto.n_used} pos={s3_auto.n_pos} neg={s3_auto.n_neg}"
                            if s3_auto.auroc_embed_lr is not None
                            else "AUROC_LR unavailable"
                        )
                        + _fmt_auroc_baselines(s3_auto)
                    )
                    a1 = (
                        f"AUROC={s3_auto.auroc_head_high:.4f} (zero-shot cell_entry P(high))"
                        if s3_auto.auroc_head_high is not None
                        else "AUROC_head unavailable"
                    )
                    patches["cppsite3_cpp"] = {
                        "status": "evaluated",
                        "metric_strings": [(0, a0, None), (1, a1, None)],
                    }

        try:
            nn_path = ensure_cppsite3_non_natural_vs_plm4neg_csv(
                plm4_combined_csv=cpp_csv_path,
                force_refresh=bool(args.refresh_data),
                seed=int(args.seed) + 100,
            )
        except Exception as err:
            report["suites"]["cpp_cppsite3_non_natural_proxy"] = {"skipped": True, "reason": repr(err)}
            if args.write_state:
                patches["cppsite3_non_natural_cpp"] = {
                    "status": "skipped",
                    "metric_strings": [(0, f"skipped: {err}", None), (1, "—", None)],
                }
        else:
            nn_res = eval_binary_csv(
                nn_path,
                head_high_field="cell_entry_likelihood",
                heads_path=heads_path if heads_path.exists() else None,
                seed=int(args.seed) + 100,
                max_rows=int(args.max_binary_rows),
                split_mode=str(args.split_mode),
                run_baselines=not args.no_baselines,
            )
            report["suites"]["cpp_cppsite3_non_natural_proxy"] = {
                "source": "CPPsite3 Non_Natural_CPP3_download.csv (CPP=1, 20-AA only) vs pLM4CPPs non-CPP (0)",
                "path": str(nn_path.relative_to(root)),
                "n_used": nn_res.n_used,
                "auroc_embed_lr": nn_res.auroc_embed_lr,
                "auroc_head_high": nn_res.auroc_head_high,
                "note": nn_res.note,
            }
            if args.write_state:
                n0 = (
                    (
                        f"AUROC={nn_res.auroc_embed_lr:.4f} (embed+LR) n={nn_res.n_used} pos={nn_res.n_pos} neg={nn_res.n_neg}"
                        if nn_res.auroc_embed_lr is not None
                        else "AUROC_LR unavailable"
                    )
                    + _fmt_auroc_baselines(nn_res)
                )
                n1 = (
                    f"AUROC={nn_res.auroc_head_high:.4f} (zero-shot cell_entry P(high))"
                    if nn_res.auroc_head_high is not None
                    else "AUROC_head unavailable"
                )
                patches["cppsite3_non_natural_cpp"] = {
                    "status": "evaluated",
                    "metric_strings": [(0, n0, None), (1, n1, None)],
                }

    if run_tox:
        assert tox_csv_path is not None
        tox_res = eval_binary_csv(
            tox_csv_path,
            head_high_field="immunogenicity_warning",
            heads_path=heads_path if heads_path.exists() else None,
            seed=int(args.seed),
            max_rows=int(args.max_binary_rows),
            split_mode=str(args.split_mode),
            run_baselines=not args.no_baselines,
        )
        report["suites"]["toxipep_0_9_train"] = {
            "source": "ToxiPep Dataset/0.9/train.txt FASTA (GitHub)",
            "path": str(tox_csv_path.relative_to(root)),
            "n_used": tox_res.n_used,
            "auroc_embed_lr": tox_res.auroc_embed_lr,
            "auroc_head_high": tox_res.auroc_head_high,
            "note": tox_res.note,
        }
        if args.write_state:
            v0 = (
                (
                    f"AUROC={tox_res.auroc_embed_lr:.4f} (embed+LR) n={tox_res.n_used} pos={tox_res.n_pos} neg={tox_res.n_neg}"
                    if tox_res.auroc_embed_lr is not None
                    else "AUROC_LR unavailable"
                )
                + _fmt_auroc_baselines(tox_res)
            )
            v1 = (
                f"AUROC={tox_res.auroc_head_high:.4f} (zero-shot immunogenicity_warning P(high))"
                if tox_res.auroc_head_high is not None
                else "AUROC_head unavailable"
            )
            patches["toxipep_toxicity_proxy"] = {
                "status": "evaluated",
                "metric_strings": [(0, v0, None), (1, v1, None)],
            }

    if run_pepmsnd:
        pep_only = "pepmsnd" in suite
        try:
            pep_csv = ensure_pepmsnd_stability_csv(force_refresh=bool(args.refresh_data))
        except ImportError as err:
            msg = str(err)
            report["suites"]["pepmsnd_median_t12"] = {"skipped": True, "reason": msg}
            if pep_only:
                raise SystemExit(f"PepMSND suite requires openpyxl: pip install -r requirements-benchmarks.txt\n{msg}") from err
            print(f"\n[skip pepmsnd] {msg}", flush=True)
            if args.write_state:
                patches["pepmsnd_stability"] = {
                    "status": "skipped",
                    "metric_strings": [
                        (0, f"skipped: need openpyxl (pip install -r requirements-benchmarks.txt). {msg}", None),
                        (1, "—", None),
                    ],
                }
        else:
            pep_res = eval_binary_csv(
                pep_csv,
                head_high_field="serum_stability_risk",
                heads_path=heads_path if heads_path.exists() else None,
                seed=int(args.seed),
                max_rows=int(args.max_binary_rows),
                split_mode=str(args.split_mode),
                run_baselines=not args.no_baselines,
            )
            report["suites"]["pepmsnd_median_t12"] = {
                "source": "PepMSND Dataset.xlsx — binary label from median T1/2 (hours)",
                "path": str(pep_csv.relative_to(root)),
                "n_used": pep_res.n_used,
                "auroc_embed_lr": pep_res.auroc_embed_lr,
                "auroc_head_high": pep_res.auroc_head_high,
                "note": pep_res.note,
            }
            if args.write_state:
                v0 = (
                    (
                        f"AUROC={pep_res.auroc_embed_lr:.4f} (embed+LR) n={pep_res.n_used} pos={pep_res.n_pos} neg={pep_res.n_neg}"
                        if pep_res.auroc_embed_lr is not None
                        else "AUROC_LR unavailable"
                    )
                    + _fmt_auroc_baselines(pep_res)
                )
                v1 = (
                    f"AUROC={pep_res.auroc_head_high:.4f} (zero-shot serum_stability P(high))"
                    if pep_res.auroc_head_high is not None
                    else "AUROC_head unavailable"
                )
                patches["pepmsnd_stability"] = {
                    "status": "evaluated",
                    "metric_strings": [(0, v0, None), (1, v1, None)],
                }

    if run_mechanism:
        mech_path = (
            Path(args.mechanism_csv).expanduser().resolve()
            if args.mechanism_csv
            else (root / "benchmarks" / "data" / "mechanism_benchmark_seed.csv").resolve()
        )
        if not mech_path.is_file():
            raise SystemExit(f"Mechanism benchmark CSV not found: {mech_path}")
        mech_res = eval_mechanism_csv(
            mech_path,
            heads_path=heads_path if heads_path.exists() else None,
            seed=int(args.seed),
            max_rows=int(args.max_binary_rows),
            split_mode=str(args.split_mode),
            run_baselines=not args.no_baselines,
        )
        try:
            rel_m = mech_path.relative_to(root)
        except ValueError:
            rel_m = mech_path
        report["suites"]["mechanism_csv"] = {
            "path": str(rel_m),
            "n_used": mech_res.n_used,
            "n_classes": mech_res.n_classes,
            "macro_f1_embed_lr": mech_res.macro_f1_embed_lr,
            "macro_f1_baseline_aa_comp": mech_res.macro_f1_baseline_aa_comp,
            "accuracy_head": mech_res.accuracy_head,
            "note": mech_res.note,
            "split_mode": mech_res.split_mode,
            "n_groups": mech_res.n_groups,
        }
        if args.write_state:
            m0 = (
                (
                    f"macro-F1={mech_res.macro_f1_embed_lr:.4f} (embed+LR) n={mech_res.n_used} classes={mech_res.n_classes}"
                    if mech_res.macro_f1_embed_lr is not None
                    else "macro-F1 unavailable (too few rows or classes)"
                )
                + _fmt_mechanism_baseline(mech_res)
            )
            m1 = (
                f"accuracy={mech_res.accuracy_head:.4f} (zero-shot mechanism_class head, same test split)"
                if mech_res.accuracy_head is not None
                else "zero-shot head skipped (constant head or heads.pkl missing)"
            )
            patches["custom_mechanism"] = {
                "status": "evaluated",
                "metric_strings": [(0, m0, None), (1, m1, None)],
            }

    if run_peppcbench:
        cpp_neg = cpp_csv_path
        if cpp_neg is None:
            cpp_neg = ensure_cpp_benchmark_csv(
                source=str(args.cpp_source),
                force_refresh=bool(args.refresh_data),
            )
        dockq_in = args.peppcbench_dockq_csv or os.environ.get("PEPPCBENCH_DOCKQ_CSV")
        dockq_m2: str | None = None
        if dockq_in:
            dq_path = Path(dockq_in).expanduser().resolve()
            summ = summarize_peppcbench_dockq_csv(dq_path)
            if summ.get("skipped"):
                dockq_m2 = f"DockQ ingest skipped: {summ.get('reason', 'unknown')}"
            else:
                dockq_m2 = (
                    f"mean DockQ={summ['mean_dockq']:.4f}; n={summ['n']}; file={dq_path.name} "
                    "(PepPCBench evaluate/cal_dockq.py)"
                )
        try:
            pep_mix = ensure_peppcbench_vs_plm4neg_csv(
                plm4_combined_csv=cpp_neg,
                force_refresh=bool(args.refresh_data),
                seed=int(args.seed),
            )
        except Exception as err:
            report["suites"]["peppcbench_peptide_proxy"] = {"skipped": True, "reason": repr(err)}
            if args.write_state:
                ms_pep: list[tuple[int, str | None, None]] = [
                    (0, f"skipped: {err}", None),
                    (1, "—", None),
                ]
                ms_pep.append((2, dockq_m2, None))
                bench_status = "skipped"
                if dockq_m2 is not None and dockq_m2.startswith("mean DockQ"):
                    bench_status = "partial"
                patches["peppcbench_structure"] = {
                    "status": bench_status,
                    "metric_strings": ms_pep,
                }
        else:
            pep_res = eval_binary_csv(
                pep_mix,
                head_high_field="cell_entry_likelihood",
                heads_path=heads_path if heads_path.exists() else None,
                seed=int(args.seed),
                max_rows=int(args.max_binary_rows),
                split_mode=str(args.split_mode),
                run_baselines=not args.no_baselines,
            )
            report["suites"]["peppcbench_peptide_proxy"] = {
                "source": "PepPCBench job_list peptides (RCSB FASTA) vs pLM4CPPs non-CPP negatives",
                "path": str(pep_mix.relative_to(root)),
                "n_used": pep_res.n_used,
                "auroc_embed_lr": pep_res.auroc_embed_lr,
                "auroc_head_high": pep_res.auroc_head_high,
                "note": pep_res.note,
            }
            if args.write_state:
                p0 = (
                    (
                        f"AUROC={pep_res.auroc_embed_lr:.4f} (embed+LR) n={pep_res.n_used} pos={pep_res.n_pos} neg={pep_res.n_neg}"
                        if pep_res.auroc_embed_lr is not None
                        else "AUROC_LR unavailable"
                    )
                    + _fmt_auroc_baselines(pep_res)
                )
                p1 = (
                    f"AUROC={pep_res.auroc_head_high:.4f} (zero-shot cell_entry P(high))"
                    if pep_res.auroc_head_high is not None
                    else "AUROC_head unavailable"
                )
                ms_ok: list[tuple[int, str | None, None]] = [(0, p0, None), (1, p1, None), (2, dockq_m2, None)]
                patches["peppcbench_structure"] = {
                    "status": "evaluated",
                    "metric_strings": ms_ok,
                }

    if run_ppb:
        ppb_csv = ensure_ppb_ibm_c_binding_csv(force=bool(args.refresh_data))
        ppb_res = eval_ppb_ibm_binding_csv(
            ppb_csv,
            max_rows=min(3000, int(args.max_binary_rows)),
            seed=int(args.seed),
            split_mode=str(args.split_mode),
            run_baselines=not args.no_baselines,
        )
        report["suites"]["ppb_ibm_binding"] = ppb_res
        if args.write_state:
            if ppb_res.get("skipped"):
                patches["ppb_ibm_binding_downstream"] = {
                    "status": "skipped",
                    "metric_strings": [
                        (0, f"skipped: {ppb_res.get('reason', 'unknown')} n={ppb_res.get('n_used', '')}", None),
                    ],
                }
            else:
                rho = ppb_res.get("spearman_rho")
                rho_s = (
                    f"Spearman_rho={float(rho):.4f}"
                    if isinstance(rho, (int, float)) and rho == rho
                    else "Spearman_rho=n/a"
                )
                p0 = (
                    f"{rho_s}; {ppb_res.get('task', '')}; "
                    f"train_n={ppb_res.get('train_n')}; test_n={ppb_res.get('test_n')}; "
                    f"{ppb_res.get('source', '')}"
                    + _fmt_spearman_baselines(ppb_res.get("baseline_spearman"))
                )
                patches["ppb_ibm_binding_downstream"] = {
                    "status": "evaluated",
                    "metric_strings": [(0, p0, None)],
                }

        try:
            ibm_cls = ensure_ppb_ibm_classification_csvs(force_refresh=bool(args.refresh_data))
        except Exception as err:
            report["suites"]["ppb_ibm_classification"] = {"skipped": True, "reason": repr(err)}
        else:
            per_cap = min(8000, int(args.max_binary_rows))
            csv_scan = min(40_000, max(per_cap * 5, 15_000))
            cls_jobs: list[tuple[str, Path, str]] = [
                ("c_cpp", ibm_cls["c_cpp"], "labels"),
                ("c_antibacterial", ibm_cls["c_antibacterial"], "Y"),
                ("c_antiviral", ibm_cls["c_antiviral"], "Y"),
            ]
            cls_metric_parts: list[str] = []
            for bid, csvp, lk in cls_jobs:
                try:
                    cres = eval_binary_csv(
                        csvp,
                        seq_key="sequence",
                        label_key=lk,
                        head_high_field="cell_entry_likelihood",
                        heads_path=heads_path if heads_path.exists() else None,
                        seed=int(args.seed),
                        max_rows=per_cap,
                        csv_row_limit=csv_scan,
                        split_mode=str(args.split_mode),
                        run_baselines=not args.no_baselines,
                    )
                except Exception as ex:
                    report["suites"][f"ppb_ibm_{bid}"] = {"skipped": True, "reason": repr(ex)}
                    cls_metric_parts.append(f"{bid}: skipped ({ex})")
                    continue
                report["suites"][f"ppb_ibm_{bid}"] = {
                    "path": str(csvp.relative_to(root)),
                    "n_used": cres.n_used,
                    "auroc_embed_lr": cres.auroc_embed_lr,
                    "auroc_head_high": cres.auroc_head_high,
                    "note": cres.note,
                }
                if cres.auroc_embed_lr is not None:
                    cls_metric_parts.append(
                        f"{bid}: AUROC_LR={cres.auroc_embed_lr:.4f} n={cres.n_used} pos={cres.n_pos} neg={cres.n_neg}"
                        + _fmt_auroc_baselines(cres)
                    )
                else:
                    cls_metric_parts.append(f"{bid}: AUROC_LR unavailable ({cres.note})")

            if args.write_state and cls_metric_parts:
                m0 = cls_metric_parts[0] if len(cls_metric_parts) > 0 else "—"
                m1 = cls_metric_parts[1] if len(cls_metric_parts) > 1 else "—"
                m2 = cls_metric_parts[2] if len(cls_metric_parts) > 2 else "—"
                patches["ppb_ibm_classification_proxy"] = {
                    "status": "evaluated",
                    "metric_strings": [(0, m0, None), (1, m1, None), (2, m2, None)],
                }
                patches["ppb_watchlist"] = {
                    "status": "partial",
                    "metric_strings": [
                        (
                            0,
                            "PPB portal (15 tasks) not automated here; IBM PeptideGeneralizationBenchmarks "
                            "cyclic subset evaluated under ppb_ibm_classification_proxy (+ binding under "
                            "ppb_ibm_binding_downstream).",
                            None,
                        )
                    ],
                }

    print(json.dumps(report, indent=2))
    last_run_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote {last_run_path.relative_to(root)}")

    if args.write_state and patches:
        merge_into_state_json(state_path, patches)
        # refresh snapshot fields
        data = json.loads(state_path.read_text(encoding="utf-8"))
        data.setdefault("model_snapshot", {})
        data["model_snapshot"]["embedding_version"] = EMBEDDING_VERSION
        state_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"Updated {state_path.relative_to(root)} — run: python -m peptide_platform.scripts.render_benchmarks")


if __name__ == "__main__":
    main()
