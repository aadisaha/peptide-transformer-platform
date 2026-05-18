"""Split policy + reproducibility manifest merged into benchmarks/state.json via sync_benchmark_evidence."""

from __future__ import annotations

from typing import Any

_DEFAULT: dict[str, Any] = {
    "test_fraction": 0.25,
    "cli": "python -m peptide_platform.scripts.run_public_benchmarks --seed N "
    "--split-mode grouped_sequence|random_stratified [--no-baselines]",
}

# benchmark id -> split_policy (human-readable) + eval_manifest (machine-ish)
BENCHMARK_SPLIT_META: dict[str, dict[str, Any]] = {
    "gtopdb_pair_binding_target_heldout": {
        "split_policy": "Binary pair classification from local SQLite `peptide_target_pairs` with 1:1 sampled unknown negatives; group-holdout by target_symbol (unseen targets).",
        "eval_manifest": {
            **_DEFAULT,
            "runner": "eval_gtopdb_pairwise_binding_from_sqlite",
            "split_mode": "target_heldout",
            "negatives": "sampled_unknown_pairs_1to1",
            "features": ["embed_peptide_combined", "hashed_char_ngrams_target_symbol"],
        },
    },
    "gtopdb_pair_binding_peptide_heldout": {
        "split_policy": "Binary pair classification from local SQLite `peptide_target_pairs` with 1:1 sampled unknown negatives; group-holdout by peptide_id (unseen peptides).",
        "eval_manifest": {
            **_DEFAULT,
            "runner": "eval_gtopdb_pairwise_binding_from_sqlite",
            "split_mode": "peptide_heldout",
            "negatives": "sampled_unknown_pairs_1to1",
            "features": ["embed_peptide_combined", "hashed_char_ngrams_target_symbol"],
        },
    },
    "tdc_develop_tap": {
        "split_policy": "Official PyTDC Develop/tap train/test via PyTDC get_split (not sequence-grouped in-repo).",
        "eval_manifest": {"runner": "eval_tdc_peptide_dataset", "note": "Antibody sequence column embedded as peptide."},
    },
    "tdc_peptide_protein_binding": {
        "split_policy": "Pooled TDC splits; median KD per (peptide,target); GroupShuffleSplit on peptide sequence (default).",
        "eval_manifest": {
            **_DEFAULT,
            "runner": "eval_tdc_protein_peptide_brown",
            "baselines_regression": ["length_ridge", "aa_comp_ridge", "physio_ridge"],
        },
    },
    "plm4cpps_kelm_cpp": {
        "split_policy": "StratifiedGroupKFold on exact sequence (default); optional random_stratified.",
        "eval_manifest": {**_DEFAULT, "runner": "eval_binary_csv", "baselines": ["length_lr", "aa_comp_lr", "physio_lr", "k3mer_lr"]},
    },
    "cppsite3_cpp": {
        "split_policy": "Same as pLM4CPPs CSV path (proxy negatives).",
        "eval_manifest": {**_DEFAULT, "runner": "eval_binary_csv"},
    },
    "cppsite3_non_natural_cpp": {
        "split_policy": "Same as pLM4CPPs CSV path (proxy negatives).",
        "eval_manifest": {**_DEFAULT, "runner": "eval_binary_csv"},
    },
    "pepmsnd_stability": {
        "split_policy": "StratifiedGroupKFold on sequence (default).",
        "eval_manifest": {**_DEFAULT, "runner": "eval_binary_csv"},
    },
    "toxipep_toxicity_proxy": {
        "split_policy": "StratifiedGroupKFold on sequence (default).",
        "eval_manifest": {**_DEFAULT, "runner": "eval_binary_csv"},
    },
    "custom_mechanism": {
        "split_policy": "StratifiedGroupKFold on seq|helm key (default).",
        "eval_manifest": {**_DEFAULT, "runner": "eval_mechanism_csv", "baselines": ["macroF1_multinomial_LR_aa_composition"]},
    },
    "peppcbench_structure": {
        "split_policy": "StratifiedGroupKFold on sequence for proxy AUROC (default).",
        "eval_manifest": {**_DEFAULT, "runner": "eval_binary_csv", "note": "Structure metrics optional via DockQ CSV."},
    },
    "ppb_ibm_classification_proxy": {
        "split_policy": "Per IBM CSV; StratifiedGroupKFold on sequence (default).",
        "eval_manifest": {**_DEFAULT, "runner": "eval_binary_csv"},
    },
    "ppb_ibm_binding_downstream": {
        "split_policy": "GroupShuffleSplit on sequence (default); Ridge Spearman vs labels.",
        "eval_manifest": {**_DEFAULT, "runner": "eval_ppb_ibm_binding_csv", "baselines_regression": ["length_ridge", "aa_comp_ridge", "physio_ridge"]},
    },
    "ppb_watchlist": {
        "split_policy": "Umbrella row; see IBM + portal tasks for real splits.",
        "eval_manifest": {"runner": "n/a"},
    },
}
