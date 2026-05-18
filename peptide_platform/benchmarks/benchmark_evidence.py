"""
Static comparability metadata for benchmarks/state.json rows.

Values for `comparability`:
- published_sota — a concrete published number exists for a closely related task/setup (still read caveats).
- related_baselines — literature / leaderboards give related numbers but not the exact same split or label.
- custom_or_proxy — in-house corpus, or a deliberate proxy (negatives, pooled splits, wrong modality).

Run: python -m peptide_platform.scripts.sync_benchmark_evidence
"""

from __future__ import annotations

from typing import Any

# benchmark id -> fields merged into state.json by sync_benchmark_evidence
COMPARABILITY_REGISTRY: dict[str, dict[str, Any]] = {
    "tdc_develop_tap": {
        "comparability": "related_baselines",
        "external_comparison": {
            "summary": "TDC Develop/tap is a real public benchmark, but in-repo we did not pin a single verified leaderboard-best score for the exact label (e.g. CDR_Length).",
            "reference_metric": None,
            "reference_value": None,
            "gap_note": "Compare to TDC-reported metrics for the same label when claiming rank; our run uses frozen peptide-style embedding on antibody sequence strings.",
            "links": [{"label": "Therapeutics Data Commons", "url": "https://tdcommons.ai/"}],
        },
    },
    "tdc_peptide_protein_binding": {
        "comparability": "custom_or_proxy",
        "external_comparison": {
            "summary": "Official TDC protein–peptide binding leaderboard targets full task setup; this repo pools splits, aggregates median KD per peptide–target, and uses peptide-only embeddings.",
            "reference_metric": None,
            "reference_value": None,
            "gap_note": "Not apples-to-apples with published binding SOTA; tiny labeled n after filtering.",
            "links": [{"label": "TDC", "url": "https://tdcommons.ai/"}],
        },
    },
    "plm4cpps_kelm_cpp": {
        "comparability": "related_baselines",
        "external_comparison": {
            "summary": "Recent CPP papers report very high AUROC (~0.99) on some CPP benchmarks; pLM4CPPs paper emphasizes ACC/MCC on Kelm rather than AUROC on the full XLSX merge.",
            "reference_metric": "ACC / MCC (pLM4CPPs Kelm, paper)",
            "reference_value": "~0.901 ACC / ~0.802 MCC (order-of-magnitude; see paper)",
            "gap_note": "Our AUROC on merged CPP vs non-CPP is strong but below top-reported AUC on some CPP suites; metrics and negatives differ.",
            "links": [
                {"label": "pLM4CPPs", "url": "https://github.com/drkumarnandan/pLM4CPPs"},
            ],
        },
    },
    "cppsite3_cpp": {
        "comparability": "custom_or_proxy",
        "external_comparison": {
            "summary": "CPPsite3 is a real CPP repository; our automated row balances natural CPPsite3 positives against pLM4CPPs non-CPP negatives (not CPPsite3’s own negative protocol).",
            "reference_metric": None,
            "reference_value": None,
            "gap_note": "High AUROC here supports CPP-like signal in the embedding; it is not a canonical CPPsite3 leaderboard score.",
            "links": [{"label": "CPPsite 3.0", "url": "https://webs.iiitd.edu.in/raghava/cppsite3/"}],
        },
    },
    "cppsite3_non_natural_cpp": {
        "comparability": "custom_or_proxy",
        "external_comparison": {
            "summary": "Same proxy-negative design as natural CPPsite3 row; additionally restricted to 20-AA-scorable non-natural rows only.",
            "reference_metric": None,
            "reference_value": None,
            "gap_note": "Proxy task; most CPPsite3 non-natural entries are excluded from this subset.",
            "links": [
                {"label": "CPPsite 3.0 downloads", "url": "https://webs.iiitd.edu.in/raghava/cppsite3/downloads.php"}
            ],
        },
    },
    "pepmsnd_stability": {
        "comparability": "published_sota",
        "external_comparison": {
            "summary": "PepMSND paper reports strong model performance on blood stability (e.g. AUC ~0.912, ACC ~0.867, MCC ~0.726 on their benchmark — see paper for exact table).",
            "reference_metric": "AUC (paper, PepMSND benchmark)",
            "reference_value": "~0.912",
            "gap_note": "Our median-split T1/2 proxy + embed+LR is rough vs paper setup; order-of-magnitude gap ~0.11 AUC vs cited paper AUC if taken at face value.",
            "links": [
                {"label": "PepMSND (GitHub)", "url": "https://github.com/hmenghu/PepMSND"},
                {"label": "Digital Discovery (paper)", "url": "https://pubs.rsc.org/en/content/articlelanding/2025/dd/d5dd00118h"},
            ],
        },
    },
    "toxipep_toxicity_proxy": {
        "comparability": "published_sota",
        "external_comparison": {
            "summary": "ToxinPred 3.0 and related work report higher AUROC on toxicity tasks (e.g. hybrid methods up to ~0.98; strong ML ~0.95; LLM setups ~0.93 — see primary literature).",
            "reference_metric": "AUROC (independent sets, ToxinPred-class)",
            "reference_value": "up to ~0.98 (hybrid, literature)",
            "gap_note": "Our ToxiPep split + embed+LR is solid but below top published toxicity predictors; head mapping uses immunogenicity as a loose proxy.",
            "links": [
                {"label": "ToxiPep (GitHub)", "url": "https://github.com/GGCL7/ToxiPep"},
            ],
        },
    },
    "custom_mechanism": {
        "comparability": "custom_or_proxy",
        "external_comparison": {
            "summary": "Internal mechanism_class ontology and bundled/held-out CSV; no external SOTA scalar.",
            "reference_metric": None,
            "reference_value": None,
            "gap_note": "Use only for internal iteration and versioning.",
            "links": [],
        },
    },
    "peppcbench_structure": {
        "comparability": "custom_or_proxy",
        "external_comparison": {
            "summary": "PepPCBench SOTA discussion targets structure quality (e.g. DockQ, lDDT, AF3-class models); our primary metric is a sequence proxy (peptides vs non-CPP).",
            "reference_metric": "Structure metrics (literature)",
            "reference_value": None,
            "gap_note": "Do not compare proxy AUROC to AlphaFold3-class complex SOTA.",
            "links": [{"label": "PepPCBench", "url": "https://github.com/zhaisilong/PepPCBench"}],
        },
    },
    "ppb_ibm_classification_proxy": {
        "comparability": "related_baselines",
        "external_comparison": {
            "summary": "IBM PeptideGeneralizationBenchmarks and PPB literature emphasize large pretrained models on multi-dataset peptide property tasks; no single pinned scalar for each downstream CSV here.",
            "reference_metric": None,
            "reference_value": None,
            "gap_note": "Good internal transfer probe; compare only to baselines trained on the same IBM files and splits.",
            "links": [
                {"label": "IBM PeptideGeneralizationBenchmarks", "url": "https://github.com/IBM/PeptideGeneralizationBenchmarks"},
            ],
        },
    },
    "ppb_ibm_binding_downstream": {
        "comparability": "related_baselines",
        "external_comparison": {
            "summary": "Same family as PPB/IBM peptide property evaluation; c-binding.csv has no official in-repo leaderboard scalar.",
            "reference_metric": None,
            "reference_value": None,
            "gap_note": "Default sequence-grouped split + row cap; use for relative tracking across embedding versions.",
            "links": [
                {"label": "IBM PeptideGeneralizationBenchmarks", "url": "https://github.com/IBM/PeptideGeneralizationBenchmarks"},
            ],
        },
    },
    "ppb_watchlist": {
        "comparability": "related_baselines",
        "external_comparison": {
            "summary": "PPB portal aggregates many tasks; large pretrained models tend to lead on standardized peptide property benchmarks (see PPB preprint).",
            "reference_metric": None,
            "reference_value": None,
            "gap_note": "No single scalar; automate portal exports or cite paper aggregates when making claims.",
            "links": [
                {"label": "PPB portal", "url": "http://ppb.molmatrix.com/index.html"},
                {"label": "PPB (bioRxiv)", "url": "https://www.biorxiv.org/content/10.64898/2026.02.09.704773"},
            ],
        },
    },
}
