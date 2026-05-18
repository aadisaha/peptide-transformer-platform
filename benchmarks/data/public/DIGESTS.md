# Public peptide data sources (digest)

Short reference for expanding training data and benchmarks. Verify licensing and citation requirements before bulk download. This file complements [SOURCES.txt](SOURCES.txt) (pinned URLs for the automated benchmark runner).

**Internal head ↔ benchmark mapping (honesty layer):** [`../../../peptide_platform/benchmarks/task_mapping.yaml`](../../../peptide_platform/benchmarks/task_mapping.yaml).

## Therapeutics Data Commons (TDC)

- **What:** Standardized drug-discovery tasks (including peptide- and antibody-adjacent bundles).
- **Use here:** Develop/tap developability; ProteinPeptide binding (see caveats in `benchmarks/state.json`).
- **Get data:** PyTDC / https://tdcommons.ai/

## IBM PeptideGeneralizationBenchmarks (PPB-adjacent)

- **What:** Apache-2.0 downstream CSVs (cyclic classification, binding regression, etc.).
- **Use here:** Already wired via `run_public_benchmarks --suite ppb`.
- **Get data:** https://github.com/IBM/PeptideGeneralizationBenchmarks

## CPPsite3

- **What:** Large CPP repository (natural and non-natural entries).
- **Use here:** Positives in automated CPP proxy; optional user-pinned CSV via `--cpp-site3-csv`.
- **Get data:** https://webs.iiitd.edu.in/raghava/cppsite3/

## pLM4CPPs dataset

- **What:** CPP vs non-CPP sequences (XLSX / Kelm splits).
- **Use here:** Primary CPP binary benchmark and **negative pool** for several proxy tasks.
- **Get data:** https://github.com/drkumarnandan/pLM4CPPs

## PepMSND

- **What:** Peptide blood stability measurements (Excel).
- **Use here:** Median T1/2 binary proxy benchmark.
- **Get data:** https://github.com/hmenghu/PepMSND

## ToxiPep

- **What:** Peptide toxicity classification (FASTA splits).
- **Use here:** Toxicity-style binary eval (not identical to in-house immunogenicity head).
- **Get data:** https://github.com/GGCL7/ToxiPep

## PepPCBench

- **What:** Protein–peptide complex benchmark (structure-focused).
- **Use here:** Sequence proxy + optional DockQ CSV ingest; true SOTA is structure metrics.
- **Get data:** https://github.com/zhaisilong/PepPCBench

## Peptide Property Benchmark (PPB portal)

- **What:** Multi-task portal aggregating many peptide property datasets (paper + molmatrix site).
- **Use here:** Umbrella row in `state.json`; not fully automated in-repo.
- **Get data:** http://ppb.molmatrix.com/index.html (plus preprint linked in state.json).

## GtoPdb / IUPHAR (already in ingest path)

- **What:** Ligand–target interactions; peptide ligands and mechanisms.
- **Use here:** `ingest_gtopdb.py` builds much of SQLite supervision.
- **Get data:** https://www.guidetopharmacology.org/ (see `technical.md`).

## High-value expansions (not yet ingested in-repo)

| Resource | Role | Notes |
|----------|------|--------|
| **APD** / **DBAASP** | Antimicrobial / bioactivity peptides | Large; watch redundancy with other AMP DBs. |
| **SATPdb** | Therapeutic peptide sequences + annotations | Good for broad functional weak labels. |
| **IEDB** | Epitopes / immunogenicity-related | Huge; subset to peptide-length and task scope. |
| **CPPsite3 (full negatives)** | Canonical CPP vs non-CPP if you export their negatives | Reduces “proxy” caveat vs pLM4CPPs negatives. |

## Synthetic / generated data

- **Augmentation** near real peptides: OK as **extra training** with clear provenance; keep out of held-out test.
- **Oracle labels** (docking, external predictors): treat as a **separate supervision tier**; do not mix with gold experimental labels without tagging.
- **Self-labeling** with the same model you evaluate: avoid as primary training signal (collapses to self-distillation).
