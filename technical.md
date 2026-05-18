# Technical overview (Peptide MoA platform)

This document tracks **implemented behavior** across releases, with emphasis on the current embedding + serving stack. **v1** was the original MVP; **v2-incremental** layers on monomer-library-aware features and a pluggable encoder interface without introducing heavyweight pretrained weights yet.

### Progress log (high level)

| Date (approx) | Change |
|----------------|--------|
| v1 | SQLite schema, seed + GtoPdb ingest, hashed k-mer monomer embedding + 13-D sequence features, multitask + multilabel heads, kNN retrieval, FastAPI + optional LLM report, Streamlit, `eval.py` holdout harness. |
| v2-incremental | `encoder.py`: `HashedKmerMonomerEncoder` + `MonomerSequenceEncoder` protocol; **8-D monomer meta-features** from Tier-1 statistics; `EMBEDDING_VERSION` + `meta.combined_dim` in API; **retrain required** after this bump. |
| v3-started | `uncertainty.py` + API `meta.head_uncertainty`: normalized entropy, top-1 probability, margin for each single-label head; compact top-`n` slice + entropy for **`targets`**. |
| v3-oracles | [`peptide_platform/core/oracles/`](peptide_platform/core/oracles/): `OracleRegistry` + `OracleContext`; **stub** `structure` / `docking` / **`structure_rerank`** (distillation hook); **`neighbor_evidence`** oracle summarizing kNN payload. API flag `include_oracles` adds `meta.oracles`. |
| v4-design | `design_engine.py`: single-point mutants from a 20-AA seed, **multi-objective** linear score from frozen heads, **chemistry / realism filters** (`compute_features`). Endpoints: **`POST /design_candidates`**, **`POST /design_agentic`**. |
| v5-guided | `guided_regularization.py`: optional **uncertainty regularizers** on design (no in-repo RL); **`rl_placeholder_note`** documents external policy training. Agentic endpoint returns a **tool trace** (validate → propose → score → rank). |
| v6-data-foundation | SQLite: **`provenance`**, **`supervision_tier`**, **`sequence_cluster_id`**, **`sample_weight`** on `peptides`; new **`peptide_target_pairs`** table (`target_pairs.py`, `init_db` / `ingest_gtopdb`). Head–task mapping: [`peptide_platform/benchmarks/task_mapping.yaml`](peptide_platform/benchmarks/task_mapping.yaml). **Rebuild DB** after pull: `init_db` or `ingest_gtopdb`. |
| v7-eval-hardening | CSV benchmarks default to **sequence-grouped** train/test (`StratifiedGroupKFold` / `GroupShuffleSplit`) via `run_public_benchmarks --split-mode grouped_sequence` (legacy: `random_stratified`). **Trivial baselines** (length / AA composition / physio / k-mer LR, or Ridge Spearman for regression) on the **same** folds. Registry: [`peptide_platform/benchmarks/benchmark_split_meta.py`](peptide_platform/benchmarks/benchmark_split_meta.py) merged into `state.json` as **`split_policy`** + **`eval_manifest`**. |
| Benchmark registry | Public benchmark tracker: [`benchmarks/state.json`](benchmarks/state.json) (`schema_version` &ge; 2 adds **`comparability`** + **`external_comparison`** via `python -m peptide_platform.scripts.sync_benchmark_evidence`), [`benchmarks/report.html`](benchmarks/report.html), `render_benchmarks` + **`run_public_benchmarks`**. Broader download targets: [`benchmarks/data/public/DIGESTS.md`](benchmarks/data/public/DIGESTS.md). **`heads.pkl`** targets **scikit-learn &ge;1.8** (see `requirements.txt`). |
| Next (planned) | Learned monomer encoder (self-supervised / contrastive), optional nonlinear heads, **real** structure/docking oracles (replace stubs), probability calibration. |

## Architecture

The codebase is a small Python package `peptide_platform/` with four layers:

1. **Persistence** — SQLite via SQLAlchemy (`peptide_platform/core/schema.py`, `peptide_platform/core/db.py`).
2. **Representation** — HELM-ish monomer tokenization, **pluggable monomer encoder** (default: hashed k-mers), **sequence-level engineered features**, and **monomer-level meta statistics** (`peptide_platform/core/helm.py`, `peptide_platform/core/encoder.py`, `peptide_platform/core/monomer_features.py`, `peptide_platform/core/embedding.py`, `peptide_platform/core/features.py`).
3. **Supervision** — multitask scikit-learn heads (multiclass logistic regression per task; optional multilabel logistic regression for gene-symbol targets) (`peptide_platform/core/heads.py`, `peptide_platform/scripts/train_heads.py`).
4. **Serving** — FastAPI: analyze + kNN + optional oracles; **design** endpoints for local mutant proposals and scoring (`peptide_platform/api/main.py`, `peptide_platform/core/retrieval.py`, `peptide_platform/core/reporting.py`, `peptide_platform/core/design_engine.py`).

Optional **Streamlit** UI posts JSON to the API (`peptide_platform/ui/app.py`).

## Database schema

Table `peptides` (see `Peptide` in `peptide_platform/core/schema.py`):

| Column | Role |
|--------|------|
| `peptide_id` | Primary key (string). |
| `name` | Human-readable name. |
| `sequence` | Canonical one-letter sequence (may be empty if HELM-only in some rows). |
| `helm` | Optional HELM-ish monomer string (MVP parser, not full HELM spec). |
| `modifications` | JSON list (reserved / future use). |
| `peptide_class`, `target_family`, `mechanism_class` | Coarse supervised labels for multitask heads. |
| `targets` | JSON list of gene symbols (multi-label supervision when present). |
| `serum_stability_risk`, `cell_entry_likelihood`, `immunogenicity_warning` | Coarse developability bins. |
| `reference` | Provenance / citation text. |
| `created_at` | Timestamp. |
| `provenance` | JSON list of source records (e.g. `[{"source":"gtopdb","ligand_id":"…"}]`). |
| `supervision_tier` | Row-level label confidence: `curated_manual`, `database_annotation`, `weak_metadata`, `oracle_computational`, `synthetic_augmented`, `unknown`. |
| `sequence_cluster_id` | Optional similarity cluster for grouped splits (empty until a clustering job runs). |
| `sample_weight` | Default `1.0`; future training weight for weak/synthetic rows. |

Table `peptide_target_pairs`: denormalized **peptide → target symbol** edges (same information as `targets` JSON, plus room for future assay fields). Populated by `init_db`, `ingest_gtopdb`, and `peptide_platform/core/target_pairs.pairs_from_peptide_targets`.

**Head ↔ public task honesty:** see [`peptide_platform/benchmarks/task_mapping.yaml`](peptide_platform/benchmarks/task_mapping.yaml).

## Data ingestion

### Seed dataset

`python -m peptide_platform.scripts.init_db` loads `peptide_platform/data/seed_peptides.csv` into SQLite. Target lists in CSV use **`;` separators** (not commas) so rows remain easy to parse.

### IUPHAR / GtoPdb bulk ingest

`python -m peptide_platform.scripts.ingest_gtopdb` downloads public GtoPdb peptide and interaction tables, **rebuilds** the SQLite DB from peptide rows, maps human **target gene symbols** into `targets`, and infers **`mechanism_class`** from human interaction `Type`/`Action` (majority vote per ligand). Rows from **`seed_peptides.csv`** are **merged in** afterward when their `peptide_id` and `(sequence, HELM)` are not already present (keeps curated demos alongside GtoPdb). Coverage depends on the downloaded snapshot.

## Monomer parsing and validation (HELM-ish)

**Tokenizer** (`peptide_platform/core/helm.py`):

- If the string contains `{` … `}`, the substring inside the first brace pair is split on `.` into monomer tokens (after light normalization and a small alias table, e.g. bracketed `[ac]` → `N-Ac`).
- Otherwise the entire string is treated as a dot-separated monomer list.

**`monomers_from_input(sequence, helm)`** prefers HELM when it yields tokens; otherwise it falls back to one-letter amino acids from `sequence`.

**`validate_monomers(..., strict=...)`**:

- `strict=False`: unknown tokens are listed in `unknown_monomers` but allowed (they still hash to distinct k-mer slots).
- `strict=True`: unknown tokens raise `InvalidHelm` (HTTP 400 from the API).

**`helm_tokens(helm)`** is the public accessor for the normalized token list (used for deduplicating “self” neighbors that match the query HELM).

**Monomer library** (`peptide_platform/core/monomer_library.py`): Tier-1-style allowlist consulted in strict mode for multi-character monomer IDs. **`lookup_tier1_monomer(id)`** returns the curated `Monomer` record (or `None`) and backs the monomer meta-feature layer.

## Embedding

`embed_peptide(sequence, dim=256, helm=...)` (`peptide_platform/core/embedding.py`) returns an `EmbedResult` with:

- `embedding`: hashed k-mer vector (`dim`, default 256)
- `feature_vector`: 13-D **sequence** features (scaled as before)
- `monomer_meta`: 8-D **Tier-1-aware monomer statistics** (new in v2-incremental)
- `combined`: concatenation of all three blocks

**Steps**

1. **Monomer sequence** from `monomers_from_input`.
2. **Monomer hash embedding** via `HashedKmerMonomerEncoder` in `peptide_platform/core/encoder.py` (implements `MonomerSequenceEncoder`): hashed k-mer bag over monomer strings (`k=3`), L2-normalized `dim`-D vector.
3. **Sequence engineered features** (`compute_features` in `peptide_platform/core/features.py`): 13 floats from **canonical 20-letter sequence only**. If no usable sequence is provided (e.g. HELM-only query), this block is **zeros** (sequence chemistry still absent for HELM-only rows).
4. **Monomer meta-features** (`monomer_meta_features` in `peptide_platform/core/monomer_features.py`): 8 floats — log-scaled length, fraction Tier-1-known, and fractional counts of D-AA / caps / linkers / lipids / topology markers / unknown tokens. This gives the heads **explicit** signal when chemistry is expressed in HELM even if sequence features are zeroed.

**Versioning**

- `peptide_platform.core.embedding.EMBEDDING_VERSION` bumps when `combined` layout changes.
- API `meta.embedding_version` and `meta.combined_dim` expose what the server used.
- **Breaking change:** older `heads.pkl` trained on the shorter vector **will not** match the new `combined` width — rerun `python -m peptide_platform.scripts.train_heads` after upgrading.

This stack remains **deterministic** and **lightweight** (no large pretrained peptide encoder yet); the protocol in `encoder.py` is the hook for swapping in a learned encoder later.

## Multitask heads

`train_multitask_heads` (`peptide_platform/core/heads.py`):

- For each single-label column, fit **`LogisticRegression` (multinomial / multiclass via sklearn)** with a `LabelEncoder`.
- If a column has fewer than two distinct classes in the training matrix, a **`ConstantHeadModel`** is used so training/serving never fails on degenerate columns (common after large public ingests for some sparse fields).

**Multilabel `targets`:**

- `MultiLabelBinarizer` + `OneVsRestClassifier(LogisticRegression)`.
- Exposed as `predict_proba` mapping gene symbol → probability (sorted descending in API output when present).

Trained weights are saved to `peptide_platform/models/heads.pkl` by `python -m peptide_platform.scripts.train_heads`.

## Retrieval (kNN)

`Retriever` (`peptide_platform/core/retrieval.py`):

- Embeds all DB peptides once via `load_all_embedded` (`peptide_platform/core/embedding_store.py`), using **`embed_peptide(..., helm=p.helm)`** so stored neighbors align with monomer-aware queries.
- Cosine similarity between query **combined** vector and corpus **combined** vectors.
- Retrieves an internal pool of size `max(k, k * pool_multiplier)`, then filters by `min_similarity` and fills up to `k` neighbors.

Each neighbor record includes **identifier, sequence, HELM, `targets`, similarity, labels, developability fields, and reference** for transparent evidence.

## API (FastAPI)

`POST /analyze_peptide` (`peptide_platform/api/main.py`, request schema in `peptide_platform/api/schemas.py`):

- Runs monomer validation (`strict_helm`), builds embedding, runs all heads (including `targets` when trained).
- Retrieves neighbors with **`min_neighbor_similarity`** and **`neighbor_pool_multiplier`**.
- Drops neighbors that match the query by **canonical sequence** or **normalized HELM token tuple** (so the database copy of the same peptide does not dominate “evidence”).
- Returns **`meta`**: embedding version + combined vector width, HELM validation summary, and neighbor filtering statistics (including `max_similarity`).

Environment variables for optional LLM narrative: see `peptide_platform/core/reporting.py` (`OPENAI_API_KEY`, `OPENAI_MODEL`, `OPENAI_BASE_URL`).

### Head-level uncertainty (v3-started)

`POST /analyze_peptide` includes `meta.head_uncertainty` (assembled in `head_predictions.py` from primitives in `uncertainty.py`):

- For each **single-label** head distribution: `top_label`, `top_probability`, `margin` (gap between top-1 and top-2 after renormalizing the reported dict), and `normalized_entropy` (0 = peaked, 1 = uniform-ish over the reported support).
- For **`targets`**: a **fixed top-12** list of `{label, p}` plus `normalized_entropy_over_topn` computed on that slice only (the full dictionary can contain hundreds of genes — this keeps payloads bounded).

These summaries are **cheap heuristics** over the classifier outputs; they are not calibrated Bayesian uncertainty.

### Oracle registry (v3)

Optional **`include_oracles=true`** on `POST /analyze_peptide` runs [`OracleRegistry`](peptide_platform/core/oracles/registry.py) and attaches **`meta.oracles`**: a dict keyed by `oracle_id`.

| `oracle_id` | Behavior today |
|-------------|------------------|
| `structure` | **Stub** — reserved for PepPCBench-style complex prediction / folding hooks. |
| `docking` | **Stub** — reserved for receptor pose / affinity tooling. |
| `neighbor_evidence` | **Active** — aggregates the neighbor list already computed for the request (counts, similarity stats, shallow class/target prefixes). |
| `structure_rerank` | **Stub** — pose fusion + **distillation** contract (`data.distillation`); real scores TBD. |

Adding a new oracle: implement `PeptideOracle`, register it in `default_oracle_registry()`, keep `OracleContext` JSON-serialization-friendly (no raw tensors in persisted API payloads).

### Design API (v4–v5)

- **`POST /design_candidates`** — 20-AA **seed** (no HELM in this MVP). **Single-point mutants**, capped by `max_candidates`; **multi-objective** linear mix of head probabilities (cell entry high, stability/immunogenicity low, optional mechanism match); **filters** via `compute_features` (length, max hydrophobic fraction, Cys cap, forbidden substrings). **`use_guided_sampling`** applies **`GuidedRegularizationConfig`** (penalize very low entropy / optional entropy bonus) plus optional **`targets_entropy_scale`**.
- **`POST /design_agentic`** — same body; adds **`trace`** (validate → propose → score → rank) for agent-style logging.

Shared: [`head_predictions.py`](peptide_platform/core/head_predictions.py), [`guided_regularization.py`](peptide_platform/core/guided_regularization.py).

## Reporting

`template_report` produces structured summary + experiment suggestions from argmax “winning” labels.

Additional **notes** are appended when:

- Neighbor list is empty after filtering, or
- Max neighbor cosine similarity is **below 0.2** (weak structural evidence in embedding space).

Optional LLM section is instructed to stay grounded in JSON predictions and neighbors.

## Offline evaluation

`python -m peptide_platform.scripts.eval` performs a **random stratified holdout** on `peptide_class` when possible, retrains the same head family on the training split, and reports:

- Per-task **accuracy** for non-constant heads on the test split.
- For multilabel targets (when trained): **Hamming loss** and **micro-averaged F1** at probability threshold 0.5.

This is a **sanity / regression harness**, not a benchmark claim: the embedding and labels are coarse and the dataset may be very noisy.

## Public benchmarks & evaluation

External tasks are **fragmented by subproblem**; this repo tracks them in one place for proposals and regression history, and can **refresh numbers automatically** from a runner script.

| Artifact | Purpose |
|----------|---------|
| [`benchmarks/state.json`](benchmarks/state.json) | Source of truth: per-benchmark status, metric rows (`value` / `baseline_or_ref`), caveats, links. Updated by `run_public_benchmarks --write-state` or by hand. |
| [`benchmarks/report.html`](benchmarks/report.html) | Standalone HTML dashboard (regenerate after JSON edits). |
| [`benchmarks/last_run.json`](benchmarks/last_run.json) | Last raw JSON output from `run_public_benchmarks` (audit / CI). |
| [`peptide_platform/scripts/render_benchmarks.py`](peptide_platform/scripts/render_benchmarks.py) | `python -m peptide_platform.scripts.render_benchmarks` → rebuilds `report.html`. |
| [`peptide_platform/scripts/run_public_benchmarks.py`](peptide_platform/scripts/run_public_benchmarks.py) | Runs evaluations; optional [`requirements-benchmarks.txt`](requirements-benchmarks.txt) (`PyTDC`, `scipy`). |

### Running the benchmark suite

```bash
pip install -r requirements-benchmarks.txt   # once: PyTDC + scipy + openpyxl
python -m peptide_platform.scripts.run_public_benchmarks --suite tdc,cpp,tox,pepmsnd,mechanism,ppb,peppcbench --write-state
python -m peptide_platform.scripts.render_benchmarks
```

- **`--suite`**: comma-separated `all` \| `tdc` \| `cpp` \| `tox` \| `pepmsnd` \| `mechanism` \| `ppb` \| `peppcbench` \| `local` (`local` = cpp+tox only; `all` includes every named suite).
- **`--cpp-source`**: `full` (default) merges pLM4CPPs train XLSX CPP + Non-CPP (\~5.4k rows, needs **openpyxl**); `kelm` uses small Kelm-only CSVs.
- **`--mechanism-csv`**: optional path; default `benchmarks/data/mechanism_benchmark_seed.csv` for the `custom_mechanism` row in `state.json`.
- **TDC (PyTDC 1.x)**: **`tdc` suite runs two evals**: (1) **`Develop` / `tap`** — antibody developability; default label is the first from TDC unless `--tdc-label` / `--tdc-dataset` is set (see `tdc.utils.retrieve_label_name_list('tap')`). Metric: **Spearman ρ** (Ridge on frozen embedding vs official test). Registry id **`tdc_develop_tap`**. (2) **`ProteinPeptide` / `brown_mdm2_ace2_12ca5`** — measured affinities are sparse in the official train split, so the runner **pools splits**, **median KD** per (peptide, protein target), then **random 75/25**; Ridge + Spearman on log10(KD nM) with **peptide-only** embedding. Registry id **`tdc_peptide_protein_binding`**.
- **CPP / toxicity / stability / PPB / CPPsite3 / PepPCBench**: first run downloads into `benchmarks/data/public/` (see [`benchmarks/data/public/SOURCES.txt`](benchmarks/data/public/SOURCES.txt)). **`cpp` suite** builds **CPPsite3 natural** and **non-natural** (20-AA-only) CPP rows vs pLM4CPPs non-CPP (`cpp_cppsite3_natural_vs_plm4neg.csv`, `cpp_cppsite3_non_natural_vs_plm4neg.csv`), merging **`cppsite3_cpp`** and **`cppsite3_non_natural_cpp`** unless **`--cpp-site3-csv`** overrides the natural row only. **`peppcbench` suite** (or `all`) downloads PepPCBench `job_list.csv`, resolves peptide sequences via **RCSB FASTA** (one HTTP/PDB; cached), and scores a **sequence proxy** vs pLM4CPPs negatives (`peppcbench_structure` in `state.json`). Pass **`--peppcbench-dockq-csv`** (or **`PEPPCBENCH_DOCKQ_CSV`**) to ingest **mean DockQ** from PepPCBench `evaluate/cal_dockq.py` output (e.g. `results/af3_dockq.csv`) into the third metric slot. **`ppb` suite** fetches IBM **c-binding** (regression) plus **c-cpp / c-antibacterial / c-antiviral** (classification bundle → **`ppb_ibm_classification_proxy`**). The official **molmatrix PPB** portal ([ppb.molmatrix.com](http://ppb.molmatrix.com/index.html)) has no stable bulk CSV wired here; **`ppb_watchlist`** remains the umbrella row. Use `--refresh-data` to re-fetch. **PepMSND** and **default CPP** need `openpyxl` from [`requirements-benchmarks.txt`](requirements-benchmarks.txt); with `--suite all` and no `openpyxl`, those steps fall back or skip (explicit `--suite pepmsnd` exits with a hint; CPP falls back to Kelm CSVs if full XLSX merge is unavailable).
- **`eval_binary_csv` row scan**: large IBM CSVs are **partially read** (`csv_row_limit`) before embedding to limit RAM; adjust via `--max-binary-rows`.
- **Caches**: TDC downloads live under `benchmarks/.cache/` (gitignored).

**Head ↔ benchmark intent** (details and caveats in JSON + HTML):

| Benchmark family | Primary head(s) | Notes |
|------------------|-----------------|--------|
| TDC Develop / tap | Embedding baseline vs label | Official split; antibody developability — registry `tdc_develop_tap`. |
| TDC protein–peptide (Brown) | `targets` (loose analogy) | Pooled labeled KD rows, median per (peptide, target), random 75/25 (\~32 pairs total); peptide-only embedding; `tdc_peptide_protein_binding`. |
| pLM4CPPs CPP vs non-CPP | `cell_entry_likelihood` | `run_public_benchmarks --suite cpp`; default full XLSX merge or `--cpp-source kelm`. |
| CPPsite3 natural + non-natural (IIITD + proxy negatives) | `cell_entry_likelihood` | Natural + **20-AA-only** non-natural CPP CSVs vs pLM4CPPs non-CPP (`cppsite3_cpp`, `cppsite3_non_natural_cpp`); `--cpp-site3-csv` overrides `cppsite3_cpp` only. |
| PepMSND blood half-life | `serum_stability_risk` | Median-split T1/2 (binary); not the same as training {low, medium, high} bins. |
| ToxiPep-style toxicity | `immunogenicity_warning` **only as proxy** | Toxicity ≠ immunogenicity; consider a dedicated toxicity label later. |
| Custom corpus | `mechanism_class` | `mechanism` suite + CSV; bundled seed is a smoke test. |
| PepPCBench | `cell_entry_likelihood` (proxy) | RCSB peptide sequences from `job_list` vs pLM4CPPs negs; **`peppcbench_structure`** third slot: optional DockQ CSV via `--peppcbench-dockq-csv` / `PEPPCBENCH_DOCKQ_CSV`. |
| IBM `c-binding` | None (Ridge on embedding) | PPB-adjacent regression; **`ppb_ibm_binding_downstream`**. |
| IBM cyclic classification | `cell_entry_likelihood` | **`ppb_ibm_classification_proxy`** (c-cpp, c-antibacterial, c-antiviral). |
| PPB (umbrella portal) | Multiple property heads | **`ppb_watchlist`**: portal not scraped; **partial** when IBM proxy rows are filled. |

**Proposal sentence (evaluation text):** *Evaluation uses standardized public benchmarks where available (e.g. TDC peptide–protein binding, CPP repositories, public peptide stability and toxicity datasets), with custom curated evaluation for less standardized outputs such as mechanism class.*

## Limitations (v1 + current)

- **`heads.pkl`** is saved with **scikit-learn &ge;1.8** (see `requirements.txt`). Loading with much older sklearn can warn or fail; re-run `train_heads` after upgrading.
- Primary monomer representation is still a **hash bag-of-k-mers**, not a learned biophysical encoder.
- Sequence engineered features still ignore **noncanonical** one-letter residues; HELM-only rows lean on **hash + monomer meta**, not full chemistry.
- HELM support is **intentionally partial** (linear monomer chain MVP).
- Probabilities from linear models on weak features are **not calibrated** for deployment.
- Nearest neighbors reflect **similarity in the chosen embedding**, not biological mechanism.

## Typical commands

```bash
python -m peptide_platform.scripts.init_db
python -m peptide_platform.scripts.train_heads
uvicorn peptide_platform.api.main:app --reload
python -m peptide_platform.scripts.eval --test-fraction 0.2
pip install -r requirements-benchmarks.txt
python -m peptide_platform.scripts.run_public_benchmarks --suite tdc,cpp,tox,pepmsnd,mechanism,ppb,peppcbench --write-state
python -m peptide_platform.scripts.render_benchmarks
```

Optional large ingest:

```bash
python -m peptide_platform.scripts.ingest_gtopdb
python -m peptide_platform.scripts.train_heads
```

Coarse mapping: agonist-like interactions → `agonist_like`; antagonist, inverse agonist, inhibitor, or blocker → `antagonist_like`; otherwise `unknown` if no mappable row exists for that ligand.
