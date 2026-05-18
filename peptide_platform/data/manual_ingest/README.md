## Manual ingest (large external datasets)

This folder is for **manually downloaded** datasets that are too large or too gated to fetch programmatically.

The goal is to support **pairwise affinity regression**: `(peptide, target) -> affinity/activity`.

### 1) BindingDB (recommended starting point for affinity scale)

- **Place file at**: `peptide_platform/data/manual_ingest/bindingdb_pairs.tsv`
- **Run ingest**:

```bash
python -m peptide_platform.scripts.ingest_manual_bindingdb --in peptide_platform/data/manual_ingest/bindingdb_pairs.tsv
```

**Expected columns (TSV/CSV)**

Minimum:
- `sequence`
- `measurement_type` (e.g. `KD`, `KI`, `IC50`, `EC50`)
- `value` (numeric, > 0)

Recommended:
- `target_uniprot` (preferred for stable id)
- `target_symbol` (gene symbol)
- `unit` (e.g. `nM`, `uM`, `M`)
- `relation` (e.g. `=`, `<`, `>`, `~`)
- `assay_id`
- `target_name`
- `organism`

Notes:
- The ingest does **not** auto-normalize units yet (it stores what you provide). For regression, prefer providing values already in a consistent unit (e.g. `nM`) or standardize later in training.

### 2) ChEMBL (good for curated activity data, but export is heavier)

- **Place file at**: `peptide_platform/data/manual_ingest/chembl_pairs.csv`
- **Run ingest**:

```bash
python -m peptide_platform.scripts.ingest_manual_chembl --in peptide_platform/data/manual_ingest/chembl_pairs.csv
```

**Expected columns (CSV/TSV)**

Minimum:
- `sequence`
- `measurement_type` (or `standard_type`)
- `value` (or `standard_value`)

Recommended:
- `target_uniprot`
- `chembl_target_id` (or `target_chembl_id`)
- `target_symbol`
- `unit` (or `standard_units`)
- `relation` (or `standard_relation`)
- `assay_id` (or `chembl_assay_id`)

### Database tables populated

After ingest, these tables are used for pairwise regression training:

- `targets`
- `peptide_target_measurements`

Peptides are also inserted into `peptides` (as lightweight stubs) so they can be embedded using the existing `embed_peptide()` pipeline.

### Creating new tables after schema updates

If you already have a `peptides.sqlite` and only need to add the new tables:

```bash
python -m peptide_platform.scripts.migrate_db_create_tables
```

