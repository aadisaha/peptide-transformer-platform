# Peptide MoA MVP Platform

An end-to-end MVP that analyzes a peptide sequence and returns:

- **Peptide class** (endocrine / AMP / CPP / toxin-like / other)
- **Target family** (GPCR / ion channel / enzyme / membrane-active / unknown)
- **Mechanism coarse class** (agonist-like / antagonist-like / membrane-disruptive / etc.)
- **Developability flags** (stability risk, cell-entry likelihood, immunogenicity warning)
- **Evidence bundle** via nearest-neighbor retrieval
- Optional **LLM-written report** grounded in the structured outputs

## Quickstart

1) Create env and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2) Create your local `.env` (optional, enables narrative report):

```bash
cp .env.example .env
```

Then edit `.env` and set `OPENAI_API_KEY` to your new key.

3) Initialize the SQLite DB with a small seed dataset:

```bash
python -m peptide_platform.scripts.init_db
```

Alternative: ingest a much larger peptide→target dataset from IUPHAR GtoPdb downloads:

```bash
python -m peptide_platform.scripts.ingest_gtopdb
```

4) Train the baseline heads:

```bash
python -m peptide_platform.scripts.train_heads
```

5) Run the API:

```bash
uvicorn peptide_platform.api.main:app --reload
```

6) Try it:

```bash
curl -s -X POST "http://127.0.0.1:8000/analyze_peptide" \
  -H "Content-Type: application/json" \
  -d '{"sequence":"HGEGTFTSDVSSYLEGQAAKEFIAWLVKGRG","modifications":[]}' | jq .
```

Design (local single-point mutants + multi-objective head scores):

```bash
curl -s -X POST "http://127.0.0.1:8000/design_candidates" \
  -H "Content-Type: application/json" \
  -d '{"seed_sequence":"YGRKKRRQRRR","max_candidates":80,"top_k":8}' | jq .

curl -s -X POST "http://127.0.0.1:8000/design_agentic" \
  -H "Content-Type: application/json" \
  -d '{"seed_sequence":"YGRKKRRQRRR","max_candidates":80,"top_k":8,"use_guided_sampling":false}' | jq .
```

## Optional LLM report

If you set an OpenAI-compatible key, the API will add an additional narrative section.

```bash
cp .env.example .env
# paste your key into .env as OPENAI_API_KEY="..."
```

If no key is set, the system falls back to a deterministic, template-based report.

## Project layout

- `peptide_platform/core/`: schema, features, embeddings, retrieval, reporting, **oracles/** (v3), **design_engine** + **guided_regularization** (v4–v5)
- `peptide_platform/api/`: FastAPI app
- `peptide_platform/data/`: seed dataset + SQLite db
- `peptide_platform/models/`: trained head weights (created after training)
- `peptide_platform/scripts/`: init/train utilities
- `peptide_platform/ui/`: simple Streamlit UI

