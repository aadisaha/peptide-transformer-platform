from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import httpx
import streamlit as st


API_URL_DEFAULT = "http://127.0.0.1:8000"


def _data_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data"


def _feedback_path() -> Path:
    return _data_dir() / "feedback.jsonl"


st.set_page_config(page_title="Peptide MoA MVP", layout="wide")
st.title("Peptide MoA MVP")

api_url = st.sidebar.text_input("API base URL", value=API_URL_DEFAULT)
top_k = st.sidebar.slider("Top-k neighbors", min_value=0, max_value=10, value=5, step=1)
min_sim = st.sidebar.slider("Min neighbor cosine similarity", min_value=0.0, max_value=1.0, value=0.0, step=0.05)
pool_mult = st.sidebar.number_input("Neighbor pool multiplier", min_value=1, max_value=50, value=8, step=1)
strict_helm = st.sidebar.checkbox("Strict HELM (reject unknown monomers)", value=False)
include_oracles = st.sidebar.checkbox("Include oracle hooks (stubs + neighbor evidence)", value=False)
include_llm = st.sidebar.checkbox("Include LLM report (requires OPENAI_API_KEY)", value=False)

sequence = st.text_area("Peptide sequence (20 AA alphabet)", height=120, placeholder="YGRKKRRQRRR")
helm = st.text_area(
    "Optional HELM-ish monomer string (overrides sequence for embedding if parseable)",
    height=80,
    placeholder='PEPTIDE1{Aib.MeLeu.S} or dot list: Aib.MeLeu.S',
)
analyze = st.button("Analyze")

if analyze:
    payload = {
        "sequence": sequence.strip(),
        "helm": helm.strip() or None,
        "modifications": [],
        "top_k_neighbors": top_k,
        "min_neighbor_similarity": float(min_sim),
        "neighbor_pool_multiplier": int(pool_mult),
        "strict_helm": bool(strict_helm),
        "include_oracles": bool(include_oracles),
        "include_llm_report": include_llm,
    }
    try:
        resp = httpx.post(f"{api_url}/analyze_peptide", json=payload, timeout=30)
        resp.raise_for_status()
        result = resp.json()
    except Exception as e:
        st.error(f"Request failed: {e}")
        st.stop()

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("Predictions (probabilities)")
        st.json(result.get("predictions", {}))
        st.subheader("Template report summary")
        st.json(result.get("report", {}).get("summary", {}))
        st.subheader("Response meta (validation + neighbor filters)")
        st.json(result.get("meta", {}))

    with col2:
        st.subheader("Nearest neighbors")
        st.json(result.get("neighbors", []))
        st.subheader("Narrative (if enabled)")
        st.write(result.get("report", {}).get("llm", {}).get("narrative", ""))

    st.divider()
    st.subheader("Design (v4): local single-point mutants")
    st.caption("Calls /design_candidates or /design_agentic — 20-AA seed only; uses frozen embedding + heads.")
    d_seed = st.text_input("Design seed sequence", value=sequence.strip() or "YGRKKRRQRRR", key="design_seed")
    d_max = st.number_input("Max mutants to try", min_value=10, max_value=2000, value=120, step=10)
    d_top = st.number_input("Top-k to return", min_value=1, max_value=50, value=8)
    d_agentic = st.checkbox("Use agentic endpoint (adds tool trace)", value=False)
    d_guided = st.checkbox("Guided sampling regularizers (uncertainty)", value=False)
    run_design = st.button("Run design")

    if run_design:
        payload = {
            "seed_sequence": d_seed.strip(),
            "max_candidates": int(d_max),
            "top_k": int(d_top),
            "use_guided_sampling": bool(d_guided),
        }
        path = "/design_agentic" if d_agentic else "/design_candidates"
        try:
            dresp = httpx.post(f"{api_url}{path}", json=payload, timeout=120)
            dresp.raise_for_status()
            dout = dresp.json()
        except Exception as e:
            st.error(f"Design request failed: {e}")
            st.stop()
        if d_agentic:
            st.subheader("Agent trace")
            st.json(dout.get("trace", []))
        st.subheader("Top candidates")
        st.json(dout.get("candidates", []))
        st.subheader("Design meta")
        st.json(dout.get("meta", {}))

    st.divider()
    st.subheader("Feedback (human correction)")
    st.caption("This writes a local JSONL line for triage + future label cleanup.")

    corrected_peptide_class = st.text_input("Correct peptide_class (optional)")
    corrected_target_family = st.text_input("Correct target_family (optional)")
    corrected_mechanism_class = st.text_input("Correct mechanism_class (optional)")
    notes = st.text_area("Notes (optional)", height=100)
    submit = st.button("Submit feedback")

    if submit:
        record = {
            "created_at": datetime.utcnow().isoformat() + "Z",
            "input": {"sequence": sequence.strip()},
            "model_output": {
                "predictions": result.get("predictions", {}),
                "neighbors": result.get("neighbors", []),
            },
            "corrections": {
                "peptide_class": corrected_peptide_class.strip() or None,
                "target_family": corrected_target_family.strip() or None,
                "mechanism_class": corrected_mechanism_class.strip() or None,
            },
            "notes": notes.strip() or None,
        }

        path = _feedback_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

        st.success(f"Saved feedback to {path}")

