from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True)
class ReportInputs:
    sequence: str
    predictions: dict[str, dict[str, float]]
    neighbors: list[dict[str, Any]]


def _top_label(dist: dict[str, float]) -> tuple[str, float]:
    if not dist:
        return ("unknown", 0.0)
    k = max(dist.items(), key=lambda kv: kv[1])
    return (k[0], float(k[1]))


def template_report(inp: ReportInputs) -> dict[str, Any]:
    pc, pc_p = _top_label(inp.predictions.get("peptide_class", {}))
    tf, tf_p = _top_label(inp.predictions.get("target_family", {}))
    mc, mc_p = _top_label(inp.predictions.get("mechanism_class", {}))
    stab, stab_p = _top_label(inp.predictions.get("serum_stability_risk", {}))
    entry, entry_p = _top_label(inp.predictions.get("cell_entry_likelihood", {}))
    imm, imm_p = _top_label(inp.predictions.get("immunogenicity_warning", {}))

    exp_suggestions = []
    if tf in {"GPCR", "ion_channel"}:
        exp_suggestions.append("Run a focused functional panel for the predicted target family (agonism/antagonism).")
    if pc in {"amp"} or mc in {"membrane_disruptive"}:
        exp_suggestions.append("Run membrane interaction / hemolysis and MIC-like screens (if relevant).")
    if entry in {"high"} or pc in {"cpp"}:
        exp_suggestions.append("Run cellular uptake assay (fluorescently labeled peptide) + endosomal escape proxy.")
    exp_suggestions.append("Run serum stability/protease panel (timecourse) to validate exposure plausibility.")

    neighbor_sims = [float(n.get("similarity", 0.0)) for n in inp.neighbors if isinstance(n, dict)]
    max_neighbor_sim = max(neighbor_sims) if neighbor_sims else None

    notes = [
        "This MVP report is a coarse classifier + similarity lookup. Treat as hypothesis generation.",
        "Confidence is model probability from a small baseline head; it is not calibrated for real-world use yet.",
    ]
    if not inp.neighbors:
        notes.append(
            "Nearest-neighbor evidence is empty after filtering; rely more on coarse heads and external validation."
        )
    elif max_neighbor_sim is not None and max_neighbor_sim < 0.2:
        notes.append(
            f"Nearest-neighbor support looks weak (max cosine similarity={max_neighbor_sim:.3f}); "
            "treat comparable peptides cautiously."
        )

    return {
        "summary": {
            "peptide_class": {"label": pc, "confidence": pc_p},
            "target_family": {"label": tf, "confidence": tf_p},
            "mechanism_class": {"label": mc, "confidence": mc_p},
            "developability": {
                "serum_stability_risk": {"label": stab, "confidence": stab_p},
                "cell_entry_likelihood": {"label": entry, "confidence": entry_p},
                "immunogenicity_warning": {"label": imm, "confidence": imm_p},
            },
        },
        "notes": notes,
        "proposed_experiments": exp_suggestions[:3],
    }


async def llm_report(inp: ReportInputs) -> dict[str, Any] | None:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None

    model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    system = (
        "You are generating a peptide analysis memo. "
        "You MUST ground all claims in the provided structured predictions and nearest-neighbor evidence. "
        "If evidence is weak, say so. Do not invent targets, pathways, or PK data."
    )
    user = {
        "sequence": inp.sequence,
        "predictions": inp.predictions,
        "neighbors": inp.neighbors,
        "required_sections": [
            "Summary",
            "Likely_class_and_target_family",
            "Mechanism_hypotheses",
            "Developability_flags",
            "Comparable_peptides",
            "Decisive_next_experiments",
        ],
    }

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": str(user)},
        ],
        "temperature": 0.2,
    }

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()

    text = data["choices"][0]["message"]["content"]
    return {"narrative": text, "model": model}


async def build_report(inp: ReportInputs, include_llm: bool) -> dict[str, Any]:
    base = template_report(inp)
    if include_llm:
        extra = await llm_report(inp)
        if extra:
            base["llm"] = extra
    return base

