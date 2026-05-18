from __future__ import annotations

from typing import Any

import numpy as np

from peptide_platform.core.heads import MultiHeadBundle


def predict_heads_proba(bundle: MultiHeadBundle, X: np.ndarray) -> dict[str, dict[str, float]]:
    """Run all single-label heads (+ multilabel targets when present). X shape (n, dim)."""
    preds: dict[str, dict[str, float]] = {
        "peptide_class": bundle.peptide_class.predict_proba(X),
        "target_family": bundle.target_family.predict_proba(X),
        "mechanism_class": bundle.mechanism_class.predict_proba(X),
        "serum_stability_risk": bundle.serum_stability_risk.predict_proba(X),
        "cell_entry_likelihood": bundle.cell_entry_likelihood.predict_proba(X),
        "immunogenicity_warning": bundle.immunogenicity_warning.predict_proba(X),
    }
    if bundle.target_multilabel is not None:
        preds["targets"] = bundle.target_multilabel.predict_proba(X)
    return preds


def head_uncertainty_bundle(preds: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Build the same meta.head_uncertainty shape as the analyze API."""
    from peptide_platform.core.uncertainty import summarize_multiclass_head, summarize_multilabel_head

    out: dict[str, Any] = {
        "peptide_class": summarize_multiclass_head(preds["peptide_class"]),
        "target_family": summarize_multiclass_head(preds["target_family"]),
        "mechanism_class": summarize_multiclass_head(preds["mechanism_class"]),
        "serum_stability_risk": summarize_multiclass_head(preds["serum_stability_risk"]),
        "cell_entry_likelihood": summarize_multiclass_head(preds["cell_entry_likelihood"]),
        "immunogenicity_warning": summarize_multiclass_head(preds["immunogenicity_warning"]),
    }
    if "targets" in preds:
        out["targets"] = summarize_multilabel_head(preds["targets"])
    return out
