from __future__ import annotations

import math
from typing import Any


def normalized_entropy(dist: dict[str, float]) -> float:
    """Shannon entropy of the distribution, normalized to [0, 1] (max-entropy = uniform)."""
    if not dist:
        return 0.0
    ps = [max(float(p), 1e-12) for p in dist.values()]
    s = sum(ps)
    if s <= 0:
        return 0.0
    ps = [p / s for p in ps]
    h = -sum(p * math.log(p) for p in ps)
    h_max = math.log(len(ps))
    if h_max <= 0:
        return 0.0
    return float(h / h_max)


def top1_and_margin(dist: dict[str, float]) -> tuple[str | None, float, float]:
    """Return (argmax label, p1, p1 - p2) with p2=0 if only one class."""
    if not dist:
        return (None, 0.0, 0.0)
    ranked = sorted(dist.items(), key=lambda kv: kv[1], reverse=True)
    top_lbl, p1 = ranked[0]
    p2 = float(ranked[1][1]) if len(ranked) > 1 else 0.0
    return (str(top_lbl), float(p1), float(p1) - float(p2))


def summarize_multiclass_head(dist: dict[str, float]) -> dict[str, Any]:
    top, p1, margin = top1_and_margin(dist)
    return {
        "top_label": top,
        "top_probability": p1,
        "margin": margin,
        "normalized_entropy": normalized_entropy(dist),
    }


def summarize_multilabel_head(dist: dict[str, float], *, top_n: int = 12) -> dict[str, Any]:
    """Lightweight summary for large multilabel dictionaries (e.g. `targets`)."""
    if not dist:
        return {"top_n": [], "normalized_entropy_over_topn": 0.0}
    ranked = sorted(dist.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    sub = {k: float(v) for k, v in ranked}
    return {
        "top_n": [{"label": k, "p": v} for k, v in ranked],
        "normalized_entropy_over_topn": normalized_entropy(sub),
    }
