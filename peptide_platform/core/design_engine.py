from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from peptide_platform.core.amino_acids import AA_SET
from peptide_platform.core.embedding import embed_peptide
from peptide_platform.core.features import InvalidPeptide, compute_features
from peptide_platform.core.guided_regularization import GuidedRegularizationConfig, rl_placeholder_note, targets_entropy_bonus
from peptide_platform.core.head_predictions import head_uncertainty_bundle, predict_heads_proba
from peptide_platform.core.heads import MultiHeadBundle


def _clean_seq(seq: str) -> str:
    s = (seq or "").strip().upper()
    s = "".join(c for c in s if c in AA_SET)
    if not s:
        raise InvalidPeptide("Empty or non-canonical seed sequence.")
    bad = sorted({c for c in (seq or "").strip().upper() if c.isalpha() and c not in AA_SET})
    if bad:
        raise InvalidPeptide(f"Non-canonical residues in seed: {bad}. Design MVP uses 20 AAs only.")
    return s


def single_point_mutants(seq: str, *, alphabet: frozenset[str], max_candidates: int, rng: random.Random) -> list[str]:
    """All single-residue substitutions; shuffle and truncate to max_candidates. `seq` must be cleaned."""
    muts: list[str] = []
    for i, aa in enumerate(seq):
        for rep in alphabet:
            if rep == aa:
                continue
            muts.append(seq[:i] + rep + seq[i + 1 :])
    rng.shuffle(muts)
    return muts[: max(0, max_candidates)]


@dataclass
class DesignWeights:
    cell_entry_high: float = 1.0
    serum_stability_low: float = 0.5
    immunogenicity_low: float = 0.5
    mechanism_match: float = 0.0


@dataclass
class DesignFilters:
    min_length: int | None = None
    max_length: int | None = None
    max_frac_hydrophobic: float | None = None
    max_cysteines: int | None = None
    forbidden_substrings: tuple[str, ...] = ()


def passes_filters(seq: str, filt: DesignFilters) -> bool:
    try:
        pf = compute_features(seq)
    except InvalidPeptide:
        return False
    if filt.min_length is not None and pf.length < filt.min_length:
        return False
    if filt.max_length is not None and pf.length > filt.max_length:
        return False
    if filt.max_frac_hydrophobic is not None and pf.frac_hydrophobic > filt.max_frac_hydrophobic:
        return False
    if filt.max_cysteines is not None and pf.cys_count > filt.max_cysteines:
        return False
    u = seq.upper()
    for sub in filt.forbidden_substrings:
        if sub and sub.upper() in u:
            return False
    return True


def composite_objective(
    preds: dict[str, dict[str, float]],
    *,
    weights: DesignWeights,
    target_mechanism_class: str | None,
) -> float:
    s = 0.0
    s += weights.cell_entry_high * float(preds["cell_entry_likelihood"].get("high", 0.0))
    s += weights.serum_stability_low * float(preds["serum_stability_risk"].get("low", 0.0))
    s += weights.immunogenicity_low * float(preds["immunogenicity_warning"].get("low", 0.0))
    if target_mechanism_class and weights.mechanism_match != 0.0:
        mc = preds["mechanism_class"].get(target_mechanism_class, 0.0)
        s += weights.mechanism_match * float(mc)
    return float(s)


@dataclass
class DesignCandidateResult:
    sequence: str
    composite_score: float
    adjusted_score: float
    predictions: dict[str, dict[str, float]]
    head_uncertainty: dict[str, Any]
    filter_passed: bool
    notes: list[str] = field(default_factory=list)

    def to_api_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "composite_score": self.composite_score,
            "adjusted_score": self.adjusted_score,
            "predictions": self.predictions,
            "head_uncertainty": self.head_uncertainty,
            "filter_passed": self.filter_passed,
            "notes": self.notes,
        }


def run_design(
    *,
    bundle: MultiHeadBundle,
    seed_sequence: str,
    max_candidates: int,
    alphabet: frozenset[str] | None,
    weights: DesignWeights,
    filters: DesignFilters,
    target_mechanism_class: str | None,
    regularization: GuidedRegularizationConfig,
    targets_entropy_scale: float,
    use_guided_sampling: bool,
    seed: int,
    top_k_return: int,
) -> dict[str, Any]:
    seq0 = _clean_seq(seed_sequence)
    rng = random.Random(seed)
    alpha = frozenset(alphabet) if alphabet is not None else frozenset(AA_SET)
    muts = single_point_mutants(seq0, alphabet=alpha, max_candidates=max_candidates, rng=rng)
    if not muts:
        return {
            "seed": seq0,
            "candidates": [],
            "meta": {
                "n_generated": 0,
                "n_scored": 0,
                "use_guided_sampling": use_guided_sampling,
                "notes": ["No mutants generated (check seed length and alphabet)."],
                "rl_note": rl_placeholder_note() if use_guided_sampling else {"enabled": False},
            },
        }

    results: list[DesignCandidateResult] = []
    for seq in muts:
        notes: list[str] = []
        ok = passes_filters(seq, filters)
        if not ok:
            notes.append("Failed chemistry / realism filters.")
        try:
            emb = embed_peptide(seq, dim=256, helm=None)
        except (InvalidPeptide, ValueError) as e:
            results.append(
                DesignCandidateResult(
                    sequence=seq,
                    composite_score=0.0,
                    adjusted_score=-1e9,
                    predictions={},
                    head_uncertainty={},
                    filter_passed=False,
                    notes=[f"embed_failed: {e}"],
                )
            )
            continue
        X = emb.combined.reshape(1, -1)
        preds = predict_heads_proba(bundle, X)
        unc = head_uncertainty_bundle(preds)
        base = composite_objective(preds, weights=weights, target_mechanism_class=target_mechanism_class)
        adj = base
        if use_guided_sampling:
            adj += regularization.score_adjustment(unc)
            adj += targets_entropy_bonus(unc, scale=targets_entropy_scale)
        results.append(
            DesignCandidateResult(
                sequence=seq,
                composite_score=base,
                adjusted_score=adj,
                predictions=preds,
                head_uncertainty=unc,
                filter_passed=ok,
                notes=notes,
            )
        )

    # Prefer filter-passing, then adjusted score (or composite if not guided)
    def sort_key(r: DesignCandidateResult) -> tuple[bool, float]:
        key_score = r.adjusted_score if use_guided_sampling else r.composite_score
        return (r.filter_passed, key_score)

    ranked = sorted(results, key=sort_key, reverse=True)
    out = [r.to_api_dict() for r in ranked[: max(1, top_k_return)]]
    meta: dict[str, Any] = {
        "n_generated": len(muts),
        "n_scored": len(results),
        "use_guided_sampling": use_guided_sampling,
        "weights": weights.__dict__,
    }
    if use_guided_sampling:
        meta["guided_regularization"] = regularization.__dict__
        meta["rl_note"] = rl_placeholder_note()
    return {"seed": seq0, "candidates": out, "meta": meta}


def run_agentic_design(
    *,
    bundle: MultiHeadBundle,
    seed_sequence: str,
    max_candidates: int,
    alphabet: frozenset[str] | None,
    weights: DesignWeights,
    filters: DesignFilters,
    target_mechanism_class: str | None,
    regularization: GuidedRegularizationConfig,
    targets_entropy_scale: float,
    use_guided_sampling: bool,
    seed: int,
    top_k_return: int,
) -> dict[str, Any]:
    """Same scoring as /design_candidates with an explicit planner-style trace (v5)."""
    trace: list[dict[str, Any]] = []
    step = 0
    try:
        seq0 = _clean_seq(seed_sequence)
        trace.append(
            {
                "step": step,
                "tool": "validate_seed",
                "ok": True,
                "summary": "Seed is canonical 20-AA; length ok for point mutants.",
                "data": {"length": len(seq0)},
            }
        )
        step += 1
    except InvalidPeptide as e:
        trace.append(
            {
                "step": step,
                "tool": "validate_seed",
                "ok": False,
                "summary": str(e),
                "data": {"error": str(e)},
            }
        )
        return {"ok": False, "trace": trace, "candidates": [], "meta": {}}

    body = run_design(
        bundle=bundle,
        seed_sequence=seq0,
        max_candidates=max_candidates,
        alphabet=alphabet,
        weights=weights,
        filters=filters,
        target_mechanism_class=target_mechanism_class,
        regularization=regularization,
        targets_entropy_scale=targets_entropy_scale,
        use_guided_sampling=use_guided_sampling,
        seed=seed,
        top_k_return=top_k_return,
    )
    meta = body.get("meta", {})
    trace.append(
        {
            "step": step,
            "tool": "propose_mutants",
            "ok": True,
            "summary": "Enumerated single-point mutants and capped batch.",
            "data": {"n_generated": meta.get("n_generated", 0), "max_candidates": max_candidates},
        }
    )
    step += 1
    trace.append(
        {
            "step": step,
            "tool": "score_heads_and_filters",
            "ok": True,
            "summary": "Frozen embedding + multitask heads; chemistry filters applied.",
            "data": {"n_scored": meta.get("n_scored", 0), "use_guided_sampling": use_guided_sampling},
        }
    )
    step += 1
    trace.append(
        {
            "step": step,
            "tool": "rank_and_return",
            "ok": True,
            "summary": "Sorted by filter pass then composite / regularized score.",
            "data": {"returned": len(body.get("candidates", []))},
        }
    )
    return {
        "ok": True,
        "trace": trace,
        "seed": body.get("seed"),
        "candidates": body.get("candidates", []),
        "meta": meta,
    }
