from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from dotenv import load_dotenv

from peptide_platform.api.schemas import (
    AnalyzePeptideRequest,
    AnalyzePeptideResponse,
    DesignAgenticResponse,
    DesignCandidatesRequest,
    DesignCandidatesResponse,
)
from peptide_platform.core.amino_acids import AA_SET
from peptide_platform.core.design_engine import (
    DesignFilters,
    DesignWeights,
    run_agentic_design,
    run_design,
)
from peptide_platform.core.embedding import EMBEDDING_VERSION, embed_peptide
from peptide_platform.core.features import InvalidPeptide
from peptide_platform.core.guided_regularization import GuidedRegularizationConfig
from peptide_platform.core.head_predictions import head_uncertainty_bundle, predict_heads_proba
from peptide_platform.core.heads import MultiHeadBundle
from peptide_platform.core.helm import InvalidHelm, helm_tokens, monomers_from_input, validate_monomers
from peptide_platform.core.oracles import OracleContext, default_oracle_registry
from peptide_platform.core.reporting import ReportInputs, build_report
from peptide_platform.core.retrieval import Neighbor, Retriever


load_dotenv()

app = FastAPI(title="Peptide MoA MVP")

_retriever = Retriever(dim=256)


def _load_heads() -> MultiHeadBundle:
    path = Path(__file__).resolve().parents[1] / "models" / "heads.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Missing heads at {path}. Run `python -m peptide_platform.scripts.train_heads`.")
    return MultiHeadBundle.load(path)


def _parse_alphabet(s: str | None) -> frozenset[str] | None:
    if not s or not s.strip():
        return None
    u = "".join(c for c in s.strip().upper() if c.isalpha())
    bad = sorted({c for c in u if c not in AA_SET})
    if bad:
        raise HTTPException(status_code=400, detail=f"Alphabet must be 20-AA subset; invalid: {bad}")
    return frozenset(u) if u else None


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/analyze_peptide", response_model=AnalyzePeptideResponse)
async def analyze_peptide(req: AnalyzePeptideRequest) -> AnalyzePeptideResponse:
    try:
        monomers = monomers_from_input(sequence=req.sequence, helm=req.helm)
        helm_meta = validate_monomers(monomers, strict=bool(req.strict_helm))
        emb = embed_peptide(req.sequence, dim=256, helm=req.helm)
    except InvalidPeptide as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except InvalidHelm as e:
        raise HTTPException(status_code=400, detail=str(e)) from e

    heads = _load_heads()
    X = emb.combined.reshape(1, -1)

    preds = predict_heads_proba(heads, X)

    q_seq = (req.sequence or "").strip().upper()
    q_helm_toks = tuple(helm_tokens(req.helm or ""))

    raw_neighbors = _retriever.query(
        emb.combined,
        k=req.top_k_neighbors,
        min_similarity=float(req.min_neighbor_similarity),
        exclude_peptide_ids=set(),
        pool_multiplier=int(req.neighbor_pool_multiplier),
    )

    filtered: list[Neighbor] = []
    for n in raw_neighbors:
        if q_seq and (n.sequence or "").strip().upper() == q_seq:
            continue
        if q_helm_toks and tuple(helm_tokens(n.helm or "")) == q_helm_toks:
            continue
        filtered.append(n)

    neighbors = [n.to_dict() for n in filtered]

    report = await build_report(
        ReportInputs(sequence=req.helm or req.sequence, predictions=preds, neighbors=neighbors),
        include_llm=req.include_llm_report,
    )

    max_sim = max((float(n["similarity"]) for n in neighbors), default=None)
    head_uncertainty = head_uncertainty_bundle(preds)

    meta: dict[str, Any] = {
        "embedding_version": EMBEDDING_VERSION,
        "combined_dim": int(emb.combined.shape[0]),
        "head_uncertainty": head_uncertainty,
        "helm": helm_meta,
        "neighbors": {
            "top_k": int(req.top_k_neighbors),
            "min_similarity": float(req.min_neighbor_similarity),
            "pool_multiplier": int(req.neighbor_pool_multiplier),
            "returned": len(neighbors),
            "max_similarity": max_sim,
        },
    }

    if req.include_oracles:
        octx = OracleContext(
            sequence=req.sequence,
            helm=req.helm,
            predictions=preds,
            neighbors=neighbors,
        )
        meta["oracles"] = default_oracle_registry().run_all(octx)

    return AnalyzePeptideResponse(
        input={"sequence": req.sequence, "helm": req.helm, "modifications": req.modifications},
        predictions=preds,
        neighbors=neighbors,
        report=report,
        meta=meta,
    )


@app.post("/design_candidates", response_model=DesignCandidatesResponse)
async def design_candidates(req: DesignCandidatesRequest) -> DesignCandidatesResponse:
    try:
        alpha = _parse_alphabet(req.alphabet)
    except HTTPException:
        raise
    heads = _load_heads()
    w = DesignWeights(**req.weights.model_dump())
    filt = DesignFilters(
        min_length=req.filters.min_length,
        max_length=req.filters.max_length,
        max_frac_hydrophobic=req.filters.max_frac_hydrophobic,
        max_cysteines=req.filters.max_cysteines,
        forbidden_substrings=tuple(req.filters.forbidden_substrings),
    )
    reg = GuidedRegularizationConfig(**req.regularization.model_dump())
    try:
        body = run_design(
            bundle=heads,
            seed_sequence=req.seed_sequence,
            max_candidates=req.max_candidates,
            alphabet=alpha,
            weights=w,
            filters=filt,
            target_mechanism_class=req.target_mechanism_class,
            regularization=reg,
            targets_entropy_scale=req.targets_entropy_scale,
            use_guided_sampling=req.use_guided_sampling,
            seed=req.seed,
            top_k_return=req.top_k,
        )
    except InvalidPeptide as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return DesignCandidatesResponse(seed=body["seed"], candidates=body["candidates"], meta=body.get("meta", {}))


@app.post("/design_agentic", response_model=DesignAgenticResponse)
async def design_agentic(req: DesignCandidatesRequest) -> DesignAgenticResponse:
    alpha = _parse_alphabet(req.alphabet)
    heads = _load_heads()
    w = DesignWeights(**req.weights.model_dump())
    filt = DesignFilters(
        min_length=req.filters.min_length,
        max_length=req.filters.max_length,
        max_frac_hydrophobic=req.filters.max_frac_hydrophobic,
        max_cysteines=req.filters.max_cysteines,
        forbidden_substrings=tuple(req.filters.forbidden_substrings),
    )
    reg = GuidedRegularizationConfig(**req.regularization.model_dump())
    try:
        body = run_agentic_design(
            bundle=heads,
            seed_sequence=req.seed_sequence,
            max_candidates=req.max_candidates,
            alphabet=alpha,
            weights=w,
            filters=filt,
            target_mechanism_class=req.target_mechanism_class,
            regularization=reg,
            targets_entropy_scale=req.targets_entropy_scale,
            use_guided_sampling=req.use_guided_sampling,
            seed=req.seed,
            top_k_return=req.top_k,
        )
    except InvalidPeptide as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return DesignAgenticResponse(
        ok=bool(body.get("ok")),
        trace=body.get("trace", []),
        seed=body.get("seed"),
        candidates=body.get("candidates", []),
        meta=body.get("meta", {}),
    )
