from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


RiskBin = Literal["low", "medium", "high", "unknown"]


class AnalyzePeptideRequest(BaseModel):
    sequence: str = Field(
        "",
        description="Canonical AA sequence (20 amino acids supported in MVP). Ignored if `helm` is provided.",
    )
    helm: str | None = Field(
        default=None,
        description="Optional HELM-like monomer string (MVP: simple PEPTIDE1{Aib.MeLeu.S...} or dot-separated list).",
    )
    modifications: list[Any] = Field(default_factory=list, description="Reserved for future use.")
    top_k_neighbors: int = Field(default=5, ge=0, le=25)
    include_llm_report: bool = Field(default=True)
    strict_helm: bool = Field(
        default=False,
        description="If true, reject HELM monomer tokens not present in the Tier-1 monomer library.",
    )
    min_neighbor_similarity: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Filter neighbors below this cosine similarity (post top-k retrieval).",
    )
    neighbor_pool_multiplier: int = Field(
        default=8,
        ge=1,
        le=50,
        description="Retrieve top_k * multiplier neighbors internally before filtering, to avoid returning empty results.",
    )
    include_oracles: bool = Field(
        default=False,
        description="If true, run pluggable oracle hooks (structure/docking/rerank stubs + neighbor evidence) under meta.oracles.",
    )


class AnalyzePeptideResponse(BaseModel):
    input: dict[str, Any]
    predictions: dict[str, dict[str, float]]
    neighbors: list[dict[str, Any]]
    report: dict[str, Any]
    meta: dict[str, Any] = Field(default_factory=dict)


class DesignWeightsModel(BaseModel):
    cell_entry_high: float = Field(default=1.0, ge=0.0)
    serum_stability_low: float = Field(default=0.5, ge=0.0)
    immunogenicity_low: float = Field(default=0.5, ge=0.0)
    mechanism_match: float = Field(default=0.0, ge=0.0)


class DesignFiltersModel(BaseModel):
    min_length: int | None = Field(default=None, ge=0)
    max_length: int | None = Field(default=None, ge=1)
    max_frac_hydrophobic: float | None = Field(default=None, ge=0.0, le=1.0)
    max_cysteines: int | None = Field(default=None, ge=0)
    forbidden_substrings: list[str] = Field(default_factory=list)


class GuidedRegularizationModel(BaseModel):
    overconfidence_penalty: float = Field(default=0.0, ge=0.0)
    entropy_threshold: float = Field(default=0.08, ge=0.0, le=1.0)
    entropy_exploration_bonus: float = Field(default=0.0, ge=0.0)


class DesignCandidatesRequest(BaseModel):
    seed_sequence: str = Field(..., min_length=1, description="Canonical 20-AA seed (HELM not supported in this MVP endpoint).")
    max_candidates: int = Field(default=256, ge=1, le=5000, description="Cap single-point mutants tried (random subset if exceeded).")
    top_k: int = Field(default=16, ge=1, le=100)
    alphabet: str | None = Field(
        default=None,
        description="Optional substring of ACDEFGHIKLMNPQRSTVWY; default = full 20.",
    )
    weights: DesignWeightsModel = Field(default_factory=DesignWeightsModel)
    filters: DesignFiltersModel = Field(default_factory=DesignFiltersModel)
    target_mechanism_class: str | None = Field(default=None, description="If set, adds weights.mechanism_match * P(class).")
    use_guided_sampling: bool = Field(
        default=False,
        description="If true, apply uncertainty regularizers (no RL); see regularization block.",
    )
    regularization: GuidedRegularizationModel = Field(default_factory=GuidedRegularizationModel)
    targets_entropy_scale: float = Field(default=0.0, ge=0.0, description="Scale for multilabel targets top-n entropy bonus.")
    seed: int = Field(default=42, description="RNG seed for mutant subsampling.")


class DesignCandidatesResponse(BaseModel):
    seed: str
    candidates: list[dict[str, Any]]
    meta: dict[str, Any] = Field(default_factory=dict)


class DesignAgenticResponse(BaseModel):
    ok: bool
    trace: list[dict[str, Any]]
    seed: str | None = None
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)

