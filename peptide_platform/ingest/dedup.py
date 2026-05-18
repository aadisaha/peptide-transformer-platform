from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from peptide_platform.core.schema import Peptide


_TIER_RANK = {
    "curated_manual": 5,
    "database_annotation": 4,
    "weak_metadata": 3,
    "oracle_computational": 2,
    "synthetic_augmented": 1,
    "unknown": 0,
}


def _tier_rank(tier: str) -> int:
    return int(_TIER_RANK.get((tier or "").strip(), 0))


def peptide_identity_key(p: Peptide) -> tuple[str, str]:
    return ((p.sequence or "").strip().upper(), (p.helm or "").strip())


@dataclass
class DedupStats:
    in_rows: int = 0
    unique_rows: int = 0
    merged_rows: int = 0


def merge_peptide_fields(dst: Peptide, src: Peptide) -> None:
    """
    Merge src into dst in-place. Never deletes information.
    Tier preference: keep higher-confidence labels when conflicting.
    """
    # Always keep non-empty name/reference if dst is placeholder.
    if (not (dst.name or "").strip()) and (src.name or "").strip():
        dst.name = src.name
    if (not (dst.reference or "").strip()) and (src.reference or "").strip():
        dst.reference = src.reference

    # Union targets.
    dst_targets = set(dst.targets or [])
    dst_targets.update([t for t in (src.targets or []) if t])
    dst.targets = sorted(dst_targets)

    # Merge provenance lists (append).
    if src.provenance:
        dst.provenance = list(dst.provenance or []) + list(src.provenance)

    # Prefer higher-tier supervision_tier and corresponding labels.
    if _tier_rank(src.supervision_tier) > _tier_rank(dst.supervision_tier):
        dst.supervision_tier = src.supervision_tier
        # Promote labels from the higher-tier row when present.
        for field in (
            "peptide_class",
            "target_family",
            "mechanism_class",
            "serum_stability_risk",
            "cell_entry_likelihood",
            "immunogenicity_warning",
        ):
            v = getattr(src, field, None)
            if v is not None and str(v).strip():
                setattr(dst, field, v)

    # sample_weight: keep max.
    try:
        dst.sample_weight = float(max(float(dst.sample_weight or 1.0), float(src.sample_weight or 1.0)))
    except Exception:
        pass


def dedup_peptides(rows: Iterable[Peptide]) -> tuple[list[Peptide], DedupStats]:
    out: list[Peptide] = []
    by_key: dict[tuple[str, str], Peptide] = {}
    st = DedupStats()

    for p in rows:
        st.in_rows += 1
        key = peptide_identity_key(p)
        if key in by_key:
            merge_peptide_fields(by_key[key], p)
            st.merged_rows += 1
            continue
        by_key[key] = p
        out.append(p)

    st.unique_rows = len(out)
    return out, st

