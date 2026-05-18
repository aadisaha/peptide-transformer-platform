"""Build PeptideTargetPair rows from Peptide.targets (denormalized edge table)."""

from __future__ import annotations

from peptide_platform.core.schema import Peptide, PeptideTargetPair


def pairs_from_peptide_targets(peptides: list[Peptide]) -> list[PeptideTargetPair]:
    """One row per (peptide_id, target_symbol) present in JSON targets."""
    out: list[PeptideTargetPair] = []
    seen: set[tuple[str, str]] = set()
    for p in peptides:
        for t in p.targets or []:
            sym = str(t).strip()
            if not sym:
                continue
            key = (p.peptide_id, sym.upper())
            if key in seen:
                continue
            seen.add(key)
            out.append(
                PeptideTargetPair(
                    peptide_id=p.peptide_id,
                    target_symbol=sym.upper(),
                    relation_type="reported_target",
                    evidence="Denormalized from peptides.targets JSON",
                    source="peptide_targets_json",
                    provenance=list(p.provenance) if p.provenance else [],
                    supervision_tier=p.supervision_tier,
                )
            )
    return out
