from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class Monomer:
    monomer_id: str  # e.g. "A", "D-Ala", "Aib", "AEEA"
    kind: str  # "aa", "d-aa", "cap", "linker", "lipid", "topology"
    description: str


def _tier1_definitions() -> list[Monomer]:
    # This is a pragmatic subset, not a chemistry catalog.
    mons: list[Monomer] = []

    # Natural amino acids (L)
    for aa in "ACDEFGHIKLMNPQRSTVWY":
        mons.append(Monomer(monomer_id=aa, kind="aa", description=f"L-{aa}"))

    # D-amino acids (prefix "D-")
    for aa in "ACDEFGHIKLMNPQRSTVWY":
        mons.append(Monomer(monomer_id=f"D-{aa}", kind="d-aa", description=f"D-{aa}"))

    # Terminal caps
    mons.extend(
        [
            Monomer("N-Ac", "cap", "N-terminal acetyl cap"),
            Monomer("pGlu", "cap", "N-terminal pyroglutamate"),
            Monomer("C-NH2", "cap", "C-terminal amide"),
            Monomer("Hexanoyl", "cap", "N-hexanoyl cap"),
        ]
    )

    # Backbone / conformation modifiers
    mons.extend(
        [
            Monomer("Aib", "aa", "2-aminoisobutyric acid"),
            Monomer("MeLeu", "aa", "alpha-methyl leucine"),
            Monomer("MeVal", "aa", "alpha-methyl valine"),
            Monomer("NMe-Ala", "aa", "N-methyl alanine"),
            Monomer("NMe-Leu", "aa", "N-methyl leucine"),
            Monomer("NMe-Phe", "aa", "N-methyl phenylalanine"),
            Monomer("NMe-Val", "aa", "N-methyl valine"),
            Monomer("Norleu", "aa", "norleucine"),
            Monomer("Nle", "aa", "norleucine (common abbreviation)"),
            Monomer("Orn", "aa", "ornithine"),
            Monomer("Cit", "aa", "citrulline"),
        ]
    )

    # Simple linkers / spacers
    mons.extend(
        [
            Monomer("AEEA", "linker", "AEEA PEG-like spacer"),
            Monomer("MiniPEG", "linker", "short PEG-like unit"),
            Monomer("gGlu", "linker", "gamma-glutamyl linker unit"),
            Monomer("betaAla", "linker", "beta-alanine spacer"),
            Monomer("Ahx", "linker", "6-aminohexanoic acid spacer"),
        ]
    )

    # Lipid / diacid groups (albumin-binding etc.)
    mons.extend(
        [
            Monomer("C16_Diacid", "lipid", "C16 diacid lipid tail"),
            Monomer("C18_Diacid", "lipid", "C18 diacid lipid tail"),
            Monomer("C20_Diacid", "lipid", "C20 diacid lipid tail"),
        ]
    )

    # Topology pseudo-monomers (for crosslinks / cyclization markers)
    mons.extend(
        [
            Monomer("XL-Disulfide", "topology", "disulfide crosslink marker"),
            Monomer("XL-HeadTail", "topology", "head-to-tail cyclization marker"),
            Monomer("XL-Lactam", "topology", "generic side-chain lactam bridge marker"),
            Monomer("Cu2+", "topology", "copper(II) complex marker"),
        ]
    )

    return mons


_TIER1: Mapping[str, Monomer] = {m.monomer_id: m for m in _tier1_definitions()}


def get_tier1_monomers() -> Mapping[str, Monomer]:
    return _TIER1


def is_known_monomer(monomer_id: str) -> bool:
    return monomer_id in _TIER1


def lookup_tier1_monomer(monomer_id: str) -> Monomer | None:
    """Return the Tier-1 definition if present, else None."""
    return _TIER1.get(monomer_id)

