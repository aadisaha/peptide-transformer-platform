from __future__ import annotations

from dataclasses import dataclass

from peptide_platform.core.schema import Peptide, PeptideNumericLabel, PeptideTargetPair


@dataclass(frozen=True)
class IngestOutput:
    peptides: list[Peptide]
    target_pairs: list[PeptideTargetPair]
    numeric_labels: list[PeptideNumericLabel]
    summary: dict

