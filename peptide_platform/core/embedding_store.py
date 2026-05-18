from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from peptide_platform.core.db import get_engine
from peptide_platform.core.embedding import embed_peptide
from peptide_platform.core.schema import Peptide


@dataclass(frozen=True)
class EmbeddedPeptide:
    peptide_id: str
    name: str
    sequence: str
    helm: str
    targets: list[str]
    combined: np.ndarray
    peptide_class: str
    target_family: str
    mechanism_class: str
    serum_stability_risk: str
    cell_entry_likelihood: str
    immunogenicity_warning: str
    reference: str


def load_all_embedded(dim: int = 256) -> list[EmbeddedPeptide]:
    engine = get_engine(echo=False)
    out: list[EmbeddedPeptide] = []
    with Session(engine) as session:
        peptides: Iterable[Peptide] = session.scalars(select(Peptide)).all()
        for p in peptides:
            emb = embed_peptide(p.sequence, dim=dim, helm=p.helm or None).combined
            out.append(
                EmbeddedPeptide(
                    peptide_id=p.peptide_id,
                    name=p.name,
                    sequence=p.sequence,
                    helm=p.helm or "",
                    targets=list(p.targets or []),
                    combined=emb,
                    peptide_class=p.peptide_class,
                    target_family=p.target_family,
                    mechanism_class=p.mechanism_class,
                    serum_stability_risk=p.serum_stability_risk,
                    cell_entry_likelihood=p.cell_entry_likelihood,
                    immunogenicity_warning=p.immunogenicity_warning,
                    reference=p.reference,
                )
            )
    return out

