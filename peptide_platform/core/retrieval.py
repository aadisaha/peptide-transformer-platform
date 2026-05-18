from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from peptide_platform.core.embedding_store import EmbeddedPeptide, load_all_embedded


@dataclass(frozen=True)
class Neighbor:
    peptide_id: str
    name: str
    sequence: str
    helm: str
    targets: list[str]
    similarity: float
    peptide_class: str
    target_family: str
    mechanism_class: str
    serum_stability_risk: str
    cell_entry_likelihood: str
    immunogenicity_warning: str
    reference: str

    def to_dict(self) -> dict:
        return asdict(self)


def _cosine_sim_matrix(query: np.ndarray, mat: np.ndarray) -> np.ndarray:
    q = query.astype(np.float32)
    qn = np.linalg.norm(q) + 1e-8
    mn = np.linalg.norm(mat, axis=1) + 1e-8
    return (mat @ q) / (mn * qn)


class Retriever:
    def __init__(self, dim: int = 256):
        self.dim = dim
        self._items: list[EmbeddedPeptide] = []
        self._mat: np.ndarray | None = None

    def refresh_from_db(self) -> None:
        items = load_all_embedded(dim=self.dim)
        self._items = items
        self._mat = np.stack([it.combined for it in items], axis=0) if items else np.zeros((0, 0), dtype=np.float32)

    def query(
        self,
        combined_embedding: np.ndarray,
        k: int = 5,
        *,
        min_similarity: float = 0.0,
        exclude_peptide_ids: set[str] | None = None,
        pool_multiplier: int = 8,
    ) -> list[Neighbor]:
        if self._mat is None:
            self.refresh_from_db()
        assert self._mat is not None

        if self._mat.shape[0] == 0:
            return []

        sims = _cosine_sim_matrix(combined_embedding, self._mat)
        pool_k = max(k, min(self._mat.shape[0], int(k) * int(pool_multiplier)))
        idxs = np.argsort(-sims)[:pool_k]

        neighbors: list[Neighbor] = []
        exclude = exclude_peptide_ids or set()
        for idx in idxs:
            it = self._items[int(idx)]
            if it.peptide_id in exclude:
                continue
            sim = float(sims[int(idx)])
            if sim < float(min_similarity):
                continue
            neighbors.append(
                Neighbor(
                    peptide_id=it.peptide_id,
                    name=it.name,
                    sequence=it.sequence,
                    helm=it.helm,
                    targets=list(it.targets or []),
                    similarity=sim,
                    peptide_class=it.peptide_class,
                    target_family=it.target_family,
                    mechanism_class=it.mechanism_class,
                    serum_stability_risk=it.serum_stability_risk,
                    cell_entry_likelihood=it.cell_entry_likelihood,
                    immunogenicity_warning=it.immunogenicity_warning,
                    reference=it.reference,
                )
            )
            if len(neighbors) >= k:
                break
        return neighbors

