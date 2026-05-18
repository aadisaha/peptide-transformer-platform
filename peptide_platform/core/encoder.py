from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

# Dimensions of non-hash parts concatenated in `embed_peptide` (see `embedding.py`).
SEQ_ENGINEERED_DIM = 13
MONOMER_META_DIM = 8


def combined_vector_dim(*, hash_dim: int) -> int:
    return int(hash_dim) + SEQ_ENGINEERED_DIM + MONOMER_META_DIM


@runtime_checkable
class MonomerSequenceEncoder(Protocol):
    """Pluggable monomer → dense vector (v2+). Default impl is hashed k-mers."""

    @property
    def dim(self) -> int:
        ...

    def encode(self, monomers: list[str]) -> np.ndarray:
        ...


@dataclass(frozen=True)
class HashedKmerMonomerEncoder:
    """Deterministic bag-of-hashed k-mers over monomer token strings (v1 baseline)."""

    dim: int = 256
    k: int = 3

    def encode(self, monomers: list[str]) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        if len(monomers) < self.k:
            return v

        for i in range(len(monomers) - self.k + 1):
            kmer = "|".join(monomers[i : i + self.k]).encode("utf-8")
            h = hashlib.blake2b(kmer, digest_size=8).digest()
            idx = int.from_bytes(h, "little") % self.dim
            v[idx] += 1.0

        norm = float(np.linalg.norm(v))
        if norm > 0:
            v /= norm
        return v
