from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from peptide_platform.core.encoder import HashedKmerMonomerEncoder
from peptide_platform.core.features import compute_features
from peptide_platform.core.helm import monomers_from_input
from peptide_platform.core.monomer_features import monomer_meta_features

# Bumped when the concatenated representation changes (requires retraining `heads.pkl`).
EMBEDDING_VERSION = "2026.04.v2-monomer-meta"


@dataclass(frozen=True)
class EmbedResult:
    embedding: np.ndarray
    feature_vector: np.ndarray
    monomer_meta: np.ndarray
    combined: np.ndarray


def embed_peptide(sequence: str, dim: int = 256, helm: str | None = None) -> EmbedResult:
    """
    Monomer-aware embedding.

    - If `helm` is provided, it is parsed into a monomer sequence (Tier-1 style).
    - Otherwise, falls back to one-letter amino-acid sequence.
    """
    monomers = monomers_from_input(sequence=sequence, helm=helm)
    # For now, features are computed from canonical one-letter sequence when provided.
    # If the user provides HELM without a canonical sequence, fall back to zeros.
    if (sequence or "").strip():
        feats = compute_features(sequence).to_vector()
    else:
        feats = np.zeros((13,), dtype=np.float32)
    emb = HashedKmerMonomerEncoder(dim=dim, k=3).encode(monomers)
    mono_meta = monomer_meta_features(monomers)

    # Normalize features roughly (hand-tuned, coarse).
    f = feats.copy()
    # length
    f[0] = f[0] / 100.0
    # mw
    f[1] = f[1] / 10000.0
    # charge
    f[2] = np.tanh(f[2] / 10.0)

    combined = np.concatenate([emb, f, mono_meta], axis=0).astype(np.float32)
    return EmbedResult(embedding=emb, feature_vector=f, monomer_meta=mono_meta, combined=combined)

