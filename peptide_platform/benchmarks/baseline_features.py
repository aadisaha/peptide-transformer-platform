"""Shallow features for trivial baseline classifiers (same splits as main eval)."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import StandardScaler

from peptide_platform.core.features import InvalidPeptide, compute_features

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"


def length_features(sequences: list[str]) -> np.ndarray:
    return np.array([[float(len((s or "").strip()))] for s in sequences], dtype=np.float64)


def composition_features(sequences: list[str]) -> np.ndarray:
    """20-D amino-acid frequencies (canonical AAs only; non-AA chars ignored)."""
    aa_set = set(AA_ORDER)
    out = np.zeros((len(sequences), 20), dtype=np.float64)
    for i, raw in enumerate(sequences):
        s = "".join(c for c in (raw or "").strip().upper() if c in aa_set)
        L = len(s)
        if L == 0:
            continue
        for j, a in enumerate(AA_ORDER):
            out[i, j] = s.count(a) / L
    return out


def physicochemical_features(sequences: list[str]) -> np.ndarray:
    """13-D engineered vector from compute_features (zeros if invalid)."""
    rows: list[np.ndarray] = []
    for s in sequences:
        try:
            rows.append(compute_features(s or "").to_vector().astype(np.float64))
        except (InvalidPeptide, ValueError):
            rows.append(np.zeros(13, dtype=np.float64))
    return np.stack(rows, axis=0)


def kmer_features(sequences: list[str], *, k: int = 3, max_features: int = 400) -> np.ndarray:
    """Sparse bag of char k-mers projected to dense max_features (sublinear)."""
    seqs = [(s or "").strip().upper() for s in sequences]
    vect = CountVectorizer(
        analyzer="char",
        ngram_range=(k, k),
        max_features=max_features,
        dtype=np.float64,
    )
    return vect.fit_transform(seqs).toarray()


def scale_fit_transform(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sc = StandardScaler()
    return sc.fit_transform(train), sc.transform(test)
