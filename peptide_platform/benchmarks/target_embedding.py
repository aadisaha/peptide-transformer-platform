from __future__ import annotations

import hashlib

import numpy as np


def embed_target_symbol(symbol: str, *, dim: int = 64, ngram: int = 3) -> np.ndarray:
    """
    Deterministic hashed character n-gram embedding for a target identifier (e.g. gene symbol).

    This is intentionally lightweight and local (no external target sequences).
    """
    s = (symbol or "").strip().upper()
    v = np.zeros(int(dim), dtype=np.float32)
    if not s:
        return v

    n = int(ngram)
    if n <= 0:
        n = 1

    if len(s) < n:
        grams = [s]
    else:
        grams = [s[i : i + n] for i in range(len(s) - n + 1)]

    for g in grams:
        h = hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest()
        idx = int.from_bytes(h, "little") % v.shape[0]
        v[idx] += 1.0

    norm = float(np.linalg.norm(v))
    if norm > 0:
        v /= norm
    return v

