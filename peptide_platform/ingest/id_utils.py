from __future__ import annotations

import hashlib


def peptide_id_for(*, prefix: str, sequence: str, helm: str = "") -> str:
    """
    Deterministic id from identity key (sequence, helm).
    Keeps dedup/merge stable across sources.
    """
    seq = (sequence or "").strip().upper()
    h = (helm or "").strip()
    raw = f"{prefix}|seq:{seq}|helm:{h}".encode("utf-8")
    digest = hashlib.sha1(raw).hexdigest()[:20]
    # Must fit schema peptide_id String(32).
    return f"{prefix}_{digest}"

