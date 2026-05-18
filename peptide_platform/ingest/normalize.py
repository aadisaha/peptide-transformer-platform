from __future__ import annotations

import re

from peptide_platform.core.amino_acids import AA_SET

_RE_WS = re.compile(r"\s+")


def normalize_sequence(raw: str) -> str:
    """
    Normalize to canonical uppercase AA-only string.
    Drops non-AA characters (spaces, separators).
    """
    s = _RE_WS.sub("", (raw or "").strip().upper())
    return "".join([c for c in s if c in AA_SET])


def is_usable_sequence(seq: str, *, min_len: int = 2, max_len: int = 120) -> bool:
    s = (seq or "").strip()
    return bool(s) and (min_len <= len(s) <= max_len)

