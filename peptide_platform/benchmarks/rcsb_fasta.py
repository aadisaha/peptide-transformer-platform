"""Parse RCSB PDB FASTA pages for peptide chain sequences (PepPCBench integration)."""

from __future__ import annotations

import re


def iter_fasta_records(text: str) -> list[tuple[str, str]]:
    """Return list of (header_without_gt, sequence) concatenating continuation lines."""
    out: list[tuple[str, str]] = []
    name: str | None = None
    chunks: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                out.append((name, "".join(chunks)))
            name = line[1:]
            chunks = []
        else:
            chunks.append(line)
    if name is not None:
        out.append((name, "".join(chunks)))
    return out


def _chain_segments(chains_field: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    cur: list[str] = []
    for c in chains_field:
        if c == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
            continue
        if c == "[":
            depth += 1
        elif c == "]" and depth > 0:
            depth -= 1
        cur.append(c)
    if cur:
        parts.append("".join(cur).strip())
    return [p for p in parts if p]


def _segment_ids(segment: str) -> set[str]:
    s = segment.strip()
    if s.lower().startswith("chain"):
        s = s[5:].strip()
    out: set[str] = set()
    base = s.split("[")[0].strip()
    if base:
        out.add(base)
    m = re.search(r"\[auth\s+([A-Za-z0-9]+)\]", segment, re.I)
    if m:
        out.add(m.group(1))
    return {x for x in out if x}


def extract_peptide_sequence_for_chain(
    fasta_text: str,
    chain_want: str,
    *,
    min_len: int = 4,
    max_len: int = 55,
) -> str | None:
    """
    Given the text body of https://www.rcsb.org/fasta/entry/{PDB_ID}, return the sequence for
    `chain_want` (PDB chain letter or [auth X] id). Prefer the shortest chain in length range
    (peptide vs protein).
    """
    want = (chain_want or "").strip()
    if not want:
        return None
    candidates: list[tuple[int, str]] = []
    for hdr, seq in iter_fasta_records(fasta_text):
        m = re.search(r"\|Chains?\s+([^|]+)\|", hdr)
        if not m:
            continue
        inner = m.group(1).strip()
        for seg in _chain_segments(inner):
            ids = _segment_ids(seg)
            if want not in ids:
                continue
            s = "".join(seq.split()).strip().upper()
            if min_len <= len(s) <= max_len:
                candidates.append((len(s), s))
    if not candidates:
        return None
    return min(candidates, key=lambda t: t[0])[1]
