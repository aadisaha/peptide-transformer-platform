from __future__ import annotations

from typing import Any, List, Optional

from peptide_platform.core.amino_acids import AA_SET
from peptide_platform.core.monomer_library import is_known_monomer


_ALIASES: dict[str, str] = {
    # Common PubChem HELM bracket tokens
    "ac": "N-Ac",
    "nle": "Nle",
    "df": "D-F",
    "c-nh2": "C-NH2",
}


def _normalize_token(tok: str) -> str:
    t = tok.strip()
    if not t:
        return t
    # Remove HELM-style bracket wrappers: [ac] -> ac
    if t.startswith("[") and t.endswith("]") and len(t) >= 3:
        t = t[1:-1]
    t = t.strip()

    # Preserve common case-sensitive monomers, but also alias case-insensitively.
    key = t.lower()
    if key in _ALIASES:
        return _ALIASES[key]

    # Normalize "D-" forms like dF already handled; but also accept "dX" short form.
    if len(t) == 2 and t[0].lower() == "d" and t[1].isalpha():
        return f"D-{t[1].upper()}"

    # One-letter AA should be uppercase.
    if len(t) == 1:
        return t.upper()

    return t


def _tokenize_simple_helm(helm: str) -> List[str]:
    """
    Very small, MVP-level tokenizer for a HELM-ISH peptide.

    We intentionally support a restricted format for now:

    - If the string contains '{' and '}', we take everything inside the first
      pair of braces and split on '.' to get monomer IDs, e.g.:
        PEPTIDE1{Aib.MeLeu.S.C20_Diacid}$$
      -> ['Aib', 'MeLeu', 'S', 'C20_Diacid']

    - Otherwise, we fall back to treating the whole string as a dot-separated
      monomer list, e.g.:
        Aib.MeLeu.S.C20_Diacid

    This is enough to start experimenting with monomer-aware encodings without
    fully implementing the HELM spec.
    """
    s = helm.strip()
    if not s:
        return []

    inner = s
    if "{" in s and "}" in s:
        start = s.index("{") + 1
        end = s.index("}", start)
        inner = s[start:end]

    parts = [_normalize_token(p) for p in inner.split(".")]
    return [p for p in parts if p]


def helm_tokens(helm: str) -> List[str]:
    """Public entrypoint: normalized monomer tokens from HELM-ish input (same rules as `_tokenize_simple_helm`)."""
    return _tokenize_simple_helm(helm)


def monomers_from_input(sequence: str, helm: Optional[str] = None) -> List[str]:
    """
    Return a linear list of monomer IDs to feed into the encoder.

    MVP behaviour:
    - If `helm` is provided and non-empty, try to parse it via `_tokenize_simple_helm`.
      Unknown monomers are kept as-is so they still get distinct hash tokens.
    - If `helm` is empty, fall back to canonical sequence: one-letter amino acids.
    """
    if helm:
        monomers = _tokenize_simple_helm(helm)
        if monomers:
            return monomers

    seq = (sequence or "").strip().upper()
    return [aa for aa in seq if aa]


class InvalidHelm(ValueError):
    pass


def validate_monomers(monomers: list[str], *, strict: bool) -> dict[str, Any]:
    """
    v1 hardening: optionally validate monomer tokens against the Tier-1 monomer library.

    - strict=False: unknown monomers are allowed (they still get distinct hash tokens),
      but are reported in `unknown_monomers`.
    - strict=True: unknown monomers raise InvalidHelm.
    """
    unknown = []
    for m in monomers:
        if len(m) == 1:
            if m not in AA_SET:
                unknown.append(m)
        else:
            if not is_known_monomer(m):
                unknown.append(m)

    if strict and unknown:
        raise InvalidHelm(f"Unknown monomer tokens (strict mode): {sorted(set(unknown))}")

    return {"unknown_monomers": sorted(set(unknown)), "strict": strict}

