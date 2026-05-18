from __future__ import annotations

import numpy as np

from peptide_platform.core.amino_acids import AA_SET
from peptide_platform.core.encoder import MONOMER_META_DIM
from peptide_platform.core.monomer_library import lookup_tier1_monomer


def monomer_meta_features(monomers: list[str]) -> np.ndarray:
    """
    Coarse, Tier-1-library-aware statistics over the monomer list.

    Vector (8,):
    0  log-scaled chain length
    1  fraction of monomers recognized in Tier-1 (or implicit one-letter L-AA)
    2  fraction D-amino (kind d-aa)
    3  fraction caps (kind cap)
    4  fraction linkers (kind linker)
    5  fraction lipids (kind lipid)
    6  fraction topology markers (kind topology)
    7  fraction unknown (not in library and not a single-letter canonical AA)
    """
    out = np.zeros((MONOMER_META_DIM,), dtype=np.float32)
    n = len(monomers)
    if n == 0:
        return out

    out[0] = float(np.log1p(n) / np.log1p(100.0))

    known = d_aa = cap = linker = lipid = topo = unk = 0
    for m in monomers:
        info = lookup_tier1_monomer(m)
        if info is not None:
            known += 1
            k = info.kind
            if k == "d-aa":
                d_aa += 1
            elif k == "cap":
                cap += 1
            elif k == "linker":
                linker += 1
            elif k == "lipid":
                lipid += 1
            elif k == "topology":
                topo += 1
            continue

        if len(m) == 1 and m in AA_SET:
            known += 1
            continue

        unk += 1

    inv = 1.0 / float(n)
    out[1] = float(known) * inv
    out[2] = float(d_aa) * inv
    out[3] = float(cap) * inv
    out[4] = float(linker) * inv
    out[5] = float(lipid) * inv
    out[6] = float(topo) * inv
    out[7] = float(unk) * inv
    return out


def monomer_meta_dim() -> int:
    return MONOMER_META_DIM
