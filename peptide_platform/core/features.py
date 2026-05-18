from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from peptide_platform.core.amino_acids import AA_MASS, AA_SET, KYTE_DOOLITTLE


class InvalidPeptide(ValueError):
    pass


@dataclass(frozen=True)
class PeptideFeatures:
    length: int
    mw_estimate: float
    net_charge_ph74: float
    frac_aromatic: float
    frac_hydrophobic: float
    mean_hydropathy: float
    cys_count: int
    disulfide_potential: int
    basic_count: int
    acidic_count: int
    gly_pro_fraction: float
    # Simple motif-ish flags
    has_cpp_like_motif: int
    has_amp_like_profile: int

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                self.length,
                self.mw_estimate,
                self.net_charge_ph74,
                self.frac_aromatic,
                self.frac_hydrophobic,
                self.mean_hydropathy,
                self.cys_count,
                self.disulfide_potential,
                self.basic_count,
                self.acidic_count,
                self.gly_pro_fraction,
                self.has_cpp_like_motif,
                self.has_amp_like_profile,
            ],
            dtype=np.float32,
        )


def _clean_sequence(seq: str) -> str:
    seq = (seq or "").strip().upper()
    if not seq:
        raise InvalidPeptide("Empty sequence.")
    # Some public peptide exports include separators or non-AA characters.
    # For engineered-feature computation we keep only canonical AA letters.
    seq = "".join([c for c in seq if c in AA_SET])
    bad = sorted({c for c in seq if c not in AA_SET})
    if bad:
        raise InvalidPeptide(f"Non-canonical residues present: {bad}. MVP supports 20 AAs only.")
    return seq


def estimate_mw(seq: str) -> float:
    # Rough peptide mass: sum residue masses + H2O (18.01056).
    # This ignores modifications; MVP uses it as a coarse feature only.
    return float(sum(AA_MASS[a] for a in seq) + 18.01056)


def estimate_net_charge_ph74(seq: str) -> float:
    # Crude net charge at physiological pH; not a full Henderson-Hasselbalch pI model.
    # Useful as a quick-and-dirty feature for CPP/AMP enrichment.
    counts = {aa: seq.count(aa) for aa in set(seq)}
    pos = counts.get("K", 0) + counts.get("R", 0) + 0.1 * counts.get("H", 0)
    neg = counts.get("D", 0) + counts.get("E", 0)
    # Add termini contributions (very approximate).
    return float(pos - neg + 0.1)


def compute_features(sequence: str) -> PeptideFeatures:
    seq = _clean_sequence(sequence)
    if not seq:
        # If the input contains no canonical residues after cleaning,
        # return a safe all-zero feature vector.
        return PeptideFeatures(
            length=0,
            mw_estimate=0.0,
            net_charge_ph74=0.0,
            frac_aromatic=0.0,
            frac_hydrophobic=0.0,
            mean_hydropathy=0.0,
            cys_count=0,
            disulfide_potential=0,
            basic_count=0,
            acidic_count=0,
            gly_pro_fraction=0.0,
            has_cpp_like_motif=0,
            has_amp_like_profile=0,
        )
    length = len(seq)

    mw = estimate_mw(seq)
    charge = estimate_net_charge_ph74(seq)

    aromatic = sum(seq.count(a) for a in ("F", "W", "Y"))
    hydrophobic = sum(seq.count(a) for a in ("A", "V", "I", "L", "M", "F", "W", "Y"))
    mean_hydro = float(np.mean([KYTE_DOOLITTLE[a] for a in seq]))

    cys = seq.count("C")
    disulfide_potential = cys // 2

    basic = seq.count("K") + seq.count("R") + seq.count("H")
    acidic = seq.count("D") + seq.count("E")

    gly_pro_fraction = (seq.count("G") + seq.count("P")) / max(1, length)

    # Very coarse motif heuristics:
    has_cpp_like_motif = int("RRR" in seq or "KKK" in seq or (charge >= 6 and length <= 25))

    # AMP-ish: short, cationic, moderately hydrophobic.
    has_amp_like_profile = int(length <= 50 and charge >= 3 and (hydrophobic / length) >= 0.25 and mean_hydro >= -0.5)

    return PeptideFeatures(
        length=length,
        mw_estimate=mw,
        net_charge_ph74=charge,
        frac_aromatic=aromatic / length,
        frac_hydrophobic=hydrophobic / length,
        mean_hydropathy=mean_hydro,
        cys_count=cys,
        disulfide_potential=disulfide_potential,
        basic_count=basic,
        acidic_count=acidic,
        gly_pro_fraction=gly_pro_fraction,
        has_cpp_like_motif=has_cpp_like_motif,
        has_amp_like_profile=has_amp_like_profile,
    )

