from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from peptide_platform.core.schema import Peptide, PeptideNumericLabel, PeptideTargetPair
from peptide_platform.ingest.id_utils import peptide_id_for
from peptide_platform.ingest.normalize import is_usable_sequence, normalize_sequence
from peptide_platform.ingest.types import IngestOutput


def _data_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "public_ingest" / "tdc"


@dataclass(frozen=True)
class _BrownAggRow:
    sequence: str
    protein_target: str
    kd_nm_median: float
    n_obs: int


def _load_brown_affinity_rows(*, force: bool) -> list[_BrownAggRow]:
    """
    Use PyTDC to download ProteinPeptide brown_mdm2_ace2_12ca5, pool splits,
    keep numeric KD rows, then median aggregate per (Sequence, Protein Target).
    """
    try:
        import pandas as pd
        from tdc.multi_pred.proteinpeptide import ProteinPeptide
    except Exception as e:  # pragma: no cover
        raise RuntimeError(f"TDC ingest requires PyTDC + pandas ({e})") from e

    cache = _data_dir() / ".cache"
    cache.mkdir(parents=True, exist_ok=True)

    data = ProteinPeptide(name="brown_mdm2_ace2_12ca5", path=str(cache))
    sp = data.get_split(seed=42)
    parts: list[pd.DataFrame] = []
    for key in ("train", "valid", "test"):
        df = sp.get(key)
        if df is not None and len(df):
            parts.append(df)
    if not parts:
        return []

    full = pd.concat(parts, ignore_index=True)
    full["expected_num"] = pd.to_numeric(full.get("expected"), errors="coerce")
    labeled = full[full["expected_num"] > 0].copy()
    if labeled.empty:
        return []

    # Median aggregate per pair.
    agg = (
        labeled.groupby(["Sequence", "Protein Target"], as_index=False)["expected_num"]
        .agg(["median", "count"])
        .reset_index()
        .rename(columns={"median": "kd_nm_median", "count": "n_obs"})
    )
    out: list[_BrownAggRow] = []
    for _, row in agg.iterrows():
        seq = normalize_sequence(str(row["Sequence"]))
        if not is_usable_sequence(seq, min_len=3, max_len=120):
            continue
        tgt = str(row["Protein Target"]).strip()
        if not tgt:
            continue
        kd = float(row["kd_nm_median"])
        if not (kd > 0):
            continue
        out.append(_BrownAggRow(sequence=seq, protein_target=tgt, kd_nm_median=kd, n_obs=int(row["n_obs"])))
    return out


def ingest_tdc(*, force: bool = False) -> IngestOutput:
    rows = _load_brown_affinity_rows(force=force)
    peptides: list[Peptide] = []
    pairs: list[PeptideTargetPair] = []
    nums: list[PeptideNumericLabel] = []

    for i, r in enumerate(rows):
        pid = peptide_id_for(prefix="TDC", sequence=r.sequence)
        peptides.append(
            Peptide(
                peptide_id=pid,
                name=f"TDC_brown_{pid}",
                sequence=r.sequence,
                helm="",
                modifications=[],
                peptide_class="other",
                target_family="unknown",
                mechanism_class="unknown",
                targets=[],
                serum_stability_risk="unknown",
                cell_entry_likelihood="unknown",
                immunogenicity_warning="unknown",
                reference="TDC ProteinPeptide brown_mdm2_ace2_12ca5 (PyTDC)",
                provenance=[
                    {
                        "source": "tdc",
                        "dataset": "ProteinPeptide:brown_mdm2_ace2_12ca5",
                        "row_index": i,
                    }
                ],
                supervision_tier="database_annotation",
                sequence_cluster_id="",
                sample_weight=1.0,
            )
        )
        pairs.append(
            PeptideTargetPair(
                peptide_id=pid,
                target_symbol=r.protein_target[:64],
                relation_type="binding_assay",
                evidence="TDC ProteinPeptide brown_mdm2_ace2_12ca5; KD (nM) median per (peptide,target)",
                source="tdc",
                provenance=[
                    {
                        "source": "tdc",
                        "dataset": "ProteinPeptide:brown_mdm2_ace2_12ca5",
                        "protein_target": r.protein_target,
                        "kd_nm_median": r.kd_nm_median,
                        "n_obs": r.n_obs,
                    }
                ],
                supervision_tier="database_annotation",
            )
        )
        nums.append(
            PeptideNumericLabel(
                peptide_id=pid,
                label_name="tdc_brown_kd_nm_median",
                value=float(r.kd_nm_median),
                unit="nM",
                source="tdc",
                provenance=[
                    {
                        "source": "tdc",
                        "dataset": "ProteinPeptide:brown_mdm2_ace2_12ca5",
                        "protein_target": r.protein_target,
                        "n_obs": r.n_obs,
                    }
                ],
                supervision_tier="database_annotation",
            )
        )

    summary = {
        "source": "tdc",
        "dataset": "ProteinPeptide:brown_mdm2_ace2_12ca5",
        "n_pairs": len(rows),
        "n_peptides": int(len({p.peptide_id for p in peptides})),
        "numeric_labels": len(nums),
        "note": "Ingests only affinity-labeled subset; does not ingest Develop/tap antibody bundle into peptide DB.",
    }
    return IngestOutput(peptides=peptides, target_pairs=pairs, numeric_labels=nums, summary=summary)


if __name__ == "__main__":
    out = ingest_tdc(force=False)
    print(out.summary)

