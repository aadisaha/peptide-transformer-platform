from __future__ import annotations

import csv
from pathlib import Path

from peptide_platform.benchmarks.datasets_public import (
    URL_IBM_PPB_C_ANTIBACTERIAL,
    URL_IBM_PPB_C_ANTIVIRAL,
    URL_IBM_PPB_C_BINDING,
    URL_IBM_PPB_C_CPP,
)
from peptide_platform.core.schema import Peptide, PeptideNumericLabel, PeptideTargetPair
from peptide_platform.ingest.download import download_to_path
from peptide_platform.ingest.id_utils import peptide_id_for
from peptide_platform.ingest.normalize import is_usable_sequence, normalize_sequence
from peptide_platform.ingest.types import IngestOutput


def _data_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "public_ingest" / "ibm_pgb"


def _read_csv(path: Path, *, limit: int | None = None) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        out: list[dict[str, str]] = []
        for i, row in enumerate(r):
            if limit is not None and i >= limit:
                break
            out.append({k: (v or "") for k, v in row.items()})
        return out


def ingest_ibm_pgb(*, force: bool = False) -> IngestOutput:
    base = _data_dir()
    c_cpp = download_to_path(url=URL_IBM_PPB_C_CPP, dest=base / "c-cpp.csv", force=force)
    c_ab = download_to_path(url=URL_IBM_PPB_C_ANTIBACTERIAL, dest=base / "c-antibacterial.csv", force=force)
    c_av = download_to_path(url=URL_IBM_PPB_C_ANTIVIRAL, dest=base / "c-antiviral.csv", force=force)
    c_bind = download_to_path(url=URL_IBM_PPB_C_BINDING, dest=base / "c-binding.csv", force=force)

    peptides: list[Peptide] = []
    pairs: list[PeptideTargetPair] = []
    nums: list[PeptideNumericLabel] = []

    def mk_base(seq: str, *, prov: dict, ref: str) -> Peptide:
        pid = peptide_id_for(prefix="IBMPGB", sequence=seq)
        return Peptide(
            peptide_id=pid,
            name=f"IBM_PGB_{pid}",
            sequence=seq,
            helm="",
            modifications=[],
            peptide_class="other",
            target_family="unknown",
            mechanism_class="unknown",
            targets=[],
            serum_stability_risk="unknown",
            cell_entry_likelihood="unknown",
            immunogenicity_warning="unknown",
            reference=ref,
            provenance=[prov],
            supervision_tier="database_annotation",
            sequence_cluster_id="",
            sample_weight=1.0,
        )

    # c-cpp: label 1/0
    rows = _read_csv(c_cpp.path)
    for i, row in enumerate(rows):
        seq = normalize_sequence(row.get("sequence", ""))
        if not is_usable_sequence(seq, min_len=3, max_len=120):
            continue
        lab = (row.get("labels") or row.get("label") or "").strip()
        if lab not in ("0", "1"):
            continue
        p = mk_base(
            seq,
            prov={
                "source": "ibm_pgb",
                "task": "c-cpp",
                "row_index": i,
                "label": int(lab),
                "download": {"url": c_cpp.url, "sha256": c_cpp.sha256},
            },
            ref="IBM PeptideGeneralizationBenchmarks downstream_data/c-cpp.csv",
        )
        if lab == "1":
            p.peptide_class = "cpp"
            p.cell_entry_likelihood = "high"
        else:
            p.cell_entry_likelihood = "low"
        peptides.append(p)

    # antibacterial / antiviral: Y column
    for task_id, dl, mech, cls in (
        ("c-antibacterial", c_ab, "membrane_disruptive", "amp"),
        ("c-antiviral", c_av, "unknown", "amp"),
    ):
        rows2 = _read_csv(dl.path)
        for i, row in enumerate(rows2):
            seq = normalize_sequence(row.get("sequence", ""))
            if not is_usable_sequence(seq, min_len=3, max_len=120):
                continue
            lab = (row.get("Y") or row.get("labels") or "").strip()
            if lab not in ("0", "1"):
                continue
            p = mk_base(
                seq,
                prov={
                    "source": "ibm_pgb",
                    "task": task_id,
                    "row_index": i,
                    "label": int(lab),
                    "download": {"url": dl.url, "sha256": dl.sha256},
                },
                ref=f"IBM PeptideGeneralizationBenchmarks downstream_data/{task_id}.csv",
            )
            if lab == "1":
                p.peptide_class = cls
                p.mechanism_class = mech
            peptides.append(p)

    # c-binding: continuous float labels (store as PeptideNumericLabel)
    rows3 = _read_csv(c_bind.path)
    for i, row in enumerate(rows3):
        seq = normalize_sequence(row.get("sequence", ""))
        if not is_usable_sequence(seq, min_len=3, max_len=120):
            continue
        raw = (row.get("labels") or row.get("label") or "").strip()
        if not raw:
            continue
        try:
            val = float(raw)
        except ValueError:
            continue
        pid = peptide_id_for(prefix="IBMPGB", sequence=seq)
        # Add a peptide stub row so the numeric label has a parent.
        peptides.append(
            mk_base(
                seq,
                prov={
                    "source": "ibm_pgb",
                    "task": "c-binding",
                    "row_index": i,
                    "download": {"url": c_bind.url, "sha256": c_bind.sha256},
                },
                ref="IBM PeptideGeneralizationBenchmarks downstream_data/c-binding.csv",
            )
        )
        nums.append(
            PeptideNumericLabel(
                peptide_id=pid,
                label_name="ibm_pgb_c_binding",
                value=val,
                unit="",
                source="ibm_pgb",
                provenance=[
                    {
                        "source": "ibm_pgb",
                        "task": "c-binding",
                        "row_index": i,
                        "raw": raw,
                        "download": {"url": c_bind.url, "sha256": c_bind.sha256},
                    }
                ],
                supervision_tier="database_annotation",
            )
        )

    summary = {
        "source": "ibm_pgb",
        "downloads": {
            "c_cpp": {"sha256": c_cpp.sha256, "from_cache": c_cpp.from_cache},
            "c_antibacterial": {"sha256": c_ab.sha256, "from_cache": c_ab.from_cache},
            "c_antiviral": {"sha256": c_av.sha256, "from_cache": c_av.from_cache},
            "c_binding": {"sha256": c_bind.sha256, "from_cache": c_bind.from_cache},
        },
        "peptides": len(peptides),
        "numeric_labels": len(nums),
    }
    # (note: rows dict above is not used; keep summary simple)
    return IngestOutput(peptides=peptides, target_pairs=pairs, numeric_labels=nums, summary=summary)


if __name__ == "__main__":
    out = ingest_ibm_pgb(force=False)
    print(out.summary)

