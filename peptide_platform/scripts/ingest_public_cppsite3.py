from __future__ import annotations

import csv
import io
from pathlib import Path

from peptide_platform.benchmarks.datasets_public import URL_CPPSITE3_NATURAL_CSV, URL_CPPSITE3_NON_NATURAL_CSV
from peptide_platform.core.schema import Peptide, PeptideTargetPair
from peptide_platform.ingest.download import download_to_path
from peptide_platform.ingest.id_utils import peptide_id_for
from peptide_platform.ingest.normalize import is_usable_sequence, normalize_sequence
from peptide_platform.ingest.types import IngestOutput


def _data_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "public_ingest" / "cppsite3"


def _read_cppsite3_sequences(csv_text: str) -> list[tuple[str, dict]]:
    """
    CPPsite3 download CSV: keep 20-AA scorable sequences only (normalize drops non-AAs).
    Returns list of (sequence, provenance_dict).
    """
    buf = io.StringIO(csv_text)
    reader = csv.DictReader(buf)
    out: list[tuple[str, dict]] = []
    for i, row in enumerate(reader):
        raw = (row.get("pepseq") or row.get("Sequence") or row.get("sequence") or "").strip()
        seq = normalize_sequence(raw)
        if not is_usable_sequence(seq, min_len=3, max_len=120):
            continue
        prov = {"row_index": i, "raw_sequence": raw}
        if row.get("id"):
            prov["cppsite3_id"] = str(row.get("id")).strip()
        # Keep a few optional fields if present (do not assume schema).
        for k in ("Name", "name", "Type", "type", "UniProt_ID", "uniprot", "PMID", "pmid"):
            if k in row and str(row.get(k) or "").strip():
                prov[k] = str(row.get(k)).strip()
        out.append((seq, prov))
    return out


def ingest_cppsite3(*, force: bool = False) -> IngestOutput:
    """
    Ingest CPPsite3 positives into training DB as labeled CPP-like peptides.
    Note: CPPsite3 provides positives; do not create negatives here.
    """
    base = _data_dir()
    nat = download_to_path(url=URL_CPPSITE3_NATURAL_CSV, dest=base / "Natural_CPP3_download.csv", force=force)
    nonnat = download_to_path(url=URL_CPPSITE3_NON_NATURAL_CSV, dest=base / "Non_Natural_CPP3_download.csv", force=force)

    nat_seqs = _read_cppsite3_sequences(nat.path.read_text(encoding="utf-8", errors="replace"))
    nn_seqs = _read_cppsite3_sequences(nonnat.path.read_text(encoding="utf-8", errors="replace"))

    peptides: list[Peptide] = []
    pairs: list[PeptideTargetPair] = []

    def mk(pid: str, seq: str, prov_extra: dict, *, subset: str) -> Peptide:
        return Peptide(
            peptide_id=pid,
            name=f"CPPsite3_{subset}_{pid}",
            sequence=seq,
            helm="",
            modifications=[],
            peptide_class="cpp",
            target_family="unknown",
            mechanism_class="cargo_delivery",
            targets=[],
            serum_stability_risk="unknown",
            cell_entry_likelihood="high",
            immunogenicity_warning="unknown",
            reference=f"CPPsite3 {subset}",
            provenance=[
                {
                    "source": "cppsite3",
                    "subset": subset,
                    "download": {"url": nat.url if subset == "natural" else nonnat.url, "sha256": nat.sha256 if subset == "natural" else nonnat.sha256},
                    **prov_extra,
                }
            ],
            supervision_tier="database_annotation",
            sequence_cluster_id="",
            sample_weight=1.0,
        )

    for seq, prov in nat_seqs:
        peptides.append(mk(peptide_id_for(prefix="CPP3", sequence=seq), seq, prov, subset="natural"))
    for seq, prov in nn_seqs:
        peptides.append(mk(peptide_id_for(prefix="CPP3", sequence=seq), seq, prov, subset="non_natural"))

    summary = {
        "source": "cppsite3",
        "natural_rows": len(nat_seqs),
        "non_natural_rows": len(nn_seqs),
        "downloaded": {
            "natural": {"path": str(nat.path), "sha256": nat.sha256, "from_cache": nat.from_cache},
            "non_natural": {"path": str(nonnat.path), "sha256": nonnat.sha256, "from_cache": nonnat.from_cache},
        },
    }
    return IngestOutput(peptides=peptides, target_pairs=pairs, numeric_labels=[], summary=summary)


if __name__ == "__main__":
    out = ingest_cppsite3(force=False)
    print(out.summary)

