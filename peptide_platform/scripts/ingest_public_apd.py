from __future__ import annotations

from pathlib import Path

from peptide_platform.core.schema import Peptide
from peptide_platform.ingest.download import download_to_path
from peptide_platform.ingest.id_utils import peptide_id_for
from peptide_platform.ingest.normalize import is_usable_sequence, normalize_sequence
from peptide_platform.ingest.types import IngestOutput


APD_FASTA_URLS: dict[str, str] = {
    "natural": "https://aps.unmc.edu/assets/sequences/naturalAMPs_APD2024a.fasta",
    "animal": "https://aps.unmc.edu/assets/sequences/animalAMPs_APD2024a.fasta",
    "plant": "https://aps.unmc.edu/assets/sequences/plantAMPs_APD2024.fasta",
    "bacteria": "https://aps.unmc.edu/assets/sequences/bacteriaAMPs_APD2024.fasta",
    "human": "https://aps.unmc.edu/assets/sequences/humanAMPs_APD2024.fasta",
    "amphibian": "https://aps.unmc.edu/assets/sequences/amphibianAMPs_APD2024.fasta",
    "insect": "https://aps.unmc.edu/assets/sequences/insectAMPs_APD2024.fasta",
}


def _data_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "public_ingest" / "apd"


def _parse_fasta(text: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    header = ""
    seq_parts: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header and seq_parts:
                out.append((header, "".join(seq_parts)))
            header = line[1:].strip()
            seq_parts = []
            continue
        seq_parts.append(line)
    if header and seq_parts:
        out.append((header, "".join(seq_parts)))
    return out


def ingest_apd(*, force: bool = False) -> IngestOutput:
    base = _data_dir()
    peptides: list[Peptide] = []

    downloads = []
    parsed = 0
    kept = 0
    for subset, url in APD_FASTA_URLS.items():
        dl = download_to_path(url=url, dest=base / f"apd_{subset}.fasta", force=force, verify_tls=False)
        downloads.append({"subset": subset, "url": dl.url, "sha256": dl.sha256, "from_cache": dl.from_cache})
        rows = _parse_fasta(dl.path.read_text(encoding="utf-8", errors="replace"))
        parsed += len(rows)
        for i, (hdr, raw_seq) in enumerate(rows):
            seq = normalize_sequence(raw_seq)
            if not is_usable_sequence(seq, min_len=3, max_len=120):
                continue
            pid = peptide_id_for(prefix="APD", sequence=seq)
            peptides.append(
                Peptide(
                    peptide_id=pid,
                    name=f"APD_{pid}",
                    sequence=seq,
                    helm="",
                    modifications=[],
                    peptide_class="amp",
                    target_family="membrane_active",
                    mechanism_class="membrane_disruptive",
                    targets=[],
                    serum_stability_risk="unknown",
                    cell_entry_likelihood="unknown",
                    immunogenicity_warning="unknown",
                    reference="APD sequence download (APD6)",
                    provenance=[
                        {
                            "source": "apd",
                            "subset": subset,
                            "download": {"url": dl.url, "sha256": dl.sha256},
                            "row_index": i,
                            "fasta_header": hdr,
                        }
                    ],
                    supervision_tier="database_annotation",
                    sequence_cluster_id="",
                    sample_weight=1.0,
                )
            )
            kept += 1

    summary = {
        "source": "apd",
        "downloads": downloads,
        "parsed_fasta_records": parsed,
        "kept_peptides": kept,
        "note": "APD downloads are positive AMPs; no negatives created.",
    }
    return IngestOutput(peptides=peptides, target_pairs=[], numeric_labels=[], summary=summary)


if __name__ == "__main__":
    out = ingest_apd(force=False)
    print(out.summary)

