from __future__ import annotations

import re
from pathlib import Path

import httpx

from peptide_platform.core.schema import Peptide, PeptideNumericLabel, PeptideTargetPair
from peptide_platform.ingest.download import download_to_path
from peptide_platform.ingest.id_utils import peptide_id_for
from peptide_platform.ingest.normalize import is_usable_sequence, normalize_sequence
from peptide_platform.ingest.types import IngestOutput


SATPDB_DOWNLOAD_PAGE = "http://crdd.osdd.net/raghava/satpdb/down.php"


def _data_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "public_ingest" / "satpdb"


def _fetch_text(url: str) -> str:
    with httpx.Client(timeout=120.0, follow_redirects=True) as c:
        r = c.get(url)
        r.raise_for_status()
        return r.text


def _pick_fasta_url(html: str) -> str | None:
    # Very lightweight: pick first href that looks like a fasta download.
    hrefs = re.findall(r'href=[\"\\\']([^\"\\\']+)[\"\\\']', html, flags=re.IGNORECASE)
    cands: list[str] = []
    for h in hrefs:
        hl = h.lower()
        if "fasta" in hl or hl.endswith((".fa", ".fasta", ".fas")):
            cands.append(h)
        elif hl.endswith(".txt") and ("fasta" in hl or "seq" in hl):
            cands.append(h)
    if not cands:
        return None
    # Normalize relative to download page.
    best = cands[0]
    if best.startswith("http://") or best.startswith("https://"):
        return best
    # down.php lives under /raghava/satpdb/ and most hrefs are rooted at /raghava/satpdb/*.fasta
    return "http://crdd.osdd.net" + best


def _all_fasta_urls(html: str) -> list[str]:
    hrefs = re.findall(r'href=[\"\\\']([^\"\\\']+)[\"\\\']', html, flags=re.IGNORECASE)
    urls: list[str] = []
    for h in hrefs:
        hl = h.lower()
        if not ("fasta" in hl or hl.endswith((".fa", ".fasta", ".fas"))):
            continue
        if h.startswith("http://") or h.startswith("https://"):
            urls.append(h)
        elif h.startswith("/"):
            urls.append("http://crdd.osdd.net" + h)
        else:
            urls.append("http://crdd.osdd.net/" + h.lstrip("/"))
    # stable order
    seen: set[str] = set()
    out: list[str] = []
    for u in urls:
        if u in seen:
            continue
        seen.add(u)
        out.append(u)
    return out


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


def ingest_satpdb(*, force: bool = False) -> IngestOutput:
    html = _fetch_text(SATPDB_DOWNLOAD_PAGE)
    urls = _all_fasta_urls(html)
    if not urls:
        raise RuntimeError(f"Could not locate a FASTA-like download link on SATPdb page: {SATPDB_DOWNLOAD_PAGE}")

    base = _data_dir()
    dls = [download_to_path(url=u, dest=base / Path(u).name, force=force) for u in urls]

    peptides: list[Peptide] = []
    kept = 0
    parsed = 0
    for dl in dls:
        text = dl.path.read_text(encoding="utf-8", errors="replace")
        rows = _parse_fasta(text)
        parsed += len(rows)
        subset = Path(dl.url).stem
        for i, (hdr, raw_seq) in enumerate(rows):
            seq = normalize_sequence(raw_seq)
            if not is_usable_sequence(seq, min_len=3, max_len=120):
                continue
            pid = peptide_id_for(prefix="SATPDB", sequence=seq)
            peptides.append(
                Peptide(
                    peptide_id=pid,
                    name=f"SATPdb_{pid}",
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
                    reference="SATPdb bulk download",
                    provenance=[
                        {
                            "source": "satpdb",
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
        "source": "satpdb",
        "downloads": [{"url": dl.url, "sha256": dl.sha256, "from_cache": dl.from_cache} for dl in dls],
        "parsed_fasta_records": parsed,
        "kept_peptides": kept,
        "note": "SATPdb categories are stored as provenance subset; downstream ontology mapping can be added later.",
    }
    return IngestOutput(peptides=peptides, target_pairs=[], numeric_labels=[], summary=summary)


if __name__ == "__main__":
    out = ingest_satpdb(force=False)
    print(out.summary)

