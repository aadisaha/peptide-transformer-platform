from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path

import httpx

from peptide_platform.core.schema import Peptide, PeptideNumericLabel, PeptideTargetPair
from peptide_platform.ingest.id_utils import peptide_id_for
from peptide_platform.ingest.normalize import is_usable_sequence, normalize_sequence
from peptide_platform.ingest.types import IngestOutput


IEDB_API = "https://query-api.iedb.org/epitope_search"


def _data_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "public_ingest" / "iedb"


@dataclass(frozen=True)
class IedbFetchConfig:
    limit: int = 10_000
    max_rows: int = 200_000
    timeout_s: float = 120.0


def _fetch_page_csv(*, offset: int, limit: int) -> str:
    params = {
        "select": "structure_id,structure_iri,linear_sequence",
        "limit": str(limit),
        "offset": str(offset),
        "order": "structure_id",
    }
    headers = {"accept": "text/csv"}
    with httpx.Client(timeout=120.0, follow_redirects=True) as c:
        r = c.get(IEDB_API, params=params, headers=headers)
        r.raise_for_status()
        return r.text


def ingest_iedb(*, force: bool = False, cfg: IedbFetchConfig | None = None) -> IngestOutput:
    """
    Ingest IEDB epitopes via IQ-API epitope_search.
    This ingests *epitope sequences*; it does not attempt to infer assay-level immunogenicity labels yet.
    """
    cfg = cfg or IedbFetchConfig()
    base = _data_dir()
    base.mkdir(parents=True, exist_ok=True)

    peptides: list[Peptide] = []
    pairs: list[PeptideTargetPair] = []
    nums: list[PeptideNumericLabel] = []

    kept = 0
    offset = 0
    page = 0
    while kept < cfg.max_rows:
        text = _fetch_page_csv(offset=offset, limit=cfg.limit)
        # Cache raw page for reproducibility (smallish 10k pages).
        (base / f"epitope_search_{offset}_{offset+cfg.limit-1}.csv").write_text(text, encoding="utf-8")

        buf = io.StringIO(text)
        reader = csv.DictReader(buf)
        rows = list(reader)
        if not rows:
            break

        for i, row in enumerate(rows):
            raw_seq = (row.get("linear_sequence") or "").strip()
            seq = normalize_sequence(raw_seq)
            if not is_usable_sequence(seq, min_len=5, max_len=60):
                continue
            pid = peptide_id_for(prefix="IEDB", sequence=seq)
            peptides.append(
                Peptide(
                    peptide_id=pid,
                    name=f"IEDB_{pid}",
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
                    reference="IEDB IQ-API epitope_search",
                    provenance=[
                        {
                            "source": "iedb",
                            "endpoint": "epitope_search",
                            "structure_id": row.get("structure_id"),
                            "structure_iri": row.get("structure_iri"),
                            "raw_linear_sequence": raw_seq,
                            "page_offset": offset,
                            "row_index_in_page": i,
                        }
                    ],
                    supervision_tier="weak_metadata",
                    sequence_cluster_id="",
                    sample_weight=1.0,
                )
            )
            kept += 1
            if kept >= cfg.max_rows:
                break

        page += 1
        offset += cfg.limit
        if len(rows) < cfg.limit:
            break

    summary = {
        "source": "iedb",
        "endpoint": IEDB_API,
        "kept_peptides": kept,
        "max_rows": cfg.max_rows,
        "page_size": cfg.limit,
        "pages_fetched": page,
        "note": "This ingests epitope sequences only (no assay-derived positive/negative immunogenicity labels yet).",
    }
    return IngestOutput(peptides=peptides, target_pairs=pairs, numeric_labels=nums, summary=summary)


if __name__ == "__main__":
    out = ingest_iedb(force=False)
    print(out.summary)

