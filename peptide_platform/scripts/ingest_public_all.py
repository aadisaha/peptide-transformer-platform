from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from sqlalchemy.orm import Session

from peptide_platform.core.db import get_engine, get_settings
from peptide_platform.core.schema import Base, Peptide, PeptideNumericLabel, PeptideTargetPair
from peptide_platform.ingest.dedup import dedup_peptides


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _parse_sources(spec: str) -> list[str]:
    parts = [p.strip().lower() for p in spec.split(",") if p.strip()]
    return parts if parts else []


def main() -> None:
    p = argparse.ArgumentParser(description="Ingest public peptide datasets into SQLite (training DB).")
    p.add_argument(
        "--sources",
        type=str,
        default="cppsite3,ibm_pgb,tdc,satpdb,iedb,apd,dbaasp",
        help="Comma-separated source ids.",
    )
    p.add_argument("--refresh", action="store_true", help="Force re-download of raw source files.")
    p.add_argument("--rebuild-db", action="store_true", help="Drop/create tables before ingest (recommended).")
    p.add_argument("--out-summary", type=str, default=None, help="Optional JSON summary path.")
    args = p.parse_args()

    sources = _parse_sources(args.sources)
    if not sources:
        raise SystemExit("No sources selected.")

    # Lazy imports so missing optional deps only affect relevant sources.
    peptides: list[Peptide] = []
    pairs: list[PeptideTargetPair] = []
    nums: list[PeptideNumericLabel] = []

    for sid in sources:
        if sid == "gtopdb":
            from peptide_platform.scripts.ingest_public_gtopdb import ingest_gtopdb_public

            out = ingest_gtopdb_public(force=args.refresh)
        elif sid == "cppsite3":
            from peptide_platform.scripts.ingest_public_cppsite3 import ingest_cppsite3

            out = ingest_cppsite3(force=args.refresh)
        elif sid == "ibm_pgb":
            from peptide_platform.scripts.ingest_public_ibm_pgb import ingest_ibm_pgb

            out = ingest_ibm_pgb(force=args.refresh)
        elif sid == "tdc":
            from peptide_platform.scripts.ingest_public_tdc import ingest_tdc

            out = ingest_tdc(force=args.refresh)
        elif sid == "satpdb":
            from peptide_platform.scripts.ingest_public_satpdb import ingest_satpdb

            out = ingest_satpdb(force=args.refresh)
        elif sid == "iedb":
            from peptide_platform.scripts.ingest_public_iedb import ingest_iedb

            out = ingest_iedb(force=args.refresh)
        elif sid == "apd":
            from peptide_platform.scripts.ingest_public_apd import ingest_apd

            out = ingest_apd(force=args.refresh)
        elif sid == "dbaasp":
            from peptide_platform.scripts.ingest_public_dbaasp import ingest_dbaasp

            out = ingest_dbaasp(force=args.refresh)
        else:
            raise SystemExit(f"Unknown source id: {sid}")

        peptides.extend(out.peptides)
        pairs.extend(out.target_pairs)
        nums.extend(out.numeric_labels)

    deduped, st = dedup_peptides(peptides)

    # Compute counts before SQLAlchemy session may expire instances.
    src_counts = Counter()
    tier_counts = Counter()
    for p0 in deduped:
        tier = (p0.supervision_tier or "").strip() or "unknown"
        tier_counts[tier] += 1
        for prov in p0.provenance or []:
            if isinstance(prov, dict) and prov.get("source"):
                src_counts[str(prov["source"])] += 1

    engine = get_engine(echo=False)
    if args.rebuild_db:
        Base.metadata.drop_all(engine)
        Base.metadata.create_all(engine)

    with Session(engine) as session:
        session.add_all(deduped)
        # Only add pairs whose peptide_id exists after dedup.
        keep_ids = {p.peptide_id for p in deduped}
        pairs2 = [pp for pp in pairs if pp.peptide_id in keep_ids]
        session.add_all(pairs2)
        nums2 = [nl for nl in nums if nl.peptide_id in keep_ids]
        session.add_all(nums2)
        session.commit()

    summary = {
        "db_path": str(get_settings().db_path),
        "sources": sources,
        "input_peptides": st.in_rows,
        "unique_peptides": st.unique_rows,
        "merged_peptides": st.merged_rows,
        "target_pairs_added": len(pairs),
        "numeric_labels_added": len(nums),
        "source_provenance_counts": dict(src_counts),
        "supervision_tier_counts": dict(tier_counts),
    }

    out_path = Path(args.out_summary).expanduser().resolve() if args.out_summary else (_repo_root() / "benchmarks" / "ingest_public_all_summary.json")
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

