from __future__ import annotations

import argparse
import csv
from pathlib import Path

from sqlalchemy.orm import Session

from peptide_platform.core.db import get_engine
from peptide_platform.core.schema import (
    DEFAULT_SUPERVISION_TIER,
    Base,
    Peptide,
    PeptideTargetMeasurement,
    Target,
)
from peptide_platform.ingest.id_utils import peptide_id_for
from peptide_platform.ingest.normalize import is_usable_sequence, normalize_sequence


def _default_in_path() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "manual_ingest" / "chembl_pairs.csv"


def _read_rows(path: Path) -> list[dict[str, str]]:
    # Default to CSV (ChEMBL exports are typically CSV); allow TSV if user provides it.
    delim = "\t" if path.suffix.lower() in {".tsv", ".tab"} else ","
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f, delimiter=delim)
        return [{k: (v or "").strip() for k, v in row.items()} for row in r]


def _target_id(*, uniprot_id: str, gene_symbol: str, chembl_target_id: str) -> str:
    up = (uniprot_id or "").strip().upper().replace(" ", "")
    gs = (gene_symbol or "").strip().upper().replace(" ", "")
    ct = (chembl_target_id or "").strip().upper().replace(" ", "")
    if up:
        return f"UP_{up}"[:32]
    if ct:
        return f"CHT_{ct}"[:32]
    if gs:
        return f"GS_{gs}"[:32]
    return "UNKNOWN"


def _mk_peptide(pid: str, seq: str, *, source: str, prov: dict) -> Peptide:
    return Peptide(
        peptide_id=pid,
        name=f"{source}_{pid}",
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
        reference=f"{source} manual import",
        provenance=[prov],
        supervision_tier=DEFAULT_SUPERVISION_TIER,
        sequence_cluster_id="",
        sample_weight=1.0,
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description="Manual ingest: ChEMBL-derived peptide–target activity/affinity pairs (regression) into SQLite."
    )
    p.add_argument("--in", dest="in_path", type=str, default=str(_default_in_path()), help="CSV/TSV path.")
    p.add_argument("--rebuild-db", action="store_true", help="Drop and recreate all tables before ingest.")
    p.add_argument("--limit", type=int, default=None, help="Optional row limit for quick tests.")
    args = p.parse_args()

    in_path = Path(args.in_path).expanduser().resolve()
    if not in_path.exists():
        raise SystemExit(
            f"Missing input file: {in_path}\n\n"
            "Expected columns (minimum): sequence, value, measurement_type.\n"
            "Recommended: target_uniprot, target_symbol, chembl_target_id, unit, relation, assay_id.\n"
        )

    engine = get_engine(echo=False)
    if args.rebuild_db:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    rows = _read_rows(in_path)
    if args.limit is not None:
        rows = rows[: int(args.limit)]

    n_rows = 0
    n_kept = 0
    n_bad = 0

    pep_cache: set[str] = set()
    tgt_cache: set[str] = set()

    with Session(engine) as session:
        for i, row in enumerate(rows):
            n_rows += 1
            seq = normalize_sequence(row.get("sequence", ""))
            if not is_usable_sequence(seq, min_len=3, max_len=120):
                n_bad += 1
                continue

            mtype = (row.get("measurement_type") or row.get("standard_type") or row.get("type") or "").strip().upper()
            if not mtype:
                n_bad += 1
                continue

            raw_val = (row.get("value") or row.get("standard_value") or "").strip()
            try:
                val = float(raw_val)
            except ValueError:
                n_bad += 1
                continue
            if not (val > 0):
                n_bad += 1
                continue

            unit = (row.get("unit") or row.get("standard_units") or "nM").strip()
            rel = (row.get("relation") or row.get("standard_relation") or "=").strip()
            assay_id = (row.get("assay_id") or row.get("chembl_assay_id") or "").strip()

            up = (row.get("target_uniprot") or row.get("uniprot_id") or "").strip()
            gs = (row.get("target_symbol") or row.get("gene_symbol") or "").strip()
            ct = (row.get("chembl_target_id") or row.get("target_chembl_id") or "").strip()
            t_id = _target_id(uniprot_id=up, gene_symbol=gs, chembl_target_id=ct)
            if t_id == "UNKNOWN":
                n_bad += 1
                continue

            pid = peptide_id_for(prefix="CHMBL", sequence=seq)
            if pid not in pep_cache and session.get(Peptide, pid) is None:
                session.add(
                    _mk_peptide(
                        pid,
                        seq,
                        source="chembl",
                        prov={"source": "chembl", "row_index": i, "input_path": str(in_path)},
                    )
                )
                pep_cache.add(pid)
            else:
                pep_cache.add(pid)

            if t_id not in tgt_cache and session.get(Target, t_id) is None:
                session.add(
                    Target(
                        target_id=t_id,
                        gene_symbol=gs[:64] if gs else "",
                        uniprot_id=up[:32] if up else "",
                        organism=(row.get("organism") or "human").strip()[:64],
                        name=(row.get("target_name") or row.get("pref_name") or "").strip()[:256],
                        provenance=[{"source": "chembl", "row_index": i, "input_path": str(in_path), "chembl_target_id": ct}],
                    )
                )
                tgt_cache.add(t_id)
            else:
                tgt_cache.add(t_id)

            session.add(
                PeptideTargetMeasurement(
                    peptide_id=pid,
                    target_id=t_id,
                    measurement_type=mtype[:16],
                    value=float(val),
                    unit=unit[:16],
                    relation=rel[:8],
                    assay_id=assay_id[:64],
                    source="chembl",
                    evidence=(row.get("evidence") or row.get("assay_description") or "").strip(),
                    provenance=[
                        {
                            "source": "chembl",
                            "row_index": i,
                            "input_path": str(in_path),
                            "raw": row,
                        }
                    ],
                    supervision_tier="database_annotation",
                )
            )
            n_kept += 1

        session.commit()

    print(
        f"chembl manual ingest complete: rows={n_rows} kept={n_kept} bad={n_bad} "
        f"peptides={len(pep_cache)} targets={len(tgt_cache)}"
    )


if __name__ == "__main__":
    main()

