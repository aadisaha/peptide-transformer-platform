from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from sqlalchemy.orm import Session

from peptide_platform.core.db import get_engine
from peptide_platform.core.schema import Base, Peptide, PeptideNumericLabel
from peptide_platform.ingest.id_utils import peptide_id_for
from peptide_platform.ingest.normalize import is_usable_sequence, normalize_sequence


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_peptides_glob() -> list[Path]:
    # User downloaded segmented dumps under benchmarks/
    root = _repo_root() / "benchmarks"
    return sorted(root.glob("peptides*.csv"))


def _default_species_activity() -> Path:
    return _repo_root() / "benchmarks" / "activity-against-target-species.csv"


def _default_hemo_cyto() -> Path:
    return _repo_root() / "hemolytic-and-cytotoxic-activities.csv"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return [{k: (v or "").strip() for k, v in row.items()} for row in r]


def _norm_key(s: str) -> str:
    s2 = re.sub(r"[^a-z0-9]+", "_", (s or "").strip().lower())
    return s2.strip("_")[:64] if s2 else "unknown"


def _parse_range_to_float(v: str) -> tuple[float | None, str]:
    """
    Returns (parsed_value, note).
    If a range 'a-b' is provided, uses geometric mean when possible.
    """
    raw = (v or "").strip()
    if not raw:
        return None, "empty"
    # normalize micro symbol
    raw = raw.replace("μ", "u").replace("µ", "u")
    m = re.match(r"^\s*([0-9]*\.?[0-9]+)\s*-\s*([0-9]*\.?[0-9]+)\s*$", raw)
    if m:
        a = float(m.group(1))
        b = float(m.group(2))
        if a > 0 and b > 0:
            import math

            return math.sqrt(a * b), "range_geom_mean"
        return (a + b) / 2.0, "range_mean"
    try:
        return float(raw), "scalar"
    except ValueError:
        return None, "non_numeric"


def ingest_dbaasp_manual(
    *,
    peptides_files: list[Path],
    hemo_cyto_csv: Path | None,
    activity_species_csv: Path | None,
    rebuild_db: bool,
    limit: int | None,
) -> dict[str, int]:
    engine = get_engine(echo=False)
    if rebuild_db:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    # Load peptide registry (ID -> sequence/name/metadata)
    pep_rows: list[dict[str, str]] = []
    for p in peptides_files:
        rows = _read_csv(p)
        pep_rows.extend(rows)
        if limit is not None and len(pep_rows) >= limit:
            pep_rows = pep_rows[:limit]
            break

    id_to_seq: dict[str, str] = {}
    id_to_name: dict[str, str] = {}
    for row in pep_rows:
        rid = (row.get("ID") or row.get("Id") or row.get("id") or "").strip()
        seq = normalize_sequence(row.get("SEQUENCE") or row.get("Peptide Sequence") or "")
        if not rid or not seq:
            continue
        if not is_usable_sequence(seq, min_len=3, max_len=120):
            continue
        id_to_seq[rid] = seq
        nm = (row.get("NAME") or row.get("Name") or "").strip()
        id_to_name[rid] = nm

    peptides_by_id: dict[str, Peptide] = {}
    for rid, seq in id_to_seq.items():
        pid = peptide_id_for(prefix="DBAASP", sequence=seq)
        if pid in peptides_by_id:
            # Multiple DBAASP IDs can share a sequence; keep the first row and append provenance.
            prov = peptides_by_id[pid].provenance or []
            prov.append({"source": "dbaasp", "dbaasp_id": rid, "files": [p.name for p in peptides_files]})
            peptides_by_id[pid].provenance = prov
            continue
        peptides_by_id[pid] = Peptide(
            peptide_id=pid,
            name=(id_to_name.get(rid) or f"DBAASP_{rid}")[:256],
            sequence=seq,
            helm="",
            modifications=[],
            peptide_class="amp",
            target_family="unknown",
            mechanism_class="unknown",
            targets=[],
            serum_stability_risk="unknown",
            cell_entry_likelihood="unknown",
            immunogenicity_warning="unknown",
            reference="DBAASP manual export",
            provenance=[{"source": "dbaasp", "dbaasp_id": rid, "files": [p.name for p in peptides_files]}],
            supervision_tier="database_annotation",
            sequence_cluster_id="",
            sample_weight=1.0,
        )

    labels: list[PeptideNumericLabel] = []

    # Hemolytic / cytotoxic activities -> numeric labels (value = concentration at stated effect)
    if hemo_cyto_csv and hemo_cyto_csv.exists():
        rows = _read_csv(hemo_cyto_csv)
        for i, r in enumerate(rows[:limit] if limit is not None else rows):
            rid = (r.get("Peptide ID") or r.get("ID") or "").strip()
            if rid not in id_to_seq:
                continue
            seq = id_to_seq[rid]
            pid = peptide_id_for(prefix="DBAASP", sequence=seq)
            measure = (r.get("Activity Measure for Lysis") or "").strip()
            conc = (r.get("Peptide Concentration") or "").strip()
            unit = (r.get("Unit") or "").strip().replace("μ", "u").replace("µ", "u")
            v, note = _parse_range_to_float(conc)
            if v is None:
                continue
            label_name = f"dbaasp_{_norm_key(measure)}_conc"
            labels.append(
                PeptideNumericLabel(
                    peptide_id=pid,
                    label_name=label_name,
                    value=float(v),
                    unit=unit or "uM",
                    source="dbaasp",
                    provenance=[
                        {
                            "source": "dbaasp",
                            "table": "hemolytic-and-cytotoxic-activities.csv",
                            "row_index": i,
                            "dbaasp_id": rid,
                            "target_cell": r.get("Target Cell", ""),
                            "measure": measure,
                            "raw_concentration": conc,
                            "parse_note": note,
                            "reference": r.get("Reference", ""),
                        }
                    ],
                    supervision_tier="database_annotation",
                )
            )

    # Activity vs target species -> numeric labels (value = activity in provided unit; MIC/MBC etc)
    if activity_species_csv and activity_species_csv.exists():
        rows = _read_csv(activity_species_csv)
        for i, r in enumerate(rows[:limit] if limit is not None else rows):
            rid = (r.get("Peptide ID") or "").strip()
            if rid not in id_to_seq:
                continue
            seq = id_to_seq[rid]
            pid = peptide_id_for(prefix="DBAASP", sequence=seq)
            species = (r.get("Target Species") or "").strip()
            measure = (r.get("Activity Measure") or "").strip()
            activity = (r.get("Activity") or "").strip()
            unit = (r.get("Unit") or "").strip().replace("μ", "u").replace("µ", "u")
            v, note = _parse_range_to_float(activity)
            if v is None:
                continue
            label_name = f"dbaasp_{_norm_key(measure)}_{_norm_key(species)}"
            labels.append(
                PeptideNumericLabel(
                    peptide_id=pid,
                    label_name=label_name,
                    value=float(v),
                    unit=unit or "",
                    source="dbaasp",
                    provenance=[
                        {
                            "source": "dbaasp",
                            "table": "activity-against-target-species.csv",
                            "row_index": i,
                            "dbaasp_id": rid,
                            "species": species,
                            "measure": measure,
                            "raw_activity": activity,
                            "parse_note": note,
                            "reference": r.get("Reference", ""),
                            "note": r.get("Note", ""),
                        }
                    ],
                    supervision_tier="database_annotation",
                )
            )

    with Session(engine) as session:
        # Avoid UNIQUE violations by skipping peptides already present.
        peptides = [p for p in peptides_by_id.values() if session.get(Peptide, p.peptide_id) is None]
        session.add_all(peptides)
        session.add_all(labels)
        session.commit()

    return {
        "peptides": len(peptides_by_id),
        "numeric_labels": len(labels),
        "source_files": len(peptides_files),
        "has_hemo_cyto": int(bool(hemo_cyto_csv and hemo_cyto_csv.exists())),
        "has_activity_species": int(bool(activity_species_csv and activity_species_csv.exists())),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Manual ingest of DBAASP exports into peptides.sqlite")
    p.add_argument(
        "--peptides-csv",
        action="append",
        default=[],
        help="Path(s) to DBAASP peptides*.csv segments. If omitted, uses benchmarks/peptides*.csv.",
    )
    p.add_argument("--hemo-cyto-csv", type=str, default=str(_default_hemo_cyto()))
    p.add_argument("--activity-species-csv", type=str, default=str(_default_species_activity()))
    p.add_argument("--rebuild-db", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    peptides_files = [Path(x).expanduser().resolve() for x in args.peptides_csv] if args.peptides_csv else _default_peptides_glob()
    peptides_files = [p for p in peptides_files if p.exists()]
    if not peptides_files:
        raise SystemExit("No DBAASP peptides*.csv files found. Provide --peptides-csv paths or place under benchmarks/ as peptides*.csv")

    out = ingest_dbaasp_manual(
        peptides_files=peptides_files,
        hemo_cyto_csv=Path(args.hemo_cyto_csv).expanduser().resolve() if args.hemo_cyto_csv else None,
        activity_species_csv=Path(args.activity_species_csv).expanduser().resolve() if args.activity_species_csv else None,
        rebuild_db=bool(args.rebuild_db),
        limit=int(args.limit) if args.limit is not None else None,
    )
    print(out)


if __name__ == "__main__":
    main()

