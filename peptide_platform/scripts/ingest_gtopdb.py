from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import httpx
from sqlalchemy.orm import Session

from peptide_platform.core.db import get_engine, get_settings
from peptide_platform.core.schema import Base, Peptide
from peptide_platform.core.seed_csv import load_seed_peptides_csv, merge_seed_peptides
from peptide_platform.core.target_pairs import pairs_from_peptide_targets


GTOP_BASE = "https://www.guidetopharmacology.org/DATA"


@dataclass(frozen=True)
class GtoPFiles:
    peptides_csv: Path
    interactions_csv: Path


def _data_dir() -> Path:
    return get_settings().data_dir / "gtopdb"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, timeout=120) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)


def ensure_gtop_files() -> GtoPFiles:
    base = _data_dir()
    peptides_csv = base / "peptides.csv"
    interactions_csv = base / "interactions.csv"

    if not peptides_csv.exists():
        _download(f"{GTOP_BASE}/peptides.csv", peptides_csv)
    if not interactions_csv.exists():
        _download(f"{GTOP_BASE}/interactions.csv", interactions_csv)

    return GtoPFiles(peptides_csv=peptides_csv, interactions_csv=interactions_csv)


def _iter_csv_rows(path: Path) -> Iterable[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        # Skip comment/version line(s) starting with '#'
        # Note: some files quote the comment line, e.g. "# GtoPdb Version..."
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                return
            stripped = line.lstrip()
            if stripped.startswith("#") or stripped.startswith('"#'):
                continue
            f.seek(pos)
            break

        reader = csv.DictReader(f)
        for row in reader:
            yield {k: (v or "") for k, v in row.items()}


def load_ligand_targets(interactions_csv: Path) -> dict[str, set[str]]:
    """
    Map ligand_id -> set(target_gene_symbol) from GtoPdb interactions.
    We filter to human targets when possible.
    """
    ligand_to_targets: dict[str, set[str]] = defaultdict(set)
    for row in _iter_csv_rows(interactions_csv):
        ligand_id = row.get("Ligand ID", "").strip()
        ligand_type = row.get("Ligand Type", "").strip()
        target_species = row.get("Target Species", "").strip()
        gene = row.get("Target Gene Symbol", "").strip()

        if not ligand_id or not gene:
            continue
        # Many interaction rows have blank Ligand Type; do not filter it out here.
        # We'll filter to peptide ligands using peptides.csv instead.
        if target_species and target_species.lower() not in {"human", "homo sapiens"}:
            continue

        ligand_to_targets[ligand_id].add(gene)
    return ligand_to_targets


def _interaction_to_mechanism(row: dict[str, str]) -> str | None:
    """
    Map a GtoPdb interaction Type/Action to our coarse mechanism_class ontology.
    Only human-target rows should be passed in (caller filters Target Species).
    """
    typ = (row.get("Type") or "").strip().lower()
    action = (row.get("Action") or "").strip().lower()
    if "inverse" in typ and "agonist" in typ:
        return "antagonist_like"
    if "inverse agonist" in action or ("inverse" in action and "agonist" in action):
        return "antagonist_like"
    if "antagonist" in typ:
        return "antagonist_like"
    if "agonist" in typ:
        return "agonist_like"
    if typ == "inhibitor":
        return "antagonist_like"
    if "blocker" in typ or "blocker" in action:
        return "antagonist_like"
    if "agonist" in action and "inverse" not in action and "antagonist" not in action:
        return "agonist_like"
    if "antagonist" in action:
        return "antagonist_like"
    return None


def infer_ligand_mechanisms(interactions_csv: Path) -> dict[str, str]:
    """
    Ligand ID -> coarse mechanism_class from human interaction rows with mappable Type/Action.
    Majority vote when a ligand has multiple interaction types.
    """
    votes: dict[str, list[str]] = defaultdict(list)
    for row in _iter_csv_rows(interactions_csv):
        ligand_id = row.get("Ligand ID", "").strip()
        if not ligand_id:
            continue
        target_species = row.get("Target Species", "").strip()
        if target_species and target_species.lower() not in {"human", "homo sapiens"}:
            continue
        m = _interaction_to_mechanism(row)
        if m:
            votes[ligand_id].append(m)
    out: dict[str, str] = {}
    for lid, vs in votes.items():
        if not vs:
            continue
        best, _ = Counter(vs).most_common(1)[0]
        out[lid] = best
    return out


def load_peptides(
    peptides_csv: Path,
    ligand_to_targets: dict[str, set[str]],
    ligand_mechanism: dict[str, str],
) -> list[Peptide]:
    """
    Build Peptide rows from GtoPdb peptides.csv.
    """
    out: list[Peptide] = []
    for row in _iter_csv_rows(peptides_csv):
        ligand_id = row.get("Ligand id", "").strip()
        name = row.get("Name", "").strip() or f"GtoP_ligand_{ligand_id}"
        seq = row.get("Single letter amino acid sequence", "").strip().upper()
        helm = row.get("HELM", "").strip()

        # Skip entries with no sequence and no HELM.
        if not seq and not helm:
            continue

        targets = sorted(ligand_to_targets.get(ligand_id, set()))

        # Our schema currently requires a sequence string; use a placeholder if only HELM is present.
        # (The embedding path can handle HELM-only, but DB schema keeps sequence non-null for now.)
        seq_for_db = seq or "X"

        out.append(
            Peptide(
                peptide_id=f"GtoP_{ligand_id}",
                name=name,
                sequence=seq_for_db,
                helm=helm,
                modifications=[],
                targets=targets,
                peptide_class="other",
                target_family="unknown",
                mechanism_class=ligand_mechanism.get(ligand_id, "unknown"),
                serum_stability_risk="unknown",
                cell_entry_likelihood="unknown",
                immunogenicity_warning="unknown",
                reference=f"GtoPdb peptides.csv ligand_id={ligand_id}",
                provenance=[
                    {
                        "source": "gtopdb",
                        "ligand_id": ligand_id,
                        "tables": ["peptides.csv", "interactions.csv"],
                    }
                ],
                supervision_tier="database_annotation",
                sequence_cluster_id="",
                sample_weight=1.0,
            )
        )
    return out


def main() -> None:
    files = ensure_gtop_files()
    ligand_to_targets = load_ligand_targets(files.interactions_csv)
    ligand_mechanism = infer_ligand_mechanisms(files.interactions_csv)
    peptides = load_peptides(files.peptides_csv, ligand_to_targets, ligand_mechanism)

    seed_path = get_settings().data_dir / "seed_peptides.csv"
    seed_merged = 0
    if seed_path.exists():
        seed_rows = load_seed_peptides_csv(seed_path)
        peptides, seed_merged = merge_seed_peptides(peptides, seed_rows)

    # Precompute summary before SQLAlchemy session detaches instances.
    unique_targets = {t for p in peptides for t in (p.targets or [])}
    mech_counts = Counter(p.mechanism_class for p in peptides)

    engine = get_engine(echo=False)
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    target_pairs = pairs_from_peptide_targets(peptides)

    with Session(engine) as session:
        session.add_all(peptides)
        session.add_all(target_pairs)
        session.commit()

    # Write a small summary for debugging.
    summary = {
        "peptides_loaded": len(peptides),
        "peptide_target_pairs": len(target_pairs),
        "seed_peptides_merged": seed_merged,
        "unique_targets": len(unique_targets),
        "mechanism_class_counts": dict(mech_counts),
        "files": {"peptides_csv": str(files.peptides_csv), "interactions_csv": str(files.interactions_csv)},
    }
    out_path = _data_dir() / "ingest_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

