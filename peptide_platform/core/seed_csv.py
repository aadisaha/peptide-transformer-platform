"""Load curated seed peptides from CSV (shared by init_db and GtoPdb ingest)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from peptide_platform.core.schema import Peptide


def load_seed_peptides_csv(path: Path) -> list[Peptide]:
    peptides: list[Peptide] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            modifications = json.loads(row["modifications"]) if row.get("modifications") else []
            helm = row.get("helm", "").strip()
            raw_targets = (row.get("targets") or "").strip()
            if not raw_targets:
                targets = []
            elif raw_targets.startswith("["):
                targets = json.loads(raw_targets)
            else:
                targets = [t.strip() for t in raw_targets.split(";") if t.strip()]
            prov_raw = (row.get("provenance") or "").strip()
            if prov_raw.startswith("["):
                provenance = json.loads(prov_raw)
            elif prov_raw:
                provenance = [{"note": prov_raw}]
            else:
                provenance = [{"source": "seed_csv", "peptide_id": row["peptide_id"]}]
            tier = (row.get("supervision_tier") or "").strip() or "curated_manual"
            cluster = (row.get("sequence_cluster_id") or "").strip()
            try:
                sw = float(row["sample_weight"]) if row.get("sample_weight") not in (None, "") else 1.0
            except ValueError:
                sw = 1.0
            peptides.append(
                Peptide(
                    peptide_id=row["peptide_id"],
                    name=row["name"],
                    sequence=row["sequence"].strip(),
                    helm=helm,
                    modifications=modifications,
                    peptide_class=row["peptide_class"],
                    target_family=row["target_family"],
                    mechanism_class=row["mechanism_class"],
                    targets=targets,
                    serum_stability_risk=row["serum_stability_risk"],
                    cell_entry_likelihood=row["cell_entry_likelihood"],
                    immunogenicity_warning=row["immunogenicity_warning"],
                    reference=row["reference"],
                    provenance=provenance,
                    supervision_tier=tier,
                    sequence_cluster_id=cluster,
                    sample_weight=sw,
                )
            )
    return peptides


def _norm_sig(p: Peptide) -> tuple[str, str]:
    seq = (p.sequence or "").strip().upper()
    helm = (p.helm or "").strip()
    return (seq, helm)


def merge_seed_peptides(gtop_peptides: list[Peptide], seed_peptides: list[Peptide]) -> tuple[list[Peptide], int]:
    """
    Append seed rows that are not already represented by ID or (sequence, HELM) signature.
    Returns (merged_list, number_of_seed_rows_appended).
    """
    merged = list(gtop_peptides)
    ids = {p.peptide_id for p in merged}
    sigs = {_norm_sig(p) for p in merged}
    added = 0
    for sp in seed_peptides:
        if sp.peptide_id in ids:
            continue
        sig = _norm_sig(sp)
        if sig in sigs:
            continue
        merged.append(sp)
        ids.add(sp.peptide_id)
        sigs.add(sig)
        added += 1
    return merged, added
