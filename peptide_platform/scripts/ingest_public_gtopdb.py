from __future__ import annotations

import hashlib
from pathlib import Path

from peptide_platform.core.schema import Peptide, PeptideTargetPair
from peptide_platform.core.target_pairs import pairs_from_peptide_targets
from peptide_platform.ingest.id_utils import peptide_id_for
from peptide_platform.ingest.types import IngestOutput
from peptide_platform.scripts.ingest_gtopdb import ensure_gtop_files, infer_ligand_mechanisms, load_ligand_targets, load_peptides


def ingest_gtopdb_public(*, force: bool = False) -> IngestOutput:
    """
    Use existing GtoPdb downloader/parser but return rows for merge-based ingest (no DB rebuild here).
    """
    files = ensure_gtop_files()
    ligand_to_targets = load_ligand_targets(files.interactions_csv)
    ligand_mechanism = infer_ligand_mechanisms(files.interactions_csv)
    peptides = load_peptides(files.peptides_csv, ligand_to_targets, ligand_mechanism)

    # Make peptide_id deterministic on (sequence, helm) so merges work across runs.
    out: list[Peptide] = []
    for p in peptides:
        seq = (p.sequence or "").strip().upper()
        helm = (p.helm or "").strip()
        # Preserve original ligand id in provenance.
        lid = None
        if p.provenance and isinstance(p.provenance, list) and p.provenance and isinstance(p.provenance[0], dict):
            lid = p.provenance[0].get("ligand_id")
        pid = peptide_id_for(prefix="GTOP", sequence=seq, helm=helm)
        p.peptide_id = pid
        if lid:
            p.name = f"GtoPdb_{lid}"
        out.append(p)

    pairs = pairs_from_peptide_targets(out)
    summary = {
        "source": "gtopdb",
        "peptides": len(out),
        "target_pairs": len(pairs),
        "note": "Targets are gene symbols from human interactions; mechanism_class inferred from Type/Action majority vote.",
    }
    return IngestOutput(peptides=out, target_pairs=pairs, numeric_labels=[], summary=summary)


if __name__ == "__main__":
    print(ingest_gtopdb_public().summary)

