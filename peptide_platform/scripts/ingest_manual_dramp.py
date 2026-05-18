from __future__ import annotations

import argparse
import re
from pathlib import Path

from sqlalchemy.orm import Session

from peptide_platform.core.db import get_engine
from peptide_platform.core.schema import Base, Peptide, PeptideNumericLabel
from peptide_platform.ingest.id_utils import peptide_id_for
from peptide_platform.ingest.normalize import is_usable_sequence, normalize_sequence


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _parse_target_organism_for_mic(text: str) -> list[tuple[str, float, str]]:
    """
    Extract (species, mic_uM, raw_unit) from DRAMP Target_Organism text.
    Looks for patterns like: "Escherichia coli 25922 (MIC=8μmol/L)"
    """
    t = (text or "").replace("μ", "u").replace("µ", "u")
    out: list[tuple[str, float, str]] = []
    # split by ## separators if present
    for part in t.split("##"):
        # capture '...: Species ... (MIC=number unit)'
        m = re.finditer(r"([A-Za-z][A-Za-z0-9 ._-]+?)\s*\\(MIC=([0-9]*\\.?[0-9]+)\\s*([a-zA-Z/]+)\\)", part)
        for mm in m:
            species = mm.group(1).strip()
            val = float(mm.group(2))
            unit = mm.group(3)
            # μmol/L is uM
            mic_uM = val
            out.append((species, mic_uM, unit))
    return out


def ingest_dramp_expanded(*, xlsx_path: Path, rebuild_db: bool, limit: int | None) -> dict[str, int]:
    try:
        import pandas as pd
    except Exception as e:  # pragma: no cover
        raise RuntimeError(f"DRAMP ingest requires pandas ({e})") from e

    engine = get_engine(echo=False)
    if rebuild_db:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    df = pd.read_excel(str(xlsx_path), sheet_name=0)
    if limit is not None:
        df = df.head(int(limit))

    peptides_by_id: dict[str, Peptide] = {}
    labels: list[PeptideNumericLabel] = []

    for i, row in df.iterrows():
        dramp_id = str(row.get("DRAMP_ID", "")).strip()
        seq = normalize_sequence(str(row.get("Sequence", "") or ""))
        if not dramp_id or not seq or not is_usable_sequence(seq, min_len=3, max_len=120):
            continue
        pid = peptide_id_for(prefix="DRAMP", sequence=seq)
        activity = str(row.get("Activity", "") or "").strip()
        binding = str(row.get("Binding_Traget", "") or "").strip()
        mech = "membrane_disruptive" if "membrane" in binding.lower() else "unknown"

        if pid in peptides_by_id:
            prov = peptides_by_id[pid].provenance or []
            prov.append(
                {
                    "source": "dramp",
                    "dramp_id": dramp_id,
                    "activity": activity,
                    "binding_target": binding,
                    "doi": str(row.get("doi", "") or "").strip(),
                }
            )
            peptides_by_id[pid].provenance = prov
        else:
            peptides_by_id[pid] = Peptide(
                peptide_id=pid,
                name=(str(row.get("Name", "") or "") or dramp_id)[:256],
                sequence=seq,
                helm="",
                modifications=[],
                peptide_class="amp" if "anti" in activity.lower() or "antimicrobial" in activity.lower() else "other",
                target_family="unknown",
                mechanism_class=mech,
                targets=[],
                serum_stability_risk="unknown",
                cell_entry_likelihood="unknown",
                immunogenicity_warning="unknown",
                reference=f"DRAMP expanded export ({dramp_id})",
                provenance=[
                    {
                        "source": "dramp",
                        "dramp_id": dramp_id,
                        "activity": activity,
                        "binding_target": binding,
                        "doi": str(row.get("doi", "") or "").strip(),
                    }
                ],
                supervision_tier="database_annotation",
                sequence_cluster_id="",
                sample_weight=1.0,
            )

        # Parse MIC values embedded in Target_Organism text (uM units).
        toks = _parse_target_organism_for_mic(str(row.get("Target_Organism", "") or ""))
        for species, mic_uM, unit in toks:
            label_name = "dramp_mic_" + re.sub(r"[^a-z0-9]+", "_", species.lower()).strip("_")[:48]
            labels.append(
                PeptideNumericLabel(
                    peptide_id=pid,
                    label_name=label_name,
                    value=float(mic_uM),
                    unit="uM",
                    source="dramp",
                    provenance=[
                        {
                            "source": "dramp",
                            "dramp_id": dramp_id,
                            "species": species,
                            "raw_unit": unit,
                            "mic_uM": mic_uM,
                        }
                    ],
                    supervision_tier="database_annotation",
                )
            )

    with Session(engine) as session:
        peptides = [p for p in peptides_by_id.values() if session.get(Peptide, p.peptide_id) is None]
        session.add_all(peptides)
        session.add_all(labels)
        session.commit()

    return {"peptides": len(peptides_by_id), "numeric_labels": len(labels)}


def main() -> None:
    p = argparse.ArgumentParser(description="Manual ingest DRAMP expanded_amps.xlsx into peptides.sqlite")
    p.add_argument("--xlsx", type=str, default=str(_repo_root() / "expanded_amps.xlsx"))
    p.add_argument("--rebuild-db", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    path = Path(args.xlsx).expanduser().resolve()
    if not path.exists():
        raise SystemExit(f"Missing DRAMP file: {path}")
    out = ingest_dramp_expanded(xlsx_path=path, rebuild_db=bool(args.rebuild_db), limit=args.limit)
    print(out)


if __name__ == "__main__":
    main()

