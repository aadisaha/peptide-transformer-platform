from __future__ import annotations

from pathlib import Path

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from peptide_platform.core.db import get_engine
from peptide_platform.core.encoder import combined_vector_dim
from peptide_platform.core.embedding import EMBEDDING_VERSION, embed_peptide
from peptide_platform.core.heads import train_multitask_heads
from peptide_platform.core.schema import Peptide


def main() -> None:
    dim = 256
    engine = get_engine(echo=False)

    with Session(engine) as session:
        n = session.scalar(select(func.count()).select_from(Peptide)) or 0
        if n <= 0:
            raise RuntimeError("No peptides found in DB. Run `python -m peptide_platform.scripts.init_db` first.")

        print(f"Loaded {n} peptides from DB. Building embeddings...")
        X_list: list[np.ndarray] = []
        y_class: list[str] = []
        y_target: list[str] = []
        y_mech: list[str] = []
        y_stab: list[str] = []
        y_entry: list[str] = []
        y_imm: list[str] = []
        y_targets: list[list[str]] = []

        stmt = select(Peptide).execution_options(stream_results=True)
        it = session.scalars(stmt).yield_per(2000)
        for i, p in enumerate(it, start=1):
            X_list.append(embed_peptide(p.sequence, dim=dim, helm=p.helm or None).combined)
            y_class.append(p.peptide_class)
            y_target.append(p.target_family)
            y_mech.append(p.mechanism_class)
            y_stab.append(p.serum_stability_risk)
            y_entry.append(p.cell_entry_likelihood)
            y_imm.append(p.immunogenicity_warning)
            y_targets.append(list(p.targets or []))
            if i % 10000 == 0 or i == n:
                print(f"  embedded {i}/{n}")

    X = np.stack(X_list, axis=0)
    print(f"Embedding version: {EMBEDDING_VERSION}  combined_dim={combined_vector_dim(hash_dim=dim)}  n={n}")
    bundle = train_multitask_heads(
        X=X,
        peptide_class=y_class,
        target_family=y_target,
        mechanism_class=y_mech,
        serum_stability_risk=y_stab,
        cell_entry_likelihood=y_entry,
        immunogenicity_warning=y_imm,
        targets=y_targets,
        dim=dim,
    )

    out_path = Path(__file__).resolve().parents[1] / "models" / "heads.pkl"
    bundle.save(out_path)
    print(f"Saved heads to {out_path} (trained on {n} peptides).")


if __name__ == "__main__":
    main()

