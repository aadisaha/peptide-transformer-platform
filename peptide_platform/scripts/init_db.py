from __future__ import annotations

from pathlib import Path

from peptide_platform.core.db import get_engine, get_settings
from peptide_platform.core.schema import Base
from peptide_platform.core.seed_csv import load_seed_peptides_csv
from peptide_platform.core.target_pairs import pairs_from_peptide_targets


def main() -> None:
    settings = get_settings()
    engine = get_engine(echo=False)

    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)

    seed_path = settings.data_dir / "seed_peptides.csv"
    if not seed_path.exists():
        raise FileNotFoundError(f"Seed dataset not found at {seed_path}")

    peptides = load_seed_peptides_csv(seed_path)

    from sqlalchemy.orm import Session

    pairs = pairs_from_peptide_targets(peptides)

    with Session(engine) as session:
        session.add_all(peptides)
        session.add_all(pairs)
        session.commit()

    print(f"Initialized DB at {settings.db_path} with {len(peptides)} peptides, {len(pairs)} target-pair rows.")


if __name__ == "__main__":
    main()

