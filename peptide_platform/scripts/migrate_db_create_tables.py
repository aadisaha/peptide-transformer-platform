from __future__ import annotations

"""
Create any missing tables in the SQLite DB without dropping existing data.

Usage:
  python -m peptide_platform.scripts.migrate_db_create_tables

This is useful after schema additions (e.g. targets / peptide_target_measurements).
"""

from peptide_platform.core.db import get_engine
from peptide_platform.core.schema import Base


def main() -> None:
    engine = get_engine(echo=False)
    Base.metadata.create_all(engine)
    print("OK: ensured all tables exist.")


if __name__ == "__main__":
    main()

