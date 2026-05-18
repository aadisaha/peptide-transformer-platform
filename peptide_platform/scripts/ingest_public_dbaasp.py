from __future__ import annotations

from pathlib import Path

import httpx

from peptide_platform.ingest.types import IngestOutput


def ingest_dbaasp(*, force: bool = False) -> IngestOutput:
    """
    DBAASP ingestion is currently blocked for direct HTTP bulk ingest.

    The public website documents an API, but in this environment the API endpoints return
    HTTP 200 with empty bodies (content-length: 0), which prevents programmatic export.

    This stub keeps the pipeline pluggable: if you later provide a working bulk endpoint
    or local export files, replace this implementation without changing ingest_public_all.
    """
    # Probe a trivial request to detect environment behavior.
    probe = "https://dbaasp.org/api/v1/?query=search&format=fasta"
    try:
        r = httpx.get(probe, timeout=30.0, follow_redirects=True, headers={"User-Agent": "curl/8"})
        ok = (r.status_code == 200 and len(r.content) > 0)
    except Exception:
        ok = False
    if ok:
        return IngestOutput(
            peptides=[],
            target_pairs=[],
            numeric_labels=[],
            summary={"source": "dbaasp", "status": "unexpectedly_available", "probe": probe},
        )
    # Non-fatal: keep pipeline running, but record that this source contributed 0 rows.
    return IngestOutput(
        peptides=[],
        target_pairs=[],
        numeric_labels=[],
        summary={
            "source": "dbaasp",
            "status": "blocked",
            "probe": probe,
            "reason": "API returned HTTP 200 with empty body in this environment; provide local exports to ingest.",
        },
    )


if __name__ == "__main__":
    ingest_dbaasp(force=False)

