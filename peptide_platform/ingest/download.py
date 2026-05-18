from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import httpx


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


@dataclass(frozen=True)
class DownloadResult:
    path: Path
    url: str
    sha256: str
    fetched_at_unix: int
    from_cache: bool


def download_to_path(
    *,
    url: str,
    dest: Path,
    force: bool = False,
    timeout_s: float = 120.0,
    verify_tls: bool = True,
) -> DownloadResult:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not force:
        raw = dest.read_bytes()
        return DownloadResult(
            path=dest,
            url=url,
            sha256=_sha256_bytes(raw),
            fetched_at_unix=int(dest.stat().st_mtime),
            from_cache=True,
        )

    with httpx.stream(
        "GET",
        url,
        timeout=timeout_s,
        follow_redirects=True,
        verify=verify_tls,
        headers={"User-Agent": "peptide_platform/ingest"},
    ) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)

    raw = dest.read_bytes()
    return DownloadResult(
        path=dest,
        url=url,
        sha256=_sha256_bytes(raw),
        fetched_at_unix=int(time.time()),
        from_cache=False,
    )

