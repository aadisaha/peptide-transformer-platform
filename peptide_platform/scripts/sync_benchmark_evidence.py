"""
Merge comparability + external_comparison from benchmark_evidence.py into benchmarks/state.json.

Does not change metric values or status from benchmark runs — only static evidence fields.

Usage:
  python -m peptide_platform.scripts.sync_benchmark_evidence
"""

from __future__ import annotations

import json
from pathlib import Path

from peptide_platform.benchmarks.benchmark_evidence import COMPARABILITY_REGISTRY
from peptide_platform.benchmarks.benchmark_split_meta import BENCHMARK_SPLIT_META


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def main() -> None:
    root = _repo_root()
    state_path = root / "benchmarks" / "state.json"
    data = json.loads(state_path.read_text(encoding="utf-8"))
    by_id = {b["id"]: b for b in data.get("benchmarks", [])}
    missing = [k for k in COMPARABILITY_REGISTRY if k not in by_id]
    if missing:
        raise SystemExit(f"Registry ids not in state.json: {missing}")
    for bid, meta in COMPARABILITY_REGISTRY.items():
        by_id[bid]["comparability"] = meta["comparability"]
        by_id[bid]["external_comparison"] = meta["external_comparison"]
    for bid, sm in BENCHMARK_SPLIT_META.items():
        if bid not in by_id:
            raise SystemExit(f"BENCHMARK_SPLIT_META id not in state.json: {bid}")
        by_id[bid]["split_policy"] = sm["split_policy"]
        by_id[bid]["eval_manifest"] = sm["eval_manifest"]
    data["schema_version"] = max(int(data.get("schema_version", 1)), 2)
    state_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Updated evidence fields for {len(COMPARABILITY_REGISTRY)} benchmarks in {state_path}")


if __name__ == "__main__":
    main()
