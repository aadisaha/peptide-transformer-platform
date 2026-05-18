from __future__ import annotations

from typing import Any, Sequence

from peptide_platform.core.oracles.base import OracleContext, PeptideOracle
from peptide_platform.core.oracles.neighbor import NeighborEvidenceOracle
from peptide_platform.core.oracles.rerank import StructureRerankOracle
from peptide_platform.core.oracles.stubs import StubDockingOracle, StubStructureOracle


class OracleRegistry:
    def __init__(self, oracles: Sequence[PeptideOracle]):
        self._oracles = tuple(oracles)

    def run_all(self, ctx: OracleContext) -> dict[str, Any]:
        return {o.oracle_id: o.run(ctx).to_dict() for o in self._oracles}


def default_oracle_registry() -> OracleRegistry:
    return OracleRegistry(
        (
            StubStructureOracle(),
            StubDockingOracle(),
            NeighborEvidenceOracle(),
            StructureRerankOracle(),
        )
    )
