from __future__ import annotations

from peptide_platform.core.oracles.base import OracleContext, OracleResult, PeptideOracle


class StubStructureOracle(PeptideOracle):
    """Placeholder until PepPCBench-style structure prediction is integrated."""

    @property
    def oracle_id(self) -> str:
        return "structure"

    def run(self, ctx: OracleContext) -> OracleResult:
        return OracleResult(
            self.oracle_id,
            "stub",
            "No structure prediction pipeline wired yet (v3+).",
            {"sequence_len": len((ctx.sequence or "").strip()), "helm_provided": bool((ctx.helm or "").strip())},
        )


class StubDockingOracle(PeptideOracle):
    """Placeholder for receptor docking / pose scoring."""

    @property
    def oracle_id(self) -> str:
        return "docking"

    def run(self, ctx: OracleContext) -> OracleResult:
        return OracleResult(
            self.oracle_id,
            "stub",
            "No docking oracle wired yet.",
            {},
        )
