"""Pluggable peptide oracles (structure, docking, retrieval, rerank hooks)."""

from __future__ import annotations

from peptide_platform.core.oracles.base import OracleContext, OracleResult, PeptideOracle
from peptide_platform.core.oracles.neighbor import NeighborEvidenceOracle
from peptide_platform.core.oracles.rerank import StructureRerankOracle
from peptide_platform.core.oracles.registry import OracleRegistry, default_oracle_registry
from peptide_platform.core.oracles.stubs import StubDockingOracle, StubStructureOracle

__all__ = [
    "OracleContext",
    "OracleRegistry",
    "OracleResult",
    "PeptideOracle",
    "NeighborEvidenceOracle",
    "StubDockingOracle",
    "StubStructureOracle",
    "StructureRerankOracle",
    "default_oracle_registry",
]
