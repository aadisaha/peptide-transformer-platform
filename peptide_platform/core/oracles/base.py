from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class OracleContext:
    """JSON-safe inputs shared across oracles (no raw numpy in API payloads)."""

    sequence: str
    helm: str | None
    predictions: dict[str, dict[str, float]]
    neighbors: list[dict[str, Any]]


@dataclass
class OracleResult:
    oracle_id: str
    status: str  # "ok" | "stub" | "skipped" | "error"
    message: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "oracle_id": self.oracle_id,
            "status": self.status,
            "message": self.message,
            "data": self.data,
        }


class PeptideOracle(ABC):
    """Hook for structure / docking / retrieval / reranking extensions."""

    @property
    @abstractmethod
    def oracle_id(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def run(self, ctx: OracleContext) -> OracleResult:
        raise NotImplementedError
