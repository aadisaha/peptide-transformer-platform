from __future__ import annotations

from peptide_platform.core.oracles.base import OracleContext, OracleResult, PeptideOracle


class NeighborEvidenceOracle(PeptideOracle):
    """Aggregates kNN retrieval outputs already computed for the request."""

    @property
    def oracle_id(self) -> str:
        return "neighbor_evidence"

    def run(self, ctx: OracleContext) -> OracleResult:
        nbrs = ctx.neighbors
        if not nbrs:
            return OracleResult(
                self.oracle_id,
                "ok",
                "No neighbors returned after filtering.",
                {"neighbor_count": 0},
            )
        sims = [float(n.get("similarity", 0.0)) for n in nbrs]
        top_classes = [str(n.get("peptide_class", "")) for n in nbrs[:8]]
        top_targets = []
        for n in nbrs[:5]:
            tg = n.get("targets")
            if isinstance(tg, list) and tg:
                top_targets.append(tg[:6])
            else:
                top_targets.append([])
        return OracleResult(
            self.oracle_id,
            "ok",
            "Summary of retrieved neighbor evidence.",
            {
                "neighbor_count": len(nbrs),
                "max_similarity": max(sims),
                "min_similarity": min(sims),
                "mean_similarity": sum(sims) / len(sims),
                "top_neighbor_peptide_classes": top_classes,
                "top_neighbor_targets_prefix": top_targets,
            },
        )
