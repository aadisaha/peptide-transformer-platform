from __future__ import annotations

from typing import Any

from peptide_platform.core.oracles.base import OracleContext, OracleResult, PeptideOracle


class StructureRerankOracle(PeptideOracle):
    """
    Hook for PepPCBench-style structure reranking and teacher–student distillation.

    When a structure oracle exists, it should populate `data["structure_candidates"]` with ranked
    poses; this oracle would fuse embedding scores with geometric metrics. Until then we expose a
    stable contract for clients and distillation trainers.
    """

    @property
    def oracle_id(self) -> str:
        return "structure_rerank"

    def run(self, ctx: OracleContext) -> OracleResult:
        # Distillation hook: what a future student model might align to.
        distillation_slots: dict[str, Any] = {
            "target_head_logits_proxy": "Use frozen multitask heads on combined embedding as soft targets.",
            "structure_rank_key": None,
            "interface_score_key": None,
            "notes": "Wire PepPCBench / AF3-ranked poses here; fuse with meta.rerank_weights.",
        }
        return OracleResult(
            self.oracle_id,
            "stub",
            "Structure reranking and pose fusion not wired; distillation contract reserved.",
            {
                "ready": False,
                "primary_rank_key": "embedding_combined_linear",
                "candidate_slot_for_pose_scores": "structure_rerank.pose_scores_by_sequence",
                "distillation": distillation_slots,
                "context_digest": {
                    "n_neighbor": len(ctx.neighbors),
                    "n_prediction_tasks": len(ctx.predictions),
                },
            },
        )
