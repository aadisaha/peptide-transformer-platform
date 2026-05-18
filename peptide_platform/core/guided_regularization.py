from __future__ import annotations

from dataclasses import dataclass
from typing import Any

@dataclass(frozen=True)
class GuidedRegularizationConfig:
    """
    Lightweight proxies for "anti-hacking" and exploration (no RL loop in-repo).

    - overconfidence_penalty: punish distributions that are extremely peaked (possible fooling).
    - entropy_exploration_bonus: reward higher entropy (softer beliefs) when exploring candidates.
    """

    overconfidence_penalty: float = 0.0
    entropy_threshold: float = 0.08
    entropy_exploration_bonus: float = 0.0

    def score_adjustment(self, head_uncertainty: dict[str, Any]) -> float:
        """Negative = penalty, positive = bonus, added to composite design score."""
        delta = 0.0
        for _task, summ in head_uncertainty.items():
            if not isinstance(summ, dict):
                continue
            h = summ.get("normalized_entropy")
            if h is None:
                continue
            hf = float(h)
            if self.overconfidence_penalty > 0 and hf < self.entropy_threshold:
                delta -= self.overconfidence_penalty * (self.entropy_threshold - hf)
            if self.entropy_exploration_bonus > 0:
                delta += self.entropy_exploration_bonus * hf
        return float(delta)


def targets_entropy_bonus(head_uncertainty: dict[str, Any], *, scale: float) -> float:
    """Optional: use top-n slice entropy on multilabel `targets` if present."""
    if scale <= 0:
        return 0.0
    t = head_uncertainty.get("targets")
    if not isinstance(t, dict):
        return 0.0
    h = t.get("normalized_entropy_over_topn")
    if h is None:
        return 0.0
    return float(scale) * float(h)


def rl_placeholder_note() -> dict[str, Any]:
    """Explicit stub for policy-gradient / RL fine-tuning (v5 optional)."""
    return {
        "enabled": False,
        "message": "No in-loop RL trainer is shipped. Use composite + regularizers; plug RL externally.",
        "suggested_regularizers": [
            "KL to frozen teacher heads",
            "diversity penalty on candidate batch",
            "uncertainty-aware reward using meta.head_uncertainty",
        ],
    }
