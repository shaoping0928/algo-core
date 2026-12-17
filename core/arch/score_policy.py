"""Candidate trajectory scoring policy for sequence planning.

Separates how multi-step rollout statistics (risk, value, stage bonus,
curiosity) are aggregated into a scalar cost from the beam-search expansion
loop itself.
"""
from __future__ import annotations

import numpy as np


class ScorePolicy:
    """Aggregate rollout risk, value, stage, and curiosity into beam costs."""

    def __init__(
        self,
        *,
        risk_weight: float = 10.0,
        sum_pain_weight: float = 0.25,
        value_weight: float = 1e-4,
        risk_stat: str = "max_plus_sum",
        value_aggregation: str = "terminal",
        value_blend: float = 0.0,
        stage_bonus_weight: float = 0.0,
        curiosity_weight: float = 0.0,
        stage_risk_guard: float = 0.0,
    ) -> None:
        if risk_stat not in ("max", "sum", "max_plus_sum"):
            raise ValueError(
                "risk_stat must be 'max', 'sum', or 'max_plus_sum'"
            )
        if value_aggregation not in ("sum", "terminal", "blend", "path"):
            raise ValueError(
                "value_aggregation must be 'sum', 'terminal', 'blend' or 'path'"
            )
        self.risk_weight = float(risk_weight)
        self.sum_pain_weight = float(sum_pain_weight)
        self.value_weight = float(value_weight)
        self.risk_stat = str(risk_stat)
        self.value_aggregation = str(value_aggregation)
        self.value_blend = float(np.clip(value_blend, 0.0, 1.0))
        self.stage_bonus_weight = float(stage_bonus_weight)
        self.curiosity_weight = float(curiosity_weight)
        self.stage_risk_guard = max(float(stage_risk_guard), 0.0)

    def score(
        self,
        cand_max_pain: np.ndarray,
        cand_sum_pain: np.ndarray,
        cand_last_val: np.ndarray,
        cand_sum_val: np.ndarray,
        cand_sum_disc: np.ndarray,
        cand_stage: np.ndarray,
        cand_curio: np.ndarray | None = None,
        *,
        stage_signal: str = "",
        path_value: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(cand_cost, cand_local, cand_risk, cand_value)`` for beams."""
        # Signal names identify boundaries, not reward scales.
        eff_sbw = self.stage_bonus_weight
        if self.risk_stat == "max":
            cand_risk = cand_max_pain
        elif self.risk_stat == "sum":
            cand_risk = cand_sum_pain
        else:
            cand_risk = cand_max_pain + self.sum_pain_weight * cand_sum_pain

        guard = float(getattr(self, "stage_risk_guard", 0.0))
        if guard > 0.0 and len(cand_risk) > 0:
            min_risk = float(np.min(cand_risk))
            stage_eligible = (cand_max_pain < 0.99) & ((cand_risk - min_risk) <= guard)
        else:
            stage_eligible = cand_max_pain < 0.99
        stage_term = np.where(stage_eligible, eff_sbw * cand_stage, 0.0)

        if self.value_aggregation == "path":
            if path_value is None:
                raise ValueError("path aggregation requires a path value")
            cand_value = path_value
        elif self.value_aggregation == "terminal":
            cand_value = cand_last_val
        elif self.value_aggregation == "sum":
            cand_value = cand_sum_val
        else:
            mean_value = cand_sum_val / np.maximum(cand_sum_disc, 1e-12)
            cand_value = (
                (1.0 - self.value_blend) * cand_last_val
                + self.value_blend * mean_value
            )

        cand_local = (
            self.risk_weight * cand_risk - self.value_weight * cand_value
        )
        if self.curiosity_weight > 0.0 and cand_curio is not None:
            cand_local = cand_local + self.curiosity_weight * cand_curio
        cand_cost = cand_local - stage_term
        return cand_cost, cand_local, cand_risk, cand_value
