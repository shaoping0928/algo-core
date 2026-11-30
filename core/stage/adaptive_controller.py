"""Dual-confidence decaying-threshold controller for adaptive segmented search."""
from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np


class AdaptiveSearchController:
    """Strictly task-agnostic dual-confidence controller for adaptive segmented search.

    Combines two causal confidence layers:
      1. **Outer evaluator reliability & mode self-audit**: unlocks clean
         multi-step deepening only after the online stage evaluator clears
         ``meta_lcb`` (causal Wilson-LCB from ``SourceAbstainGate``), and
         continuously audits realized episode lengths against the running
         conservative baseline median via a second ``SourceAbstainGate`` so
         any seed/regime where deeper lookahead underperforms automatically
         reverts to the conservative fallback.
      2. **Inner decaying-threshold plan-state confidence**: releases shallow
         plans immediately when their monotonic path confidence clears
         ``tau_k = tau_0 * (conf_decay ** k)`` (optionally self-calibrated from
         a rolling quantile of Tier-0 confidences), while guaranteeing finite
         termination on the final tier.
    """

    def __init__(
        self,
        conf_threshold: float = 0.72,
        conf_decay: float = 0.80,
        conf_quantile: float = 0.0,
        conf_window: int = 256,
        meta_lcb: float = 0.65,
        stage_warmup: int = 5,
        audit_warmup: int = 8,
        audit_target_lcb: float = 0.25,
        audit_ratio: float = 0.55,
        audit_decay: float = 0.90,
        audit_z: float = 1.0,
        min_episodes: int = 0,
        probe_every: int = 0,
        base_window: int = 0,
    ):
        if not 0.0 <= float(conf_threshold) <= 1.0:
            raise ValueError("conf_threshold must be in [0, 1]")
        if not 0.0 < float(conf_decay) <= 1.0:
            raise ValueError("conf_decay must be in (0, 1]")
        if not 0.0 <= float(conf_quantile) <= 1.0:
            raise ValueError("conf_quantile must be in [0, 1]")
        if int(conf_window) < 8:
            raise ValueError("conf_window must be at least 8")
        if not 0.0 <= float(meta_lcb) <= 1.0:
            raise ValueError("meta_lcb must be in [0, 1]")
        if int(stage_warmup) < 0:
            raise ValueError("stage_warmup must be non-negative")
        if int(audit_warmup) < 1:
            raise ValueError("audit_warmup must be positive")
        if not 0.0 <= float(audit_target_lcb) <= 1.0:
            raise ValueError("audit_target_lcb must be in [0, 1]")
        if float(audit_ratio) < 0.0:
            raise ValueError("audit_ratio must be non-negative")
        if int(min_episodes) < 0:
            raise ValueError("min_episodes must be non-negative")
        if int(probe_every) < 0:
            raise ValueError("probe_every must be non-negative")
        if int(base_window) < 0:
            raise ValueError("base_window must be non-negative")

        from node_variables import SourceAbstainGate

        self.conf_threshold = float(conf_threshold)
        self.conf_decay = float(conf_decay)
        self.conf_quantile = float(conf_quantile)
        self.conf_window = int(conf_window)
        self.meta_lcb = float(meta_lcb)
        self.stage_warmup = int(stage_warmup)
        self.min_episodes = int(min_episodes)
        self.probe_every = int(probe_every)
        self.base_window = int(base_window)
        self.audit_ratio = float(audit_ratio)
        self.mode_audit_gate = SourceAbstainGate(
            warmup=int(audit_warmup),
            decay=float(audit_decay),
            target_lcb=float(audit_target_lcb),
            floor_weight=0.0,
            z=float(audit_z),
        )
        self._base_episode_lengths: deque = deque(
            maxlen=(self.base_window or None)
        )
        self._conf_history: deque = deque(maxlen=self.conf_window)
        self.active: bool = False
        self.base_steps: int = 0
        self.adaptive_steps: int = 0
        self.tier_counts: Dict[int, int] = {}
        self.audit_blocked_episodes: int = 0
        self.episodes_seen: int = 0
        # Decision-time diagnostics for the opt-in online trace.
        self.last_stage_ok: Optional[bool] = None
        self.last_audit_ok: Optional[bool] = None
        self.last_stage_trials: int = 0
        self.last_stage_lcb: Optional[float] = None
        self.last_audit_trials: int = 0
        self.last_audit_lcb: Optional[float] = None
        self.last_base_median: Optional[float] = None
        self.last_audit_win: Optional[bool] = None
        self.last_min_block: bool = False
        self.last_probe: bool = False

    def begin_episode(self, stage_gate=None) -> bool:
        """Decide causally whether the upcoming episode uses adaptive deepening.

        Adaptive deepening is unlocked only when BOTH outer causal gates pass:
          1. ``stage_gate`` confirms the online stage evaluator has predictive
             signal (Wilson-LCB >= ``meta_lcb`` after ``stage_warmup`` episodes).
          2. ``mode_audit_gate`` confirms adaptive episodes are not collapsing
             relative to the running conservative baseline median.
        """
        if self.meta_lcb <= 0.0:
            stage_ok = True
        else:
            stage_ok = (
                stage_gate is not None
                and int(getattr(stage_gate, "raw_trials", 0)) >= self.stage_warmup
                and float(stage_gate.lcb()) >= self.meta_lcb
            )
        audit_ok = True
        if (
            self.mode_audit_gate.target_lcb > 0.0
            and self.mode_audit_gate.raw_trials >= self.mode_audit_gate.warmup
            and self.mode_audit_gate.lcb() < self.mode_audit_gate.target_lcb
        ):
            audit_ok = False
        min_block = self.episodes_seen < self.min_episodes
        self.last_min_block = bool(min_block)
        probe = (
            self.probe_every > 0
            and (self.episodes_seen + 1) % self.probe_every == 0
        )
        self.last_probe = bool(probe)
        if stage_ok and not audit_ok:
            self.audit_blocked_episodes += 1
        self.active = bool(
            stage_ok and audit_ok and not min_block and not probe
        )
        self.last_stage_ok = bool(stage_ok)
        self.last_audit_ok = bool(audit_ok)
        self.last_stage_trials = (
            int(getattr(stage_gate, "raw_trials", 0))
            if stage_gate is not None else 0
        )
        self.last_stage_lcb = (
            float(stage_gate.lcb()) if stage_gate is not None else None
        )
        self.last_audit_trials = int(self.mode_audit_gate.raw_trials)
        self.last_audit_lcb = float(self.mode_audit_gate.lcb())
        return self.active

    def record_episode(
        self, frames: int, used_adaptive: Optional[bool] = None,
    ) -> None:
        """Record realized episode survival for the causal mode self-audit.

        Conservative episodes populate the baseline survival reference; adaptive
        episodes are judged against ``audit_ratio * median(base_lengths)`` so
        regressing regimes trigger automatic fallback without future leakage.
        """
        ep_len = float(max(int(frames), 0))
        was_adaptive = self.active if used_adaptive is None else bool(used_adaptive)
        self.episodes_seen += 1
        self.last_base_median = None
        self.last_audit_win = None
        if not was_adaptive:
            self._base_episode_lengths.append(ep_len)
        elif self._base_episode_lengths:
            base_med = float(np.median(list(self._base_episode_lengths)))
            self.last_base_median = base_med
            win = ep_len >= self.audit_ratio * base_med
            self.last_audit_win = bool(win)
            self.mode_audit_gate.observe(win)

    def observe_tier0_confidence(self, conf: float) -> Tuple[float, float]:
        """Record Tier-0 plan confidence and return ``(tau_0, decay)``.

        When ``conf_quantile > 0``, waits for at least 32 Tier-0 samples before
        switching from ``conf_threshold`` to the rolling quantile estimate so
        cold-start variance does not destabilize early thresholds.
        """
        c = float(conf)
        if math.isfinite(c):
            self._conf_history.append(c)
        if self.conf_quantile > 0.0 and len(self._conf_history) >= 32:
            tau0 = float(np.quantile(self._conf_history, self.conf_quantile))
            return tau0, self.conf_decay
        return self.conf_threshold, self.conf_decay

    @staticmethod
    def threshold_for_tier(
        tier_index: int, tau0: float, decay: float, is_final: bool,
    ) -> float:
        """Return decaying release threshold for ``tier_index`` (final always passes)."""
        if is_final:
            return -1.0
        return float(tau0) * (float(decay) ** max(int(tier_index), 0))

    def record_step(
        self, used_adaptive: bool, tier_index: Optional[int] = None,
    ) -> None:
        if used_adaptive:
            self.adaptive_steps += 1
            if tier_index is not None:
                idx = int(tier_index)
                self.tier_counts[idx] = self.tier_counts.get(idx, 0) + 1
        else:
            self.base_steps += 1

    def snapshot(self) -> dict:
        tot_steps = self.base_steps + self.adaptive_steps
        return dict(
            conf_threshold=self.conf_threshold,
            conf_decay=self.conf_decay,
            conf_quantile=self.conf_quantile,
            meta_lcb=self.meta_lcb,
            stage_warmup=int(self.stage_warmup),
            min_episodes=int(self.min_episodes),
            probe_every=int(self.probe_every),
            base_window=int(self.base_window),
            audit_ratio=float(self.audit_ratio),
            active=bool(self.active),
            episodes_seen=int(self.episodes_seen),
            base_episodes=len(self._base_episode_lengths),
            audit_blocked_episodes=int(self.audit_blocked_episodes),
            last_stage_ok=self.last_stage_ok,
            last_audit_ok=self.last_audit_ok,
            last_stage_trials=int(self.last_stage_trials),
            last_stage_lcb=self.last_stage_lcb,
            last_audit_trials=int(self.last_audit_trials),
            last_audit_lcb=self.last_audit_lcb,
            last_base_median=self.last_base_median,
            last_audit_win=self.last_audit_win,
            last_min_block=bool(self.last_min_block),
            last_probe=bool(self.last_probe),
            base_steps=int(self.base_steps),
            adaptive_steps=int(self.adaptive_steps),
            adaptive_step_fraction=(
                round(float(self.adaptive_steps) / float(tot_steps), 4)
                if tot_steps > 0 else 0.0
            ),
            tier_counts={int(k): int(v) for k, v in sorted(self.tier_counts.items())},
            mode_audit_gate=self.mode_audit_gate.snapshot(),
        )

