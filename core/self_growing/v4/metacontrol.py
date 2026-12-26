"""Self-Monitoring & Slow-Timescale Meta-Control grown natively on v4 Tape nodes.

The meta-controller reads strictly task-agnostic internal signals (``int.*``)
and learns a real ``GraphNode`` rule predicting the net Value of Computation:

    meta_voc = ΔLoss - cost_weight * ΔF2_Cost

Positive predicted ``meta_voc > 0`` triggers deliberate computation or divergent
exploration; non-positive prediction reuses the cheap existing policy. No
hardcoded ``if novelty > threshold`` heuristic governs the grown decision.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from math import copysign, exp, isfinite, log1p, sqrt
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .agent import UnifiedSelfGrowingAgent
from .kernel import FrozenStep, UnifiedKernelConfig

INTERNAL_FEATURE_NAMES: Tuple[str, ...] = (
    "int_err_ratio",
    "int_surprise",
    "int_disagreement",
    "int_novelty",
    "int_fail_streak",
    "int_has_active",
)


@dataclass(frozen=True)
class MetaControlConfig:
    """Configuration for slow-timescale self-grown meta-control."""

    cost_weight: float = 0.25
    cold_start_prob: float = 0.55
    probe_eps: float = 0.08
    eval_probe_eps: float = 0.0
    min_meta_history: int = 28
    meta_shadow_trials: int = 6
    meta_consolidate_uses: int = 12
    block_steps: int = 20
    block_edit_steps: int = 5
    royalty_horizon: float = 40.0
    voc_clip: float = 3.0
    symlog_scale: float = 0.20
    credit_window: int = 4
    credit_decay: float = 0.70
    seed: int = 0


def _scale_voc(v: float, scale: float, clip: float) -> float:
    """Monotonic odd sign-preserving symlog transform compressing extreme value skew."""
    u = copysign(log1p(abs(v) / scale), v) if scale > 0.0 else v
    return float(np.clip(u, -clip, clip))


class InternalStateMonitor:
    """Pure read-only F1-causal observer exposing internal system dynamics as ``int.*``."""

    def __init__(
        self,
        agent: UnifiedSelfGrowingAgent,
        port: str = "y",
        *,
        max_familiar: int = 512,
    ) -> None:
        self.agent = agent
        self.port = port
        self.max_familiar = max(8, int(max_familiar))
        self._settled_errs: List[float] = []
        self._spreads: List[float] = []
        self._familiar_obs: List[np.ndarray] = []
        self._unproductive_streak: float = 0.0

    def observe(self, x_vec: Optional[Sequence[float] | np.ndarray] = None) -> Dict[str, float]:
        """Compute current task-agnostic internal features strictly before decision/freeze."""
        graph = self.agent.graph
        base_err = max(float(graph.port_base_err_ema.get(self.port, 1.0)), 0.05)
        err_ema = float(graph.port_err_ema.get(self.port, base_err))
        int_err_ratio = float(min(max(err_ema / base_err, 0.0), 2.5))

        if len(self._settled_errs) < 8:
            int_surprise = 1.0
        else:
            recent_4 = float(np.mean(self._settled_errs[-4:]))
            prev_16 = float(np.mean(self._settled_errs[-20:-4]))
            int_surprise = float(min(max(recent_4 / max(prev_16, 0.05), 0.0), 3.0))

        spread = float(np.mean(self._spreads[-4:])) if self._spreads else 0.0
        int_disagreement = float(min(max(spread / base_err, 0.0), 3.0))

        if x_vec is None or not self._familiar_obs:
            int_novelty = 1.0
        else:
            xv = np.asarray(x_vec, dtype=np.float64).ravel()
            scale = max(sqrt(float(max(len(xv), 1))), 1.0)
            fam = np.asarray(self._familiar_obs, dtype=np.float64)
            dists = np.linalg.norm(fam - xv[None, :], axis=1)
            min_dist = float(np.min(dists))
            int_novelty = float(min(max(1.0 - exp(-min_dist / scale), 0.0), 1.0))

        int_fail_streak = float(min(self._unproductive_streak / 4.0, 1.5))
        int_has_active = 1.0 if graph.active_nodes(self.port) else 0.0

        return {
            "int_err_ratio": int_err_ratio,
            "int_surprise": int_surprise,
            "int_disagreement": int_disagreement,
            "int_novelty": int_novelty,
            "int_fail_streak": int_fail_streak,
            "int_has_active": int_has_active,
        }

    def record_step(
        self,
        x_vec: Optional[Sequence[float] | np.ndarray],
        frozen: FrozenStep,
        settle_report: Mapping[str, Any],
    ) -> None:
        """Update internal monitor buffers strictly after F1 settlement."""
        ferr = settle_report.get("formal_errs", {}).get(self.port)
        if ferr is None or not isfinite(float(ferr)):
            return
        ferr_f = float(ferr)
        self._settled_errs.append(ferr_f)
        if len(self._settled_errs) > 64:
            del self._settled_errs[: len(self._settled_errs) - 64]

        preds = list(frozen.active_preds.get(self.port, {}).values()) + list(
            frozen.shadow_preds.get(self.port, {}).values()
        )
        spread = float(np.std(preds)) if len(preds) >= 2 else 0.0
        self._spreads.append(spread if isfinite(spread) else 0.0)
        if len(self._spreads) > 16:
            del self._spreads[: len(self._spreads) - 16]

        graph = self.agent.graph
        base_err = max(float(graph.port_base_err_ema.get(self.port, 1.0)), 0.05)
        err_ema = float(graph.port_err_ema.get(self.port, base_err))

        if x_vec is not None and ferr_f <= 0.25 * base_err:
            xv = np.asarray(x_vec, dtype=np.float64).ravel().copy()
            if np.all(np.isfinite(xv)):
                if not self._familiar_obs:
                    self._familiar_obs.append(xv)
                else:
                    scale = max(sqrt(float(max(len(xv), 1))), 1.0)
                    fam = np.asarray(self._familiar_obs, dtype=np.float64)
                    min_dist = float(np.min(np.linalg.norm(fam - xv[None, :], axis=1)))
                    if min_dist > 0.05 * scale or len(self._familiar_obs) < 32:
                        self._familiar_obs.append(xv)
                        if len(self._familiar_obs) > self.max_familiar:
                            self._familiar_obs.pop(0)

        # Mastery resets unproductive exploration streak cleanly
        if err_ema <= 0.15 * base_err:
            self._unproductive_streak = 0.0

    def record_think_outcome(self, succeeded: bool) -> None:
        """Track whether a divergent think episode actually produced useful capability."""
        if succeeded:
            self._unproductive_streak = 0.0
        else:
            self._unproductive_streak += 1.0

    def record_rest(self, decay: float = 0.35) -> None:
        """Refractory cooldown during rest blocks so prior fatigue can subside."""
        self._unproductive_streak = max(0.0, self._unproductive_streak - float(decay))


class MetaControlAgent:
    """Slow-timescale meta-controller backed by its own ``UnifiedSelfGrowingAgent``."""

    def __init__(self, config: MetaControlConfig | None = None) -> None:
        self.config = config or MetaControlConfig()
        self.rng = np.random.default_rng(self.config.seed + 31337)
        kcfg = UnifiedKernelConfig(
            min_shadow_trials=self.config.meta_shadow_trials,
            consolidate_min_uses=self.config.meta_consolidate_uses,
            max_active_per_port=3,
            min_shadow_rel_err_drop=0.05,
            min_shadow_win_rate=0.60,
            lcb_z=0.8,
        )
        self.meta_agent = UnifiedSelfGrowingAgent(
            INTERNAL_FEATURE_NAMES,
            ("meta_voc",),
            kernel_config=kcfg,
            min_history=self.config.min_meta_history,
            max_history=512,
            memory_max_slots=0,
            seed=self.config.seed + 7919,
            stream="v4_meta_control",
        )
        self.meta_agent.editor.non_temporal_ports.add("meta_voc")
        self._pending_burst: List[Tuple[Dict[str, float], float]] = []

    def decide(
        self,
        int_obs: Mapping[str, float],
        *,
        arm: str = "grown_meta",
        training: bool = True,
        fixed_rate: float = 0.5,
        permute_obs: Optional[Mapping[str, float]] = None,
    ) -> Tuple[bool, FrozenStep, str]:
        """Freeze F1 meta prediction and decide whether to think / explore vs reuse."""
        obs_used = permute_obs if (arm == "permuted_meta" and permute_obs is not None) else int_obs
        meta_frozen = self.meta_agent.predict(obs_used)

        if arm == "always_fast":
            return False, meta_frozen, "always_fast"
        if arm == "always_think":
            return True, meta_frozen, "always_think"
        if arm == "random_meta":
            want = bool(self.rng.random() < fixed_rate)
            return want, meta_frozen, "random_meta"
        if arm not in ("grown_meta", "permuted_meta"):
            raise ValueError(f"Unknown meta-control arm: {arm}")

        if self.meta_agent.graph.active_nodes("meta_voc"):
            pred_voc = float(meta_frozen.formal_preds["meta_voc"])
            want_think = pred_voc > 0.0
            eps = self.config.probe_eps if training else self.config.eval_probe_eps
            if not want_think and eps > 0.0 and self.rng.random() < eps:
                return True, meta_frozen, "safety_probe"
            return want_think, meta_frozen, ("meta_think" if want_think else "meta_fast")

        if training:
            want = bool(self.rng.random() < self.config.cold_start_prob)
            return want, meta_frozen, ("cold_think" if want else "cold_fast")
        return False, meta_frozen, "no_meta_rule"

    def settle_decision(
        self,
        meta_frozen: FrozenStep,
        *,
        did_think: bool,
        realized_voc: Optional[float],
        allow_meta_edits: bool = True,
    ) -> Dict[str, Any]:
        """Settle observed VOC when think executed; omit label when fast skipped observation."""
        if did_think and realized_voc is not None and isfinite(float(realized_voc)):
            scaled = _scale_voc(float(realized_voc), self.config.symlog_scale, self.config.voc_clip)
            return self.meta_agent.settle(
                meta_frozen,
                {"meta_voc": scaled},
                allow_edits=allow_meta_edits,
            )
        return self.meta_agent.settle(meta_frozen, {}, allow_edits=False)

    def record_delayed_think(
        self,
        int_obs: Mapping[str, float],
        *,
        edit_cost: float,
        royalty_gain: float,
        is_mastered: bool = False,
        allow_meta_edits: bool = True,
    ) -> List[Dict[str, Any]]:
        """Accumulate a think burst and backflow F3 royalty causally across the window."""
        self._pending_burst.append(({k: float(int_obs[k]) for k in INTERNAL_FEATURE_NAMES}, float(edit_cost)))
        reports: List[Dict[str, Any]] = []

        def _settle_one(obs_j: Mapping[str, float], raw_voc: float) -> None:
            fr = self.meta_agent.predict(obs_j)
            reports.append(
                self.settle_decision(
                    fr,
                    did_think=True,
                    realized_voc=raw_voc,
                    allow_meta_edits=allow_meta_edits,
                )
            )

        if royalty_gain > 0.0:
            m = len(self._pending_burst)
            for idx, (obs_j, cost_j) in enumerate(self._pending_burst):
                age = m - 1 - idx
                share = float(royalty_gain) * (float(self.config.credit_decay) ** age)
                _settle_one(obs_j, share - float(self.config.cost_weight) * cost_j)
            self._pending_burst.clear()
        elif is_mastered:
            for obs_j, cost_j in self._pending_burst:
                _settle_one(obs_j, -float(self.config.cost_weight) * cost_j)
            self._pending_burst.clear()
        else:
            win = max(1, int(self.config.credit_window))
            while len(self._pending_burst) >= win:
                obs_old, cost_old = self._pending_burst.pop(0)
                _settle_one(obs_old, -float(self.config.cost_weight) * cost_old)
        return reports

    def flush_pending_burst(self, *, allow_meta_edits: bool = True) -> List[Dict[str, Any]]:
        """Flush any unresolved tail of a think burst with zero realized royalty."""
        reports: List[Dict[str, Any]] = []
        while self._pending_burst:
            obs_old, cost_old = self._pending_burst.pop(0)
            fr = self.meta_agent.predict(obs_old)
            reports.append(
                self.settle_decision(
                    fr,
                    did_think=True,
                    realized_voc=-float(self.config.cost_weight) * cost_old,
                    allow_meta_edits=allow_meta_edits,
                )
            )
        return reports

    def active_meta_rules(self) -> List[Dict[str, Any]]:
        """Inspect active/consolidated symbolic rules grown on ``meta_voc``."""
        out: List[Dict[str, Any]] = []
        for nid, nd in self.meta_agent.graph.active_nodes("meta_voc").items():
            out.append(
                {
                    "node_id": nid,
                    "status": nd.status,
                    "expr": nd.display(),
                    "live_uses": nd.live_uses,
                    "live_gain_sum": round(float(nd.live_gain_sum), 4),
                    "deps": tuple(nd.deps),
                }
            )
        return out

    def clone_frozen(self, seed_offset: int = 0) -> "MetaControlAgent":
        """Create an isolated deep copy for frozen evaluation and causal ablation."""
        cloned = copy.deepcopy(self)
        cloned._pending_burst = []
        cloned.config = replace(self.config, seed=self.config.seed + seed_offset)
        cloned.rng = np.random.default_rng(cloned.config.seed + 10007)
        return cloned
