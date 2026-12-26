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
from math import copysign, exp, isfinite, log1p, sqrt, tanh
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .kernel import FrozenStep, UnifiedKernelConfig

if TYPE_CHECKING:
    from .agent import UnifiedSelfGrowingAgent

INTERNAL_FEATURE_NAMES: Tuple[str, ...] = (
    "int_err_ratio",
    "int_surprise",
    "int_disagreement",
    "int_novelty",
    "int_fail_streak",
    "int_has_active",
    "int_tail_err",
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
        if len(self._settled_errs) < 5:
            int_tail_err = int_err_ratio
        else:
            tail_buf = sorted(self._settled_errs[-32:])
            k_worst = max(1, len(tail_buf) // 10)
            tail_mean = float(np.mean(tail_buf[-k_worst:]))
            int_tail_err = float(min(max(tail_mean / base_err, 0.0), 3.0))

        return {
            "int_err_ratio": int_err_ratio,
            "int_surprise": int_surprise,
            "int_disagreement": int_disagreement,
            "int_novelty": int_novelty,
            "int_fail_streak": int_fail_streak,
            "int_has_active": int_has_active,
            "int_tail_err": int_tail_err,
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

        # Mastery requires BOTH routine mean accuracy AND >= 5 samples with low worst-10% tail error
        if len(self._settled_errs) >= 5:
            tail_buf = sorted(self._settled_errs[-32:])
            k_worst = max(1, len(tail_buf) // 10)
            tail_err_ratio = float(np.mean(tail_buf[-k_worst:])) / base_err
            if err_ema <= 0.15 * base_err and tail_err_ratio <= 0.45:
                self._unproductive_streak = 0.0

    def is_converged(self) -> bool:
        """Require BOTH routine mean error and worst-10% tail error to be converged."""
        obs = self.observe()
        return bool(self.agent.graph.active_nodes(self.port)) and (
            obs["int_err_ratio"] <= 0.15 and obs["int_tail_err"] <= 0.45
        )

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
        from .agent import UnifiedSelfGrowingAgent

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
        self.meta_agent.editor.balanced_sign_ports.add("meta_voc")
        self._pending_bursts: Dict[str, List[Tuple[Dict[str, float], float]]] = {}
        self.settled_count: int = 0
        self.pos_count: int = 0
        self.neg_count: int = 0

    def reset_bursts(self) -> None:
        """Clear transient per-port bursts before reusing this controller on a new task."""
        self._pending_bursts.clear()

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
            self.settled_count += 1
            if scaled > 0.0:
                self.pos_count += 1
            elif scaled < 0.0:
                self.neg_count += 1
            hist = self.meta_agent.graph.history
            cap = self.meta_agent.graph.max_history
            if len(hist) >= cap and cap >= 8:
                if "meta_voc" in hist[0].targets and hist[0].targets["meta_voc"] > 0.0:
                    n_pos = sum(1 for f in hist if f.targets.get("meta_voc", 0.0) > 0.0)
                    n_neg = len(hist) - n_pos
                    if n_neg > 2 * n_pos:
                        for idx_h, frame_h in enumerate(hist):
                            if frame_h.targets.get("meta_voc", 0.0) <= 0.0:
                                del hist[idx_h]
                                break
            return self.meta_agent.settle(
                meta_frozen,
                {"meta_voc": scaled},
                allow_edits=allow_meta_edits,
            )
        return self.meta_agent.settle(meta_frozen, {}, allow_edits=False)

    def _settle_burst_with_royalty(
        self,
        burst: List[Tuple[Dict[str, float], float]],
        royalty_gain: float,
        *,
        allow_meta_edits: bool,
    ) -> List[Dict[str, Any]]:
        """Backflow ``royalty_gain`` over ``burst`` in chronological order and clear it."""
        reports: List[Dict[str, Any]] = []
        m = len(burst)
        for idx, (obs_j, cost_j) in enumerate(burst):
            age = m - 1 - idx
            share = float(royalty_gain) * (float(self.config.credit_decay) ** age)
            fr = self.meta_agent.predict(obs_j)
            reports.append(
                self.settle_decision(
                    fr,
                    did_think=True,
                    realized_voc=share - float(self.config.cost_weight) * cost_j,
                    allow_meta_edits=allow_meta_edits,
                )
            )
        burst.clear()
        return reports

    def record_delayed_think(
        self,
        int_obs: Mapping[str, float],
        *,
        edit_cost: float,
        royalty_gain: float,
        is_mastered: bool = False,
        allow_meta_edits: bool = True,
        burst_key: str = "default",
    ) -> List[Dict[str, Any]]:
        """Accumulate a think burst and backflow F3 royalty causally within ``burst_key``."""
        burst = self._pending_bursts.setdefault(burst_key, [])
        burst.append(({k: float(int_obs[k]) for k in INTERNAL_FEATURE_NAMES}, float(edit_cost)))
        reports: List[Dict[str, Any]] = []

        if royalty_gain > 0.0:
            return self._settle_burst_with_royalty(burst, royalty_gain, allow_meta_edits=allow_meta_edits)
        if is_mastered:
            return self._settle_burst_with_royalty(burst, 0.0, allow_meta_edits=allow_meta_edits)
        win = max(1, int(self.config.credit_window))
        while len(burst) >= win:
            obs_old, cost_old = burst.pop(0)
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

    def credit_pending_burst(
        self,
        royalty_gain: float,
        *,
        allow_meta_edits: bool = True,
        burst_key: str = "default",
    ) -> List[Dict[str, Any]]:
        """Retroactively credit a delayed promotion to an earlier ``burst_key`` think burst."""
        if royalty_gain <= 0.0:
            return []
        burst = self._pending_bursts.get(burst_key, [])
        if not burst:
            return []
        return self._settle_burst_with_royalty(burst, royalty_gain, allow_meta_edits=allow_meta_edits)

    def flush_pending_burst(
        self,
        *,
        allow_meta_edits: bool = True,
        burst_key: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Flush any unresolved tail of pending think bursts with zero realized royalty."""
        reports: List[Dict[str, Any]] = []
        keys = [burst_key] if burst_key is not None else list(self._pending_bursts.keys())
        for k in keys:
            burst = self._pending_bursts.get(k, [])
            while burst:
                obs_old, cost_old = burst.pop(0)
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
        cloned._pending_bursts = {}
        cloned.config = replace(self.config, seed=self.config.seed + seed_offset)
        cloned.rng = np.random.default_rng(cloned.config.seed + 10007)
        return cloned


_AUDIT_PROBES: Dict[str, Dict[str, float]] = {
    "familiar_converged": {
        "int_err_ratio": 0.02,
        "int_surprise": 0.40,
        "int_disagreement": 0.02,
        "int_novelty": 0.05,
        "int_fail_streak": 0.00,
        "int_has_active": 1.00,
        "int_tail_err": 0.05,
    },
    "novel_unsolved": {
        "int_err_ratio": 1.00,
        "int_surprise": 1.80,
        "int_disagreement": 0.60,
        "int_novelty": 0.90,
        "int_fail_streak": 0.00,
        "int_has_active": 0.00,
        "int_tail_err": 1.40,
    },
    "tail_unsolved": {
        "int_err_ratio": 0.15,
        "int_surprise": 1.50,
        "int_disagreement": 0.30,
        "int_novelty": 0.50,
        "int_fail_streak": 0.00,
        "int_has_active": 1.00,
        "int_tail_err": 1.80,
    },
    "noise_exhausted": {
        "int_err_ratio": 1.00,
        "int_surprise": 1.00,
        "int_disagreement": 0.10,
        "int_novelty": 0.30,
        "int_fail_streak": 1.50,
        "int_has_active": 0.00,
        "int_tail_err": 1.20,
    },
}


def audit_meta_rules(meta: MetaControlAgent) -> Dict[str, Any]:
    """Evaluate causal quadrant signs of grown ``meta_voc`` rules on canonical internal probes."""
    rules = meta.active_meta_rules()
    if not rules:
        return {"has_rules": False, "rules": []}
    cloned = meta.clone_frozen()
    cloned.meta_agent.kernel._pending = None
    vocs: Dict[str, float] = {}
    for name, obs in _AUDIT_PROBES.items():
        fr = cloned.meta_agent.predict(obs)
        vocs[name] = float(fr.formal_preds["meta_voc"])
        cloned.meta_agent.settle(fr, {}, allow_edits=False)
    voc_fam = vocs["familiar_converged"]
    voc_nov = vocs["novel_unsolved"]
    voc_tail = vocs["tail_unsolved"]
    voc_noise = vocs["noise_exhausted"]
    causal_nov_gt_fam = bool(voc_nov > 0.0 and voc_fam < voc_nov and voc_fam <= 0.05)
    causal_nov_gt_noise = bool(voc_nov > voc_noise)
    return {
        "has_rules": True,
        "voc_familiar": round(voc_fam, 4),
        "voc_novel": round(voc_nov, 4),
        "voc_tail": round(voc_tail, 4),
        "voc_noise": round(voc_noise, 4),
        "causal_novel_gt_familiar": causal_nov_gt_fam,
        "causal_novel_gt_noise": causal_nov_gt_noise,
        "healthy_sign": causal_nov_gt_fam,
    }


@dataclass(frozen=True)
class SelfPlasticityConfig:
    """Configuration for the Tape-grown continuous ``act_plasticity`` internal knob."""

    window_steps: int = 6
    cost_weight: float = 0.50
    royalty_horizon: float = 40.0
    task_value_weight: float = 25.0
    probe_eps: float = 0.08
    min_meta_history: int = 16
    meta_shadow_trials: int = 4
    meta_consolidate_uses: int = 8
    seed: int = 0


class SelfPlasticityController:
    """Shared self-referential Tape meta-controller modulating continuous ``act_plasticity`` in [0, 1]."""

    def __init__(
        self,
        agent: "UnifiedSelfGrowingAgent",
        config: SelfPlasticityConfig | None = None,
        *,
        shared_meta: Optional[MetaControlAgent] = None,
    ) -> None:
        self.agent = agent
        self.config = config or SelfPlasticityConfig()
        self.rng = np.random.default_rng(self.config.seed + 4242)
        if shared_meta is not None:
            shared_meta.reset_bursts()
            self.meta = shared_meta
        else:
            self.meta = MetaControlAgent(
                MetaControlConfig(
                    cost_weight=self.config.cost_weight,
                    royalty_horizon=self.config.royalty_horizon,
                    probe_eps=self.config.probe_eps,
                    min_meta_history=self.config.min_meta_history,
                    meta_shadow_trials=self.config.meta_shadow_trials,
                    meta_consolidate_uses=self.config.meta_consolidate_uses,
                    credit_decay=0.90,
                    seed=self.config.seed,
                )
            )
        monitored_ports = [p for p in agent.graph.target_names if p not in agent.shortcut_ports]
        if not monitored_ports:
            monitored_ports = list(agent.graph.target_names)
        self.monitors: Dict[str, InternalStateMonitor] = {
            p: InternalStateMonitor(agent, p) for p in monitored_ports
        }
        self.plasticity: Dict[str, float] = {p: 0.45 for p in monitored_ports}
        self._win_steps: Dict[str, int] = {p: 0 for p in monitored_ports}
        self._win_obs: Dict[str, Optional[Dict[str, float]]] = {p: None for p in monitored_ports}
        self._win_ledger_start: Dict[str, int] = {p: 0 for p in monitored_ports}
        self._credited_nids: set[str] = set(agent.graph.active_nodes().keys())
        self._credited_pids: set[str] = {
            pid
            for pid, pol in agent.graph.memory.policies.items()
            if pol.status in ("provisional", "consolidated")
        }
        self._win_promoted_nids: Dict[str, set[str]] = {p: set() for p in monitored_ports}
        self._win_promoted_pids: Dict[str, set[str]] = {p: set() for p in monitored_ports}
        self._win_task_bonus: Dict[str, float] = {p: 0.0 for p in monitored_ports}
        self._win_rejected: Dict[str, bool] = {p: False for p in monitored_ports}
        self._win_is_probe: Dict[str, bool] = {p: False for p in monitored_ports}
        self.idle_steps: int = 0
        self.local_steps: int = 0
        self.deep_steps: int = 0
        self.total_promotions_credited: int = 0
        self.skipped_zero_work_windows: int = 0
        self.skipped_confirmed_probes: int = 0
        self.throttled_saturated_negatives: int = 0
        if shared_meta is not None and self.meta.meta_agent.graph.active_nodes("meta_voc"):
            for p in monitored_ports:
                self.plasticity[p] = self._next_plasticity(p, self.monitors[p].observe())

    def _next_plasticity(self, port: str, int_obs: Mapping[str, float]) -> float:
        mon = self.monitors[port]
        self._win_is_probe[port] = False
        if self.meta.meta_agent.graph.active_nodes("meta_voc"):
            meta_frozen = self.meta.meta_agent.predict(int_obs)
            self.meta.settle_decision(meta_frozen, did_think=False, realized_voc=None, allow_meta_edits=False)
            pred_voc = float(meta_frozen.formal_preds["meta_voc"])
            if pred_voc <= 0.0:
                if (not mon.is_converged()) and self.rng.random() < self.config.probe_eps:
                    self._win_is_probe[port] = True
                    return 0.75
                return 0.0
            return float(0.25 + 0.75 * tanh(float(np.clip(pred_voc, 0.0, 10.0)) / 1.25))
        if mon.is_converged():
            return 0.0 if self.rng.random() < 0.65 else 0.45
        return 0.45 if self.rng.random() < 0.45 else 0.85

    def record_task_feedback(self, port: str, delta_task_util: float) -> None:
        """Attribute real closed-loop episode utility deltas back to ``port``."""
        if port in self._win_task_bonus:
            self._win_task_bonus[port] += float(delta_task_util) * self.config.task_value_weight

    def on_settle(
        self,
        port: str,
        x_vec: Optional[Sequence[float] | np.ndarray],
        frozen: FrozenStep,
        settle_report: Mapping[str, Any],
    ) -> float:
        """Record settled step, settle delayed VOC at window end, and return continuous plasticity."""
        mon = self.monitors[port]
        if self._win_steps[port] == 0:
            self._win_obs[port] = mon.observe(x_vec)
            self._win_ledger_start[port] = len(self.agent.kernel.ledger.ordered_refs)

        for item in settle_report.get("promoted", ()):
            nd = self.agent.graph.nodes.get(item)
            if nd is not None and nd.target_port == port:
                self._win_promoted_nids[port].add(item)
            pol = self.agent.graph.memory.policies.get(item)
            if pol is not None and pol.target_port == port:
                self._win_promoted_pids[port].add(item)

        for _, ep_port, rew in settle_report.get("edit_outcomes", ()):
            if ep_port == port and float(rew) < 0.0:
                self._win_rejected[port] = True

        mon.record_step(x_vec, frozen, settle_report)
        self._win_steps[port] += 1
        u = self.plasticity[port]

        if self._win_steps[port] >= self.config.window_steps:
            was_rejected = self._win_rejected[port]
            self._win_rejected[port] = False
            is_probe = self._win_is_probe[port]

            recs = self.agent.kernel.ledger.records
            refs = self.agent.kernel.ledger.ordered_refs[self._win_ledger_start[port] :]
            edit_cost = float(
                sum(
                    recs[ref].cost
                    for ref in refs
                    if ref in recs and ref.lane == "edit" and recs[ref].target == port
                )
            )
            royalty_gain = 0.0
            new_nids = (set(self.agent.graph.active_nodes(port).keys()) | self._win_promoted_nids[port]) - self._credited_nids
            for nid in new_nids:
                self._credited_nids.add(nid)
                self.total_promotions_credited += 1
                nd = self.agent.graph.nodes.get(nid)
                if nd is None:
                    continue
                if nd.live_uses > 0:
                    mg = nd.live_gain_sum / nd.live_uses
                elif nd.shadow_trials > 0:
                    mg = nd.mean_shadow_util_gain
                else:
                    mg = 0.0
                royalty_gain += max(0.0, mg) * self.config.royalty_horizon

            new_pids = (set(self.agent.graph.memory.active_policies(port).keys()) | self._win_promoted_pids[port]) - self._credited_pids
            for pid in new_pids:
                self._credited_pids.add(pid)
                self.total_promotions_credited += 1
                pol = self.agent.graph.memory.policies.get(pid)
                if pol is None:
                    continue
                if pol.live_gains:
                    mg = float(np.mean(pol.live_gains))
                elif pol.shadow_gains:
                    mg = float(np.mean(pol.shadow_gains))
                else:
                    mg = 0.0
                royalty_gain += max(0.0, mg) * self.config.royalty_horizon

            self._win_promoted_nids[port].clear()
            self._win_promoted_pids[port].clear()

            if u >= 0.20:
                task_bonus = self._win_task_bonus[port]
                self._win_task_bonus[port] = 0.0
                if task_bonus >= 0.0:
                    total_royalty = royalty_gain + task_bonus
                    eff_edit_cost = edit_cost
                else:
                    total_royalty = royalty_gain
                    eff_edit_cost = edit_cost + (-task_bonus) / max(self.config.cost_weight, 1e-6)

                actually_worked = (eff_edit_cost > 1e-9) or (total_royalty > 0.0)
                if actually_worked:
                    has_pending_shadow = bool(
                        self.agent.graph.shadow_nodes(port) or self.agent.graph.memory.shadow_policies(port)
                    )
                    if total_royalty > 0.0:
                        mon.record_think_outcome(True)
                    elif was_rejected or (not has_pending_shadow):
                        mon.record_think_outcome(False)

                    win_obs = self._win_obs[port] or mon.observe(x_vec)
                    if total_royalty > 0.0:
                        should_settle = True
                    elif is_probe:
                        should_settle = False
                        self.skipped_confirmed_probes += 1
                    elif (
                        win_obs["int_fail_streak"] >= 1.25
                        and self.meta.neg_count > max(24, 2 * self.meta.pos_count + 16)
                        and self.rng.random() >= 0.15
                    ):
                        should_settle = False
                        self.throttled_saturated_negatives += 1
                    else:
                        should_settle = True

                    if should_settle:
                        self.meta.record_delayed_think(
                            win_obs,
                            edit_cost=eff_edit_cost,
                            royalty_gain=total_royalty,
                            is_mastered=mon.is_converged(),
                            allow_meta_edits=True,
                            burst_key=port,
                        )
                else:
                    self.skipped_zero_work_windows += 1
            else:
                if royalty_gain > 0.0:
                    mon.record_think_outcome(True)
                    self.meta.credit_pending_burst(
                        royalty_gain,
                        allow_meta_edits=True,
                        burst_key=port,
                    )
                else:
                    mon.record_rest()

            next_obs = mon.observe(x_vec)
            self.plasticity[port] = self._next_plasticity(port, next_obs)
            self._win_steps[port] = 0
            self._win_obs[port] = None

        if u < 0.20:
            self.idle_steps += 1
        elif u < 0.65:
            self.local_steps += 1
        else:
            self.deep_steps += 1
        return u

    def summary(self) -> Dict[str, Any]:
        tot = max(self.idle_steps + self.local_steps + self.deep_steps, 1)
        return {
            "meta_rules": self.meta.active_meta_rules(),
            "health": audit_meta_rules(self.meta),
            "meta_settled": self.meta.settled_count,
            "meta_pos": self.meta.pos_count,
            "meta_neg": self.meta.neg_count,
            "promotions_credited": self.total_promotions_credited,
            "skipped_zero_work": self.skipped_zero_work_windows,
            "skipped_confirmed_probes": self.skipped_confirmed_probes,
            "throttled_saturated_negatives": self.throttled_saturated_negatives,
            "idle_frac": round(self.idle_steps / tot, 3),
            "local_frac": round(self.local_steps / tot, 3),
            "deep_frac": round(self.deep_steps / tot, 3),
            "ports": {
                p: {
                    "plasticity": round(self.plasticity[p], 3),
                    "int_err_ratio": round(self.monitors[p].observe()["int_err_ratio"], 3),
                    "int_tail_err": round(self.monitors[p].observe()["int_tail_err"], 3),
                }
                for p in self.monitors
            },
        }
