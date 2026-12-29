"""Self-Monitoring & Slow-Timescale Meta-Control grown natively on v4 Tape nodes.

The meta-controller reads strictly task-agnostic internal signals (``int.*``)
and learns a real ``GraphNode`` rule predicting the net Value of Computation:

    meta_voc = ΔLoss - cost_weight * ΔF2_Cost

Positive predicted ``meta_voc > 0`` triggers deliberate computation or divergent
exploration; non-positive prediction reuses the cheap existing policy. No
hardcoded ``if novelty > threshold`` heuristic governs the grown decision.
"""
from __future__ import annotations

from collections import Counter
import copy
from dataclasses import dataclass, replace
from math import copysign, exp, isfinite, log1p, sqrt, tanh
import os
from pathlib import Path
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
    "int_acc_rate",
    "int_conf_gap",
    "int_res_struct",
)

# Original observation, actual cost, single-use F1 receipt for a delayed label.
_ThinkWindow = Tuple[Dict[str, float], float, Optional[int]]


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
    symlog_scale: float = 0.25
    credit_window: int = 4
    credit_decay: float = 0.70
    steady_state_gate: bool = False
    steady_sign_acc: float = 0.80
    wake_surprise_streak: int = 4
    seed: int = 0
    # Older checkpoints and raw VOC experiments retain their original symlog units.
    decision_target: bool = False


def _classify_meta_quadrant(obs: Mapping[str, float], y: float) -> str:
    """Partition an internal observation + VOC label into one of four behavioral quadrants."""
    err = float(obs.get("int_err_ratio", 0.0))
    tail = float(obs.get("int_tail_err", 0.0))
    fail = float(obs.get("int_fail_streak", 0.0))
    acc = float(obs.get("int_acc_rate", 0.0))
    gap = float(obs.get("int_conf_gap", 0.0))
    if y > 0.0:
        if (err < 0.35 and tail >= 0.55) or (err < 0.55 and acc >= 0.35 and (tail >= 0.70 or gap >= 0.70)):
            return "pos_tail"
        return "pos_novel"
    if fail >= 0.75 and (err > 0.25 or tail >= 0.70 or gap >= 0.70):
        return "neg_noise"
    return "neg_fam"


def _meta_frame_quadrant(frame: Any) -> str:
    """Partition a ``meta_voc`` history frame into unlabeled or one of four behavioral quadrants."""
    if "meta_voc" not in frame.targets:
        return "unlabeled"
    return _classify_meta_quadrant(frame.node_values, float(frame.targets["meta_voc"]))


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
        self._recent_xr: List[Tuple[np.ndarray, float]] = []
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
            int_acc_rate = 0.0
            int_conf_gap = 0.0
        else:
            arr_e = np.asarray(self._settled_errs[-32:], dtype=np.float64)
            tail_buf = np.sort(arr_e)
            k_worst = max(1, len(tail_buf) // 10)
            tail_mean = float(np.mean(tail_buf[-k_worst:]))
            int_tail_err = float(min(max(tail_mean / base_err, 0.0), 3.0))
            int_acc_rate = float(np.mean(arr_e <= 0.20 * base_err))
            med_ratio = float(np.median(arr_e)) / base_err
            recent4_ratio = float(np.mean(self._settled_errs[-4:])) / base_err
            int_conf_gap = float(
                min(max(max(0.0, int_tail_err - med_ratio), max(0.0, recent4_ratio - med_ratio)), 2.0)
            )

        int_res_struct = 0.0
        if len(self._recent_xr) >= 10 and err_ema > 0.12 * base_err:
            last_dim = int(self._recent_xr[-1][0].size)
            same_dim = [(xv_r, rv) for xv_r, rv in self._recent_xr if int(xv_r.size) == last_dim]
            if len(same_dim) >= 10 and last_dim >= 1:
                x_mat = np.stack([row[0] for row in same_dim], axis=0)
                r_vec = np.asarray([row[1] for row in same_dim], dtype=np.float64)
                x_std = np.maximum(np.std(x_mat, axis=0), 1e-6)
                xs = (x_mat - np.mean(x_mat, axis=0)) / x_std
                d2 = np.sum((xs[:, None, :] - xs[None, :, :]) ** 2, axis=2)
                np.fill_diagonal(d2, float("inf"))
                r_nn = r_vec[np.argmin(d2, axis=1)]
                r_c = r_vec - float(np.mean(r_vec))
                rn_c = r_nn - float(np.mean(r_nn))
                denom = sqrt(float(np.sum(r_c * r_c)) * float(np.sum(rn_c * rn_c)))
                if denom > 1e-10:
                    corr = float(np.sum(r_c * rn_c)) / denom
                    int_res_struct = float(min(max(corr, 0.0), 1.0))

        return {
            "int_err_ratio": int_err_ratio,
            "int_surprise": int_surprise,
            "int_disagreement": int_disagreement,
            "int_novelty": int_novelty,
            "int_fail_streak": int_fail_streak,
            "int_has_active": int_has_active,
            "int_tail_err": int_tail_err,
            "int_acc_rate": int_acc_rate,
            "int_conf_gap": int_conf_gap,
            "int_res_struct": int_res_struct,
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

        if x_vec is not None:
            xv_rec = np.asarray(x_vec, dtype=np.float64).ravel().copy()
            raw_res = settle_report.get("residuals", {}).get(self.port, ferr_f)
            if isfinite(float(raw_res)) and xv_rec.size > 0 and np.all(np.isfinite(xv_rec)):
                self._recent_xr.append((xv_rec, float(raw_res)))
                if len(self._recent_xr) > 32:
                    del self._recent_xr[: len(self._recent_xr) - 32]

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
        elif x_vec is not None and ferr_f > 0.40 * base_err and self._familiar_obs:
            xv = np.asarray(x_vec, dtype=np.float64).ravel()
            if np.all(np.isfinite(xv)):
                scale = max(sqrt(float(max(len(xv), 1))), 1.0)
                fam = np.asarray(self._familiar_obs, dtype=np.float64)
                dists = np.linalg.norm(fam - xv[None, :], axis=1)
                idx_min = int(np.argmin(dists))
                if float(dists[idx_min]) < 0.35 * scale:
                    self._familiar_obs.pop(idx_min)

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

    def record_think_outcome(self, succeeded: bool, *, penalty: float = 1.0) -> None:
        """Track whether a divergent think episode actually produced useful capability."""
        if succeeded:
            self._unproductive_streak = 0.0
        else:
            self._unproductive_streak += float(penalty)

    def has_bimodal_tail_residual(self) -> bool:
        """Detect structured heavy-tail residuals (mostly mastered, localized high-error subset)."""
        if len(self._settled_errs) < 16 or not self.agent.graph.active_nodes(self.port):
            return False
        base_err = max(float(self.agent.graph.port_base_err_ema.get(self.port, 1.0)), 0.05)
        arr = np.asarray(self._settled_errs[-32:], dtype=np.float64)
        low_frac = float(np.mean(arr <= 0.20 * base_err))
        obs = self.observe()
        return bool(
            low_frac >= 0.25
            and obs["int_tail_err"] >= 0.85
            and obs["int_tail_err"] >= 2.0 * max(obs["int_err_ratio"], 0.10)
        )

    def record_rest(self, decay: float = 0.35) -> None:
        """Refractory cooldown during rest blocks so prior fatigue can subside."""
        eff_decay = max(float(decay), 0.70) if self.has_bimodal_tail_residual() else float(decay)
        self._unproductive_streak = max(0.0, self._unproductive_streak - eff_decay)


class MetaControlAgent:
    """Slow-timescale meta-controller backed by its own ``UnifiedSelfGrowingAgent``."""

    def __init__(self, config: MetaControlConfig | None = None) -> None:
        from .agent import UnifiedSelfGrowingAgent

        self.config = config or MetaControlConfig()
        self.rng = np.random.default_rng(self.config.seed + 31337)
        bound = 1.0 if self.config.decision_target else self.config.voc_clip
        kcfg = UnifiedKernelConfig(
            min_shadow_trials=self.config.meta_shadow_trials,
            consolidate_min_uses=self.config.meta_consolidate_uses,
            max_active_per_port=3,
            min_shadow_rel_err_drop=0.05,
            min_shadow_win_rate=0.60,
            lcb_z=0.8,
            output_bounds=(("meta_voc", -bound, bound),) if isfinite(bound) and bound > 0.0 else (),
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
            sparse_inputs=True,
        )
        self.meta_agent.editor.non_temporal_ports.add("meta_voc")
        self.meta_agent.editor.balanced_sign_ports.add("meta_voc")
        self._open_decisions: Dict[str, int] = {}
        self._long_keys: set[int] = set()
        self._pending_bursts: Dict[str, List[_ThinkWindow]] = {}
        self._probe_bursts: Dict[str, List[_ThinkWindow]] = {}
        self._window_clock: Dict[str, int] = {}
        self._probe_sources: Dict[int, Tuple[int, set[str]]] = {}
        self.settled_count: int = 0
        self.pos_count: int = 0
        self.neg_count: int = 0
        self.noise_neg_count: int = 0
        self.fam_neg_count: int = 0
        self._meta_sign_hits: List[float] = []
        self._meta_surprise_streak: int = 0
        self._in_steady_state: bool = False
        self.meta_edits_suppressed: int = 0
        self.meta_edits_woken: int = 0
        self._replay_frames: List[Tuple[Dict[str, float], float]] = []

    def _record_replay_frame(self, obs: Mapping[str, float], scaled_y: float) -> None:
        """Retain bounded 4-quadrant replay frames from continuous experience without task labels."""
        clean_obs = {k: float(obs.get(k, 0.0)) for k in INTERNAL_FEATURE_NAMES}
        y = float(scaled_y)

        q_new = _classify_meta_quadrant(clean_obs, y)
        same_q = [i for i, (fo, fv) in enumerate(self._replay_frames) if _classify_meta_quadrant(fo, fv) == q_new]
        if len(same_q) >= 16:
            del self._replay_frames[same_q[0]]
        self._replay_frames.append((clean_obs, y))
        if len(self._replay_frames) > 64:
            counts = Counter(_classify_meta_quadrant(fo, fv) for fo, fv in self._replay_frames)
            dom_q = max(counts.items(), key=lambda kv: kv[1])[0]
            for idx_r, (fo, fv) in enumerate(self._replay_frames):
                if _classify_meta_quadrant(fo, fv) == dom_q:
                    del self._replay_frames[idx_r]
                    break

    def _eval_node_on_replay(self, nid: str) -> Optional[Tuple[float, float]]:
        """Evaluate ``nid`` (pure read-only) on continuous multi-quadrant replay memory."""
        graph = self.meta_agent.graph
        if nid not in graph.nodes or not self._replay_frames:
            return None
        order: List[str] = []
        seen: set[str] = set()

        def _collect(cur: str) -> bool:
            if cur in graph.input_names:
                return True
            if cur in seen:
                return True
            nd = graph.nodes.get(cur)
            if nd is None or nd.status == "archived":
                return False
            for d in nd.deps:
                if not _collect(d):
                    return False
            seen.add(cur)
            order.append(cur)
            return True

        if not _collect(nid):
            return None
        errs: List[float] = []
        hits = 0
        for obs, y in self._replay_frames:
            nmap = dict(obs)
            ok = True
            for cur_id in order:
                nd = graph.nodes[cur_id]
                val, _ = graph.evaluate_node_forward(nd, nmap, trace=False)
                if val is None or not isfinite(val):
                    ok = False
                    break
                nmap[cur_id] = float(val)
            if not ok or nid not in nmap:
                return None
            pred = self.meta_agent.kernel.bounded("meta_voc", float(nmap[nid]))
            errs.append(abs(y - pred))
            if (pred > 0.0) == (y > 0.0):
                hits += 1
        return float(np.mean(errs)), float(hits) / float(len(self._replay_frames))

    def _evict_for_capacity(self) -> None:
        """Preserve labeled 4-quadrant diversity by evicting unlabeled frames first, else dominant quadrant."""
        hist = self.meta_agent.graph.history
        cap = self.meta_agent.graph.max_history
        if len(hist) < cap or cap < 8:
            return
        for idx_h, frame_h in enumerate(hist):
            if "meta_voc" not in frame_h.targets:
                del hist[idx_h]
                return
        counts = Counter(_meta_frame_quadrant(f) for f in hist)
        dominant_q = max(counts.items(), key=lambda kv: kv[1])[0]
        for idx_h, frame_h in enumerate(hist):
            if _meta_frame_quadrant(frame_h) == dominant_q:
                del hist[idx_h]
                return

    def reset_bursts(self) -> None:
        """Clear transient per-port bursts before reusing this controller on a new task."""
        for key in self._long_keys:
            self.meta_agent.kernel.discard_deferred(key)
        self._long_keys.clear()
        for key in self._open_decisions.values():
            self.meta_agent.kernel.discard_deferred(key)
        self._open_decisions.clear()
        for queues in (self._pending_bursts, self._probe_bursts):
            for burst in queues.values():
                for _, _, key in burst:
                    if key is not None:
                        self.meta_agent.kernel.discard_deferred(key)
        self._pending_bursts.clear()
        self._probe_bursts.clear()
        self._window_clock.clear()
        self._probe_sources.clear()

    def start_window(self, port: str, obs: Mapping[str, float]) -> float:
        """Commit to the forecast that will actually govern this window."""
        self._window_clock[port] = self._window_clock.get(port, 0) + 1
        self._expire_probes(port)
        previous = self._open_decisions.pop(port, None)
        if previous is not None:  # Idle or skipped window with no label
            self.meta_agent.kernel.discard_deferred(previous)
        frozen = self.meta_agent.predict(obs)
        self._open_decisions[port] = self.meta_agent.kernel.defer(frozen)
        return float(frozen.formal_preds["meta_voc"])

    def decision_rule(self, port: str) -> Optional[str]:
        """An active but abstaining rule did not authorize this decision."""
        key = self._open_decisions.get(port)
        return self.meta_agent.kernel._deferred[key].chosen if key is not None else None

    def _take_window(self, port: str, obs: Mapping[str, float], cost: float) -> _ThinkWindow:
        # Standalone callers can record costs directly without a plasticity controller.
        if port not in self._open_decisions:
            self.start_window(port, obs)
        return ({k: float(obs.get(k, 0.0)) for k in INTERNAL_FEATURE_NAMES}, float(cost),
                self._open_decisions.pop(port))

    def _resume_window(self, obs: Mapping[str, float], key: Optional[int]) -> FrozenStep:
        if key is None:  # Legacy checkpoint contains only the observation and cost.
            return self.meta_agent.predict(obs)
        return self.meta_agent.kernel.resume_delayed(key)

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

        if meta_frozen.chosen_nodes["meta_voc"] is not None:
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
        if self.meta_agent.kernel._pending is not meta_frozen:
            raise RuntimeError("F1 violation: settle_decision() requires the active forecast")
        if did_think and realized_voc is not None and isfinite(float(realized_voc)):
            scaled = _scale_voc(float(realized_voc), self.config.symlog_scale, self.config.voc_clip)
            if self.config.decision_target and self.config.voc_clip > 0.0:
                # This policy decides both whether to spend and how much to spend.
                # Give equal weight to the net payoff's sign and bounded magnitude.
                # Evaluate both only after discounting and charging the actual cost.
                scaled = 0.5 * (float(np.sign(realized_voc)) + scaled / self.config.voc_clip)
            self.settled_count += 1
            nv = meta_frozen.node_values
            q_cur = _classify_meta_quadrant(nv, scaled)
            if scaled > 0.0:
                self.pos_count += 1
            elif scaled < 0.0:
                self.neg_count += 1
                if q_cur == "neg_noise":
                    self.noise_neg_count += 1
                else:
                    self.fam_neg_count += 1
            self._evict_for_capacity()

            eff_allow_edits = bool(allow_meta_edits)
            if self.config.steady_state_gate and self.meta_agent.graph.consolidated_nodes("meta_voc"):
                pred_voc = float(meta_frozen.formal_preds["meta_voc"])
                sign_ok = (pred_voc > 0.0) == (scaled > 0.0)
                self._meta_sign_hits.append(1.0 if sign_ok else 0.0)
                if len(self._meta_sign_hits) > 16:
                    del self._meta_sign_hits[: len(self._meta_sign_hits) - 16]
                self._meta_surprise_streak = 0 if sign_ok else self._meta_surprise_streak + 1
                steady_now = (
                    self.pos_count >= 4
                    and self.neg_count >= 4
                    and len(self._meta_sign_hits) >= 10
                    and (sum(self._meta_sign_hits) / len(self._meta_sign_hits)) >= self.config.steady_sign_acc
                    and self._meta_surprise_streak < self.config.wake_surprise_streak
                )
                if self._in_steady_state and not steady_now:
                    self.meta_edits_woken += 1
                self._in_steady_state = steady_now
                # Direct F1 surprise on localized tail/conf_gap overrides steady suppression
                tail_surprise = q_cur == "pos_tail" and pred_voc <= 0.0
                if tail_surprise and eff_allow_edits:
                    self.meta_edits_woken += 1
                elif eff_allow_edits and steady_now:
                    eff_allow_edits = False
                    self.meta_edits_suppressed += 1

            prev_cons = list(self.meta_agent.graph.consolidated_nodes("meta_voc").keys())
            rep = self.meta_agent.settle(
                meta_frozen,
                {"meta_voc": scaled},
                allow_edits=eff_allow_edits,
            )
            rep["realized_voc"] = float(realized_voc)
            rep["predicted_voc"] = float(meta_frozen.formal_preds["meta_voc"])
            rep["target_voc"] = scaled
            self._record_replay_frame(meta_frozen.node_values, scaled)
            if prev_cons and len(self._replay_frames) >= 16:
                graph = self.meta_agent.graph
                surv_stats: List[Tuple[float, float]] = []
                for cid in prev_cons:
                    if cid in graph.active_nodes("meta_voc"):
                        st = self._eval_node_on_replay(cid)
                        if st is not None:
                            surv_stats.append(st)
                if surv_stats:
                    best_cons_mae = min(s[0] for s in surv_stats)
                    best_cons_sign = max(s[1] for s in surv_stats)
                    changed_topo = False
                    if best_cons_sign >= 0.72:
                        for pnid in rep.get("promoted", ()):
                            pnd = graph.nodes.get(pnid)
                            if pnd is None or not pnd.is_active:
                                continue
                            pst = self._eval_node_on_replay(pnid)
                            if pst is None or pst[1] < best_cons_sign - 0.08 or pst[0] > best_cons_mae * 1.25 + 0.10:
                                pnd.status = "archived"
                                changed_topo = True
                    best_active_sign = best_cons_sign
                    for aid in graph.active_nodes("meta_voc"):
                        ast = self._eval_node_on_replay(aid)
                        if ast is not None and ast[1] > best_active_sign:
                            best_active_sign = ast[1]
                    for dnid in rep.get("demoted", ()):
                        if dnid not in prev_cons:
                            continue
                        dnd = graph.nodes.get(dnid)
                        if dnd is None or dnd.status != "dormant":
                            continue
                        dst = self._eval_node_on_replay(dnid)
                        if dst is not None and dst[1] >= 0.78 and dst[1] > best_active_sign:
                            dnd.status = "consolidated"
                            dnd.bad_streak = 0
                            best_active_sign = dst[1]
                            changed_topo = True
                    if changed_topo:
                        graph.invalidate_topo()
            return rep
        self._evict_for_capacity()
        return self.meta_agent.settle(meta_frozen, {}, allow_edits=False)

    def _settle_burst_with_royalty(
        self,
        burst: List[_ThinkWindow],
        royalty_gain: float,
        *,
        allow_meta_edits: bool,
    ) -> List[Dict[str, Any]]:
        """Backflow ``royalty_gain`` over ``burst`` in chronological order and clear it."""
        reports: List[Dict[str, Any]] = []
        m = len(burst)
        for idx, (obs_j, cost_j, key) in enumerate(burst):
            age = m - 1 - idx
            share = float(royalty_gain) * (float(self.config.credit_decay) ** age)
            fr = self._resume_window(obs_j, key)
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

    def record_probe_pending(
        self,
        int_obs: Mapping[str, float],
        *,
        edit_cost: float,
        burst_key: str = "default",
        candidate_ids: Sequence[str] = (),
    ) -> None:
        """Keep one receipt per probe, tied to exactly the candidates it proposed.

        Unattributed standalone probes can expire, but never collect generic port income.
        """
        ids = set(candidate_ids)
        for _, _, existing in self._probe_bursts.get(burst_key, ()):
            if existing is not None and ids.intersection(self._probe_sources[existing][1]):
                raise ValueError("A candidate already belongs to an outstanding probe")
        if not candidate_ids and burst_key not in self._open_decisions:
            # Auxiliary callers can attach a probe to a window without starting a second one.
            fr = self.meta_agent.predict(int_obs)
            self._open_decisions[burst_key] = self.meta_agent.kernel.defer(fr)
        window = self._take_window(burst_key, int_obs, edit_cost)
        key = window[2]
        assert key is not None
        self._probe_sources[key] = (self._window_clock.get(burst_key, 0), ids)
        pburst = self._probe_bursts.setdefault(burst_key, [])
        pburst.append(window)
        self._expire_probes(burst_key)

    def _expire_probes(self, port: str) -> None:
        burst = self._probe_bursts.get(port, [])
        win = max(1, int(self.config.credit_window))
        now = self._window_clock.get(port, 0)
        while burst:
            key = burst[0][2]
            born, _ = self._probe_sources.get(key, (now - win - 1, set()))
            if len(burst) <= win and now - born <= win:
                break
            burst.pop(0)
            if key is not None:
                self._probe_sources.pop(key, None)
                self.meta_agent.kernel.discard_deferred(key)

    def resolve_probes(
        self, port: str, gains: Mapping[str, float], remaining: set[str], *, allow_meta_edits: bool = True,
    ) -> List[Dict[str, Any]]:
        """Settle matched proposals once. Discard failed, retired and expired trials."""
        burst = self._probe_bursts.get(port, [])
        reports = []
        for window in list(burst):
            key = window[2]
            if key is None:
                continue
            _, sources = self._probe_sources[key]
            matched = sources.intersection(gains)
            if not matched and sources.intersection(remaining):
                sources.intersection_update(remaining)
                continue
            burst.remove(window)
            self._probe_sources.pop(key)
            gain = sum(gains[eid] for eid in sorted(matched))
            if gain > 0.0:
                reports.extend(self._settle_burst_with_royalty([window], gain, allow_meta_edits=allow_meta_edits))
            else:
                self.meta_agent.kernel.discard_deferred(key)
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
        burst.append(self._take_window(burst_key, int_obs, edit_cost))
        reports: List[Dict[str, Any]] = []

        if royalty_gain > 0.0:
            reports.extend(
                self._settle_burst_with_royalty(burst, royalty_gain, allow_meta_edits=allow_meta_edits)
            )
            return reports
        if is_mastered:
            return self._settle_burst_with_royalty(burst, 0.0, allow_meta_edits=allow_meta_edits)
        win = max(1, int(self.config.credit_window))
        exhausted = float(int_obs.get("int_fail_streak", 0.0)) >= 0.75
        while len(burst) >= win:
            obs_old, cost_old, key = burst.pop(0)
            if not exhausted:
                if key is not None:
                    self.meta_agent.kernel.discard_deferred(key)
                continue
            fr = self._resume_window(obs_old, key)
            reports.append(
                self.settle_decision(
                    fr,
                    did_think=True,
                    realized_voc=-float(self.config.cost_weight) * cost_old,
                    allow_meta_edits=allow_meta_edits,
                )
            )
        return reports

    def flush_exhausted_bursts(
        self,
        *,
        min_fail_streak: float = 0.75,
        allow_meta_edits: bool = False,
    ) -> List[Dict[str, Any]]:
        """Settle unresolved high-fail-streak tail bursts as negative VOC before switching tasks."""
        reports: List[Dict[str, Any]] = []
        for k in list(self._pending_bursts.keys()):
            burst = self._pending_bursts.get(k, [])
            if not burst:
                continue
            latest_obs = burst[-1][0]
            if float(latest_obs.get("int_fail_streak", 0.0)) < float(min_fail_streak):
                continue
            while burst:
                obs_j, cost_j, key = burst.pop(0)
                # Exhaustion determines when to settle, never which inputs to learn from.
                fr = self._resume_window(obs_j, key)
                reports.append(
                    self.settle_decision(
                        fr,
                        did_think=True,
                        realized_voc=-float(self.config.cost_weight) * cost_j,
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
        reports: List[Dict[str, Any]] = []
        burst = self._pending_bursts.get(burst_key, [])
        if burst:
            reports.extend(self._settle_burst_with_royalty(burst, royalty_gain, allow_meta_edits=allow_meta_edits))
        return reports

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
                obs_old, cost_old, key = burst.pop(0)
                fr = self._resume_window(obs_old, key)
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
        cloned.reset_bursts()
        cloned.config = replace(self.config, seed=self.config.seed + seed_offset)
        cloned.rng = np.random.default_rng(cloned.config.seed + 10007)
        return cloned

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Persist this meta-controller as a versioned JSON checkpoint."""
        from .checkpoint import save_checkpoint

        return save_checkpoint(self, path)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "MetaControlAgent":
        """Load a saved ``MetaControlAgent`` (or extract one from a full agent checkpoint)."""
        from .checkpoint import load_meta_checkpoint

        return load_meta_checkpoint(path)


_AUDIT_PROBES: Dict[str, Dict[str, float]] = {
    "familiar_converged": {
        "int_err_ratio": 0.02,
        "int_surprise": 0.40,
        "int_disagreement": 0.02,
        "int_novelty": 0.05,
        "int_fail_streak": 0.00,
        "int_has_active": 1.00,
        "int_tail_err": 0.05,
        "int_acc_rate": 0.95,
        "int_conf_gap": 0.03,
        "int_res_struct": 0.00,
    },
    "novel_unsolved": {
        "int_err_ratio": 1.00,
        "int_surprise": 1.80,
        "int_disagreement": 0.60,
        "int_novelty": 0.90,
        "int_fail_streak": 0.00,
        "int_has_active": 0.00,
        "int_tail_err": 1.40,
        "int_acc_rate": 0.05,
        "int_conf_gap": 0.40,
        "int_res_struct": 0.85,
    },
    "tail_unsolved": {
        "int_err_ratio": 0.15,
        "int_surprise": 1.50,
        "int_disagreement": 0.30,
        "int_novelty": 0.50,
        "int_fail_streak": 0.00,
        "int_has_active": 1.00,
        "int_tail_err": 1.80,
        "int_acc_rate": 0.70,
        "int_conf_gap": 1.65,
        "int_res_struct": 0.70,
    },
    "mid_unconverged": {
        "int_err_ratio": 0.45,
        "int_surprise": 1.00,
        "int_disagreement": 0.25,
        "int_novelty": 0.25,
        "int_fail_streak": 0.00,
        "int_has_active": 1.00,
        "int_tail_err": 0.75,
        "int_acc_rate": 0.30,
        "int_conf_gap": 0.45,
        "int_res_struct": 0.70,
    },
    "noise_exhausted": {
        "int_err_ratio": 1.00,
        "int_surprise": 1.00,
        "int_disagreement": 0.10,
        "int_novelty": 0.30,
        "int_fail_streak": 1.50,
        "int_has_active": 0.00,
        "int_tail_err": 1.20,
        "int_acc_rate": 0.12,
        "int_conf_gap": 0.45,
        "int_res_struct": 0.00,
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
    voc_mid = vocs["mid_unconverged"]
    voc_noise = vocs["noise_exhausted"]
    causal_nov_gt_fam = bool(voc_nov > 0.0 and voc_fam < voc_nov and voc_fam <= 0.05)
    causal_nov_gt_noise = bool(voc_nov > voc_noise)
    healthy_4quad = bool(causal_nov_gt_fam and voc_noise < 0.0 and voc_nov > voc_noise)
    return {
        "has_rules": True,
        "voc_familiar": round(voc_fam, 4),
        "voc_novel": round(voc_nov, 4),
        "voc_tail": round(voc_tail, 4),
        "voc_mid": round(voc_mid, 4),
        "voc_noise": round(voc_noise, 4),
        "causal_novel_gt_familiar": causal_nov_gt_fam,
        "causal_novel_gt_noise": causal_nov_gt_noise,
        "healthy_sign": causal_nov_gt_fam,
        "healthy_4quad": healthy_4quad,
        "healthy_all": bool(healthy_4quad and voc_mid > 0.0 and voc_tail > 0.0),
    }


@dataclass(frozen=True)
class SelfPlasticityConfig:
    """Configuration for the Tape-grown continuous ``act_plasticity`` internal knob."""

    window_steps: int = 6
    cost_weight: float = 0.50
    royalty_horizon: float = 7.0
    window_think_rent: float = 0.12
    task_value_weight: float = 2.0
    probe_eps: float = 0.08
    min_meta_history: int = 16
    meta_shadow_trials: int = 4
    meta_consolidate_uses: int = 8
    steady_state_gate: bool = True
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
            shared_meta.flush_exhausted_bursts(allow_meta_edits=False)
            shared_meta.reset_bursts()
            self.meta = shared_meta
        else:
            self.meta = MetaControlAgent(
                MetaControlConfig(
                    cost_weight=self.config.cost_weight,
                    royalty_horizon=self.config.royalty_horizon,
                    voc_clip=2.0,
                    probe_eps=self.config.probe_eps,
                    min_meta_history=self.config.min_meta_history,
                    meta_shadow_trials=self.config.meta_shadow_trials,
                    meta_consolidate_uses=self.config.meta_consolidate_uses,
                    credit_window=6,
                    credit_decay=0.90,
                    steady_state_gate=self.config.steady_state_gate,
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
        self._win_proposed: Dict[str, set[str]] = {p: set() for p in monitored_ports}
        # Retain ownership until each shadow resolves even if its receipt expires.
        self._probe_owned: Dict[str, set[str]] = {p: set() for p in monitored_ports}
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
        self._win_obs[port] = dict(int_obs)
        pred_voc = self.meta.start_window(port, int_obs)
        if self.meta.decision_rule(port) is not None:
            if pred_voc <= 0.0:
                if (not mon.is_converged()) and self.config.probe_eps > 0.0:
                    eff_eps = (
                        min(0.35, max(self.config.probe_eps, 0.25))
                        if mon.has_bimodal_tail_residual()
                        else self.config.probe_eps
                    )
                    book = self.agent.long_credit
                    if (book is not None and port not in book.tested_ports
                            and not book.windows.get(port) and not int_obs["int_has_active"]):
                        # An inherited prediction of no value has not yet had
                        # a local trial. Reuse the existing cold-start budget
                        # until real work is in flight. Idle is never a label.
                        eff_eps = max(eff_eps, self.meta.config.cold_start_prob)
                    if self.rng.random() < eff_eps:
                        self._win_is_probe[port] = True
                        return 0.75
                return 0.0
            return float(0.25 + 0.75 * tanh(float(np.clip(pred_voc, 0.0, 10.0)) / 1.25))
        if mon.is_converged():
            return 0.0 if self.rng.random() < 0.65 else 0.45
        return 0.45 if self.rng.random() < 0.45 else 0.85

    def record_task_feedback(self, port: str, delta_task_util: float) -> None:
        """Attribute bounded dimensionless closed-loop episode utility deltas back to ``port``."""
        if port in self._win_task_bonus:
            updated = self._win_task_bonus[port] + float(delta_task_util) * self.config.task_value_weight
            self._win_task_bonus[port] = float(np.clip(updated, -0.5, 1.0))

    def note_proposal(self, port: str, candidate_id: str) -> None:
        """Associate an edit with the decision that actually produced it."""
        self._win_proposed[port].add(candidate_id)

    def control_state(self, port: str) -> Dict[str, float]:
        """Read the decision-time signals and applied control without another prediction."""
        obs = self._win_obs[port]
        return {
            **(self.monitors[port].observe() if obs is None else obs),
            "plasticity": self.plasticity[port],
            "is_probe": float(self._win_is_probe[port]),
        }

    def begin_step(
        self,
        port: str,
        x_vec: Optional[Sequence[float] | np.ndarray],
        frozen: FrozenStep,
        settle_report: Mapping[str, Any],
    ) -> float:
        """Capture window-start F1 state and accumulate step outcome before port edits run."""
        mon = self.monitors[port]
        if self._win_steps[port] == 0:
            if self._win_obs[port] is None:  # Bootstrap before any previous window exists.
                self._win_obs[port] = mon.observe(x_vec)
                self.meta.start_window(port, self._win_obs[port])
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
        return self.plasticity[port]

    def finish_step(
        self,
        port: str,
        x_vec: Optional[Sequence[float] | np.ndarray],
        *,
        allow_meta_edits: bool = True,
    ) -> None:
        """Advance reflection window AFTER current-step edits and settle delayed VOC if closed."""
        mon = self.monitors[port]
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
            if self.agent.long_credit is not None:
                self.agent.long_credit.finish_window(self, port, edit_cost, allow_meta_edits)
                self._win_promoted_nids[port].clear()
                self._win_promoted_pids[port].clear()
                self._advance_control(port, mon, x_vec)
                self._record_plasticity(u)
                return
            base_err = max(float(self.agent.graph.port_base_err_ema.get(port, 1.0)), 0.05)
            gains: Dict[str, float] = {}
            new_nids = (set(self.agent.graph.active_nodes(port).keys()) | self._win_promoted_nids[port]) - self._credited_nids
            for nid in new_nids:
                self._credited_nids.add(nid)
                nd = self.agent.graph.nodes.get(nid)
                if nd is None or nd.origin_ref.lane == "review":
                    continue
                self.total_promotions_credited += 1
                if nd.live_uses > 0:
                    mg = nd.live_gain_sum / nd.live_uses
                elif nd.shadow_trials > 0:
                    mg = nd.mean_shadow_util_gain
                else:
                    mg = 0.0
                rel_mg = min(max(mg / base_err, 0.0), 1.5)
                gains[nid] = rel_mg * self.config.royalty_horizon

            new_pids = (set(self.agent.graph.memory.active_policies(port).keys()) | self._win_promoted_pids[port]) - self._credited_pids
            for pid in new_pids:
                self._credited_pids.add(pid)
                pol = self.agent.graph.memory.policies.get(pid)
                if pol is None or pol.origin_ref.lane == "review":
                    continue
                self.total_promotions_credited += 1
                if pol.live_gains:
                    mg = float(np.mean(pol.live_gains))
                elif pol.shadow_gains:
                    mg = float(np.mean(pol.shadow_gains))
                else:
                    mg = 0.0
                rel_mg = min(max(mg / base_err, 0.0), 1.5)
                gains[pid] = rel_mg * self.config.royalty_horizon

            self._win_promoted_nids[port].clear()
            self._win_promoted_pids[port].clear()
            pending = set(self.agent.graph.shadow_nodes(port)) | set(self.agent.graph.memory.shadow_policies(port))
            if self.agent.kernel.retention is not None:
                pending.difference_update(self.agent.kernel.retention.pending)
            proposed = self._win_proposed[port]
            owned = self._probe_owned[port]
            probe_gains = {eid: gains.pop(eid) for eid in sorted(owned.intersection(gains))}
            paid = self.meta.resolve_probes(port, probe_gains, pending, allow_meta_edits=allow_meta_edits)
            if paid:
                mon.record_think_outcome(True)
            owned.intersection_update(pending)
            if is_probe:
                # A previous ordinary edit that happens to mature during a probe
                # belongs to the ordinary queue, never to the exploratory window.
                ordinary = sum(gains.pop(eid) for eid in sorted(gains.keys() - proposed))
                if ordinary > 0.0:
                    self.meta.credit_pending_burst(ordinary, allow_meta_edits=allow_meta_edits, burst_key=port)
                pending.intersection_update(proposed)
                owned.update(pending)
            proposed.clear()
            royalty_gain = sum(gains.values())
            task_bonus = self._win_task_bonus[port]
            self._win_task_bonus[port] = 0.0

            if u >= 0.20:
                actually_worked = (edit_cost > 1e-9) or (royalty_gain > 0.0) or (abs(task_bonus) > 1e-9)
                if task_bonus >= 0.0:
                    total_royalty = royalty_gain + task_bonus
                    eff_edit_cost = edit_cost + self.config.window_think_rent
                else:
                    total_royalty = royalty_gain
                    eff_edit_cost = (
                        edit_cost
                        + self.config.window_think_rent
                        + (-task_bonus) / max(self.config.cost_weight, 1e-6)
                    )

                if actually_worked:
                    has_pending_shadow = bool(pending)
                    # Strict F1 causality: use decision-time window-start observation and mastery status!
                    win_obs = self._win_obs[port] or mon.observe(x_vec)
                    if total_royalty > 0.0:
                        mon.record_think_outcome(True)
                    elif was_rejected or (not has_pending_shadow):
                        partial_mastery = (
                            win_obs.get("int_acc_rate", 0.0) >= 0.25
                            and win_obs.get("int_conf_gap", 0.0) >= 0.70
                        )
                        mon.record_think_outcome(False, penalty=(0.25 if partial_mastery else 1.0))

                    is_mast = bool(
                        win_obs.get("int_has_active", 0.0) >= 0.5
                        and win_obs.get("int_err_ratio", 1.0) <= 0.15
                        and win_obs.get("int_tail_err", 1.0) <= 0.45
                    )
                    if is_probe and total_royalty > 0.0:
                        # An immediate probe success owns its own reward, too.
                        current = self.meta._take_window(port, win_obs, eff_edit_cost)
                        self.meta._settle_burst_with_royalty(
                            [current], total_royalty, allow_meta_edits=allow_meta_edits,
                        )
                        should_settle = False
                    elif total_royalty > 0.0:
                        should_settle = True
                    elif is_probe:
                        if has_pending_shadow:
                            self.meta.record_probe_pending(
                                win_obs, edit_cost=eff_edit_cost, burst_key=port, candidate_ids=sorted(pending),
                            )
                        else:
                            self.skipped_confirmed_probes += 1
                        should_settle = False
                    elif (
                        win_obs["int_fail_streak"] >= 1.25
                        and self.meta.noise_neg_count >= max(24, 2 * self.meta.pos_count)
                        and self.rng.random() >= 0.15
                    ):
                        should_settle = False
                        self.throttled_saturated_negatives += 1
                    elif (
                        is_mast
                        and self.meta.fam_neg_count >= max(24, 2 * self.meta.pos_count)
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
                            is_mastered=is_mast,
                            allow_meta_edits=allow_meta_edits,
                            burst_key=port,
                        )
                else:
                    self.skipped_zero_work_windows += 1
            else:
                if royalty_gain > 0.0:
                    mon.record_think_outcome(True)
                    self.meta.credit_pending_burst(
                        royalty_gain,
                        allow_meta_edits=allow_meta_edits,
                        burst_key=port,
                    )
                else:
                    mon.record_rest()

            self._advance_control(port, mon, x_vec)
        self._record_plasticity(u)

    def _advance_control(self, port, mon, x_vec):
        self.plasticity[port] = self._next_plasticity(port, mon.observe(x_vec))
        self._win_steps[port] = 0
        self._win_ledger_start[port] = len(self.agent.kernel.ledger.ordered_refs)

    def _record_plasticity(self, u):
        if u < 0.20:
            self.idle_steps += 1
        elif u < 0.65:
            self.local_steps += 1
        else:
            self.deep_steps += 1

    def on_settle(
        self,
        port: str,
        x_vec: Optional[Sequence[float] | np.ndarray],
        frozen: FrozenStep,
        settle_report: Mapping[str, Any],
    ) -> float:
        """Record settled step, settle delayed VOC at window end, and return continuous plasticity."""
        if self._win_is_probe[port] and self._win_steps[port] == 0:
            # Standalone callers hand off an already-issued trial with its first observation.
            for pool in (self.agent.graph.shadow_nodes(port), self.agent.graph.memory.shadow_policies(port)):
                self._win_proposed[port].update(
                    eid for eid, entity in pool.items() if entity.created_step == frozen.step
                )
        u = self.begin_step(port, x_vec, frozen, settle_report)
        self.finish_step(port, x_vec)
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
            "meta_steady": self.meta._in_steady_state,
            "meta_edits_suppressed": self.meta.meta_edits_suppressed,
            "meta_edits_woken": self.meta.meta_edits_woken,
            "meta_sign_acc": (
                round(sum(self.meta._meta_sign_hits) / len(self.meta._meta_sign_hits), 3)
                if self.meta._meta_sign_hits
                else None
            ),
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
