"""Task-agnostic, persistent foundational LearningCore (v4.7).

Combines three domain-free components grown purely under F1-F5 mechanics:
  1. ``MetaControlAgent``        : When to think, refine locally, or idle (via Tape VOC).
  2. ``ContextualMetaStrategy``  : Which edit family fits the current error/residual shape.
  3. ``LiftedMotifBank``         : De-identified structural algebraic motifs lifted from
                                   proven consolidated circuits for rapid cross-task reuse.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from math import exp, isfinite, sqrt
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..operators import ExprNode
from .graph import UnifiedGraph
from .metacontrol import MetaControlAgent, MetaControlConfig, audit_meta_rules


LEARNING_CORE_FORMAT = "algo_core.self_growing.v4.learning_core"
LEARNING_CORE_VERSION = 1

EDIT_CONTEXT_NAMES: Tuple[str, ...] = (
    "bias",
    "has_active",
    "err_ratio",
    "bimodal_tail",
    "temporal_ac",
    "tail_excess",
)

STRATEGY_ACTIONS: Tuple[str, ...] = (
    "compose",
    "branch",
    "wire_prev",
    "tune",
    "cultivate_memory",
)

_PURE_ALGEBRAIC_OPS = frozenset({"add", "sub", "mul", "div", "sq", "abs", "neg", "max2", "min2"})
_NONLINEAR_ALGEBRAIC_OPS = frozenset({"abs", "sq", "mul", "div", "max2", "min2"})
_COMMUTATIVE_OPS = frozenset({"add", "mul", "max2", "min2"})


def _has_nonlinear_op(expr: ExprNode) -> bool:
    if expr.kind != "call":
        return False
    if str(expr.value) in _NONLINEAR_ALGEBRAIC_OPS:
        return True
    return any(_has_nonlinear_op(a) for a in expr.args)


def _enc_expr_node(expr: ExprNode) -> Dict[str, Any]:
    val = float(expr.value) if expr.kind == "const" else (int(expr.value) if expr.kind == "param" else str(expr.value))
    return {
        "kind": str(expr.kind),
        "value": val,
        "args": [_enc_expr_node(a) for a in expr.args],
    }


def _dec_expr_node(data: Mapping[str, Any]) -> ExprNode:
    kind = str(data["kind"])
    raw_val = data["value"]
    val: Any = float(raw_val) if kind == "const" else (int(raw_val) if kind == "param" else str(raw_val))
    args = tuple(_dec_expr_node(a) for a in data.get("args", ()))
    return ExprNode(kind=kind, value=val, args=args)


def compute_edit_context(
    graph: UnifiedGraph,
    port: str,
    monitor: Any = None,
) -> np.ndarray:
    """Compute bounded F1-causal diagnostic features from settled past residuals on ``port``."""
    has_active = 1.0 if graph.active_nodes(port) else 0.0
    base_err = max(float(graph.port_base_err_ema.get(port, 1.0)), 0.05)
    err_ema = float(graph.port_err_ema.get(port, base_err))
    err_ratio_raw = min(max(err_ema / base_err, 0.0), 2.0)
    err_ratio = 0.5 * err_ratio_raw

    port_frames = [f for f in graph.history[-32:] if port in f.targets]
    res_arr = np.asarray(
        [float(f.residuals.get(port, f.targets[port])) for f in port_frames],
        dtype=np.float64,
    )
    abs_arr = np.abs(res_arr)

    if len(abs_arr) >= 5:
        sorted_abs = np.sort(abs_arr)
        k_worst = max(1, len(sorted_abs) // 10)
        tail_ratio = min(max(float(np.mean(sorted_abs[-k_worst:])) / base_err, 0.0), 3.0)
    else:
        tail_ratio = err_ratio_raw

    if monitor is not None and hasattr(monitor, "has_bimodal_tail_residual"):
        bimodal_tail = 1.0 if monitor.has_bimodal_tail_residual() else 0.0
    elif len(abs_arr) >= 16 and has_active > 0.5:
        low_frac = float(np.mean(abs_arr <= 0.20 * base_err))
        bimodal_tail = (
            1.0
            if (low_frac >= 0.25 and tail_ratio >= 0.85 and tail_ratio >= 2.0 * max(err_ratio_raw, 0.10))
            else 0.0
        )
    else:
        bimodal_tail = 0.0

    recent_res = res_arr[-24:]
    if len(recent_res) >= 8 and float(np.std(recent_res)) > 1e-8:
        a = recent_res[:-1]
        b = recent_res[1:]
        sa = float(np.std(a))
        sb = float(np.std(b))
        if sa > 1e-8 and sb > 1e-8:
            corr = float(np.corrcoef(a, b)[0, 1])
            temporal_ac = min(max(corr, 0.0), 1.0) if isfinite(corr) else 0.0
        else:
            temporal_ac = 0.0
    else:
        temporal_ac = 0.0

    tail_excess = min(max((tail_ratio - err_ratio_raw) / 1.5, 0.0), 1.0)
    return np.asarray(
        [1.0, has_active, err_ratio, bimodal_tail, temporal_ac, tail_excess],
        dtype=np.float64,
    )


class ContextualMetaStrategy:
    """F1-F5 native contextual ROI learner backed by its own ``UnifiedSelfGrowingAgent``.

    Learns real symbolic ``Tape`` rules mapping ``EDIT_CONTEXT_NAMES`` to expected F4
    promotion ROI for each edit family in ``STRATEGY_ACTIONS``, with consolidated steady-state
    protection and pure F1 side-effect-free ``predict_scores``.
    """

    def __init__(self, *, lr: float = 0.15, l2: float = 0.01, seed: int = 0) -> None:
        from .agent import UnifiedSelfGrowingAgent
        from .kernel import UnifiedKernelConfig

        self.lr = float(lr)
        self.l2 = float(l2)
        self.seed = int(seed)
        self.dim = len(EDIT_CONTEXT_NAMES)
        kcfg = UnifiedKernelConfig(
            min_shadow_trials=5,
            consolidate_min_uses=10,
            max_active_per_port=2,
            min_shadow_util_gain=0.015,
            min_shadow_rel_err_drop=0.05,
            min_shadow_win_rate=0.58,
            lcb_z=0.7,
        )
        self.strategy_agent = UnifiedSelfGrowingAgent(
            EDIT_CONTEXT_NAMES,
            STRATEGY_ACTIONS,
            kernel_config=kcfg,
            min_history=14,
            max_history=256,
            memory_max_slots=0,
            seed=self.seed,
            stream="v4_meta_strategy",
            enable_self_meta=False,
            learning_core=None,
        )
        self.strategy_agent.editor.non_temporal_ports.update(STRATEGY_ACTIONS)
        self.strategy_agent.editor.isolate_target_ports = True
        self.strategy_agent.editor.balanced_sign_ports.update(STRATEGY_ACTIONS)
        self.pulls: Dict[str, int] = {a: 0 for a in STRATEGY_ACTIONS}
        self.wins: Dict[str, int] = {a: 0 for a in STRATEGY_ACTIONS}
        self._ctx_mean: Dict[str, np.ndarray] = {
            a: np.zeros(self.dim, dtype=np.float64) for a in STRATEGY_ACTIONS
        }
        self._sign_hits: Dict[str, List[float]] = {a: [] for a in STRATEGY_ACTIONS}
        self._surprise_streak: Dict[str, int] = {a: 0 for a in STRATEGY_ACTIONS}
        self._replay_frames: Dict[str, List[Tuple[Dict[str, float], float]]] = {
            a: [] for a in STRATEGY_ACTIONS
        }

    def _record_replay_frame(self, action: str, obs_map: Mapping[str, float], target: float) -> None:
        buf = self._replay_frames.setdefault(action, [])
        clean = {k: float(obs_map.get(k, 0.0)) for k in EDIT_CONTEXT_NAMES}
        y = float(target)
        pos_bucket = y > 0.0
        same_bucket = [i for i, (_, fv) in enumerate(buf) if (fv > 0.0) == pos_bucket]
        if len(same_bucket) >= 16:
            del buf[same_bucket[0]]
        buf.append((clean, y))
        if len(buf) > 32:
            del buf[0]

    def _eval_node_on_replay(self, action: str, nid: str) -> Optional[float]:
        buf = self._replay_frames.get(action, ())
        graph = self.strategy_agent.graph
        if nid not in graph.nodes or not buf:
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
        for obs, y in buf:
            nmap = dict(obs)
            for cur_id in order:
                nd = graph.nodes[cur_id]
                val, _ = graph.evaluate_node_forward(nd, nmap, trace=False)
                if val is None or not isfinite(val):
                    return None
                nmap[cur_id] = float(val)
            if nid not in nmap:
                return None
            errs.append(abs(y - float(nmap[nid])))
        return float(np.mean(errs)) if errs else None

    def total_pulls(self) -> int:
        return int(sum(self.pulls.values()))

    def _raw_score(self, x: np.ndarray, action: str) -> float:
        if self.pulls.get(action, 0) == 0:
            return 0.0
        graph = self.strategy_agent.graph
        kernel = self.strategy_agent.kernel
        node_map: Dict[str, float] = {
            nm: (float(x[i]) if isfinite(float(x[i])) else 0.0)
            for i, nm in enumerate(EDIT_CONTEXT_NAMES)
        }
        active_preds: Dict[str, float] = {}
        active_costs: Dict[str, float] = {}
        for nid in graph.active_topological_order():
            nd = graph.nodes[nid]
            if nd.target_port != action and nd.node_id not in kernel._active_upstream_refs():
                continue
            if not graph.all_deps_available(nd, node_map):
                continue
            val, run = graph.evaluate_node_forward(nd, node_map, trace=False)
            if val is not None and isfinite(val):
                node_map[nid] = val
                if nd.target_port == action:
                    active_preds[nid] = val
                    active_costs[nid] = run.cost * kernel.config.tape_step_cost
        if active_preds:
            cands = {nid: (active_preds[nid], active_costs[nid]) for nid in active_preds}
            pred, _, _ = kernel._select_port_incumbent(action, cands, float(graph.port_mean.get(action, 0.0)))
        else:
            bpred = float(graph.port_mean.get(action, 0.0))
            diff = x - self._ctx_mean.get(action, x)
            sq_dist = float(np.dot(diff, diff))
            pred = bpred * exp(-0.5 * sq_dist)
        return float(np.clip(pred, -1.0, 1.0)) if isfinite(pred) else 0.0

    def predict_scores(self, ctx: Sequence[float] | np.ndarray, actions: Sequence[str]) -> Dict[str, float]:
        """Pure side-effect-free F1 read over grown strategy ``Tape`` nodes."""
        x = np.asarray(ctx, dtype=np.float64).ravel()
        if len(x) != self.dim or not np.all(np.isfinite(x)):
            return {a: 0.0 for a in actions}
        graph = self.strategy_agent.graph
        kernel = self.strategy_agent.kernel
        want_set = set(actions)
        node_map: Dict[str, float] = {
            nm: float(x[i]) for i, nm in enumerate(EDIT_CONTEXT_NAMES)
        }
        active_preds: Dict[str, Dict[str, float]] = {a: {} for a in actions}
        active_costs: Dict[str, Dict[str, float]] = {a: {} for a in actions}
        for nid in graph.active_topological_order():
            nd = graph.nodes[nid]
            if not graph.all_deps_available(nd, node_map):
                continue
            val, run = graph.evaluate_node_forward(nd, node_map, trace=False)
            if val is not None and isfinite(val):
                node_map[nid] = val
                if nd.target_port in want_set:
                    active_preds[nd.target_port][nid] = val
                    active_costs[nd.target_port][nid] = run.cost * kernel.config.tape_step_cost

        out: Dict[str, float] = {}
        for a in actions:
            if self.pulls.get(a, 0) == 0:
                out[a] = 0.0
                continue
            if active_preds.get(a):
                cands = {nid: (active_preds[a][nid], active_costs[a][nid]) for nid in active_preds[a]}
                pred, _, _ = kernel._select_port_incumbent(a, cands, float(graph.port_mean.get(a, 0.0)))
            else:
                bpred = float(graph.port_mean.get(a, 0.0))
                diff = x - self._ctx_mean.get(a, x)
                pred = bpred * exp(-0.5 * float(np.dot(diff, diff)))
            out[a] = float(np.clip(pred, -1.0, 1.0)) if isfinite(pred) else 0.0
        return out

    def freeze_proposal(self, action: str, ctx: Sequence[float] | np.ndarray) -> int:
        """Save the selected family's forecasts before any trial of the proposed edit."""
        if action not in self.pulls:
            raise ValueError(f"Unknown strategy action: {action}")
        agent = self.strategy_agent
        return agent.kernel.defer(agent.predict(ctx), port=action)

    def discard_proposal(self, receipt: int) -> None:
        self.strategy_agent.kernel.discard_deferred(receipt)

    def update(
        self, action: str, ctx: Sequence[float] | np.ndarray, reward: float, *, receipt: Optional[int] = None,
    ) -> None:
        """Consume a proposal-time forecast, or train on a directly supplied immediate example."""
        if action not in self.pulls:
            return
        x = np.asarray(ctx, dtype=np.float64).ravel()
        if len(x) != self.dim or not np.all(np.isfinite(x)):
            return
        rew = float(reward)
        if not isfinite(rew):
            return
        obs_map = {nm: float(x[i]) for i, nm in enumerate(EDIT_CONTEXT_NAMES)}
        if receipt is None:
            fr = self.strategy_agent.predict(obs_map)
        else:
            fr = self.strategy_agent.kernel.resume_delayed(receipt)
            if action not in fr.formal_preds:
                self.strategy_agent.advance(fr, {})
                raise ValueError("Strategy receipt belongs to a different edit family")
            obs_map = {nm: float(fr.node_values[nm]) for nm in EDIT_CONTEXT_NAMES}
            x = np.asarray(list(obs_map.values()), dtype=np.float64)
        n_new = self.pulls.get(action, 0) + 1
        self.pulls[action] = n_new
        if rew > 0.0:
            self.wins[action] = self.wins.get(action, 0) + 1
        alpha_ctx = 1.0 / float(n_new)
        self._ctx_mean[action] = (1.0 - alpha_ctx) * self._ctx_mean.get(
            action, np.zeros(self.dim, dtype=np.float64)
        ) + alpha_ctx * x

        target = float(np.clip(rew, -0.5, 1.5))
        allow_edits = True
        if self.strategy_agent.graph.consolidated_nodes(action):
            pred = float(fr.formal_preds[action])
            sign_ok = (pred > 0.0) == (target > 0.0)
            hits = self._sign_hits.setdefault(action, [])
            hits.append(1.0 if sign_ok else 0.0)
            if len(hits) > 12:
                del hits[: len(hits) - 12]
            self._surprise_streak[action] = 0 if sign_ok else self._surprise_streak.get(action, 0) + 1
            if len(hits) >= 8 and (sum(hits) / len(hits)) >= 0.75 and self._surprise_streak[action] < 3:
                allow_edits = False
        prev_cons = list(self.strategy_agent.graph.consolidated_nodes(action).keys())
        rep = self.strategy_agent.settle(fr, {action: target}, allow_edits=allow_edits)
        self._record_replay_frame(action, obs_map, target)
        buf = self._replay_frames.get(action, ())
        if prev_cons and len(buf) >= 12:
            graph = self.strategy_agent.graph
            cons_maes: List[float] = []
            for cid in prev_cons:
                if cid in graph.active_nodes(action):
                    m = self._eval_node_on_replay(action, cid)
                    if m is not None:
                        cons_maes.append(m)
            if cons_maes:
                best_cons_mae = min(cons_maes)
                changed_topo = False
                for pnid in rep.get("promoted", ()):
                    pnd = graph.nodes.get(pnid)
                    if pnd is None or not pnd.is_active:
                        continue
                    c_mae = self._eval_node_on_replay(action, pnid)
                    if c_mae is None or c_mae > best_cons_mae * 1.10 + 0.01:
                        pnd.status = "archived"
                        changed_topo = True
                if changed_topo:
                    graph.invalidate_topo()

    def active_rules(self) -> Dict[str, List[Dict[str, Any]]]:
        """Inspect grown active/consolidated symbolic rules per edit-action port."""
        out: Dict[str, List[Dict[str, Any]]] = {}
        for act in STRATEGY_ACTIONS:
            act_nodes = self.strategy_agent.graph.active_nodes(act)
            if not act_nodes:
                continue
            out[act] = [
                {
                    "node_id": nid,
                    "status": nd.status,
                    "expr": nd.display(),
                    "live_uses": nd.live_uses,
                    "live_gain_sum": round(float(nd.live_gain_sum), 4),
                    "deps": tuple(nd.deps),
                }
                for nid, nd in act_nodes.items()
            ]
        return out

    @property
    def weights(self) -> Dict[str, np.ndarray]:
        """Deterministic finite-difference feature sensitivities around a neutral context."""
        base = np.array([1.0, 0.5, 0.5, 0.0, 0.0, 0.0], dtype=np.float64)
        eps = 0.1
        out: Dict[str, np.ndarray] = {}
        for a in STRATEGY_ACTIONS:
            if self.pulls.get(a, 0) == 0:
                out[a] = np.zeros(self.dim, dtype=np.float64)
                continue
            g = np.zeros(self.dim, dtype=np.float64)
            # Bias slot reflects baseline score level at the neutral context
            g[0] = self._raw_score(base, a)
            for i in range(1, self.dim):
                xp = base.copy()
                xm = base.copy()
                xp[i] += eps
                xm[i] -= eps
                g[i] = (self._raw_score(xp, a) - self._raw_score(xm, a)) / (2.0 * eps)
            out[a] = g
        return out

    def describe(self) -> Dict[str, Any]:
        w_map = self.weights
        rules = self.active_rules()
        return {
            a: {
                "pulls": int(self.pulls.get(a, 0)),
                "wins": int(self.wins.get(a, 0)),
                "rules": rules.get(a, []),
                "weights": {
                    nm: round(float(w_map[a][i]), 4)
                    for i, nm in enumerate(EDIT_CONTEXT_NAMES)
                },
            }
            for a in STRATEGY_ACTIONS
        }

    def to_dict(self) -> Dict[str, Any]:
        from .checkpoint import _enc_streaming_agent

        return {
            "lr": float(self.lr),
            "l2": float(self.l2),
            "seed": int(self.seed),
            "pulls": {a: int(v) for a, v in self.pulls.items()},
            "wins": {a: int(v) for a, v in self.wins.items()},
            "_ctx_mean": {a: [float(v) for v in vec.tolist()] for a, vec in self._ctx_mean.items()},
            "_sign_hits": {a: [float(v) for v in vals] for a, vals in self._sign_hits.items()},
            "_surprise_streak": {a: int(v) for a, v in self._surprise_streak.items()},
            "_replay_frames": {
                a: [[{str(k): float(v) for k, v in obs.items()}, float(y)] for obs, y in frames]
                for a, frames in self._replay_frames.items()
            },
            "strategy_agent": _enc_streaming_agent(self.strategy_agent),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ContextualMetaStrategy":
        from .checkpoint import _dec_streaming_agent

        obj = cls(
            lr=float(data.get("lr", 0.15)),
            l2=float(data.get("l2", 0.01)),
            seed=int(data.get("seed", 0)),
        )
        if "strategy_agent" in data:
            obj.strategy_agent = _dec_streaming_agent(data["strategy_agent"])
            obj.strategy_agent.editor.non_temporal_ports.update(STRATEGY_ACTIONS)
            obj.strategy_agent.editor.isolate_target_ports = True
            obj.strategy_agent.editor.balanced_sign_ports.update(STRATEGY_ACTIONS)
        else:
            has_legacy_weights = "weights" in data and bool(data.get("weights"))
            has_legacy_counts = any(int(v) > 0 for v in data.get("pulls", {}).values()) or any(
                int(v) > 0 for v in data.get("wins", {}).values()
            )
            if has_legacy_weights or has_legacy_counts:
                raise ValueError(
                    "Legacy linear ContextualMetaStrategy checkpoint missing 'strategy_agent' "
                    "cannot be loaded without discarding learned strategy weights."
                )
        for a, cnt in data.get("pulls", {}).items():
            obj.pulls[str(a)] = int(cnt)
        for a, cnt in data.get("wins", {}).items():
            obj.wins[str(a)] = int(cnt)
        for a, arr in data.get("_ctx_mean", {}).items():
            vec = np.asarray(arr, dtype=np.float64)
            if len(vec) == obj.dim:
                obj._ctx_mean[str(a)] = vec
        for a, vals in data.get("_sign_hits", {}).items():
            obj._sign_hits[str(a)] = [float(v) for v in vals]
        for a, streak in data.get("_surprise_streak", {}).items():
            obj._surprise_streak[str(a)] = int(streak)
        for a, frames in data.get("_replay_frames", {}).items():
            obj._replay_frames[str(a)] = [
                ({str(k): float(v) for k, v in obs.items()}, float(y))
                for obs, y in frames
            ]
        return obj


@dataclass
class LiftedMotif:
    """De-identified parametric structural motif lifted from proven Tape circuits under F2/F4/F5."""

    motif_id: str
    arity: int
    body: ExprNode
    signature: str
    harvest_count: int = 1
    uses: int = 0
    wins: int = 0
    net_gain: float = 0.0
    status: str = "provisional"
    f2_cost: Optional[float] = None
    recent_gains: List[float] = field(default_factory=list)
    wins_at_wake: int = 0

    def __post_init__(self) -> None:
        if self.f2_cost is None:
            self.f2_cost = round(0.015 * float(self.body.size()) + 0.02 * float(self.arity), 6)

    @property
    def score(self) -> float:
        if self.status == "dormant":
            return -1e9
        losses = max(self.uses - self.wins, 0)
        cons_bonus = 0.30 if self.status == "consolidated" else 0.0
        cost = float(self.f2_cost if self.f2_cost is not None else 0.0)
        return (self.net_gain + cons_bonus + 0.06 * self.harvest_count - 0.5 * cost) / (1.0 + 0.35 * losses)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "motif_id": self.motif_id,
            "arity": int(self.arity),
            "body": _enc_expr_node(self.body),
            "signature": self.signature,
            "harvest_count": int(self.harvest_count),
            "uses": int(self.uses),
            "wins": int(self.wins),
            "net_gain": float(self.net_gain),
            "status": str(self.status),
            "f2_cost": float(self.f2_cost if self.f2_cost is not None else 0.0),
            "recent_gains": [float(v) for v in self.recent_gains],
            "wins_at_wake": int(self.wins_at_wake),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LiftedMotif":
        return cls(
            motif_id=str(data["motif_id"]),
            arity=int(data["arity"]),
            body=_dec_expr_node(data["body"]),
            signature=str(data["signature"]),
            harvest_count=int(data.get("harvest_count", 1)),
            uses=int(data.get("uses", 0)),
            wins=int(data.get("wins", 0)),
            net_gain=float(data.get("net_gain", 0.0)),
            status=str(data.get("status", "provisional")),
            f2_cost=(float(data["f2_cost"]) if "f2_cost" in data and data["f2_cost"] is not None else None),
            recent_gains=[float(v) for v in data.get("recent_gains", ())],
            wins_at_wake=int(data.get("wins_at_wake", 0)),
        )


def _strip_const_weights(expr: ExprNode) -> Optional[ExprNode]:
    """Strip calibrated affine constants to uncover underlying structural skeletons."""
    if expr.kind in ("var", "param"):
        return expr
    if expr.kind == "const":
        return None
    if expr.kind != "call":
        return None
    op = str(expr.value)
    if op not in _PURE_ALGEBRAIC_OPS:
        return None
    if op == "mul" and len(expr.args) == 2:
        a, b = expr.args
        if a.kind == "const":
            return _strip_const_weights(b)
        if b.kind == "const":
            return _strip_const_weights(a)
    if op == "add" and len(expr.args) == 2:
        a, b = expr.args
        sa = _strip_const_weights(a)
        sb = _strip_const_weights(b)
        if a.kind == "const":
            return sb
        if b.kind == "const":
            return sa
        if sa is None:
            return sb
        if sb is None:
            return sa
        return ExprNode("call", "add", (sa, sb))
    if op == "sub" and len(expr.args) == 2:
        a, b = expr.args
        sa = _strip_const_weights(a)
        sb = _strip_const_weights(b)
        if b.kind == "const":
            return sa
        if sa is not None and sb is not None:
            return ExprNode("call", "sub", (sa, sb))
        return None
    stripped_args: List[ExprNode] = []
    for a in expr.args:
        sa = _strip_const_weights(a)
        if sa is None:
            return None
        stripped_args.append(sa)
    return ExprNode("call", op, tuple(stripped_args))


def _is_pure_structural_algebra(expr: ExprNode) -> bool:
    if expr.kind == "var":
        return True
    if expr.kind != "call" or str(expr.value) not in _PURE_ALGEBRAIC_OPS:
        return False
    return all(_is_pure_structural_algebra(a) for a in expr.args)


def _deidentify_expr(expr: ExprNode) -> Tuple[ExprNode, int]:
    """Strip concrete input/node names into ordered positional ``param(0..arity-1)`` slots."""
    var_order: List[str] = []

    def _walk(nd: ExprNode) -> ExprNode:
        if nd.kind == "var":
            nm = str(nd.value)
            if nm not in var_order:
                var_order.append(nm)
            return ExprNode("param", var_order.index(nm))
        if nd.kind == "call":
            return ExprNode("call", nd.value, tuple(_walk(a) for a in nd.args))
        return nd

    body = _walk(expr)
    return body, len(var_order)


class LiftedMotifBank:
    """Bounded bank of variable-agnostic algebraic motifs grown and pruned under F4/F5."""

    def __init__(self, *, max_motifs: int = 24) -> None:
        self.max_motifs = max(4, int(max_motifs))
        self.motifs: Dict[str, LiftedMotif] = {}
        self._by_sig: Dict[str, str] = {}
        self._next_id: int = 1

    def _register_subtree(self, sub: ExprNode, seen: set[str]) -> Optional[str]:
        if not _is_pure_structural_algebra(sub):
            return None
        if not _has_nonlinear_op(sub):
            return None
        if sub.depth() < 2 or not (3 <= sub.size() <= 9):
            return None
        body, arity = _deidentify_expr(sub)
        if not (2 <= arity <= 4):
            return None
        sig = repr((arity, body.canonical_key(_COMMUTATIVE_OPS)))
        if sig in seen:
            return None
        seen.add(sig)
        existing = self._by_sig.get(sig)
        if existing is not None and existing in self.motifs:
            motif = self.motifs[existing]
            motif.harvest_count += 1
            if motif.status == "dormant":
                # A proven circuit independently rediscovered this structure.
                # Let it compete again, retaining lifetime credit but requiring
                # fresh outcomes for both consolidation and renewed dormancy.
                motif.status = "provisional"
                motif.wins_at_wake = motif.wins
                motif.recent_gains.clear()
            return existing

        if len(self.motifs) >= self.max_motifs:
            worst_id = min(
                self.motifs,
                key=lambda k: (self.motifs[k].score, self.motifs[k].harvest_count),
            )
            worst = self.motifs.pop(worst_id)
            self._by_sig.pop(worst.signature, None)

        mid = f"m{self._next_id}"
        self._next_id += 1
        motif = LiftedMotif(motif_id=mid, arity=arity, body=body, signature=sig)
        self.motifs[mid] = motif
        self._by_sig[sig] = mid
        return mid

    def harvest_from_expr(self, expr: Optional[ExprNode]) -> List[str]:
        """Extract de-identified multi-op algebraic motifs from a proven circuit."""
        if expr is None:
            return []
        registered: List[str] = []
        seen: set[str] = set()

        def _visit(nd: ExprNode) -> None:
            if nd.kind != "call":
                return
            op = str(nd.value)
            if op == "select" and len(nd.args) == 3:
                # Never harvest gate condition subtrees; inspect only computational leaves
                _visit(nd.args[1])
                _visit(nd.args[2])
                return
            if op in ("lt", "gt"):
                return
            if op in _PURE_ALGEBRAIC_OPS:
                mid = self._register_subtree(nd, seen)
                if mid is not None:
                    registered.append(mid)
            for ch in nd.args:
                _visit(ch)

        _visit(expr)
        skeleton = _strip_const_weights(expr)
        if skeleton is not None:
            mid = self._register_subtree(skeleton, seen)
            if mid is not None:
                registered.append(mid)
        return [mid for mid in registered if mid in self.motifs]

    def top_motifs(self, limit: int = 8) -> List[LiftedMotif]:
        ordered = sorted(
            (m for m in self.motifs.values() if m.status != "dormant"),
            key=lambda m: (m.score, m.harvest_count, -m.body.size()),
            reverse=True,
        )
        return ordered[: max(0, int(limit))]

    def consolidated_motifs(self, limit: int = 4) -> List[LiftedMotif]:
        """Return myelinated consolidated motifs ranked by cross-context performance."""
        ordered = sorted(
            (m for m in self.motifs.values() if m.status == "consolidated"),
            key=lambda m: (m.score, m.wins, -m.body.size()),
            reverse=True,
        )
        return ordered[: max(0, int(limit))]

    def instantiate(self, motif: LiftedMotif, var_names: Sequence[str]) -> ExprNode:
        if len(var_names) != motif.arity:
            raise ValueError(f"Expected {motif.arity} vars for motif {motif.motif_id}, got {len(var_names)}")

        def _sub(nd: ExprNode) -> ExprNode:
            if nd.kind == "param":
                return ExprNode("var", str(var_names[int(nd.value)]))
            if nd.kind == "call":
                return ExprNode("call", nd.value, tuple(_sub(a) for a in nd.args))
            return nd

        return _sub(motif.body)

    def record_outcome(self, motif_id: str, accepted: bool, gain: float) -> None:
        motif = self.motifs.get(motif_id)
        if motif is None:
            return
        motif.uses += 1
        if accepted:
            motif.wins += 1
        motif.net_gain += float(gain)
        f2_cost = float(motif.f2_cost if motif.f2_cost is not None else 0.0)
        net = (float(gain) - f2_cost) if accepted else (-0.02 - f2_cost)
        motif.recent_gains.append(net)
        if len(motif.recent_gains) > 16:
            del motif.recent_gains[: len(motif.recent_gains) - 16]
        n = len(motif.recent_gains)
        arr = np.asarray(motif.recent_gains, dtype=np.float64)
        mean_g = float(np.mean(arr))
        se = float(np.std(arr, ddof=1)) / sqrt(n) if n >= 2 else 0.0
        lcb_g = mean_g - 0.5 * se
        fresh_wins = motif.wins - motif.wins_at_wake
        if motif.status == "provisional" and fresh_wins >= 2 and lcb_g > 0.0:
            motif.status = "consolidated"
        elif n >= 4 and (fresh_wins == 0 or float(np.mean(arr[-4:])) < -0.02):
            motif.status = "dormant"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_motifs": int(self.max_motifs),
            "_next_id": int(self._next_id),
            "motifs": [m.to_dict() for m in self.motifs.values()],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LiftedMotifBank":
        bank = cls(max_motifs=int(data.get("max_motifs", 24)))
        bank._next_id = int(data.get("_next_id", 1))
        for md in data.get("motifs", ()):
            m = LiftedMotif.from_dict(md)
            bank.motifs[m.motif_id] = m
            bank._by_sig[m.signature] = m.motif_id
        return bank


def _default_learning_core_meta() -> MetaControlAgent:
    return MetaControlAgent(
        MetaControlConfig(
            cost_weight=0.50,
            royalty_horizon=7.0,
            voc_clip=2.0,
            symlog_scale=0.25,
            probe_eps=0.08,
            min_meta_history=16,
            meta_shadow_trials=4,
            meta_consolidate_uses=8,
            credit_window=6,
            credit_decay=0.90,
            steady_state_gate=True,
            decision_target=True,
        )
    )


@dataclass
class LearningCore:
    """Unified, persistent foundational learner: Meta-Plasticity + Meta-Strategy + Motif Bank."""

    meta: MetaControlAgent = field(default_factory=_default_learning_core_meta)
    strategy: ContextualMetaStrategy = field(default_factory=ContextualMetaStrategy)
    motifs: LiftedMotifBank = field(default_factory=LiftedMotifBank)
    tasks_trained: int = 0

    def clone(self, seed_offset: int = 0) -> "LearningCore":
        cloned_meta = self.meta.clone_frozen(seed_offset=seed_offset)
        cloned_strategy = ContextualMetaStrategy.from_dict(self.strategy.to_dict())
        # Transfer a learned strategy, never a former agent's in-flight edit trials.
        kernel = cloned_strategy.strategy_agent.kernel
        for key in list(kernel._deferred):
            kernel.discard_deferred(key)
        cloned_motifs = LiftedMotifBank.from_dict(self.motifs.to_dict())
        return LearningCore(
            meta=cloned_meta,
            strategy=cloned_strategy,
            motifs=cloned_motifs,
            tasks_trained=int(self.tasks_trained),
        )

    def summary(self) -> Dict[str, Any]:
        return {
            "tasks_trained": int(self.tasks_trained),
            "meta_rules": self.meta.active_meta_rules(),
            "meta_health": audit_meta_rules(self.meta),
            "strategy_pulls": self.strategy.total_pulls(),
            "strategy_rules": self.strategy.active_rules(),
            "strategy": self.strategy.describe(),
            "top_motifs": [
                {
                    "id": m.motif_id,
                    "status": m.status,
                    "arity": m.arity,
                    "expr": m.body.format(),
                    "harvested": m.harvest_count,
                    "uses": m.uses,
                    "wins": m.wins,
                    "net_gain": round(m.net_gain, 3),
                }
                for m in self.motifs.top_motifs(10)
            ],
        }

    def to_dict(self) -> Dict[str, Any]:
        from .checkpoint import _enc_meta_control

        return {
            "meta": _enc_meta_control(self.meta),
            "strategy": self.strategy.to_dict(),
            "motifs": self.motifs.to_dict(),
            "tasks_trained": int(self.tasks_trained),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LearningCore":
        from .checkpoint import _dec_meta_control

        return cls(
            meta=_dec_meta_control(data["meta"]),
            strategy=ContextualMetaStrategy.from_dict(data["strategy"]),
            motifs=LiftedMotifBank.from_dict(data["motifs"]),
            tasks_trained=int(data.get("tasks_trained", 0)),
        )

    def save(self, path: str | os.PathLike[str]) -> Path:
        dest = Path(path)
        envelope = {
            "format": LEARNING_CORE_FORMAT,
            "version": LEARNING_CORE_VERSION,
            "summary": self.summary(),
            "payload": self.to_dict(),
        }
        text = json.dumps(envelope, indent=2, allow_nan=False)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dest.with_name(f"{dest.name}.tmp.{os.getpid()}")
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, dest)
        return dest

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "LearningCore":
        envelope = json.loads(Path(path).read_text(encoding="utf-8"))
        if envelope.get("format") != LEARNING_CORE_FORMAT:
            raise ValueError(f"Unsupported learning_core format: {envelope.get('format')!r}")
        if int(envelope.get("version", -1)) != LEARNING_CORE_VERSION:
            raise ValueError(f"Unsupported learning_core version: {envelope.get('version')!r}")
        return cls.from_dict(envelope["payload"])
