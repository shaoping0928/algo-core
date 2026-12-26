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
from math import isfinite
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
_COMMUTATIVE_OPS = frozenset({"add", "mul", "max2", "min2"})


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
    """Online contextual ROI learner mapping ``EDIT_CONTEXT_NAMES`` to edit-family preferences.

    Initialized strictly to zeros (zero hardcoded task/edit priors) and updated solely from
    real F4 promotion/rejection outcomes.
    """

    def __init__(self, *, lr: float = 0.15, l2: float = 0.01) -> None:
        self.lr = float(lr)
        self.l2 = float(l2)
        self.dim = len(EDIT_CONTEXT_NAMES)
        self.weights: Dict[str, np.ndarray] = {
            a: np.zeros(self.dim, dtype=np.float64) for a in STRATEGY_ACTIONS
        }
        self.pulls: Dict[str, int] = {a: 0 for a in STRATEGY_ACTIONS}
        self.wins: Dict[str, int] = {a: 0 for a in STRATEGY_ACTIONS}

    def total_pulls(self) -> int:
        return int(sum(self.pulls.values()))

    def predict_scores(self, ctx: Sequence[float] | np.ndarray, actions: Sequence[str]) -> Dict[str, float]:
        x = np.asarray(ctx, dtype=np.float64).ravel()
        out: Dict[str, float] = {}
        for a in actions:
            w = self.weights.get(a)
            if w is None or len(w) != len(x):
                out[a] = 0.0
            else:
                out[a] = float(np.clip(float(np.dot(w, x)), -1.0, 1.0))
        return out

    def update(self, action: str, ctx: Sequence[float] | np.ndarray, reward: float) -> None:
        w = self.weights.get(action)
        if w is None:
            return
        x = np.asarray(ctx, dtype=np.float64).ravel()
        if len(x) != len(w) or not np.all(np.isfinite(x)):
            return
        self.pulls[action] = self.pulls.get(action, 0) + 1
        if reward > 0.0:
            self.wins[action] = self.wins.get(action, 0) + 1
        target = float(np.clip(float(reward), -0.5, 1.5))
        pred = float(np.dot(w, x))
        new_w = (1.0 - self.l2) * w + self.lr * (target - pred) * x
        self.weights[action] = np.clip(new_w, -1.5, 1.5)

    def describe(self) -> Dict[str, Any]:
        return {
            a: {
                "pulls": int(self.pulls.get(a, 0)),
                "wins": int(self.wins.get(a, 0)),
                "weights": {
                    nm: round(float(self.weights[a][i]), 4)
                    for i, nm in enumerate(EDIT_CONTEXT_NAMES)
                },
            }
            for a in STRATEGY_ACTIONS
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lr": float(self.lr),
            "l2": float(self.l2),
            "weights": {a: [float(v) for v in w.tolist()] for a, w in self.weights.items()},
            "pulls": {a: int(v) for a, v in self.pulls.items()},
            "wins": {a: int(v) for a, v in self.wins.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ContextualMetaStrategy":
        obj = cls(lr=float(data.get("lr", 0.15)), l2=float(data.get("l2", 0.01)))
        for a, arr in data.get("weights", {}).items():
            vec = np.asarray(arr, dtype=np.float64)
            if len(vec) == obj.dim:
                obj.weights[str(a)] = vec
        for a, cnt in data.get("pulls", {}).items():
            obj.pulls[str(a)] = int(cnt)
        for a, cnt in data.get("wins", {}).items():
            obj.wins[str(a)] = int(cnt)
        return obj


@dataclass
class LiftedMotif:
    """De-identified parametric structural motif lifted from proven Tape circuits."""

    motif_id: str
    arity: int
    body: ExprNode
    signature: str
    harvest_count: int = 1
    uses: int = 0
    wins: int = 0
    net_gain: float = 0.0

    @property
    def score(self) -> float:
        losses = max(self.uses - self.wins, 0)
        return (self.net_gain + 0.08 * self.harvest_count) / (1.0 + 0.25 * losses)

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

    def _register_subtree(self, sub: ExprNode) -> Optional[str]:
        if not _is_pure_structural_algebra(sub):
            return None
        if sub.depth() < 2 or not (3 <= sub.size() <= 11):
            return None
        body, arity = _deidentify_expr(sub)
        if not (2 <= arity <= 4):
            return None
        sig = repr((arity, body.canonical_key(_COMMUTATIVE_OPS)))
        existing = self._by_sig.get(sig)
        if existing is not None and existing in self.motifs:
            self.motifs[existing].harvest_count += 1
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
                mid = self._register_subtree(nd)
                if mid is not None:
                    registered.append(mid)
            for ch in nd.args:
                _visit(ch)

        _visit(expr)
        skeleton = _strip_const_weights(expr)
        if skeleton is not None:
            mid = self._register_subtree(skeleton)
            if mid is not None and mid not in registered:
                registered.append(mid)
        return registered

    def top_motifs(self, limit: int = 8) -> List[LiftedMotif]:
        ordered = sorted(
            self.motifs.values(),
            key=lambda m: (m.score, m.harvest_count, -m.body.size()),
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


@dataclass
class LearningCore:
    """Unified, persistent foundational learner: Meta-Plasticity + Meta-Strategy + Motif Bank."""

    meta: MetaControlAgent = field(default_factory=lambda: MetaControlAgent(MetaControlConfig()))
    strategy: ContextualMetaStrategy = field(default_factory=ContextualMetaStrategy)
    motifs: LiftedMotifBank = field(default_factory=LiftedMotifBank)
    tasks_trained: int = 0

    def clone(self, seed_offset: int = 0) -> "LearningCore":
        cloned_meta = self.meta.clone_frozen(seed_offset=seed_offset)
        cloned_strategy = ContextualMetaStrategy.from_dict(self.strategy.to_dict())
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
            "strategy": self.strategy.describe(),
            "top_motifs": [
                {
                    "id": m.motif_id,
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
