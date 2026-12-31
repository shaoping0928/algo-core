"""Unified Tiered Node Memory & Storage Hierarchy bridged onto v2 ``core.arch.nodes.NodeBank``.

All state, short-term experience, shadow hypotheses, long-term verified expressions/operators,
and zero-counterexample archived structures live inside ONE unified node-addressable store:

  - **Working Tier (Registers)**:
      External observation nodes (v2 ``NodeBank``) + self-monitoring nodes (``sm.*`` via
      ``NodeBank.register_internal_inputs``) + active bound expressions & active operators.
  - **Short-Term Tier (Episodic Buffer)**:
      Rolling committed experience frames + shadow candidates awaiting Kernel F4 validation.
  - **Long-Term & Archive Tier (Persistent Storage)**:
      Verified lifted operators, verified bound expressions, and zero-counterexample archived
      structures that occupy ZERO active search branching factor and can be woken on demand.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import isclose, isfinite
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core.arch.nodes import Node, NodeBank
from core.arch.provenance import FactRef, OperationRef
from core.arch.types import State

from .homeostasis import HomeostasisPool
from .operators import ExprNode, LiftedOperator


SELF_MONITOR_NODES: Tuple[str, ...] = (
    "sm.change_max",
    "sm.surprise",
    "sm.budget_left",
    "sm.stagnation",
    "sm.uncovered_ratio",
    "sm.active_ops",
    "sm.archived_ops",
    "sm.study_roi",
)


@dataclass(frozen=True)
class ShortTermFrame:
    """One settled observation, indexed by the clock at forecast issuance.

    The issued number and source survive refits and changes to the active pool.
    Older records have no signed forecast. Never infer it from formal_err.
    """

    fact_index: int
    node_map: Dict[str, float]
    actual_y: float
    baseline_pred: float
    formal_err: float
    formal_pred: Optional[float] = None
    fact_ref: Optional[FactRef] = None
    chosen_source: Optional[str] = None
    origin_ref: Optional[OperationRef] = None


@dataclass
class DerivedNodeSpec:
    """One system-grown derived concept node."""

    name: str
    expr: Any
    origin_ref: OperationRef
    status: str = "shadow"  # "shadow" | "active" | "archived"
    uses: int = 0
    net_gain: float = 0.0


class CooccurrenceGraph:
    """Online Salient-Node & Pairwise Co-occurrence Graph (v3.4 Guidance Pillar 1 & 2).

    Contrasts node activation intensity and pairwise co-activation on *surprising/extreme*
    frames against *normal* frames so causal nodes and co-acting pairs stand out even in
    high-dimensional (64-96 col) sparse spaces with zero task-specific hardcoding.
    """

    def __init__(self, obs_names: Sequence[str]) -> None:
        self.obs_names: Tuple[str, ...] = tuple(obs_names)
        self.dim: int = len(self.obs_names)
        self.reset()

    def reset(self) -> None:
        self.n_frames: int = 0
        self.n_extreme: int = 0
        self.n_normal: int = 0
        self._mean = np.zeros(self.dim, dtype=np.float64)
        self._m2 = np.zeros(self.dim, dtype=np.float64)
        self._res_ema: float = 0.0
        self._node_ext = np.zeros(self.dim, dtype=np.float64)
        self._node_norm = np.zeros(self.dim, dtype=np.float64)
        self._pair_ext = np.zeros((self.dim, self.dim), dtype=np.float64)
        self._pair_norm = np.zeros((self.dim, self.dim), dtype=np.float64)

    def update(self, obs_vec: np.ndarray, abs_residual: float) -> None:
        """Update online Welford stats, salient node intensity, and vectorized pairwise co-activation."""
        self.n_frames += 1
        delta = obs_vec - self._mean
        self._mean += delta / self.n_frames
        delta2 = obs_vec - self._mean
        self._m2 += delta * delta2

        if self.n_frames == 1:
            self._res_ema = abs_residual
            return
        prev_res_ema = self._res_ema
        self._res_ema = 0.90 * self._res_ema + 0.10 * abs_residual
        if self.n_frames < 8:
            return

        std = np.sqrt(np.maximum(self._m2 / max(self.n_frames - 1, 1), 1e-8))
        z_abs = np.minimum(np.abs(obs_vec - self._mean) / std, 4.0)
        outer = np.outer(z_abs, z_abs)

        is_extreme = abs_residual > max(1.25 * prev_res_ema, 1e-6)
        if is_extreme:
            self.n_extreme += 1
            self._node_ext += z_abs
            self._pair_ext += outer
        else:
            self.n_normal += 1
            self._node_norm += z_abs
            self._pair_norm += outer

    def is_confident(self) -> bool:
        return self.n_extreme >= 10 and self.n_normal >= 10

    def _shrinkage(self) -> float:
        m = min(self.n_extreme, self.n_normal)
        return float(m / (m + 15.0)) if m >= 10 else 0.0

    def node_salience_score(self, idx: int) -> float:
        """Empirical-Bayes shrunk contrastive salience on extreme vs normal frames."""
        sh = self._shrinkage()
        if sh <= 0.0:
            return 0.0
        ext_rate = float(self._node_ext[idx]) / self.n_extreme
        norm_rate = float(self._node_norm[idx]) / self.n_normal
        return float(max(0.0, ext_rate - norm_rate) * sh)

    def pair_score(self, idx_a: int, idx_b: int) -> float:
        """Empirical-Bayes shrunk contrastive pairwise co-activation."""
        sh = self._shrinkage()
        if sh <= 0.0 or idx_a == idx_b:
            return 0.0
        ext_pair = float(self._pair_ext[idx_a, idx_b]) / self.n_extreme
        norm_pair = float(self._pair_norm[idx_a, idx_b]) / self.n_normal
        return float(max(0.0, ext_pair - norm_pair) * sh)

    def top_salient_names(self, k: int = 8) -> List[str]:
        if not self.is_confident():
            return []
        scored = [(self.node_salience_score(i), self.obs_names[i]) for i in range(self.dim)]
        scored.sort(key=lambda x: -x[0])
        return [nm for sc, nm in scored[:k] if sc > 0.05]

    def top_cooccurring_pairs(self, k: int = 12) -> List[Tuple[str, str, float]]:
        sh = self._shrinkage()
        if sh <= 0.0:
            return []
        diff = ((self._pair_ext / self.n_extreme) - (self._pair_norm / self.n_normal)) * sh
        np.fill_diagonal(diff, -1.0)
        iu, ju = np.triu_indices(self.dim, k=1)
        vals = diff[iu, ju]
        top_idx = np.argsort(-vals)[:k]
        out: List[Tuple[str, str, float]] = []
        for pos in top_idx:
            sc = float(vals[int(pos)])
            if sc > 0.05:
                out.append((self.obs_names[int(iu[int(pos)])], self.obs_names[int(ju[int(pos)])], round(sc, 4)))
        return out


class UnifiedNodeStore:
    """Single tiered memory & storage hierarchy (Working / Short-Term / Long-Term / Archive)."""

    def __init__(
        self,
        obs_names: Sequence[str],
        *,
        context_names: Sequence[str] = (),
        max_short_term: int = 128,
        max_active_ops: int = 8,
        max_archived_ops: int = 64,
        max_active_exprs: int = 6,
        max_derived_nodes: int = 4,
        ema_decay: float = 0.90,
    ) -> None:
        self.obs_names: Tuple[str, ...] = tuple(str(n) for n in obs_names)
        if not self.obs_names:
            raise ValueError("obs_names must be non-empty")
        self.name_to_idx: Dict[str, int] = {n: i for i, n in enumerate(self.obs_names)}
        self.context_names: Tuple[str, ...] = tuple(
            str(n) for n in context_names if str(n) not in self.name_to_idx
        )

        # Working Tier: genuine v2 NodeBank (observed nodes + internal self-monitoring nodes)
        v2_nodes = [
            Node(id=i, name=name, kind="observed", observed=True, start=i, stop=i + 1)
            for i, name in enumerate(self.obs_names)
        ]
        self.bank = NodeBank(v2_nodes, region_growth=False)
        self.bank.register_internal_inputs(SELF_MONITOR_NODES)

        # Native causal change tracker (working-tier sensory memory)
        self.ema_decay = float(ema_decay)
        self._prev_obs: Optional[np.ndarray] = None
        self._ema_abs_delta = np.zeros(len(self.obs_names), dtype=np.float64)
        self._last_change_scores = np.zeros(len(self.obs_names), dtype=np.float64)

        # Short-Term Tier: rolling committed frames + causal regime-boundary marker + CooccurrenceGraph
        self.max_short_term = max(int(max_short_term), 8)
        self.short_term: List[ShortTermFrame] = []
        self._regime_start_fact: int = 0
        self.cooccurrence = CooccurrenceGraph(self.obs_names)

        # Long-Term & Archive Tier: bound expressions + lifted operator HomeostasisPool + derived nodes
        self.max_active_exprs = max(int(max_active_exprs), 1)
        self.max_derived_nodes = max(int(max_derived_nodes), 1)
        self.bound_exprs: Dict[str, Any] = {}  # eid -> BoundExpression
        self._expr_canonical: Dict[Tuple[Any, ...], str] = {}
        self._other_calibrations: Dict[Tuple[Any, ...], List[str]] = {}
        self.op_pool = HomeostasisPool(max_active_ops=max_active_ops, max_archived_ops=max_archived_ops)
        self.derived_nodes: Dict[str, DerivedNodeSpec] = {}
        self._derived_canonical: Dict[Tuple[Any, ...], str] = {}
        self._next_derived_id: int = 0
        self.op_pool.protected_roots = self._protected_roots
        self.expr_wakeups: int = 0

    def __setstate__(self, state: Dict[str, Any]) -> None:
        # Earlier checkpoints only stored the first binding of each tree.
        self.__dict__.update(state)
        self.__dict__.setdefault("_other_calibrations", {})
        self.__dict__.setdefault("context_names", ())
        self.__dict__.setdefault("max_derived_nodes", 4)
        self.__dict__.setdefault("_derived_canonical", {})
        self.__dict__.setdefault("_next_derived_id", len(self.derived_nodes))

    def _protected_roots(self) -> Iterator[str]:
        """Keep operator definitions needed for current predictions and shadow trials."""
        for be in self.bound_exprs.values():
            if be.status in ("active", "shadow") and isinstance(be.expr, ExprNode):
                yield from be.expr.called_ops()
        for spec in self.derived_nodes.values():
            if spec.status == "active" and isinstance(spec.expr, ExprNode):
                yield from spec.expr.called_ops()

    @property
    def obs_dim(self) -> int:
        return len(self.obs_names)

    # -------------------------------------------------------------------------
    # Working Tier Operations
    # -------------------------------------------------------------------------
    def encode_working(
        self,
        obs: Mapping[str, float] | Sequence[float],
        *,
        sm_overrides: Optional[Mapping[str, float]] = None,
        context_overrides: Optional[Mapping[str, float]] = None,
    ) -> Tuple[State, Dict[str, float], Dict[str, float]]:
        """Load current observation + self-monitoring readings into v2 NodeBank working tier."""
        vec = np.zeros(self.obs_dim, dtype=np.float64)
        if isinstance(obs, Mapping):
            for name, idx in self.name_to_idx.items():
                v = obs.get(name, 0.0)
                vec[idx] = float(v) if isfinite(float(v)) else 0.0
        else:
            arr = np.asarray(obs, dtype=np.float64).reshape(-1)
            m = min(len(arr), self.obs_dim)
            vec[:m] = np.where(np.isfinite(arr[:m]), arr[:m], 0.0)

        change_scores = np.zeros(self.obs_dim, dtype=np.float64)
        if self._prev_obs is not None:
            delta = np.abs(vec - self._prev_obs)
            denom = self._ema_abs_delta + delta + 1e-6
            change_scores = delta / denom
            self._ema_abs_delta = self.ema_decay * self._ema_abs_delta + (1.0 - self.ema_decay) * delta
        self._prev_obs = vec.copy()
        self._last_change_scores = change_scores.copy()

        node_map: Dict[str, float] = {name: float(vec[i]) for i, name in enumerate(self.obs_names)}
        if self.context_names:
            ctx_src = context_overrides if context_overrides is not None else (obs if isinstance(obs, Mapping) else {})
            for cname in self.context_names:
                cv = ctx_src.get(cname, 0.0)
                node_map[cname] = float(cv) if isfinite(float(cv)) else 0.0
        sm_vals: Dict[str, float] = {
            "sm.change_max": float(change_scores.max()) if len(change_scores) else 0.0,
            "sm.surprise": 0.0,
            "sm.budget_left": 1.0,
            "sm.stagnation": 0.0,
            "sm.uncovered_ratio": 1.0,
            "sm.active_ops": float(len(self.op_pool.active_operators())),
            "sm.archived_ops": float(len(self.op_pool.archived_operators())),
            "sm.study_roi": 0.0,
        }
        if sm_overrides:
            for k, v in sm_overrides.items():
                if k in sm_vals and isfinite(float(v)):
                    sm_vals[k] = float(v)
        node_map.update(sm_vals)

        for dname, spec in self.derived_nodes.items():
            if spec.status != "active":
                continue
            val = spec.expr.eval_dict(node_map, lifted_ops=self.op_pool.operators)
            if val is not None and isfinite(val):
                node_map[dname] = float(val)

        state = self.bank.annotate(State(vec))
        state = self.bank.annotate_inputs(state, sm_vals)
        change_dict = {name: float(change_scores[i]) for i, name in enumerate(self.obs_names)}
        return state, node_map, change_dict

    def top_changed_nodes(self, k: int = 8) -> List[str]:
        if self.obs_dim == 0:
            return []
        order = np.argsort(-self._last_change_scores)
        return [self.obs_names[int(i)] for i in order[: max(int(k), 1)]]

    # -------------------------------------------------------------------------
    # Short-Term Tier Operations
    # -------------------------------------------------------------------------
    def commit_short_term(
        self,
        fact_index: int,
        node_map: Mapping[str, float],
        actual_y: float,
        baseline_pred: float,
        formal_err: float,
        *,
        formal_pred: Optional[float] = None,
        fact_ref: Optional[FactRef] = None,
        chosen_source: Optional[str] = None,
        origin_ref: Optional[OperationRef] = None,
    ) -> None:
        if fact_ref is not None and fact_ref.index != fact_index:
            raise ValueError("forecast address does not match the committed fact")
        self.short_term.append(
            ShortTermFrame(
                fact_index=int(fact_index),
                node_map=dict(node_map),
                actual_y=float(actual_y),
                baseline_pred=float(baseline_pred),
                formal_err=float(formal_err),
                formal_pred=float(formal_pred) if formal_pred is not None else None,
                fact_ref=fact_ref,
                chosen_source=chosen_source,
                origin_ref=origin_ref,
            )
        )
        if len(self.short_term) > self.max_short_term:
            self.short_term = self.short_term[-self.max_short_term :]
        obs_vec = np.asarray([node_map.get(nm, 0.0) for nm in self.obs_names], dtype=np.float64)
        self.cooccurrence.update(obs_vec, abs(float(actual_y) - float(baseline_pred)))

    def settled_history(self, window: int, *, stop: int) -> Tuple[ShortTermFrame, ...]:
        """Return detached frames in [stop - window, stop), in fact order.

        Pass the absolute fact clock as stop. A forecast issued at i first
        becomes visible at i + 1, after settlement. Expired facts stay absent.
        History spans regimes and never consults a later boundary marker.
        """
        if type(window) is not int or type(stop) is not int or window < 0 or stop < 0:
            raise ValueError("expected a nonnegative window and exclusive fact clock")
        return tuple(
            replace(frame, node_map=frame.node_map.copy())
            for frame in self.short_term if stop - window <= frame.fact_index < stop
        )

    def mark_regime_boundary(self, fact_index: int) -> None:
        """Mark a causal regime boundary so short-term study/wake reads only post-shift frames."""
        self._regime_start_fact = max(self._regime_start_fact, int(fact_index))
        self.cooccurrence.reset()

    def current_regime_len(self) -> int:
        return sum(1 for fr in self.short_term if fr.fact_index >= self._regime_start_fact)

    def recent_batch(
        self, window: int, *, post_shift_only: bool = True, extra_inputs: Sequence[str] = ()
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """Include requested optional columns only where every issued frame had the input."""
        pool = [fr for fr in self.short_term if (not post_shift_only or fr.fact_index >= self._regime_start_fact)]
        if not pool:
            pool = self.short_term
        win = min(len(pool), max(int(window), 1))
        frames = pool[-win:]
        mat = {nm: np.asarray([fr.node_map[nm] for fr in frames], dtype=np.float64) for nm in self.obs_names}
        for name in extra_inputs:
            if name in mat or not frames:
                continue
            if all(fr.node_map.get(name) is not None and isfinite(fr.node_map[name]) for fr in frames):
                mat[name] = np.asarray([fr.node_map[name] for fr in frames], dtype=np.float64)
        y = np.asarray([fr.actual_y for fr in frames], dtype=np.float64)
        base = np.asarray([fr.baseline_pred for fr in frames], dtype=np.float64)
        return mat, y, base

    # -------------------------------------------------------------------------
    # Long-Term & Archive Tier Operations (Bound Expressions & Lifted Operators)
    # -------------------------------------------------------------------------
    def register_bound_expr(self, be: Any) -> Tuple[Any, bool]:
        """Deduplicate executable versions, keeping each refit's evidence separate."""
        numeric = isinstance(be.expr, ExprNode)
        ckey = be.expr.canonical_key() if numeric else ("program", be.expr.key())
        primary = self._expr_canonical.get(ckey)
        indexed = (primary, *self._other_calibrations.get(ckey, ()))
        versions = [eid for eid in indexed if eid in self.bound_exprs]
        for eid in versions:
            ex = self.bound_exprs[eid]
            if numeric and not (
                isclose(ex.scale, be.scale, rel_tol=1e-12)
                and isclose(ex.bias, be.bias, rel_tol=1e-12, abs_tol=1e-12)
            ):
                continue
            if ex.status == "archived":
                ex.status = "shadow"
                ex.shadow_verified = False
                ex.shadow_trials = 0
                ex.shadow_mae_gain_sum = 0.0
                ex.shadow_base_err_sum = 0.0
                ex.shadow_expr_err_sum = 0.0
                ex.live_uses = 0
                ex.live_mae_gain_sum = 0.0
                ex.recent_err_ema = 0.0
                ex.image = ex.image_ref = None
                ex.trace_features = ()
                self.expr_wakeups += 1
            return ex, False
        if be.expr_id in self.bound_exprs:
            raise ValueError("different binding already uses this expression ID")
        be.lifted_parents = self.op_pool.direct_ids(be.expr) if numeric else ()
        # Bound noisy refits per tree. Reserve room beyond the active budget for
        # a verified archive and a fresh trial. Ties discard the oldest first.
        if numeric and len(versions) >= self.max_active_exprs + 2:
            inactive = (self.bound_exprs[eid] for eid in versions if self.bound_exprs[eid].status != "active")
            old = min(inactive, key=lambda v: (v.shadow_verified, v.status == "shadow"))
            versions.remove(old.expr_id)
            del self.bound_exprs[old.expr_id]
        self.bound_exprs[be.expr_id] = be
        versions.append(be.expr_id)
        self._expr_canonical[ckey] = versions[0]
        if len(versions) > 1:
            self._other_calibrations[ckey] = versions[1:]
        else:
            self._other_calibrations.pop(ckey, None)
        return be, True

    def active_exprs(self) -> Dict[str, Any]:
        return {k: v for k, v in self.bound_exprs.items() if v.status == "active"}

    def archived_exprs(self) -> Dict[str, Any]:
        return {k: v for k, v in self.bound_exprs.items() if v.status == "archived"}

    def can_wake(self, exclude: Sequence[str]) -> bool:
        return any(eid not in exclude and (isinstance(be.expr, ExprNode) or be.shadow_verified)
                   for eid, be in self.archived_exprs().items())

    def expression_overflow(
        self, utilities: Mapping[str, Tuple[float, float]], *, preferred: set[str]
    ) -> List[str]:
        """Prefer new promotions or wakes but count every expression against F5."""
        excess = len(utilities) - self.max_active_exprs
        if excess <= 0:
            return []
        return sorted(utilities, key=lambda eid: (eid in preferred, utilities[eid]))[:excess]

    def enforce_expr_capacity(self, *, exclude: set[str] | None = None) -> List[str]:
        preferred = exclude or set()
        demoted: List[str] = []
        # Deduplicate active calibrated variants of the same canonical ExprNode tree:
        # keep only the strongest active calibration per tree so refits never occupy
        # multiple active slots simultaneously.
        by_tree: Dict[Tuple[Any, ...], List[str]] = {}
        for eid, be in self.active_exprs().items():
            if isinstance(be.expr, ExprNode):
                by_tree.setdefault(be.expr.canonical_key(), []).append(eid)
        for eids in by_tree.values():
            if len(eids) <= 1:
                continue
            keeper = max(
                eids,
                key=lambda eid: (
                    eid in preferred,
                    -self.bound_exprs[eid].recent_err_ema,
                    self.bound_exprs[eid].live_mae_gain_sum,
                ),
            )
            for eid in eids:
                if eid != keeper:
                    self.bound_exprs[eid].status = "archived"
                    demoted.append(eid)

        cap_demoted = self.expression_overflow(
            {eid: (-be.recent_err_ema, be.live_mae_gain_sum) for eid, be in self.active_exprs().items()},
            preferred=preferred,
        )
        for eid in cap_demoted:
            self.bound_exprs[eid].status = "archived"
        demoted.extend(cap_demoted)
        return demoted

    def wake_matching_archived_exprs(
        self,
        atomic_ops: Mapping[str, Any],
        *,
        exclude: Sequence[str] = (),
        window: int = 8,
        min_rel_gain: float = 0.40,
        replayed: Mapping[str, Any] | None = None,
    ) -> List[str]:
        """Low-cost archive scan: wake archived expressions that immediately fit recent frames!"""
        # A program's mutable state cannot be recovered by replaying independent rows.
        archived = {eid: be for eid, be in self.archived_exprs().items() if isinstance(be.expr, ExprNode)}
        for eid in exclude:
            archived.pop(eid, None)
        if (not archived and not replayed) or self.current_regime_len() < 3:
            return []
        inputs = tuple(dict.fromkeys(name for be in archived.values() for name in be.expr.referenced_vars()))
        mat, y, base = self.recent_batch(window, post_shift_only=True, extra_inputs=inputs)
        base_mae = float(np.mean(np.abs(y - base)))
        best_eid: Optional[str] = None
        best_mae: float = 1e18
        lifted_all = self.op_pool.operators
        for eid, be in archived.items():
            if base_mae < 1e-4:
                break
            arr = be.expr.eval_batch(mat, atomic_ops=atomic_ops, lifted_ops=lifted_all)
            if arr is None:
                continue
            mae = float(np.mean(np.abs(y - (be.scale * arr + be.bias))))
            rel_gain = (base_mae - mae) / max(base_mae, 1e-8)
            if rel_gain >= min_rel_gain and mae < best_mae:
                best_mae = mae
                best_eid = eid
        for eid, replay in (replayed or {}).items():
            if eid in exclude or replay.baseline < 1e-4:
                continue
            if replay.mae <= (1. - min_rel_gain) * replay.baseline and replay.mae < best_mae:
                best_mae, best_eid = replay.mae, eid
        woken: List[str] = []
        if best_eid is not None:
            be = self.bound_exprs[best_eid]
            if not be.shadow_verified:
                # The window selected this candidate. It cannot also validate it.
                self.register_bound_expr(be)
                return []
            if replayed and best_eid in replayed:
                replay = replayed[best_eid]
                be.image, be.image_ref = replay.image, replay.ref
            for lop_id in be.lifted_parents:
                self.op_pool.wake_archived(lop_id)
            be.status = "active"
            be.recent_err_ema = best_mae
            self.expr_wakeups += 1
            woken.append(best_eid)
            self.enforce_expr_capacity(exclude={best_eid})
        return woken

    def register_derived_node(self, name: str, expr: Any, origin_ref: OperationRef, *, status: str = "shadow") -> DerivedNodeSpec:
        spec = DerivedNodeSpec(name=str(name), expr=expr, origin_ref=origin_ref, status=str(status))
        self.derived_nodes[spec.name] = spec
        if hasattr(expr, "canonical_key"):
            self._derived_canonical[expr.canonical_key()] = spec.name
        return spec

    def active_derived_names(self) -> Tuple[str, ...]:
        return tuple(nm for nm, sp in self.derived_nodes.items() if sp.status == "active")

    def promote_derived_concept(
        self,
        expr: Any,
        origin_ref: OperationRef,
        *,
        initial_gain: float = 0.0,
    ) -> Optional[DerivedNodeSpec]:
        """Autonomously crystallize a compact, pure observed-var ExprNode into a shared DerivedNode.

        Enforces deduplication by canonical tree, acyclic depth/size bounds, and F5-style
        active capacity homeostasis (archiving idle concepts when full while protecting any
        concept currently referenced by active rules).
        """
        if not isinstance(expr, ExprNode):
            return None
        # Only compact, pure observed-variable algebraic sub-structures become shared concepts
        if not (1 <= expr.depth() <= 2 and 2 <= expr.size() <= 5):
            return None
        obs_set = set(self.obs_names)
        ref_vars = expr.referenced_vars()
        if not ref_vars or not set(ref_vars).issubset(obs_set):
            return None
        called = set(expr.called_ops())
        if called & {"select", "lt", "gt"}:
            return None
        # Avoid constants inside crystallized concepts
        pending = [expr]
        while pending:
            nd = pending.pop()
            if nd.kind == "const":
                return None
            pending.extend(nd.args)

        ckey = expr.canonical_key()
        existing_name = self._derived_canonical.get(ckey)
        if existing_name is not None and existing_name in self.derived_nodes:
            sp = self.derived_nodes[existing_name]
            if sp.status != "active":
                sp.status = "active"
            sp.net_gain += float(initial_gain)
            self.enforce_derived_capacity(preferred={sp.name})
            return sp

        while f"d{self._next_derived_id}" in self.derived_nodes or f"d{self._next_derived_id}" in self.name_to_idx:
            self._next_derived_id += 1
        dname = f"d{self._next_derived_id}"
        self._next_derived_id += 1
        spec = self.register_derived_node(dname, expr, origin_ref, status="active")
        spec.net_gain = float(initial_gain)
        self.enforce_derived_capacity(preferred={spec.name})
        return spec if spec.status == "active" else None

    def enforce_derived_capacity(self, *, preferred: set[str] | None = None) -> List[str]:
        """F5-style capacity homeostasis for derived concept nodes."""
        pref = preferred or set()
        actives = [nm for nm, sp in self.derived_nodes.items() if sp.status == "active"]
        excess = len(actives) - self.max_derived_nodes
        if excess <= 0:
            return []
        in_use: set[str] = set()
        for be in self.active_exprs().values():
            if isinstance(be.expr, ExprNode):
                in_use.update(be.expr.referenced_vars())
        candidates = sorted(
            actives,
            key=lambda nm: (
                nm in in_use,
                nm in pref,
                self.derived_nodes[nm].uses,
                self.derived_nodes[nm].net_gain,
            ),
        )
        archived: List[str] = []
        for nm in candidates[:excess]:
            if nm in in_use:
                continue
            self.derived_nodes[nm].status = "archived"
            archived.append(nm)
        return archived


# Backward-compatible alias
SelfGrowingNodeSpace = UnifiedNodeStore
