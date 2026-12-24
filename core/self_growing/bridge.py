"""v3.3 Capability Primitives: Progressive Refinement, Bidirectional Frontiers & Crack-Meeting Bridge.

Rather than hard-coding a task-specific search algorithm, this module provides four general
substrate capabilities that operate strictly under the ImmutableKernel (F1–F5):

1. **Intermediate Feature Materialization** (``IntermediateFeature``):
   Allows partial-signal sub-expressions that pass a strict *local* holdout self-acceptance gate
   to be materialized as reusable building blocks (supporting bottom-up refinement from coarse to fine).
2. **Associative Knowledge Index** (``AssociativeIndex``):
   Tracks empirical positive links between features and operators so forward/backward probing
   prioritizes historically compatible knowledge instead of blind enumeration.
3. **Continuous Bidirectional Frontier & Crack-Meeting Bridge** (``BidirectionalFrontierBridge``):
   Expands a bounded Forward Frontier from observed + intermediate features and a bounded Backward
   Frontier by backprojecting the target / unexpected residual anchor through invertible primitives.
   When a forward feature collides with a backward subgoal (``|corr| >= threshold`` or tight L1),
   the two cracks are spliced into a complete depth-3/4 hypothesis for Kernel F4 holdout verification.
4. **Discrete Symbolic Coarse-to-Fine Refinement & Multi-Hop Bidirectional Bridge**
   (``SymbolicBidirectionalBridge``):
   - Refines coarse symbolic pointer rules by contrasting Hits vs Misses to extract distinguishing guards.
   - Performs bounded bidirectional state-transition meet-in-the-middle search over learned transitions.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, Hashable, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from core.self_growing.operators import (
    AtomicOp,
    BackwardSubgoal,
    ExprNode,
    LiftedOperator,
    backproject_binary,
    backproject_unary,
    simplify_expr,
)

if TYPE_CHECKING:
    from core.self_growing.nodes import CooccurrenceGraph
    from core.self_growing.symbolic import SymbolicPointerRule


# =============================================================================
# 1. Intermediate Feature Materialization & Associative Index
# =============================================================================
@dataclass(frozen=True)
class IntermediateFeature:
    """A partial-signal intermediate building block that passed local holdout self-acceptance."""

    expr: ExprNode
    local_rel_gain: float
    val_mae_after: float
    round_index: int


class AssociativeIndex:
    """Empirical association table linking feature names <-> operator names."""

    def __init__(self) -> None:
        self.weights: Dict[Tuple[str, str], float] = defaultdict(float)

    def reinforce(self, expr: ExprNode, gain: float) -> None:
        if gain <= 0.0:
            return
        vars_used = expr.referenced_vars()
        ops_used: List[str] = []

        def _walk(node: ExprNode) -> None:
            if node.kind == "call":
                ops_used.append(str(node.value))
                for ch in node.args:
                    _walk(ch)

        _walk(expr)
        for v in vars_used:
            for op in ops_used:
                self.weights[(v, op)] += float(gain)

    def op_prior(self, var_names: Sequence[str], op_name: str) -> float:
        return sum(self.weights.get((v, op_name), 0.0) for v in var_names)


# =============================================================================
# 2. Continuous Bidirectional Frontier & Progressive Refinement Bridge
# =============================================================================
@dataclass(frozen=True)
class FrontierNode:
    """One materialized vector in the Forward Frontier (evaluated strictly on discovery fold)."""

    expr: ExprNode
    vec_tr: np.ndarray
    depth: int
    relevance: float


@dataclass(frozen=True)
class BridgeResult:
    """Outcome of a bounded bidirectional + progressive refinement bridge pass."""

    best_expr: Optional[ExprNode]
    best_val_mae: float
    baseline_val_mae: float
    trials_used: int
    spliced_hypotheses: int
    refinement_steps: Tuple[IntermediateFeature, ...]
    mode: str  # "bidirectional_splice" | "progressive_refinement" | "none"


def _abs_corr(a: np.ndarray, b: np.ndarray) -> float:
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa < 1e-8 or sb < 1e-8:
        return 0.0
    return abs(float(np.mean((a - a.mean()) * (b - b.mean()))) / (sa * sb))


def _fit_affine_tr(pred_tr: np.ndarray, target_tr: np.ndarray) -> Tuple[float, float]:
    var = float(np.var(pred_tr))
    if var < 1e-10:
        return 1.0, 0.0
    cov = float(np.mean((pred_tr - pred_tr.mean()) * (target_tr - target_tr.mean())))
    sc = cov / var
    bi = float(target_tr.mean() - sc * pred_tr.mean())
    if not (np.isfinite(sc) and np.isfinite(bi)):
        return 1.0, 0.0
    return sc, bi


class BidirectionalFrontierBridge:
    """Continuous bidirectional crack-meeting + progressive residual refinement capability.

    Strict Kernel F1/F4 discipline:
      - Forward and Backward frontiers are constructed ONLY on ``mat_tr / y_tr``.
      - Every candidate hypothesis and every local-refinement intermediate step is accepted ONLY
        if it strictly improves error on the unseen holdout slice ``mat_va / y_va``.
    """

    def __init__(
        self,
        *,
        max_forward_frontier: int = 72,
        max_backward_anchors: int = 24,
        max_refinement_rounds: int = 3,
        collision_corr_threshold: float = 0.90,
        local_accept_rel_gain: float = 0.12,
        associative_index: Optional[AssociativeIndex] = None,
    ) -> None:
        self.max_forward_frontier = int(max_forward_frontier)
        self.max_backward_anchors = int(max_backward_anchors)
        self.max_refinement_rounds = int(max_refinement_rounds)
        self.collision_corr_threshold = float(collision_corr_threshold)
        self.local_accept_rel_gain = float(local_accept_rel_gain)
        self.assoc = associative_index if associative_index is not None else AssociativeIndex()

    def _build_forward_frontier(
        self,
        mat_tr: Dict[str, np.ndarray],
        target_tr: np.ndarray,
        top_names: Sequence[str],
        lifted_ops: Mapping[str, LiftedOperator],
        *,
        extra_nodes: Sequence[Tuple[ExprNode, np.ndarray]] = (),
        cooccurrence: Optional["CooccurrenceGraph"] = None,
    ) -> List[FrontierNode]:
        """Build depth-0 + depth-1 Forward Frontier on discovery fold (guided by CooccurrenceGraph)."""
        abs_t = np.abs(target_tr)
        seen: Set[Tuple[Any, ...]] = set()
        frontier: List[FrontierNode] = []
        name_to_idx = {nm: i for i, nm in enumerate(cooccurrence.obs_names)} if cooccurrence is not None else {}

        def _add(expr: ExprNode, vec: Optional[np.ndarray], depth: int) -> None:
            if vec is None or not np.all(np.isfinite(vec)) or float(np.std(vec)) < 1e-8:
                return
            ck = expr.canonical_key()
            if ck in seen:
                return
            seen.add(ck)
            rel = max(_abs_corr(vec, target_tr), _abs_corr(np.abs(vec), abs_t))
            # Mild associative boost from historically compatible operators
            if expr.kind == "call":
                rel += 0.03 * min(self.assoc.op_prior(expr.referenced_vars(), str(expr.value)), 3.0)
                # Co-occurrence graph guidance boost for pairwise interactions (only when statistically confident)
                if cooccurrence is not None and cooccurrence.is_confident() and len(expr.args) == 2:
                    vs = expr.referenced_vars()
                    if len(vs) == 2 and vs[0] in name_to_idx and vs[1] in name_to_idx:
                        rel += 0.15 * cooccurrence.pair_score(name_to_idx[vs[0]], name_to_idx[vs[1]])
            frontier.append(FrontierNode(expr=expr, vec_tr=vec, depth=depth, relevance=float(rel)))

        # Depth-0: base nominated variables + previously materialized intermediate nodes
        for nm in top_names:
            _add(ExprNode("var", nm), mat_tr[nm], depth=0)
        for ex, vec in extra_nodes:
            _add(ex, vec, depth=ex.depth())

        # Depth-1: unary + binary atomic ops over top_names
        for nm in top_names:
            v = mat_tr[nm]
            _add(ExprNode("call", "sq", (ExprNode("var", nm),)), v * v, depth=1)
            _add(ExprNode("call", "abs", (ExprNode("var", nm),)), np.abs(v), depth=1)

        n = len(top_names)
        for i in range(n):
            a_nm = top_names[i]
            va = mat_tr[a_nm]
            ea = ExprNode("var", a_nm)
            for j in range(i + 1, n):
                b_nm = top_names[j]
                vb = mat_tr[b_nm]
                eb = ExprNode("var", b_nm)
                _add(ExprNode("call", "mul", (ea, eb)), va * vb, depth=1)
                _add(ExprNode("call", "add", (ea, eb)), va + vb, depth=1)
                _add(ExprNode("call", "sub", (ea, eb)), va - vb, depth=1)
                _add(ExprNode("call", "sub", (eb, ea)), vb - va, depth=1)

        # Also include active LiftedOperators (arity 2) in the forward frontier
        for op_id, lop in lifted_ops.items():
            if lop.status != "active" or lop.arity != 2:
                continue
            for i in range(min(n, 6)):
                for j in range(min(n, 6)):
                    if i == j:
                        continue
                    ex = ExprNode("call", op_id, (ExprNode("var", top_names[i]), ExprNode("var", top_names[j])))
                    vec = ex.eval_batch(mat_tr, lifted_ops=lifted_ops)
                    _add(ex, vec, depth=1)

        # Keep ALL depth-0 nodes + top-relevance depth-1 nodes up to cap
        d0 = [fn for fn in frontier if fn.depth == 0]
        d1 = [fn for fn in frontier if fn.depth > 0]
        d1.sort(key=lambda fn: -fn.relevance)
        keep_d1 = max(self.max_forward_frontier - len(d0), 16)
        return d0 + d1[:keep_d1]

    def _find_crack_collisions(
        self,
        frontier: Sequence[FrontierNode],
        target_tr: np.ndarray,
        *,
        max_hypotheses: int = 32,
    ) -> List[ExprNode]:
        """Expand Backward Frontier from target_tr and detect vectorized collisions with Forward Frontier."""
        if not frontier:
            return []

        # Build Backward Frontier subgoals: unary (sq, neg) + binary against top forward anchors
        subgoals: List[BackwardSubgoal] = list(backproject_unary(target_tr))
        anchors = sorted(frontier, key=lambda fn: -fn.relevance)[: self.max_backward_anchors]
        for anc in anchors:
            subgoals.extend(backproject_binary(target_tr, anc.vec_tr, anc.expr))

        # Also 2-step backward for unary sq(target): if sqrt(target) exists, backproject sqrt(target) against anchors!
        for sg in list(subgoals):
            if sg.op_name == "sq":
                sqrt_t = sg.needed_vec
                for anc in anchors[: min(12, len(anchors))]:
                    for sub2 in backproject_binary(sqrt_t, anc.vec_tr, anc.expr):
                        # Wrap sub2 inside sq(...)
                        subgoals.append(
                            _WrappedBackwardSubgoal(outer_op="sq", inner=sub2)  # type: ignore[arg-type]
                        )

        if not subgoals:
            return []

        # Vectorized normalized dot-product matrix: S = B_norm @ F_norm.T
        f_mat = np.stack([fn.vec_tr for fn in frontier], axis=0)
        f_centered = f_mat - f_mat.mean(axis=1, keepdims=True)
        f_norms = np.linalg.norm(f_centered, axis=1, keepdims=True) + 1e-12
        f_unit = f_centered / f_norms

        b_mat = np.stack([sg.needed_vec for sg in subgoals], axis=0)
        b_centered = b_mat - b_mat.mean(axis=1, keepdims=True)
        b_norms = np.linalg.norm(b_centered, axis=1, keepdims=True) + 1e-12
        b_unit = b_centered / b_norms

        sim = b_unit @ f_unit.T  # shape (M_b, M_f)
        abs_sim = np.abs(sim)

        # Extract top crack collisions above threshold
        rows, cols = np.where(abs_sim >= self.collision_corr_threshold)
        if len(rows) == 0:
            return []
        order = np.argsort(-abs_sim[rows, cols])
        hyps: List[ExprNode] = []
        seen: Set[Tuple[Any, ...]] = set()
        for idx in order:
            r = int(rows[idx])
            c = int(cols[idx])
            sg = subgoals[r]
            fn = frontier[c]
            # Avoid degenerate self-cancellation like sub(sub(a,b), neg(sub(b,a))) == 0
            if sg.known_expr is not None and (set(sg.known_expr.referenced_vars()) & set(fn.expr.referenced_vars())):
                continue
            match_expr = fn.expr if sim[r, c] >= 0.0 else ExprNode("call", "neg", (fn.expr,))
            hyp = sg.splice(match_expr)
            ck = hyp.canonical_key()
            if ck not in seen:
                seen.add(ck)
                hyps.append(hyp)
                if len(hyps) >= max_hypotheses:
                    break
        return hyps

    def _find_salient_zero_slice_hypotheses(
        self,
        frontier: Sequence[FrontierNode],
        target_tr: np.ndarray,
        *,
        max_hypotheses: int = 12,
    ) -> List[ExprNode]:
        """v3.4 Salient Extreme-Intensity Slice Filter: resolves sign-ambiguous non-injective sq/abs!

        When ``target_tr >= 0``, points near ``target_tr == 0`` form a salient zero-crossing slice
        where ``sq(F_i + F_j) == 0  <=>  F_i + F_j == 0`` with ZERO sign ambiguity!
        """
        if not frontier or len(target_tr) < 10:
            return []
        if float(np.min(target_tr)) < -1e-6 or float(np.max(target_tr)) <= 1e-4:
            return []
        k_low = max(4, int(0.30 * len(target_tr)))
        low_idx = np.argsort(target_tr)[:k_low]

        pool = list(frontier[: min(48, len(frontier))])
        n = len(pool)
        # Pre-slice frontier vectors onto the salient zero-crossing subset
        sliced = np.stack([fn.vec_tr[low_idx] for fn in pool], axis=0)  # (M, K)
        scales = np.asarray([float(np.mean(np.abs(fn.vec_tr))) + 1e-8 for fn in pool], dtype=np.float64)

        scored: List[Tuple[float, ExprNode]] = []
        for i in range(n):
            vi = sliced[i]
            si = scales[i]
            ei = pool[i].expr
            fi_full = pool[i].vec_tr
            vi_vars = set(ei.referenced_vars())
            for j in range(i + 1, n):
                ej = pool[j].expr
                if vi_vars & set(ej.referenced_vars()):
                    continue
                vj = sliced[j]
                denom = si + scales[j]
                r_add = float(np.mean(np.abs(vi + vj))) / denom
                if r_add < 0.42:
                    full_sq = (fi_full + pool[j].vec_tr) ** 2
                    corr = _abs_corr(full_sq, target_tr)
                    if corr >= 0.85:
                        scored.append((-corr, ExprNode("call", "sq", (ExprNode("call", "add", (ei, ej)),))))
                r_sub = float(np.mean(np.abs(vi - vj))) / denom
                if r_sub < 0.42:
                    full_sq = (fi_full - pool[j].vec_tr) ** 2
                    corr = _abs_corr(full_sq, target_tr)
                    if corr >= 0.85:
                        scored.append((-corr, ExprNode("call", "sq", (ExprNode("call", "sub", (ei, ej)),))))

        scored.sort(key=lambda x: x[0])
        out: List[ExprNode] = []
        seen: Set[Tuple[Any, ...]] = set()
        for _, hyp in scored:
            ck = hyp.canonical_key()
            if ck not in seen:
                seen.add(ck)
                out.append(hyp)
                if len(out) >= max_hypotheses:
                    break
        return out

    def solve(
        self,
        mat_tr: Dict[str, np.ndarray],
        y_tr: np.ndarray,
        mat_va: Dict[str, np.ndarray],
        y_va: np.ndarray,
        baseline_va: np.ndarray,
        top_names: Sequence[str],
        *,
        lifted_ops: Mapping[str, LiftedOperator] = (),
        cooccurrence: Optional["CooccurrenceGraph"] = None,
        budget_trials: int = 120,
        calibrate_linear: bool = False,
    ) -> BridgeResult:
        """Run bounded bidirectional crack-meeting + progressive residual refinement.

        Scenario 2 (Bidirectional Crack-Meeting):
            Directly collides Forward & Backward frontiers on the full target signal.
        Scenario 1 (Progressive Refinement):
            If the full target is not yet solved, accepts a locally-verified partial building block
            that strictly reduces holdout residual, subtracts it, and repeats on the remaining residual!
        """
        lifted_map: Mapping[str, LiftedOperator] = lifted_ops if isinstance(lifted_ops, Mapping) else {}
        base_val_mae = float(np.mean(np.abs(y_va - baseline_va)))
        best_expr: Optional[ExprNode] = None
        best_val_mae: float = base_val_mae
        best_mode: str = "none"
        trials_used = 0
        spliced_count = 0

        def _eval_holdout(expr: ExprNode) -> Optional[float]:
            nonlocal trials_used
            trials_used += 1
            p_tr = expr.eval_batch(mat_tr, lifted_ops=lifted_map)
            if p_tr is None or float(np.std(p_tr)) < 1e-6:
                return None
            p_va = expr.eval_batch(mat_va, lifted_ops=lifted_map)
            if p_va is None:
                return None
            if calibrate_linear:
                sc, bi = _fit_affine_tr(p_tr, y_tr)
                p_va = sc * p_va + bi
            mae = float(np.mean(np.abs(y_va - p_va)))
            return mae if np.isfinite(mae) else None

        # Progressive refinement loop: start with residual = full target y
        cur_expr: Optional[ExprNode] = None
        cur_tr_pred = np.zeros_like(y_tr)
        cur_va_pred = np.zeros_like(y_va)
        cur_val_mae = float(np.mean(np.abs(y_va)))
        refinement_steps: List[IntermediateFeature] = []
        extra_nodes: List[Tuple[ExprNode, np.ndarray]] = []

        for rnd in range(self.max_refinement_rounds):
            if trials_used >= budget_trials:
                break
            res_tr = y_tr - cur_tr_pred
            res_va = y_va - cur_va_pred
            res_va_mae = float(np.mean(np.abs(res_va)))
            if res_va_mae < 1e-4:
                break

            # 1. Re-extract features against the CURRENT residual (Scenario 1: refine features on remaining error!)
            if rnd == 0 or len(mat_tr) <= len(top_names):
                round_names = list(top_names)
            else:
                abs_r = np.abs(res_tr)
                scored_cols = [
                    (max(_abs_corr(vec, res_tr), _abs_corr(vec * vec, res_tr), _abs_corr(np.abs(vec), abs_r)), nm)
                    for nm, vec in mat_tr.items()
                ]
                scored_cols.sort(key=lambda x: -x[0])
                round_names = [nm for _, nm in scored_cols[: len(top_names)]]

            # Build Forward Frontier on current residual (guided by CooccurrenceGraph!)
            frontier = self._build_forward_frontier(
                mat_tr, res_tr, round_names, lifted_map, extra_nodes=extra_nodes, cooccurrence=cooccurrence
            )

            # 2. Salient Zero-Slice (high-confidence non-injective) + Bidirectional Crack-Meeting
            spliced: List[ExprNode] = []
            if cur_expr is None:
                spliced.extend(
                    self._find_salient_zero_slice_hypotheses(
                        frontier, res_tr, max_hypotheses=min(8, max(budget_trials - trials_used, 1))
                    )
                )
            spliced.extend(
                self._find_crack_collisions(
                    frontier, res_tr, max_hypotheses=min(24, max(budget_trials - trials_used, 1))
                )
            )
            spliced_count += len(spliced)
            for hyp in spliced:
                if trials_used >= budget_trials:
                    break
                full_hyp = simplify_expr(hyp if cur_expr is None else ExprNode("call", "add", (cur_expr, hyp)))
                mae = _eval_holdout(full_hyp)
                if mae is not None and mae + 1e-6 < best_val_mae:
                    best_val_mae = mae
                    best_expr = full_hyp
                    best_mode = "bidirectional_splice" if cur_expr is None else "progressive_refinement"
                    if mae < 1e-4:
                        self.assoc.reinforce(full_hyp, max(base_val_mae - mae, 0.1))
                        return BridgeResult(
                            best_expr=best_expr,
                            best_val_mae=best_val_mae,
                            baseline_val_mae=base_val_mae,
                            trials_used=trials_used,
                            spliced_hypotheses=spliced_count,
                            refinement_steps=tuple(refinement_steps),
                            mode=best_mode,
                        )

            # 3. Local Self-Acceptance (Scenario 1): select single best partial building block STRICTLY on discovery fold (res_tr),
            # then verify ONCE on holdout (res_va) — zero multiple-testing leakage onto holdout!
            res_tr_mae = float(np.mean(np.abs(res_tr)))
            best_part_expr: Optional[ExprNode] = None
            best_part_tr_mae: float = res_tr_mae
            best_part_tr: Optional[np.ndarray] = None
            best_part_sign: float = 1.0

            top_f = sorted(frontier, key=lambda fn: -fn.relevance)[: min(24, len(frontier))]
            for fn in top_f:
                sign = 1.0 if float(np.mean((fn.vec_tr - fn.vec_tr.mean()) * (res_tr - res_tr.mean()))) >= 0.0 else -1.0
                cand_tr = fn.vec_tr if sign > 0 else -fn.vec_tr
                new_res_tr_mae = float(np.mean(np.abs(res_tr - cand_tr)))
                if new_res_tr_mae < best_part_tr_mae:
                    best_part_tr_mae = new_res_tr_mae
                    best_part_expr = fn.expr if sign > 0 else ExprNode("call", "neg", (fn.expr,))
                    best_part_tr = cand_tr
                    best_part_sign = sign

            tr_rel_gain = (res_tr_mae - best_part_tr_mae) / max(res_tr_mae, 1e-8)
            accepted_local = False
            if (
                best_part_expr is not None
                and best_part_tr is not None
                and tr_rel_gain >= self.local_accept_rel_gain
                and trials_used < budget_trials
            ):
                trials_used += 1
                cand_va = best_part_expr.eval_batch(mat_va, lifted_ops=lifted_map)
                if cand_va is not None:
                    new_res_va_mae = float(np.mean(np.abs(res_va - cand_va)))
                    va_rel_gain = (res_va_mae - new_res_va_mae) / max(res_va_mae, 1e-8)
                    if va_rel_gain >= self.local_accept_rel_gain:
                        cur_expr = simplify_expr(
                            best_part_expr if cur_expr is None else ExprNode("call", "add", (cur_expr, best_part_expr))
                        )
                        cur_tr_pred = cur_tr_pred + best_part_tr
                        cur_va_pred = cur_va_pred + cand_va
                        cur_val_mae = new_res_va_mae
                        extra_nodes.append((cur_expr, cur_tr_pred))
                        refinement_steps.append(
                            IntermediateFeature(
                                expr=best_part_expr,
                                local_rel_gain=round(va_rel_gain, 4),
                                val_mae_after=round(cur_val_mae, 6),
                                round_index=rnd + 1,
                            )
                        )
                        self.assoc.reinforce(best_part_expr, va_rel_gain)
                        if cur_val_mae + 1e-6 < best_val_mae:
                            best_val_mae = cur_val_mae
                            best_expr = cur_expr
                            best_mode = "progressive_refinement"
                        accepted_local = True
            if not accepted_local:
                # Local self-acceptance failed -> stop refining (prevents overfitting on pure noise!)
                break

        if best_expr is not None:
            self.assoc.reinforce(best_expr, max(base_val_mae - best_val_mae, 0.05))
        return BridgeResult(
            best_expr=best_expr,
            best_val_mae=best_val_mae,
            baseline_val_mae=base_val_mae,
            trials_used=trials_used,
            spliced_hypotheses=spliced_count,
            refinement_steps=tuple(refinement_steps),
            mode=best_mode,
        )


@dataclass(frozen=True)
class _WrappedBackwardSubgoal:
    """Two-step backward subgoal wrapper, e.g. sq(inner_op(known, match))."""

    outer_op: str
    inner: BackwardSubgoal

    @property
    def needed_vec(self) -> np.ndarray:
        return self.inner.needed_vec

    @property
    def known_expr(self) -> Optional[ExprNode]:
        return self.inner.known_expr

    def splice(self, match_expr: ExprNode) -> ExprNode:
        return ExprNode("call", self.outer_op, (self.inner.splice(match_expr),))


# =============================================================================
# 3. Discrete Symbolic Coarse-to-Fine Refinement & Multi-Hop Bidirectional Bridge
# =============================================================================
@dataclass(frozen=True)
class TransitionPathResult:
    """Outcome of a discrete state-transition path search."""

    found: bool
    path_states: Tuple[Hashable, ...]
    path_ops: Tuple[str, ...]
    nodes_expanded: int
    bridge_state: Optional[Hashable] = None


class SymbolicBidirectionalBridge:
    """Discrete symbolic counterpart for Scenario 1 (coarse-to-fine refinement) & Scenario 2 (bidirectional bridge)."""

    @staticmethod
    def refine_coarse_rule(
        coarse_rule: "SymbolicPointerRule",
        frames: Sequence[Tuple[Tuple[Hashable, ...], Tuple[Tuple[Hashable, ...], ...], Hashable]],
        *,
        max_refined: int = 4,
        min_hit_coverage: float = 0.60,
    ) -> List["SymbolicPointerRule"]:
        """Scenario 1: Given a coarse rule with partial precision, contrast Hits vs Misses to add distinguishing guards."""
        from core.self_growing.symbolic import SymbolicPointerRule
        hits: List[Tuple[Tuple[Hashable, ...], Tuple[Tuple[Hashable, ...], ...], Hashable]] = []
        misses: List[Tuple[Tuple[Hashable, ...], Tuple[Tuple[Hashable, ...], ...], Hashable]] = []
        for ctx, recs, actual in frames:
            pred = coarse_rule.resolve(ctx, recs)
            if pred is None:
                continue
            if pred == actual:
                hits.append((ctx, recs, actual))
            else:
                misses.append((ctx, recs, actual))
        if not hits or not misses:
            return []

        existing_gq = {coarse_rule.query_offset} | {gq for gq, _ in coarse_rule.guards}
        # Collect candidate guards (gq, gd) present in Hits
        cand_counts: Dict[Tuple[int, int], int] = defaultdict(int)
        for ctx, recs, _ in hits:
            n_ctx = len(ctx)
            q_idx = n_ctx + coarse_rule.query_offset
            if q_idx < 0 or q_idx >= n_ctx:
                continue
            anchor = ctx[q_idx]
            # Find the firing match in records (most recent)
            for rec in reversed(recs):
                rlen = len(rec)
                matched_pos: Optional[int] = None
                for pos in range(rlen - 1, -1, -1):
                    if rec[pos] != anchor:
                        continue
                    tpos = pos + coarse_rule.memory_offset
                    if not (0 <= tpos < rlen):
                        continue
                    ok = True
                    for gq, gd in coarse_rule.guards:
                        gi, gpos = n_ctx + gq, pos + gd
                        if not (0 <= gi < n_ctx and 0 <= gpos < rlen and rec[gpos] == ctx[gi]):
                            ok = False
                            break
                    if ok:
                        matched_pos = pos
                        break
                if matched_pos is not None:
                    seen_in_frame: Set[Tuple[int, int]] = set()
                    for gq in range(-1, -n_ctx - 1, -1):
                        if gq in existing_gq:
                            continue
                        gtok = ctx[n_ctx + gq]
                        for gpos, rtok in enumerate(rec):
                            if gpos == matched_pos or rtok != gtok:
                                continue
                            gd = gpos - matched_pos
                            if abs(gd) <= 8:
                                seen_in_frame.add((gq, gd))
                    for gpair in seen_in_frame:
                        cand_counts[gpair] += 1
                    break

        # Score each candidate guard by Hit retention minus Miss firing rate (pure discriminative power!)
        scored: List[Tuple[float, float, SymbolicPointerRule]] = []
        n_hits = len(hits)
        n_misses = len(misses)
        for (gq, gd), h_cnt in cand_counts.items():
            if h_cnt / n_hits < min_hit_coverage:
                continue
            refined = SymbolicPointerRule(
                query_offset=coarse_rule.query_offset,
                memory_offset=coarse_rule.memory_offset,
                guards=tuple(sorted(coarse_rule.guards + ((gq, gd),))),
            )
            r_hits = sum(1 for ctx, recs, act in hits if refined.resolve(ctx, recs) == act)
            r_miss_fires = sum(1 for ctx, recs, _ in misses if refined.resolve(ctx, recs) is not None)
            hit_cov = r_hits / n_hits
            miss_rate = r_miss_fires / n_misses
            prec = r_hits / max(r_hits + r_miss_fires, 1)
            if hit_cov >= min_hit_coverage and (hit_cov - miss_rate) > 0.25:
                scored.append((prec, hit_cov - miss_rate, refined))

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [r for _, _, r in scored[:max_refined]]

    @staticmethod
    def search_unidirectional(
        transitions: Sequence[Tuple[Hashable, str, Hashable]],
        start: Hashable,
        goal: Hashable,
        *,
        max_expansions: int = 2000,
    ) -> TransitionPathResult:
        """Baseline forward-only bounded search over observed transitions."""
        if start == goal:
            return TransitionPathResult(True, (start,), (), 0, start)
        fwd: Dict[Hashable, List[Tuple[str, Hashable]]] = defaultdict(list)
        for s, op, d in transitions:
            fwd[s].append((op, d))

        q: deque[Hashable] = deque([start])
        parent: Dict[Hashable, Tuple[Optional[Hashable], Optional[str]]] = {start: (None, None)}
        expanded = 0
        while q and expanded < max_expansions:
            cur = q.popleft()
            expanded += 1
            for op, nxt in fwd.get(cur, ()):
                if nxt in parent:
                    continue
                parent[nxt] = (cur, op)
                if nxt == goal:
                    states: List[Hashable] = [goal]
                    ops: List[str] = []
                    node: Optional[Hashable] = goal
                    while node is not None:
                        p, pop = parent[node]
                        if p is not None and pop is not None:
                            states.append(p)
                            ops.append(pop)
                        node = p
                    states.reverse()
                    ops.reverse()
                    return TransitionPathResult(True, tuple(states), tuple(ops), expanded, goal)
                q.append(nxt)
        return TransitionPathResult(False, (), (), expanded, None)

    @staticmethod
    def search_bidirectional(
        transitions: Sequence[Tuple[Hashable, str, Hashable]],
        start: Hashable,
        goal: Hashable,
        *,
        max_expansions: int = 2000,
    ) -> TransitionPathResult:
        """Scenario 2: Bidirectional crack-meeting over forward & backward transition frontiers."""
        if start == goal:
            return TransitionPathResult(True, (start,), (), 0, start)
        fwd: Dict[Hashable, List[Tuple[str, Hashable]]] = defaultdict(list)
        bwd: Dict[Hashable, List[Tuple[str, Hashable]]] = defaultdict(list)
        for s, op, d in transitions:
            fwd[s].append((op, d))
            bwd[d].append((op, s))

        q_f: deque[Hashable] = deque([start])
        q_b: deque[Hashable] = deque([goal])
        par_f: Dict[Hashable, Tuple[Optional[Hashable], Optional[str]]] = {start: (None, None)}
        par_b: Dict[Hashable, Tuple[Optional[Hashable], Optional[str]]] = {goal: (None, None)}
        expanded = 0

        def _splice(mid: Hashable) -> TransitionPathResult:
            f_states: List[Hashable] = [mid]
            f_ops: List[str] = []
            node: Optional[Hashable] = mid
            while node is not None:
                p, pop = par_f[node]
                if p is not None and pop is not None:
                    f_states.append(p)
                    f_ops.append(pop)
                node = p
            f_states.reverse()
            f_ops.reverse()

            b_states: List[Hashable] = []
            b_ops: List[str] = []
            node = mid
            while node is not None:
                nxt, nop = par_b[node]
                if nxt is not None and nop is not None:
                    b_states.append(nxt)
                    b_ops.append(nop)
                node = nxt
            return TransitionPathResult(
                found=True,
                path_states=tuple(f_states + b_states),
                path_ops=tuple(f_ops + b_ops),
                nodes_expanded=expanded,
                bridge_state=mid,
            )

        while (q_f or q_b) and expanded < max_expansions:
            # Always expand the smaller frontier (classic meet-in-the-middle balance)
            expand_fwd = bool(q_f) and (not q_b or len(q_f) <= len(q_b))
            if expand_fwd:
                cur = q_f.popleft()
                expanded += 1
                for op, nxt in fwd.get(cur, ()):
                    if nxt in par_f:
                        continue
                    par_f[nxt] = (cur, op)
                    if nxt in par_b:
                        return _splice(nxt)
                    q_f.append(nxt)
            else:
                cur = q_b.popleft()
                expanded += 1
                for op, prev in bwd.get(cur, ()):
                    if prev in par_b:
                        continue
                    par_b[prev] = (cur, op)
                    if prev in par_f:
                        return _splice(prev)
                    q_b.append(prev)
        return TransitionPathResult(False, (), (), expanded, None)
