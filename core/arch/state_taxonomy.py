"""Precision-first hierarchical state taxonomy (opt-in, offline audit first).

Each ``StateNode`` holds a conjunction of generic ``Constraint`` predicates, a
static ``FeatureSpec`` extractor, parent/child links, and per-edge local
transition models (``EdgeModel``). Precision on held-out episodes—rather than
fixed dimensionality—governs whether a node's transitions are local and
reliable.

This is an experimental component (P0: data model + per-edge precision audit).
It is not wired into the default search/control stack.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class Constraint:
    """Generic scalar threshold constraint over a state coordinate."""

    feature: int
    op: str
    threshold: float

    def __post_init__(self) -> None:
        if self.op not in ("<", "<=", ">", ">="):
            raise ValueError(
                "Constraint.op must be one of '<', '<=', '>', '>=', got %r"
                % (self.op,)
            )
        if int(self.feature) < 0:
            raise ValueError("Constraint.feature must be non-negative")
        if not np.isfinite(float(self.threshold)):
            raise ValueError("Constraint.threshold must be finite")
        object.__setattr__(self, "feature", int(self.feature))
        object.__setattr__(self, "threshold", float(self.threshold))

    def matches(self, states: np.ndarray) -> np.ndarray:
        arr = np.asarray(states, dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        if self.feature >= arr.shape[1]:
            return np.zeros(len(arr), dtype=bool)
        col = arr[:, self.feature]
        if self.op == "<":
            return col < self.threshold
        if self.op == "<=":
            return col <= self.threshold
        if self.op == ">":
            return col > self.threshold
        return col >= self.threshold

    def negated(self) -> "Constraint":
        """Return the strict complementary threshold constraint.

        ``<= t`` and ``> t`` (and ``>= t`` / ``< t``) partition the axis
        without putting a boundary sample into both children.
        """
        complement = {
            "<": ">=",
            "<=": ">",
            ">": "<=",
            ">=": "<",
        }[self.op]
        return Constraint(
            feature=self.feature,
            op=complement,
            threshold=self.threshold,
        )


@dataclass(frozen=True)
class FeatureSpec:
    """Static per-node feature extractor over state columns and optional deep ops."""

    indices: tuple[int, ...]
    names: tuple[str, ...] = ()
    deep_ops: tuple[tuple[str, int, int], ...] = ()

    def __post_init__(self) -> None:
        idx = tuple(int(i) for i in self.indices)
        if not idx:
            raise ValueError("FeatureSpec.indices cannot be empty")
        if any(i < 0 for i in idx):
            raise ValueError("FeatureSpec indices must be non-negative")
        ops = tuple((str(op), int(i), int(j)) for op, i, j in self.deep_ops)
        for op, i, j in ops:
            if op not in ("prod", "diff", "sq"):
                raise ValueError("unknown deep_op: %r" % (op,))
            if i < 0 or j < 0:
                raise ValueError("deep_op indices must be non-negative")
        object.__setattr__(self, "indices", idx)
        object.__setattr__(self, "deep_ops", ops)
        if self.names:
            if len(self.names) != len(idx) + len(ops):
                raise ValueError("FeatureSpec.names length must match indices + deep_ops")
            object.__setattr__(self, "names", tuple(str(n) for n in self.names))
        else:
            base_names = ["f%d" % i for i in idx]
            deep_names = ["%s(f%d,f%d)" % (op, i, j) for op, i, j in ops]
            object.__setattr__(self, "names", tuple(base_names + deep_names))

    @property
    def dim(self) -> int:
        return len(self.indices) + len(self.deep_ops)

    def transform(self, states: np.ndarray) -> np.ndarray:
        arr = np.asarray(states, dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        base = arr[:, self.indices]
        if not self.deep_ops:
            return base
        cols = [base]
        for op, i, j in self.deep_ops:
            if op == "prod":
                cols.append((arr[:, i] * arr[:, j])[:, None])
            elif op == "diff":
                cols.append((arr[:, i] - arr[:, j])[:, None])
            else:
                cols.append((arr[:, i] ** 2)[:, None])
        return np.hstack(cols)


@dataclass
class EdgeModel:
    """Small local transition model ``[phi_src, action_onehot, 1] -> phi_dst``."""

    src: int
    dst: int
    feature_spec: FeatureSpec
    weights: np.ndarray
    action_space: tuple[int, ...]
    precision: float
    support: int
    residual_summary: dict[str, float] = field(default_factory=dict)
    target_spec: FeatureSpec | None = None

    def predict(self, states: np.ndarray, actions: np.ndarray | int) -> np.ndarray:
        phi = self.feature_spec.transform(states)
        act_arr = np.asarray(actions, dtype=int).reshape(-1)
        if len(act_arr) == 1 and len(phi) > 1:
            act_arr = np.full(len(phi), int(act_arr[0]), dtype=int)
        onehot = np.zeros((len(phi), len(self.action_space)), dtype=float)
        for col, a_val in enumerate(self.action_space):
            onehot[act_arr == int(a_val), col] = 1.0
        design = np.hstack([phi, onehot, np.ones((len(phi), 1), dtype=float)])
        return design @ self.weights


@dataclass
class StateNode:
    """One node in the hierarchical state taxonomy."""

    node_id: int
    parent_id: int | None
    constraints: tuple[Constraint, ...]
    feature_spec: FeatureSpec
    children: tuple[int, ...] = ()
    outgoing: dict[int, EdgeModel] = field(default_factory=dict)
    depth: int = 0
    source_model: EdgeModel | None = None
    parent_model: EdgeModel | None = None

    def matches(self, states: np.ndarray) -> np.ndarray:
        arr = np.asarray(states, dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        mask = np.ones(len(arr), dtype=bool)
        for c in self.constraints:
            mask &= c.matches(arr)
        return mask


@dataclass(frozen=True)
class PrecisionReport:
    """Per-edge held-out precision and support summary."""

    weighted_precision: float
    retained_precision: float
    total_edges: int
    retained_edges: int
    min_support: int
    precision_target: float
    edge_summaries: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class ParentAbstractionReport:
    """Parent-level stable + deep feature ablation summary."""

    parent_id: int
    stable_indices: tuple[int, ...]
    deep_ops: tuple[tuple[str, int, int], ...]
    stable_only_precision: float
    with_deep_precision: float
    ablation_gain: float
    kept_deep: bool


class StateTaxonomy:
    """Hierarchical state taxonomy (P0-P2: model, precision split, parent abstraction)."""

    def __init__(
        self,
        *,
        precision_target: float = 0.9,
        min_support: int = 30,
        max_features: int = 8,
        ridge: float = 1e-4,
        val_fraction: float = 0.3,
        auto_split: bool = True,
        max_depth: int = 3,
        min_gain: float = 0.02,
        quantiles: tuple[float, ...] = (0.25, 0.5, 0.75),
        abstract_parents: bool = True,
        min_ablation_gain: float = 0.01,
        refit_full: bool = True,
        require_held_out: bool = False,
        min_eval_count: int = 2,
    ):
        self.precision_target = float(precision_target)
        self.min_support = max(int(min_support), 1)
        self.max_features = max(int(max_features), 1)
        self.ridge = float(ridge)
        self.val_fraction = float(np.clip(val_fraction, 0.0, 0.9))
        self.auto_split = bool(auto_split)
        self.max_depth = max(int(max_depth), 0)
        self.min_gain = float(min_gain)
        self.quantiles = tuple(float(q) for q in quantiles)
        self.abstract_parents = bool(abstract_parents)
        self.min_ablation_gain = float(min_ablation_gain)
        self.refit_full = bool(refit_full)
        self.require_held_out = bool(require_held_out)
        self.min_eval_count = max(int(min_eval_count), 1)
        self.nodes: dict[int, StateNode] = {}
        self.root_id: int = 0
        self.action_space: tuple[int, ...] = (0, 1)
        self.observed_actions: tuple[int, ...] = ()
        self.state_dim: int = 0
        self._last_report: PrecisionReport | None = None
        self._parent_reports: tuple[ParentAbstractionReport, ...] = ()
        self._source_reports: tuple[dict[str, Any], ...] = ()
        self._parent_edge_reports: tuple[dict[str, Any], ...] = ()

    def _solve_edge_weights(
        self,
        src_node: StateNode,
        dst_node: StateNode,
        X: np.ndarray,
        A: np.ndarray,
        Y: np.ndarray,
    ) -> np.ndarray:
        phi = src_node.feature_spec.transform(X)
        tgt = dst_node.feature_spec.transform(Y)
        onehot = np.zeros((len(phi), len(self.action_space)), dtype=float)
        for col, a_val in enumerate(self.action_space):
            onehot[A == int(a_val), col] = 1.0
        des = np.hstack([phi, onehot, np.ones((len(phi), 1), dtype=float)])
        gram = des.T @ des + self.ridge * np.eye(des.shape[1], dtype=float)
        return np.linalg.solve(gram, des.T @ tgt)

    def _fit_edge_model(
        self,
        src: int,
        dst: int,
        src_node: StateNode,
        dst_node: StateNode,
        X_tr: np.ndarray,
        A_tr: np.ndarray,
        Y_tr: np.ndarray,
        X_va: np.ndarray,
        A_va: np.ndarray,
        Y_va: np.ndarray,
        support: int | None = None,
        refit_X: np.ndarray | None = None,
        refit_A: np.ndarray | None = None,
        refit_Y: np.ndarray | None = None,
        held_out: bool | None = None,
    ) -> EdgeModel:
        weights = self._solve_edge_weights(src_node, dst_node, X_tr, A_tr, Y_tr)

        edge = EdgeModel(
            src=src,
            dst=dst,
            feature_spec=src_node.feature_spec,
            weights=weights,
            action_space=self.action_space,
            precision=0.0,
            support=int(support) if support is not None else int(len(X_tr) + len(X_va)),
            residual_summary={},
            target_spec=dst_node.feature_spec,
        )
        held_out = (len(X_va) >= 2) if held_out is None else bool(
            held_out and len(X_va) >= 2
        )
        eval_X = X_va if held_out else X_tr
        eval_A = A_va if held_out else A_tr
        eval_Y = Y_va if held_out else Y_tr
        tgt_ev = dst_node.feature_spec.transform(eval_Y)
        pred_ev = edge.predict(eval_X, eval_A)
        err = tgt_ev - pred_ev
        mse = float(np.mean(err ** 2))
        var = float(np.mean((tgt_ev - tgt_ev.mean(axis=0, keepdims=True)) ** 2))
        precision = float(1.0 - mse / max(var, 1e-12))
        rmse = float(np.sqrt(mse))
        t_flat = (tgt_ev - tgt_ev.mean()).reshape(-1)
        p_flat = (pred_ev - pred_ev.mean()).reshape(-1)
        denom = float(np.linalg.norm(t_flat) * np.linalg.norm(p_flat))
        corr = float(np.dot(t_flat, p_flat) / denom) if denom > 1e-12 else 0.0
        edge.precision = precision
        edge.residual_summary = {
            "mse": mse,
            "rmse": rmse,
            "var": var,
            "corr": corr,
            "eval_count": int(len(eval_X)),
            "held_out": 1.0 if held_out else 0.0,
            "held_out_enough": 1.0 if len(X_va) >= self.min_eval_count else 0.0,
        }
        if refit_X is not None and refit_A is not None and refit_Y is not None and len(refit_X) > len(X_tr):
            edge.weights = self._solve_edge_weights(src_node, dst_node, refit_X, refit_A, refit_Y)
        return edge

    def _build_pairs(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        episodes: np.ndarray,
        next_states: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if next_states is not None:
            return (
                np.asarray(states, dtype=float),
                np.asarray(actions, dtype=int).reshape(-1),
                np.asarray(next_states, dtype=float),
                np.asarray(episodes, dtype=int).reshape(-1),
            )
        X_list, A_list, Y_list, E_list = [], [], [], []
        ep_arr = np.asarray(episodes, dtype=int).reshape(-1)
        for idx in range(len(states) - 1):
            if ep_arr[idx] == ep_arr[idx + 1]:
                X_list.append(states[idx])
                A_list.append(int(actions[idx]))
                Y_list.append(states[idx + 1])
                E_list.append(int(ep_arr[idx]))
        if not X_list:
            return (
                np.zeros((0, states.shape[1]), dtype=float),
                np.zeros(0, dtype=int),
                np.zeros((0, states.shape[1]), dtype=float),
                np.zeros(0, dtype=int),
            )
        return (
            np.asarray(X_list, dtype=float),
            np.asarray(A_list, dtype=int),
            np.asarray(Y_list, dtype=float),
            np.asarray(E_list, dtype=int),
        )

    def _refresh_edges(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        episodes: np.ndarray,
        next_states: np.ndarray | None = None,
    ) -> PrecisionReport:
        X, A, Y, E = self._build_pairs(states, actions, episodes, next_states=next_states)
        if len(X) < 2:
            report = PrecisionReport(0.0, 0.0, 0, 0, self.min_support, self.precision_target, ())
            self._last_report = report
            return report
        unique_eps = sorted(set(int(ep) for ep in E))
        if len(unique_eps) >= 2 and self.val_fraction > 0.0:
            val_count = max(1, int(round(len(unique_eps) * self.val_fraction)))
            val_eps = set(unique_eps[-val_count:])
            val_mask = np.isin(E, list(val_eps))
            tr_mask = ~val_mask
            if not tr_mask.any():
                tr_mask = val_mask
                has_holdout = False
            else:
                has_holdout = True
        else:
            tr_mask = np.ones(len(X), dtype=bool)
            val_mask = np.ones(len(X), dtype=bool)
            has_holdout = False

        src_ids = self.assign(X)
        dst_ids = self.assign(Y)
        for node in self.nodes.values():
            node.outgoing = {}
            node.source_model = None
            node.parent_model = None

        def _retained(edge: EdgeModel) -> bool:
            if edge.support < self.min_support:
                return False
            if not self.require_held_out:
                return True
            return bool(
                edge.residual_summary.get("held_out", 0.0) >= 1.0
                and edge.residual_summary.get("held_out_enough", 0.0) >= 1.0
            )

        def _summary(kind: str, edge: EdgeModel) -> dict[str, Any]:
            return {
                "kind": kind,
                "src": edge.src,
                "dst": edge.dst,
                "support": edge.support,
                "precision": edge.precision,
                "rmse": float(edge.residual_summary.get("rmse", 0.0)),
                "corr": float(edge.residual_summary.get("corr", 0.0)),
                "eval_count": int(edge.residual_summary.get("eval_count", 0)),
                "held_out": bool(edge.residual_summary.get("held_out", 0.0) >= 1.0),
                "retained": _retained(edge),
            }

        def _fit_node_model(
            node_id: int, node: StateNode, mask: np.ndarray,
        ) -> EdgeModel | None:
            m_tr = mask & tr_mask
            m_va = mask & val_mask
            min_rows = max(
                2, node.feature_spec.dim + len(self.action_space) + 1,
            )
            if int(m_tr.sum()) < min_rows:
                return None
            use_refit = self.refit_full and int(mask.sum()) > int(m_tr.sum())
            return self._fit_edge_model(
                node_id,
                node_id,
                node,
                node,
                X[m_tr],
                A[m_tr],
                Y[m_tr],
                X[m_va],
                A[m_va],
                Y[m_va],
                support=int(mask.sum()),
                refit_X=X[mask] if use_refit else None,
                refit_A=A[mask] if use_refit else None,
                refit_Y=Y[mask] if use_refit else None,
                held_out=has_holdout,
            )

        summaries: list[dict[str, Any]] = []
        edges_all: list[EdgeModel] = []
        leaf_ids = sorted(nid for nid, node in self.nodes.items() if not node.children)
        for src in leaf_ids:
            for dst in leaf_ids:
                pair_mask = (src_ids == src) & (dst_ids == dst)
                m_tr = pair_mask & tr_mask
                m_va = pair_mask & val_mask
                if int(m_tr.sum()) < max(2, self.nodes[src].feature_spec.dim + len(self.action_space) + 1):
                    continue
                edge = self._fit_edge_model(
                    src,
                    dst,
                    self.nodes[src],
                    self.nodes[dst],
                    X[m_tr],
                    A[m_tr],
                    Y[m_tr],
                    X[m_va],
                    A[m_va],
                    Y[m_va],
                    support=int(pair_mask.sum()),
                    refit_X=X[pair_mask] if (self.refit_full and int(pair_mask.sum()) > int(m_tr.sum())) else None,
                    refit_A=A[pair_mask] if (self.refit_full and int(pair_mask.sum()) > int(m_tr.sum())) else None,
                    refit_Y=Y[pair_mask] if (self.refit_full and int(pair_mask.sum()) > int(m_tr.sum())) else None,
                    held_out=has_holdout,
                )
                self.nodes[src].outgoing[dst] = edge
                edges_all.append(edge)
                summaries.append(_summary("leaf_edge", edge))

        source_summaries: list[dict[str, Any]] = []
        for src in leaf_ids:
            edge = _fit_node_model(src, self.nodes[src], src_ids == src)
            if edge is None:
                continue
            self.nodes[src].source_model = edge
            source_summaries.append(_summary("source_edge", edge))

        parent_summaries: list[dict[str, Any]] = []
        for nid in sorted(self.nodes):
            node = self.nodes[nid]
            if not node.children:
                continue
            edge = _fit_node_model(nid, node, node.matches(X))
            if edge is None:
                continue
            node.parent_model = edge
            parent_summaries.append(_summary("parent_edge", edge))
        self._source_reports = tuple(source_summaries)
        self._parent_edge_reports = tuple(parent_summaries)

        total_sup = sum(e.support for e in edges_all)
        w_prec = (
            sum(e.precision * e.support for e in edges_all) / total_sup
            if total_sup > 0 else 0.0
        )
        retained = [e for e in edges_all if _retained(e)]
        ret_sup = sum(e.support for e in retained)
        r_prec = (
            sum(e.precision * e.support for e in retained) / ret_sup
            if ret_sup > 0 else 0.0
        )
        report = PrecisionReport(
            weighted_precision=float(w_prec),
            retained_precision=float(r_prec),
            total_edges=len(edges_all),
            retained_edges=len(retained),
            min_support=self.min_support,
            precision_target=self.precision_target,
            edge_summaries=tuple(summaries),
        )
        self._last_report = report
        return report

    def _source_precision(
        self,
        node: StateNode,
        X_tr: np.ndarray,
        A_tr: np.ndarray,
        Y_tr: np.ndarray,
        X_va: np.ndarray,
        A_va: np.ndarray,
        Y_va: np.ndarray,
    ) -> tuple[float, int]:
        min_rows = max(2, node.feature_spec.dim + len(self.action_space) + 1)
        if len(X_tr) < min_rows:
            return 0.0, 0
        edge = self._fit_edge_model(
            node.node_id, node.node_id, node, node,
            X_tr, A_tr, Y_tr, X_va, A_va, Y_va,
        )
        return float(edge.precision), int(edge.support)

    def _split_recursive(
        self,
        node_id: int,
        depth: int,
        X: np.ndarray,
        A: np.ndarray,
        Y: np.ndarray,
        tr_mask: np.ndarray,
        val_mask: np.ndarray,
    ) -> None:
        if depth >= self.max_depth:
            return
        node = self.nodes[node_id]
        n_mask = node.matches(X)
        m_tr = n_mask & tr_mask
        m_va = n_mask & val_mask
        if int(n_mask.sum()) < 2 * self.min_support:
            return
        parent_prec, parent_sup = self._source_precision(
            node, X[m_tr], A[m_tr], Y[m_tr], X[m_va], A[m_va], Y[m_va],
        )
        if parent_sup < 2 * self.min_support or parent_prec >= self.precision_target:
            return

        best_gain = self.min_gain
        best_constraint: Constraint | None = None
        seen_cands: set[tuple[int, float]] = set()
        for col in node.feature_spec.indices:
            col_vals = X[m_tr, col] if m_tr.any() else X[n_mask, col]
            if len(col_vals) < 4:
                continue
            for q in self.quantiles:
                thr = round(float(np.quantile(col_vals, q)), 6)
                if (col, thr) in seen_cands:
                    continue
                seen_cands.add((col, thr))
                cand = Constraint(feature=col, op="<=", threshold=thr)
                l_mask = n_mask & cand.matches(X)
                r_mask = n_mask & (~cand.matches(X))
                if int(l_mask.sum()) < self.min_support or int(r_mask.sum()) < self.min_support:
                    continue
                l_tr, l_va = l_mask & tr_mask, l_mask & val_mask
                r_tr, r_va = r_mask & tr_mask, r_mask & val_mask
                p_l, s_l = self._source_precision(
                    node, X[l_tr], A[l_tr], Y[l_tr], X[l_va], A[l_va], Y[l_va],
                )
                p_r, s_r = self._source_precision(
                    node, X[r_tr], A[r_tr], Y[r_tr], X[r_va], A[r_va], Y[r_va],
                )
                if s_l < self.min_support or s_r < self.min_support:
                    continue
                child_prec = (p_l * s_l + p_r * s_r) / float(s_l + s_r)
                gain = child_prec - parent_prec
                if gain >= best_gain:
                    best_gain = gain
                    best_constraint = cand

        if best_constraint is None:
            return
        left_id, right_id = self.split(node_id, best_constraint)
        self._split_recursive(left_id, depth + 1, X, A, Y, tr_mask, val_mask)
        self._split_recursive(right_id, depth + 1, X, A, Y, tr_mask, val_mask)

    def fit(
        self,
        states: Sequence[Sequence[float]] | np.ndarray,
        actions: Sequence[int] | np.ndarray,
        episodes: Sequence[int] | np.ndarray,
        events: Any = None,
        feedback: Any = None,
        next_states: Sequence[Sequence[float]] | np.ndarray | None = None,
        action_space: Sequence[int] | None = None,
    ) -> PrecisionReport:
        """Fit hierarchical taxonomy with precision-first splitting when ``auto_split=True``."""
        _ = (events, feedback)
        S = np.asarray(states, dtype=float)
        A = np.asarray(actions, dtype=int).reshape(-1)
        E = np.asarray(episodes, dtype=int).reshape(-1)
        if S.ndim != 2 or len(S) < 2:
            raise ValueError("states must be a 2D array with at least 2 rows")
        if len(A) != len(S) or len(E) != len(S):
            raise ValueError("states, actions, and episodes must have equal length")
        Y_in: np.ndarray | None = None
        if next_states is not None:
            Y_in = np.asarray(next_states, dtype=float)
            if Y_in.shape != S.shape:
                raise ValueError("next_states must match states shape")
        self.state_dim = int(S.shape[1])
        self.observed_actions = tuple(sorted(set(int(a) for a in A)))
        declared = (
            tuple(sorted(set(int(item) for item in action_space)))
            if action_space is not None else self.observed_actions
        )
        if not set(self.observed_actions).issubset(set(declared)):
            raise ValueError(
                "action_space must contain every action observed during fit"
            )
        self.action_space = declared or (0, 1)
        # The root source model must cover every state dimension; max_features
        # only limits split/parent feature selection, not the served state.
        use_dims = self.state_dim
        root_spec = FeatureSpec(indices=tuple(range(use_dims)))
        self.root_id = 0
        self._parent_reports = ()
        self._source_reports = ()
        self._parent_edge_reports = ()
        self.nodes = {
            0: StateNode(
                node_id=0,
                parent_id=None,
                constraints=(),
                feature_spec=root_spec,
            )
        }
        if self.auto_split and self.max_depth > 0:
            X, A_p, Y, E_p = self._build_pairs(S, A, E, next_states=Y_in)
            if len(X) >= 2 * self.min_support:
                unique_eps = sorted(set(int(ep) for ep in E_p))
                if len(unique_eps) >= 2 and self.val_fraction > 0.0:
                    val_count = max(1, int(round(len(unique_eps) * self.val_fraction)))
                    val_eps = set(unique_eps[-val_count:])
                    val_mask = np.isin(E_p, list(val_eps))
                    tr_mask = ~val_mask
                    if not tr_mask.any():
                        tr_mask = val_mask
                else:
                    tr_mask = np.ones(len(X), dtype=bool)
                    val_mask = np.ones(len(X), dtype=bool)
                self._split_recursive(0, 0, X, A_p, Y, tr_mask, val_mask)
                if self.abstract_parents and len(self.nodes) > 1:
                    self._abstract_parents(X, A_p, Y, tr_mask, val_mask)
        return self._refresh_edges(S, A, E, next_states=Y_in)

    def _eval_parent_spec(
        self,
        src_spec: FeatureSpec,
        tgt_spec: FeatureSpec,
        X_tr: np.ndarray,
        A_tr: np.ndarray,
        Y_tr: np.ndarray,
        X_va: np.ndarray,
        A_va: np.ndarray,
        Y_va: np.ndarray,
    ) -> float:
        src_dummy = StateNode(0, None, (), src_spec)
        dst_dummy = StateNode(1, None, (), tgt_spec)
        if len(X_tr) < max(2, src_spec.dim + len(self.action_space) + 1):
            return 0.0
        edge = self._fit_edge_model(0, 1, src_dummy, dst_dummy, X_tr, A_tr, Y_tr, X_va, A_va, Y_va)
        return float(edge.precision)

    def _abstract_parents(
        self,
        X: np.ndarray,
        A: np.ndarray,
        Y: np.ndarray,
        tr_mask: np.ndarray,
        val_mask: np.ndarray,
    ) -> None:
        """Extract stable child features + ablated deep features for each parent node."""
        reports: list[ParentAbstractionReport] = []
        for nid in sorted(self.nodes):
            node = self.nodes[nid]
            if not node.children:
                continue
            n_mask = node.matches(X)
            m_tr = n_mask & tr_mask
            m_va = n_mask & val_mask
            if int(m_tr.sum()) < self.min_support:
                continue
            base_cols = node.feature_spec.indices
            # Score base features by cross-child stability (low within-child std / global std)
            stabilities: list[tuple[float, int]] = []
            for col in base_cols:
                g_std = float(np.std(X[m_tr, col])) + 1e-6
                c_stds = []
                for cid in node.children:
                    cm = m_tr & self.nodes[cid].matches(X)
                    if cm.any():
                        c_stds.append(float(np.std(X[cm, col])))
                ratio = (float(np.mean(c_stds)) / g_std) if c_stds else 1.0
                stabilities.append((ratio, col))
            stabilities.sort(key=lambda item: (item[0], item[1]))
            keep_n = len(base_cols) if len(base_cols) <= 2 else max(2, len(base_cols) - 1)
            stable_cols = tuple(sorted(col for _r, col in stabilities[:keep_n]))
            stable_spec = FeatureSpec(indices=stable_cols)
            stable_prec = self._eval_parent_spec(
                stable_spec, stable_spec,
                X[m_tr], A[m_tr], Y[m_tr], X[m_va], A[m_va], Y[m_va],
            )
            # Candidate generic deep features over base_cols
            cand_ops: list[tuple[str, int, int]] = []
            for idx_i, ci in enumerate(base_cols):
                cand_ops.append(("sq", ci, ci))
                for cj in base_cols[idx_i + 1:]:
                    cand_ops.append(("prod", ci, cj))
                    cand_ops.append(("diff", ci, cj))
            kept_ops: list[tuple[str, int, int]] = []
            cur_prec = stable_prec
            for _step in range(min(2, max(1, self.max_features - len(stable_cols)))):
                best_op = None
                best_p = cur_prec
                for op in cand_ops:
                    if op in kept_ops:
                        continue
                    test_spec = FeatureSpec(indices=stable_cols, deep_ops=tuple(kept_ops + [op]))
                    p = self._eval_parent_spec(
                        test_spec, stable_spec,
                        X[m_tr], A[m_tr], Y[m_tr], X[m_va], A[m_va], Y[m_va],
                    )
                    if p > best_p:
                        best_p = p
                        best_op = op
                if best_op is not None and (best_p - cur_prec) >= self.min_ablation_gain:
                    kept_ops.append(best_op)
                    cur_prec = best_p
                else:
                    break
            kept_deep = bool(kept_ops) and (cur_prec - stable_prec) >= self.min_ablation_gain
            final_ops = tuple(kept_ops) if kept_deep else ()
            node.feature_spec = FeatureSpec(indices=stable_cols, deep_ops=final_ops)
            reports.append(ParentAbstractionReport(
                parent_id=nid,
                stable_indices=stable_cols,
                deep_ops=final_ops,
                stable_only_precision=stable_prec,
                with_deep_precision=cur_prec if kept_deep else stable_prec,
                ablation_gain=(cur_prec - stable_prec) if kept_deep else 0.0,
                kept_deep=kept_deep,
            ))
        self._parent_reports = tuple(reports)

    def split(self, node_id: int, constraint: Constraint) -> tuple[int, int]:
        """Split a leaf node into two child nodes with complementary constraints."""
        if node_id not in self.nodes:
            raise KeyError("unknown node_id: %d" % node_id)
        node = self.nodes[node_id]
        if node.children:
            raise ValueError("cannot split non-leaf node %d" % node_id)
        next_id = max(self.nodes) + 1
        left_id = next_id
        right_id = next_id + 1
        self.nodes[left_id] = StateNode(
            node_id=left_id,
            parent_id=node_id,
            constraints=node.constraints + (constraint,),
            feature_spec=node.feature_spec,
            depth=node.depth + 1,
        )
        self.nodes[right_id] = StateNode(
            node_id=right_id,
            parent_id=node_id,
            constraints=node.constraints + (constraint.negated(),),
            feature_spec=node.feature_spec,
            depth=node.depth + 1,
        )
        node.children = (left_id, right_id)
        return left_id, right_id

    def merge(self, node_ids: Sequence[int]) -> int:
        """Placeholder P2 API: collapse sibling leaves back into their shared parent."""
        ids = tuple(int(i) for i in node_ids)
        if len(ids) < 2:
            raise ValueError("merge requires at least two node_ids")
        parents = {self.nodes[i].parent_id for i in ids}
        if len(parents) != 1 or None in parents:
            raise ValueError("merged nodes must share a non-root parent")
        parent_id = int(next(iter(parents)))
        for nid in ids:
            self.nodes.pop(nid, None)
        self.nodes[parent_id].children = tuple(
            cid for cid in self.nodes[parent_id].children if cid not in ids
        )
        return parent_id

    def _assign_into(
        self, node_id: int, mask: np.ndarray, arr: np.ndarray, out: np.ndarray,
    ) -> None:
        node = self.nodes[node_id]
        if not node.children:
            out[mask] = node_id
            return
        remaining = mask.copy()
        for child_id in node.children:
            child_mask = remaining & self.nodes[child_id].matches(arr)
            if child_mask.any():
                self._assign_into(child_id, child_mask, arr, out)
                remaining &= ~child_mask
        # A state that falls through a malformed/disjoint boundary stays at
        # the parent.  Its parent_model can still provide a prediction.

    def assign(self, states: np.ndarray) -> np.ndarray:
        """Assign each state row to a leaf ``node_id`` by traversing constraints."""
        arr = np.asarray(states, dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        if not self.nodes:
            return np.zeros(len(arr), dtype=int)
        out = np.full(len(arr), self.root_id, dtype=int)
        self._assign_into(self.root_id, np.ones(len(arr), dtype=bool), arr, out)
        return out

    def _node_model(self, node_id: int) -> EdgeModel | None:
        node = self.nodes[int(node_id)]
        if node.source_model is not None:
            return node.source_model
        return node.parent_model

    def predict(self, state: np.ndarray, action: int) -> tuple[np.ndarray, int, float]:
        """Predict next node features from the assigned source node and action."""
        arr = np.asarray(state, dtype=float).reshape(1, -1)
        if not self.nodes:
            raise ValueError("StateTaxonomy must be fitted before predict")
        if int(action) not in self.observed_actions:
            raise ValueError(
                "action %d was not observed during fit" % int(action)
            )
        src = int(self.assign(arr)[0])
        node = self.nodes[src]
        edge = self._node_model(src)
        if edge is None:
            phi = node.feature_spec.transform(arr)[0]
            return phi, src, 0.0
        pred = edge.predict(arr, int(action))[0]
        return pred, src, float(edge.precision)

    def predict_parent(
        self, state: np.ndarray, action: int, node_id: int | None = None,
    ) -> tuple[np.ndarray, int, float]:
        """Predict features on the nearest available parent edge."""
        arr = np.asarray(state, dtype=float).reshape(1, -1)
        if node_id is None:
            current: int | None = int(self.assign(arr)[0])
            while current is not None and self.nodes[current].parent_model is None:
                current = self.nodes[current].parent_id
            if current is None:
                leaf = int(self.assign(arr)[0])
                return self.nodes[leaf].feature_spec.transform(arr)[0], leaf, 0.0
            node_id = current
        node = self.nodes[int(node_id)]
        if node.parent_model is None:
            return node.feature_spec.transform(arr)[0], node.node_id, 0.0
        pred = node.parent_model.predict(arr, int(action))[0]
        return pred, node.node_id, float(node.parent_model.precision)

    def predict_state(
        self, state: np.ndarray, action: int,
    ) -> tuple[np.ndarray, int, float]:
        """Predict a full state vector by overwriting the node's raw coordinates."""
        arr = np.asarray(state, dtype=float).reshape(-1)
        pred, src, precision = self.predict(arr, action)
        edge = self._node_model(src)
        spec = (
            edge.target_spec
            if edge is not None and edge.target_spec is not None
            else self.nodes[src].feature_spec
        )
        out = arr.copy()
        count = min(len(spec.indices), len(pred))
        if count:
            out[np.asarray(spec.indices[:count], dtype=int)] = pred[:count]
        return out, src, precision

    def predict_batch(
        self, states: np.ndarray, actions: np.ndarray | int,
    ) -> np.ndarray:
        """Vectorized full-state prediction for an assigned leaf node."""
        arr = np.asarray(states, dtype=float)
        if arr.ndim == 1:
            arr = arr[None, :]
        act = np.asarray(actions, dtype=int).reshape(-1)
        if len(act) == 1 and len(arr) > 1:
            act = np.full(len(arr), int(act[0]), dtype=int)
        if not self.nodes:
            raise ValueError("StateTaxonomy must be fitted before predict_batch")
        unknown = set(int(item) for item in act) - set(self.observed_actions)
        if unknown:
            raise ValueError(
                "actions %s were not observed during fit"
                % sorted(unknown)
            )
        out = arr.copy()
        if len(arr) == 0:
            return out
        src_ids = self.assign(arr)
        for src in np.unique(src_ids):
            edge = self._node_model(int(src))
            if edge is None:
                continue
            rows = np.flatnonzero(src_ids == src)
            pred = edge.predict(arr[rows], act[rows])
            spec = (
                edge.target_spec
                if edge.target_spec is not None
                else self.nodes[int(src)].feature_spec
            )
            count = min(len(spec.indices), pred.shape[1])
            if count:
                out[np.ix_(rows, np.asarray(spec.indices[:count], dtype=int))] = (
                    pred[:, :count]
                )
        return out

    def diagnostics(self) -> dict[str, Any]:
        """Return plain summary dict of current taxonomy and edge precision."""
        rep = self._last_report
        parent_info = tuple(
            {
                "parent_id": pr.parent_id,
                "stable_indices": pr.stable_indices,
                "deep_ops": pr.deep_ops,
                "stable_only_precision": pr.stable_only_precision,
                "with_deep_precision": pr.with_deep_precision,
                "ablation_gain": pr.ablation_gain,
                "kept_deep": pr.kept_deep,
            }
            for pr in self._parent_reports
        )
        if rep is None:
            return {
                "nodes": len(self.nodes),
                "total_edges": 0,
                "retained_edges": 0,
                "weighted_precision": 0.0,
                "retained_precision": 0.0,
                "served_precision": 0.0,
                "edges": (),
                "source_edges": (),
                "parent_edges": (),
                "parent_abstractions": parent_info,
            }
        src_sup = sum(int(item.get("support", 0)) for item in self._source_reports)
        served_prec = (
            sum(float(item.get("precision", 0.0)) * int(item.get("support", 0)) for item in self._source_reports)
            / src_sup
            if src_sup > 0 else 0.0
        )
        return {
            "nodes": len(self.nodes),
            "total_edges": rep.total_edges,
            "retained_edges": rep.retained_edges,
            "weighted_precision": rep.weighted_precision,
            "retained_precision": rep.retained_precision,
            "served_precision": served_prec,
            "edges": rep.edge_summaries,
            "source_edges": self._source_reports,
            "parent_edges": self._parent_edge_reports,
            "parent_abstractions": parent_info,
        }
