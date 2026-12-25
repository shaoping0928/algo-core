"""v4.0 Primitive 1 & 2: Unified Single-Graph Substrate on Native Tape.

All observables, grown intermediate concepts, next-state dynamics predictors,
risk/pain predictors, and direct reflex policies are homogeneous nodes inside
ONE single acyclic ``UnifiedGraph`` executing natively on ``Tape`` / ``RuleProgram``.

There are NO separate world-model runtimes, NO separate risk runtimes, and NO
separate ``DerivedNode`` container: every active node predicting ANY port
automatically exposes its forward output as a first-class input node ``node_id``
for every other node in the graph (in topological order).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core.arch.provenance import OperationRef

from ..operators import ExprNode
from ..program import RuleProgram
from ..tape import Run, Tape


@dataclass
class GraphNode:
    """One grown computational node (always executed natively as a ``RuleProgram`` on ``Tape``)."""

    node_id: str
    target_port: str
    program: RuleProgram
    image: Tape
    deps: Tuple[str, ...]
    edit_kind: str  # "compose" | "branch" | "wire_prev" | "tune" | "shortcut"
    origin_ref: OperationRef
    canonical_key: str
    expr_tree: Optional[ExprNode] = None
    scale: float = 1.0
    bias: float = 0.0
    stateful: bool = False
    label: str = ""
    status: str = "shadow"  # "shadow" | "active" | "archived"

    # F4 shadow validation statistics (strictly independent post-discovery frames)
    shadow_trials: int = 0
    shadow_util_gain_sum: float = 0.0
    shadow_err_sum: float = 0.0
    shadow_ref_err_sum: float = 0.0
    shadow_cost_sum: float = 0.0

    # F2 / F3 / F5 live accounting
    live_uses: int = 0
    live_gain_sum: float = 0.0
    live_cost_sum: float = 0.0
    royalty_gain: float = 0.0
    recent_err_ema: float = 0.0
    recent_util_ema: float = 0.0
    bad_streak: int = 0
    created_step: int = 0
    faults: int = 0

    @property
    def mean_shadow_util_gain(self) -> float:
        return self.shadow_util_gain_sum / max(self.shadow_trials, 1)

    @property
    def mean_shadow_err(self) -> float:
        return self.shadow_err_sum / max(self.shadow_trials, 1)

    @property
    def mean_tape_cost(self) -> float:
        if self.live_uses > 0:
            return self.live_cost_sum / self.live_uses
        if self.shadow_trials > 0:
            return self.shadow_cost_sum / self.shadow_trials
        return float(max(1, self.program.split))

    @property
    def total_value(self) -> float:
        """Combined direct + F3 upstream royalty utility used by F5 homeostasis."""
        return self.live_gain_sum + self.royalty_gain

    def display(self) -> str:
        if self.label:
            return self.label
        if self.expr_tree is not None:
            s = self.expr_tree.format()
            if abs(self.scale - 1.0) < 1e-3 and abs(self.bias) < 1e-3:
                return s
            return f"{self.scale:.3f}*{s}{self.bias:+.3f}"
        return self.program.format()


@dataclass(frozen=True)
class HistoryFrame:
    """One causally settled past frame stored in the unified graph buffer."""

    step: int
    node_values: Dict[str, float]
    targets: Dict[str, float]
    residuals: Dict[str, float]


class UnifiedGraph:
    """Single unified namespace & DAG of homogeneous Tape nodes across all ports."""

    def __init__(
        self,
        input_names: Sequence[str],
        target_names: Sequence[str],
        *,
        max_history: int = 128,
        ema_decay: float = 0.88,
    ) -> None:
        if not input_names:
            raise ValueError("input_names must be non-empty")
        if not target_names:
            raise ValueError("target_names must be non-empty")
        self.input_names: Tuple[str, ...] = tuple(str(n) for n in input_names)
        self.target_names: Tuple[str, ...] = tuple(str(n) for n in target_names)
        self.max_history = int(max_history)
        self.ema_decay = float(ema_decay)

        self.nodes: Dict[str, GraphNode] = {}
        self._next_node_num: int = 0
        self._topo_cache: Optional[List[str]] = None

        # Trivial 1-scalar running mean baseline per port (zero separate linear model!)
        self.port_mean: Dict[str, float] = {t: 0.0 for t in self.target_names}
        self.port_count: Dict[str, int] = {t: 0 for t in self.target_names}
        self.port_err_ema: Dict[str, float] = {t: 1.0 for t in self.target_names}
        self.port_base_err_ema: Dict[str, float] = {t: 1.0 for t in self.target_names}
        self.port_abs_target_ema: Dict[str, float] = {t: 1.0 for t in self.target_names}

        self.history: List[HistoryFrame] = []

    def allocate_node_id(self) -> str:
        nid = f"n{self._next_node_num}"
        self._next_node_num += 1
        return nid

    def invalidate_topo(self) -> None:
        self._topo_cache = None

    def available_source_names(self) -> List[str]:
        """All currently readable nodes in the unified graph: external inputs + active grown nodes."""
        return [*self.input_names, *self.active_topological_order()]

    def active_nodes(self, target_port: Optional[str] = None) -> Dict[str, GraphNode]:
        if target_port is None:
            return {nid: n for nid, n in self.nodes.items() if n.status == "active"}
        return {
            nid: n
            for nid, n in self.nodes.items()
            if n.status == "active" and n.target_port == target_port
        }

    def shadow_nodes(self, target_port: Optional[str] = None) -> Dict[str, GraphNode]:
        if target_port is None:
            return {nid: n for nid, n in self.nodes.items() if n.status == "shadow"}
        return {
            nid: n
            for nid, n in self.nodes.items()
            if n.status == "shadow" and n.target_port == target_port
        }

    def archived_nodes(self, target_port: Optional[str] = None) -> Dict[str, GraphNode]:
        if target_port is None:
            return {nid: n for nid, n in self.nodes.items() if n.status == "archived"}
        return {
            nid: n
            for nid, n in self.nodes.items()
            if n.status == "archived" and n.target_port == target_port
        }

    def has_canonical(self, target_port: str, canonical_key: str) -> bool:
        for n in self.nodes.values():
            if n.status in ("shadow", "active") and n.target_port == target_port and n.canonical_key == canonical_key:
                return True
        return False

    def would_create_cycle(self, node_id: str, deps: Sequence[str]) -> bool:
        """Verify adding ``node_id -> deps`` preserves strict DAG acyclicity."""
        if node_id in deps:
            return True
        visited: set[str] = set()
        stack = [d for d in deps if d in self.nodes]
        while stack:
            cur = stack.pop()
            if cur == node_id:
                return True
            if cur in visited:
                continue
            visited.add(cur)
            nd = self.nodes.get(cur)
            if nd is not None:
                for nxt in nd.deps:
                    if nxt in self.nodes:
                        stack.append(nxt)
        return False

    def depends_on_any(self, name: str, forbidden: Sequence[str]) -> bool:
        """Return True if ``name`` is in ``forbidden`` or transitively depends on any forbidden input."""
        forb = set(forbidden)
        if not forb:
            return False
        if name in forb:
            return True
        visited: set[str] = set()
        stack = [name]
        while stack:
            cur = stack.pop()
            if cur in forb:
                return True
            if cur in visited:
                continue
            visited.add(cur)
            nd = self.nodes.get(cur)
            if nd is not None:
                stack.extend(nd.deps)
        return False

    def register_node(self, node: GraphNode) -> bool:
        if node.node_id in self.nodes:
            return False
        if self.would_create_cycle(node.node_id, node.deps):
            return False
        self.nodes[node.node_id] = node
        self.invalidate_topo()
        return True

    def active_topological_order(self) -> List[str]:
        """Return active node_ids in dependency-first topological order."""
        if self._topo_cache is not None:
            return list(self._topo_cache)
        active = {nid: n for nid, n in self.nodes.items() if n.status == "active"}
        order: List[str] = []
        state: Dict[str, int] = {}  # 1 = visiting, 2 = done

        def dfs(nid: str) -> None:
            st = state.get(nid, 0)
            if st == 2 or st == 1:
                return
            state[nid] = 1
            nd = active[nid]
            for d in nd.deps:
                if d in active:
                    dfs(d)
            state[nid] = 2
            order.append(nid)

        for nid in sorted(active):
            dfs(nid)
        self._topo_cache = order
        return list(order)

    def all_deps_available(self, node: GraphNode, node_map: Mapping[str, float]) -> bool:
        for d in node.deps:
            if d not in node_map:
                return False
        return True

    def evaluate_node_forward(
        self,
        node: GraphNode,
        node_map: Mapping[str, float],
        *,
        trace: bool = False,
    ) -> Tuple[Optional[float], Run]:
        """Run a node's forward Tape segment ``[0, split)`` without mutating state."""
        run = node.program.run(node_map, image=node.image, feedback=False, trace=trace)
        if run.status != "end":
            return None, run
        val = float(run.image.cells[node.program.output])
        if not isfinite(val) or abs(val) > 1e9:
            return None, run
        return val, run

    def step_node_feedback(
        self,
        node: GraphNode,
        node_map: Mapping[str, float],
        actual_y: float,
        *,
        trace: bool = False,
    ) -> Run:
        """Run a node's feedback Tape segment ``[split, size)`` after real outcome arrives."""
        if node.program.split >= node.program.tape.size:
            return Run(node.image, "end", (), 0)
        fb_map = dict(node_map)
        fb_map["feedback.actual"] = float(actual_y)
        run = node.program.run(fb_map, image=node.image, feedback=True, trace=trace)
        if run.status == "end":
            node.image = run.image
        else:
            node.faults += 1
        return run

    def update_port_baseline(
        self,
        target_port: str,
        actual_y: float,
        formal_err: float,
        base_err: Optional[float] = None,
    ) -> None:
        c = self.port_count[target_port] + 1
        self.port_count[target_port] = c
        alpha = max(1.0 / c, 0.05)
        self.port_mean[target_port] = (1.0 - alpha) * self.port_mean[target_port] + alpha * float(actual_y)
        be = float(formal_err if base_err is None else base_err)
        if c == 1:
            self.port_err_ema[target_port] = float(formal_err)
            self.port_base_err_ema[target_port] = be
            self.port_abs_target_ema[target_port] = max(abs(float(actual_y)), 0.1)
        else:
            d = self.ema_decay
            self.port_err_ema[target_port] = d * self.port_err_ema[target_port] + (1.0 - d) * float(formal_err)
            self.port_base_err_ema[target_port] = d * self.port_base_err_ema[target_port] + (1.0 - d) * be
            self.port_abs_target_ema[target_port] = (
                d * self.port_abs_target_ema[target_port] + (1.0 - d) * max(abs(float(actual_y)), 0.05)
            )

    def record_history(
        self,
        step: int,
        node_values: Dict[str, float],
        targets: Dict[str, float],
        residuals: Dict[str, float],
    ) -> None:
        self.history.append(
            HistoryFrame(
                step=step,
                node_values=dict(node_values),
                targets=dict(targets),
                residuals=dict(residuals),
            )
        )
        if len(self.history) > self.max_history:
            del self.history[: len(self.history) - self.max_history]

    def summary(self) -> Dict[str, Any]:
        active = self.active_nodes()
        return {
            "inputs": list(self.input_names),
            "targets": list(self.target_names),
            "n_active": len(active),
            "n_shadow": len(self.shadow_nodes()),
            "n_archived": len(self.archived_nodes()),
            "active_nodes": {
                nid: {
                    "target": n.target_port,
                    "edit": n.edit_kind,
                    "deps": list(n.deps),
                    "stateful": n.stateful,
                    "expr": n.display(),
                    "uses": n.live_uses,
                    "gain": round(n.live_gain_sum, 4),
                    "royalty": round(n.royalty_gain, 4),
                    "err_ema": round(n.recent_err_ema, 4),
                    "tape_cost": round(n.mean_tape_cost, 1),
                }
                for nid, n in active.items()
            },
        }
