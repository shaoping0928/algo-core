"""v4.0 Primitive 3: Unified Immutable Kernel (F1-F5) over One Multi-Port Graph.

Enforces the exact 5 physical laws across ALL ports (dynamics, risk/pain,
supervised targets, and direct action shortcuts) under ONE unified cost-vs-utility
equation:

    utility(node) = -error(node) - cost_weight * f2_cost(node)

  - F1. Causal Freeze: every port forecast is locked before any target arrives.
  - F2. Unified Compute Budget: every Tape step, edit trial, and multi-step rollout
        charges real cost on ``ProvenanceLedger``.
  - F3. Provenance & Royalty Credit: positive live gain of a downstream node
        propagates royalty credit to every active upstream dependency node.
  - F4. Shadow-to-Commit Gate: candidates prove positive cost-adjusted utility gain
        over the current port incumbent (or scalar baseline) on independent future
        steps before gaining formal authority.
  - F5. Active-Set Homeostasis: evicts lowest (direct + royalty) active nodes when
        global or per-port capacity is exceeded.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Tuple

from core.arch.provenance import FactRef, OperationRef

from ..ledger import ProvenanceLedger
from .graph import GraphNode, UnifiedGraph


@dataclass(frozen=True)
class UnifiedKernelConfig:
    """Immutable physical laws of the v4.0 unified kernel."""

    max_active_nodes: int = 16
    max_active_per_port: int = 4
    max_shadow_per_port: int = 6
    min_shadow_trials: int = 9
    min_shadow_util_gain: float = 0.025
    min_shadow_rel_err_drop: float = 0.12
    tape_step_cost: float = 0.0005  # F2 cost per executed Tape instruction unit
    trial_cost: float = 0.001       # F2 cost per candidate evaluation during edits
    cost_weight: float = 0.05       # lambda_cost in utility = -err - lambda * f2_cost
    royalty_share: float = 0.40     # F3 fraction of live gain credited to upstream deps
    royalty_decay: float = 0.85
    ema_decay: float = 0.85
    demote_err_ratio: float = 1.35  # Archive/demote if active node degrades badly vs baseline
    demote_min_uses: int = 8


@dataclass(frozen=True)
class FrozenStep:
    """Immutable F1 receipt locked before real outcomes arrive."""

    step: int
    fact_ref: FactRef
    node_values: Mapping[str, float]
    formal_preds: Mapping[str, float]
    baseline_preds: Mapping[str, float]
    chosen_nodes: Mapping[str, Optional[str]]
    chosen_costs: Mapping[str, float]
    shadow_preds: Mapping[str, Mapping[str, float]]
    shadow_costs: Mapping[str, Mapping[str, float]]
    active_preds: Mapping[str, Mapping[str, float]]
    active_costs: Mapping[str, Mapping[str, float]]
    eval_cost_spent: float


class UnifiedKernel:
    """F1-F5 physical law enforcer over a single ``UnifiedGraph``."""

    def __init__(
        self,
        graph: UnifiedGraph,
        config: UnifiedKernelConfig | None = None,
        *,
        stream: str = "v4_unified",
    ) -> None:
        self.graph = graph
        self.config = config if config is not None else UnifiedKernelConfig()
        self.ledger = ProvenanceLedger(
            stream=stream,
            royalty_decay=self.config.royalty_decay,
            royalty_share=self.config.royalty_share,
        )
        self.step_clock: int = 0
        self.total_cost_spent: float = 0.0
        self._pending: Optional[FrozenStep] = None

    def ensure_ready(self) -> None:
        if self._pending is not None:
            raise RuntimeError("F1 violation: previous FrozenStep must be settled before next freeze()")

    def charge_cost(
        self,
        amount: float,
        *,
        phase: str,
        kind: str,
        target: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> OperationRef:
        cost = max(0.0, float(amount))
        self.total_cost_spent += cost
        rec = self.ledger.record(
            self.step_clock,
            phase,
            kind,
            target=target,
            cost=cost,
            details=details or {},
        )
        return rec.ref

    def _select_port_incumbent(
        self,
        port: str,
        candidates: Mapping[str, Tuple[float, float]],
        baseline_pred: float,
    ) -> Tuple[float, Optional[str], float]:
        """Pick the highest cost-adjusted utility active node for ``port``, or baseline."""
        if not candidates:
            return baseline_pred, None, 0.0

        best_nid: Optional[str] = None
        best_score = -float("inf")
        best_pred = baseline_pred
        best_cost = 0.0
        for nid, (val, f2_cost) in candidates.items():
            nd = self.graph.nodes[nid]
            # Use live EMA error if used, else shadow mean error
            est_err = nd.recent_err_ema if nd.live_uses > 0 else nd.mean_shadow_err
            score = -est_err - self.config.cost_weight * f2_cost
            if score > best_score:
                best_score = score
                best_nid = nid
                best_pred = val
                best_cost = f2_cost
        return best_pred, best_nid, best_cost

    def freeze(self, obs_map: Mapping[str, float]) -> FrozenStep:
        """F1: Evaluate the unified graph in topological order and freeze all port forecasts."""
        self.ensure_ready()
        step = self.step_clock
        fact_ref = FactRef(self.ledger.stream, step)

        # 1. Start node_map with external input ports
        node_map: Dict[str, float] = {}
        for nm in self.graph.input_names:
            val = float(obs_map.get(nm, 0.0))
            node_map[nm] = val if isfinite(val) else 0.0

        eval_cost = 0.0
        active_preds_by_port: Dict[str, Dict[str, float]] = {t: {} for t in self.graph.target_names}
        active_costs_by_port: Dict[str, Dict[str, float]] = {t: {} for t in self.graph.target_names}

        # 2. Evaluate all ACTIVE nodes in DAG topological order -> each output immediately
        # becomes readable by all downstream nodes in the SAME graph!
        for nid in self.graph.active_topological_order():
            nd = self.graph.nodes[nid]
            if not self.graph.all_deps_available(nd, node_map):
                continue
            val, run = self.graph.evaluate_node_forward(nd, node_map, trace=False)
            c = run.cost * self.config.tape_step_cost
            eval_cost += c
            if val is not None:
                node_map[nid] = val
                if nd.target_port in active_preds_by_port:
                    active_preds_by_port[nd.target_port][nid] = val
                    active_costs_by_port[nd.target_port][nid] = c
            else:
                nd.faults += 1

        # 3. Evaluate SHADOW nodes (may read external inputs AND active nodes!)
        shadow_preds_by_port: Dict[str, Dict[str, float]] = {t: {} for t in self.graph.target_names}
        shadow_costs_by_port: Dict[str, Dict[str, float]] = {t: {} for t in self.graph.target_names}
        for nid, nd in list(self.graph.shadow_nodes().items()):
            if not self.graph.all_deps_available(nd, node_map):
                continue
            val, run = self.graph.evaluate_node_forward(nd, node_map, trace=False)
            c = run.cost * self.config.tape_step_cost
            eval_cost += c
            if val is not None and nd.target_port in shadow_preds_by_port:
                shadow_preds_by_port[nd.target_port][nid] = val
                shadow_costs_by_port[nd.target_port][nid] = c
            elif val is None:
                nd.faults += 1

        # 4. Choose formal prediction per port (strictly from ACTIVE nodes or baseline)
        formal_preds: Dict[str, float] = {}
        baseline_preds: Dict[str, float] = {}
        chosen_nodes: Dict[str, Optional[str]] = {}
        chosen_costs: Dict[str, float] = {}
        for port in self.graph.target_names:
            bpred = float(self.graph.port_mean[port])
            baseline_preds[port] = bpred
            cands = {
                nid: (active_preds_by_port[port][nid], active_costs_by_port[port][nid])
                for nid in active_preds_by_port[port]
            }
            fpred, cnid, ccost = self._select_port_incumbent(port, cands, bpred)
            formal_preds[port] = fpred
            chosen_nodes[port] = cnid
            chosen_costs[port] = ccost

        self.total_cost_spent += eval_cost
        frozen = FrozenStep(
            step=step,
            fact_ref=fact_ref,
            node_values=MappingProxyType(dict(node_map)),
            formal_preds=MappingProxyType(formal_preds),
            baseline_preds=MappingProxyType(baseline_preds),
            chosen_nodes=MappingProxyType(chosen_nodes),
            chosen_costs=MappingProxyType(chosen_costs),
            shadow_preds=MappingProxyType(
                {p: MappingProxyType(d) for p, d in shadow_preds_by_port.items()}
            ),
            shadow_costs=MappingProxyType(
                {p: MappingProxyType(d) for p, d in shadow_costs_by_port.items()}
            ),
            active_preds=MappingProxyType(
                {p: MappingProxyType(d) for p, d in active_preds_by_port.items()}
            ),
            active_costs=MappingProxyType(
                {p: MappingProxyType(d) for p, d in active_costs_by_port.items()}
            ),
            eval_cost_spent=eval_cost,
        )
        self._pending = frozen
        return frozen

    def _propagate_royalty(self, node: GraphNode, gain: float) -> None:
        """F3: Propagate positive live gain upstream to active dependencies (deduplicated)."""
        if gain <= 0.0 or not node.deps:
            return
        visited: set[str] = {node.node_id}
        frontier: List[Tuple[str, float]] = [(d, gain * self.config.royalty_share) for d in node.deps]
        while frontier:
            dep_id, amount = frontier.pop(0)
            if dep_id in visited or amount < 1e-6:
                continue
            dep_node = self.graph.nodes.get(dep_id)
            if dep_node is None or dep_node.status != "active":
                continue
            visited.add(dep_id)
            dep_node.royalty_gain += amount
            if dep_node.deps:
                share = amount * self.config.royalty_decay * self.config.royalty_share / len(dep_node.deps)
                for parent_dep in dep_node.deps:
                    frontier.append((parent_dep, share))

    def _active_upstream_refs(self) -> set[str]:
        """Return set of active node_ids currently referenced as dependencies by another active node."""
        refs: set[str] = set()
        for nd in self.graph.active_nodes().values():
            refs.update(nd.deps)
        return refs

    def _enforce_homeostasis(self) -> List[str]:
        """F5: Enforce per-port and global active capacity by lowest (direct + royalty) value."""
        archived: List[str] = []
        refs = self._active_upstream_refs()

        # Per-port cap (never evict a node actively feeding a downstream active node!)
        for port in self.graph.target_names:
            act = list(self.graph.active_nodes(port).values())
            if len(act) > self.config.max_active_per_port:
                act.sort(key=lambda n: (1 if n.node_id in refs else 0, n.total_value, -n.recent_err_ema, n.created_step))
                while len(act) > self.config.max_active_per_port:
                    victim = act.pop(0)
                    if victim.node_id in refs:
                        break
                    victim.status = "archived"
                    archived.append(victim.node_id)

        # Global active cap
        all_act = list(self.graph.active_nodes().values())
        if len(all_act) > self.config.max_active_nodes:
            refs = self._active_upstream_refs()
            all_act.sort(key=lambda n: (1 if n.node_id in refs else 0, n.total_value, -n.recent_err_ema, n.created_step))
            while len(all_act) > self.config.max_active_nodes:
                victim = all_act.pop(0)
                if victim.node_id in refs:
                    break
                victim.status = "archived"
                archived.append(victim.node_id)

        if archived:
            self.graph.invalidate_topo()
        return archived

    def settle(
        self,
        frozen: FrozenStep,
        targets: Mapping[str, float],
        *,
        external_ref_costs: Optional[Mapping[str, float]] = None,
        external_ref_errs: Optional[Mapping[str, float]] = None,
    ) -> Dict[str, Any]:
        """Settle all observed target ports under F1-F5, run Tape feedback, and update F4 gates.

        Parameters
        ----------
        targets:
            Real outcomes observed for any subset (or all) of ``graph.target_names``.
        external_ref_costs / external_ref_errs:
            Optional reference cost & error for a port (e.g. multi-step System-2 rollout on
            action port ``a``), allowing direct Tape nodes to compete against expensive
            rollouts under the EXACT same unified utility equation!
        """
        if self._pending is None or self._pending is not frozen:
            raise RuntimeError("F1 violation: settle() must match the active FrozenStep")
        self._pending = None

        step = frozen.step
        self.step_clock += 1

        promoted: List[str] = []
        rejected: List[str] = []
        demoted: List[str] = []
        edit_outcomes: List[Tuple[str, str, float]] = []  # (edit_kind, port, net_reward)
        formal_errs: Dict[str, float] = {}
        residuals: Dict[str, float] = {}
        settled_targets: Dict[str, float] = {}
        fb_cost_total = 0.0

        for port, raw_y in targets.items():
            if port not in self.graph.target_names:
                continue
            y = float(raw_y)
            if not isfinite(y):
                continue
            settled_targets[port] = y
            fpred = frozen.formal_preds[port]
            bpred = frozen.baseline_preds[port]
            ferr = abs(y - fpred)
            berr = abs(y - bpred)
            formal_errs[port] = ferr
            residuals[port] = y - fpred

            # Determine reference error & reference F2 cost for F4 shadow comparison on this port:
            # compare against current best formal predictor (or external System-2 rollout if supplied!)
            ref_err = float(external_ref_errs[port]) if (external_ref_errs and port in external_ref_errs) else ferr
            ref_cost = float(external_ref_costs[port]) if (external_ref_costs and port in external_ref_costs) else frozen.chosen_costs[port]
            ref_util = -ref_err - self.config.cost_weight * ref_cost

            # 1. Update ALL active nodes on this port (live EMA + Tape feedback segment)
            chosen_nid = frozen.chosen_nodes[port]
            upstream_refs = self._active_upstream_refs()
            base_err_ema = self.graph.port_base_err_ema[port]
            for nid, pred_v in frozen.active_preds[port].items():
                nd = self.graph.nodes[nid]
                err_v = abs(y - pred_v)
                c_v = frozen.active_costs[port][nid]
                if nd.live_uses == 0:
                    nd.recent_err_ema = err_v
                    nd.recent_util_ema = -err_v - self.config.cost_weight * c_v
                else:
                    d = self.config.ema_decay
                    nd.recent_err_ema = d * nd.recent_err_ema + (1.0 - d) * err_v
                    nd.recent_util_ema = d * nd.recent_util_ema + (1.0 - d) * (-err_v - self.config.cost_weight * c_v)

                if nid == chosen_nid:
                    nd.live_uses += 1
                    nd.live_cost_sum += c_v
                    gain = (berr - err_v) - self.config.cost_weight * c_v
                    nd.live_gain_sum += gain
                    if gain > 0.0:
                        self._propagate_royalty(nd, gain)

                # Execute native Tape feedback segment for stateful active nodes
                if nd.stateful:
                    fb_run = self.graph.step_node_feedback(nd, frozen.node_values, y, trace=False)
                    fb_cost_total += fb_run.cost * self.config.tape_step_cost

                # Auto-demote if a leaf active node persistently degrades below the scalar baseline
                # (streak >= 4 prevents 1-step regime-jump spikes from killing self-syncing stateful nodes,
                #  while persistent drift or false noise rules still demote within 4 steps!)
                if nid not in upstream_refs and nd.live_uses >= self.config.demote_min_uses:
                    step_bad = err_v > max(base_err_ema, 0.05) * 1.10 and nd.recent_err_ema > max(base_err_ema, 0.05) * 1.12
                    nd.bad_streak = (nd.bad_streak + 1) if step_bad else 0
                    net_negative = nd.live_gain_sum < -0.4 * max(base_err_ema, 0.25) * nd.live_uses * 0.15
                    if nd.bad_streak >= 4 or net_negative:
                        nd.status = "archived"
                        demoted.append(nid)
                        self.graph.invalidate_topo()

            # 2. Update ALL shadow nodes on this port (F4 strict independent future verification!)
            for nid, spred in frozen.shadow_preds[port].items():
                nd = self.graph.nodes.get(nid)
                if nd is None or nd.status != "shadow":
                    continue
                serr = abs(y - spred)
                scost = frozen.shadow_costs[port][nid]
                sutil = -serr - self.config.cost_weight * scost
                util_gain = sutil - ref_util

                nd.shadow_trials += 1
                nd.shadow_err_sum += serr
                nd.shadow_ref_err_sum += ref_err
                nd.shadow_cost_sum += scost
                nd.shadow_util_gain_sum += util_gain

                # Execute native Tape feedback segment so stateful shadows track state causally
                if nd.stateful:
                    fb_run = self.graph.step_node_feedback(nd, frozen.node_values, y, trace=False)
                    fb_cost_total += fb_run.cost * self.config.tape_step_cost

                if nd.shadow_trials >= self.config.min_shadow_trials:
                    mean_ug = nd.mean_shadow_util_gain
                    mean_serr = nd.mean_shadow_err
                    mean_rerr = nd.shadow_ref_err_sum / nd.shadow_trials
                    scale_floor = max(
                        self.config.min_shadow_util_gain,
                        0.03 * self.graph.port_abs_target_ema[port],
                    )
                    rel_ok = mean_serr <= mean_rerr * (1.0 - self.config.min_shadow_rel_err_drop)
                    # Also allow promotion when F2 cost savings strictly dominate at equal accuracy!
                    cost_saved = ref_cost - (nd.shadow_cost_sum / nd.shadow_trials)
                    accuracy_close = (mean_serr <= mean_rerr + 0.05)
                    shortcut_win = (cost_saved > 0.02 and accuracy_close and mean_ug > 0.0)
                    if (mean_ug >= scale_floor and rel_ok) or shortcut_win:
                        nd.status = "active"
                        nd.recent_err_ema = nd.mean_shadow_err
                        nd.recent_util_ema = -nd.mean_shadow_err - self.config.cost_weight * nd.mean_tape_cost
                        # Seed small initial F3 royalty to active upstream deps so newly wired
                        # concepts are immediately valued by F5 homeostasis!
                        self._propagate_royalty(nd, max(mean_ug, 0.05))
                        self.graph.invalidate_topo()
                        promoted.append(nid)
                        edit_outcomes.append((nd.edit_kind, port, max(mean_ug, 0.05)))
                        self.ledger.record(
                            step,
                            "kernel",
                            "promote",
                            parents=(nd.origin_ref,),
                            target=nid,
                            status="promoted",
                            details={
                                "port": port,
                                "edit": nd.edit_kind,
                                "mean_util_gain": round(mean_ug, 4),
                                "expr": nd.display(),
                            },
                        )
                    else:
                        # Failed F4 gate -> cleanly remove shadow so it spends 0 future F2 cost
                        rejected.append(nid)
                        edit_outcomes.append((nd.edit_kind, port, -0.02))
                        self.graph.nodes.pop(nid, None)

            self.graph.update_port_baseline(port, y, ferr, base_err=berr)

        self.total_cost_spent += fb_cost_total
        archived_cap = self._enforce_homeostasis()
        demoted.extend(archived_cap)

        # Record causally settled frame in the unified graph history
        self.graph.record_history(step, dict(frozen.node_values), settled_targets, residuals)

        return {
            "step": step,
            "formal_errs": formal_errs,
            "residuals": residuals,
            "chosen_nodes": dict(frozen.chosen_nodes),
            "promoted": promoted,
            "rejected": rejected,
            "demoted": demoted,
            "edit_outcomes": edit_outcomes,
            "eval_cost": frozen.eval_cost_spent + fb_cost_total,
            "total_cost": self.total_cost_spent,
        }
