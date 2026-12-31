"""v4.1 Primitive 3: Unified Immutable Kernel (F1-F5) with Capability Retention & Cross-Time Memory Credit.

Enforces the exact 5 physical laws across ALL ports (Tape rules AND cultivated episodic memory)
under ONE unified cost-vs-utility law:

    utility(node) = -error(node) - cost_weight * f2_cost(node)

v4.1 Additions (Retain ONLY Proven Capability):
  1. Statistical LCB + Robust Win-Rate F4 Gate: reduces lucky pure-noise promotions while
     protecting 24/25-exact trackers from 1-step jump false demotion via trimmed ``robust_err``.
  2. 4-State Capability Lifecycle (``shadow -> provisional -> consolidated <-> dormant``):
     only multi-window proven or load-bearing capabilities consolidate into long-term storage;
     when a regime shifts, consolidated capabilities hibernate in ``dormant`` (0 active cost)
     and wake up in a few steps when the regime returns.
  3. Counterfactual Leave-One-Out Marginal Contribution Pruning (F5): redundant copies with
     ``delta <= 0`` evaporate while load-bearing upstream concepts stay protected.
  4. Cross-Time F3 Royalty for ``EpisodicMemoryBank``: retrieval gain at ``t2`` flows back to
     both the retrieved case (offsetting F2 rent) and the ``WritePolicy`` that stored it at ``t1``.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite, sqrt
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core.arch.provenance import FactRef, OperationRef

from ..ledger import ProvenanceLedger
from ..operators import default_atomic_seed
from .graph import GraphNode, UnifiedGraph
from .memory import MemoryReadHit, WritePolicy
from .contract import OutcomeContract, StandardOutcomeContract
from .passive import PassiveField, PassiveTrace
from .regulation import InternalPolicy, Review
from .rule_experience import RuleRun, resolve_runs
from .contribution import ContributionBook, local_winner, retained_advantage


_ATOMS = default_atomic_seed()


def _lcb_and_winrate(gains: List[float], z: float = 1.0) -> Tuple[float, float, float]:
    """Return ``(mean, lcb, win_rate)`` over per-step utility gains."""
    n = len(gains)
    if n == 0:
        return 0.0, -1.0, 0.0
    arr = np.asarray(gains, dtype=np.float64)
    mean = float(np.mean(arr))
    win_rate = float(np.mean(arr > 0.0))
    if n < 2:
        return mean, mean, win_rate
    se = float(np.std(arr, ddof=1)) / sqrt(n)
    return mean, mean - z * se, win_rate


@dataclass(frozen=True)
class UnifiedKernelConfig:
    """Resource limits, scoring contract and bootstrap policies."""

    max_active_nodes: int = 16
    max_active_per_port: int = 4
    max_shadow_per_port: int = 6
    min_shadow_trials: int = 9
    min_shadow_util_gain: float = 0.025
    min_shadow_rel_err_drop: float = 0.12
    min_shadow_win_rate: float = 0.62
    lcb_z: float = 1.0
    consolidate_min_uses: int = 16
    consolidate_min_win_rate: float = 0.65
    tape_step_cost: float = 0.0005  # F2 cost per executed Tape instruction unit
    trial_cost: float = 0.001       # F2 cost per candidate evaluation during edits
    cost_weight: float = 0.05       # lambda_cost in utility = -err - lambda * f2_cost
    royalty_share: float = 0.40     # F3 fraction of live gain credited to upstream deps
    royalty_decay: float = 0.85
    ema_decay: float = 0.85
    demote_min_uses: int = 8
    # Output contract for conditional probabilities. Other ports estimate scalars.
    probability_ports: Tuple[str, ...] = ()
    output_bounds: Tuple[Tuple[str, float, float], ...] = ()
    enable_fair_review: bool = False
    enable_residual_split: bool = False
    enable_paired_readout: bool = False
    # Spend duplicate leaf fits only when a residual split is nominated.
    enable_split_recombination: bool = False
    # Record paths and predict edit effects. Enabled internal reviews can
    # also read settled rule facts, without granting any additional authority.
    enable_rule_experience: bool = False
    enable_path_credit: bool = False
    enable_local_evidence: bool = False
    enable_resource_feedback: bool = False
    enable_capsules: bool = False
    enable_capacity_shadow: bool = False
    enable_long_credit: bool = False
    # Opt-in structural edit: factor compound expressions into port-independent
    # computation nodes plus port readout nodes.
    enable_shared_computations: bool = False
    # Opt-in reuse of verified parameterized macro operators lifted from rules.
    enable_lifted_operators: bool = False
    # Extra guarded-copy compositions per wire_prev edit. No fixed timescales.
    register_trials: int = 0

    def __post_init__(self) -> None:
        if type(self.register_trials) is not int or self.register_trials < 0:
            raise ValueError("register_trials must be a nonnegative integer")
        object.__setattr__(self, "probability_ports", tuple(self.probability_ports))
        bounds = tuple((str(p), float(lo), float(hi)) for p, lo, hi in self.output_bounds)
        if any(not (isfinite(lo) and isfinite(hi) and lo < hi) or p in self.probability_ports
               for p, lo, hi in bounds) or len({p for p, _, _ in bounds}) != len(bounds):
            raise ValueError("Invalid or duplicate output bounds")
        object.__setattr__(self, "output_bounds", bounds)

    def bounded(self, port: str, value: float) -> float:
        if port in self.probability_ports:
            return min(1., max(0., value))
        for name, lo, hi in self.output_bounds:
            if port == name:
                return min(hi, max(lo, value))
        return value


@dataclass(frozen=True)
class FrozenStep:
    """Immutable F1 receipt locked before real outcomes arrive."""

    step: int
    fact_ref: FactRef
    node_values: Mapping[str, float]
    formal_preds: Mapping[str, float]
    rule_preds: Mapping[str, float]
    baseline_preds: Mapping[str, float]
    chosen_nodes: Mapping[str, Optional[str]]
    chosen_costs: Mapping[str, float]
    chosen_memory_hits: Mapping[str, Optional[MemoryReadHit]]
    shadow_memory_hits: Mapping[str, Tuple[MemoryReadHit, ...]]
    shadow_preds: Mapping[str, Mapping[str, float]]
    shadow_costs: Mapping[str, Mapping[str, float]]
    active_preds: Mapping[str, Mapping[str, float]]
    active_costs: Mapping[str, Mapping[str, float]]
    eval_cost_spent: float
    passive: Optional[PassiveTrace] = None
    review: Optional[Review] = None
    review_failed: bool = False
    unavailable_shadows: Tuple[str, ...] = ()
    study_forecasts: Tuple[Tuple, ...] = ()
    readout_changes: Tuple[Tuple[str, str, str], ...] = ()
    rule_runs: Tuple[RuleRun, ...] = ()
    credit_runs: Tuple[RuleRun, ...] = ()
    alternatives: Tuple[Tuple[str, str, Optional[str], float], ...] = ()
    local_changes: Tuple[Tuple[str, Optional[str], str], ...] = ()


class UnifiedKernel:
    """F1-F5 physical law enforcer over a single ``UnifiedGraph`` + ``EpisodicMemoryBank``."""

    def __init__(
        self,
        graph: UnifiedGraph,
        config: UnifiedKernelConfig | None = None,
        *,
        stream: str = "v4_unified",
        use_shadow_evidence: bool = False,
        outcome_contract: OutcomeContract | None = None,
    ) -> None:
        self.graph = graph
        self.use_shadow_evidence = use_shadow_evidence
        self.config = config if config is not None else UnifiedKernelConfig()
        self.contract = (
            outcome_contract
            if outcome_contract is not None
            else StandardOutcomeContract(
                self.config.probability_ports, self.config.output_bounds
            )
        )
        self.ledger = ProvenanceLedger(
            stream=stream,
            royalty_decay=self.config.royalty_decay,
            royalty_share=self.config.royalty_share,
        )
        self.step_clock: int = 0
        self.total_cost_spent: float = 0.0
        self._pending: Optional[FrozenStep] = None
        self._deferred: Dict[int, _DeferredPrediction] = {}
        self._next_deferred_id = 0
        self.passive: Optional[PassiveField] = None
        self.regulation: Optional[InternalPolicy] = None
        self.origin_credit = None
        self.contribution = (ContributionBook() if self.config.enable_path_credit
                             or self.config.enable_local_evidence or self.config.enable_resource_feedback
                             else None)
        self.research = None
        if self.config.enable_rule_experience:
            from .research_memory import ResearchMemory
            self.research = ResearchMemory(graph.max_history, self.config.min_shadow_trials)
        self.paired_readout = None
        self.fair_review = None
        self.capacity_review = None
        if self.config.enable_capacity_shadow or self.config.enable_capsules:
            from .capacity_review import CapacityReview
            self.capacity_review = CapacityReview()
        if self.config.enable_fair_review:
            from .fair_review import FairReview
            self.fair_review = FairReview()
        if self.config.enable_paired_readout:
            from .paired_readout import PairedReadout
            self.paired_readout = PairedReadout()
        self.permitted = lambda node: True
        self._event_context = {}
        # Tracks remaining steps of low-cost dormant wakeup priority when a regime shift hits
        self.dormant_wait_steps: Dict[str, int] = {t: 0 for t in self.graph.target_names}

    @property
    def retention(self):
        policy = self.regulation
        return policy.study.retention if policy is not None and policy.study is not None else None

    def set_event_context(self, *, origin_step=None, event_kind="frame", signals=None) -> None:
        """Attach metadata to the next settlement, never to its prediction inputs."""
        self.ensure_ready()
        values = {str(k): float(v) for k, v in (signals or {}).items() if isfinite(float(v))}
        self._event_context = dict(origin_step=origin_step, event_kind=event_kind, signals=values)

    def cancel_pending(self) -> None:
        """Abort after an environment fault without committing any feedback."""
        self._pending = None
        self._event_context = {}
        if self.regulation is not None:
            self.regulation.model.kernel.cancel_pending()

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

    def edit_cost_since(self, start: int) -> float:
        """Sum one edit directly. Other lanes and lifetime rounding cannot leak into its label."""
        ledger = self.ledger
        return fsum(ledger.records[ref].cost for ref in ledger.ordered_refs[start:] if ref.lane == "edit")

    def readable_policies(self, port: Optional[str] = None) -> Dict[str, WritePolicy]:
        return {pid: p for pid, p in self.graph.memory.active_policies(port).items()
                if self.permitted(p)}

    def may_restore(self, node: GraphNode) -> bool:
        """Re-check the full dependency chain, including cross-port restrictions."""
        stack = [node]
        seen = set()
        while stack:
            nd = stack.pop()
            if nd.node_id in seen:
                continue
            seen.add(nd.node_id)
            if not self.permitted(nd):
                return False
            for dep in nd.deps:
                if dep in self.graph.input_names or dep in self.graph.workspace.slots:
                    continue
                child = self.graph.nodes.get(dep)
                if child is None or not (
                    child.is_active
                    or child.status == "dormant"
                    or (child.target_port is None and child.status == "shadow")
                ):
                    return False
                stack.append(child)
        return True

    def bounded(self, port: str, value: float) -> float:
        return self.contract.bounded(port, value)

    def is_probability_port(self, port: str) -> bool:
        return self.contract.is_probability(port)

    def _selection_loss(self, port: str, y: float, pred: float) -> float:
        return self.contract.loss(port, y, pred)

    def _record_selection_loss(self, node: GraphNode, y: float, pred: float, base: float) -> None:
        """Record predictions on the same fact, even for a rule without authority."""
        port = node.target_port
        node.selection_losses.append((self._selection_loss(port, y, pred), self._selection_loss(port, y, base)))
        del node.selection_losses[:-64]

    def selection_risk(self, node: GraphNode) -> float:
        """Conservative prediction error, independent of action cost and usage credit.

        A newly promoted node has only its actual shadow observations. All active
        alternatives keep accumulating evidence even while another one is used.
        Keep the recent regime signal for scalar forecasts. For probabilities use
        untrimmed Brier loss: a rare outcome is part of calibration.
        """
        pairs = node.selection_losses
        if not pairs:  # previous checkpoint or a newly reawakened circuit
            return node.robust_err
        losses = [loss for loss, _ in pairs]
        probabilistic = self.is_probability_port(node.target_port)
        n = len(losses)
        avg = sum(losses) / n
        se = sqrt(sum((e - avg) ** 2 for e in losses) / (n * (n - 1))) if n > 1 else 0.0
        if not probabilistic and len(pairs) > 16:
            # Recent observations already appear in the full sample. Give
            # the recent window one extra vote per fact, not half the mass
            # regardless of how many long-run observations it competes with.
            # Keep the full-window average inclusive of large losses: trimming
            # an exceptional loss hides recurring heavy-tail risk.
            recent = len(node.recent_errs)
            avg = (n * avg + recent * node.robust_err) / (n + recent)
        return avg + self.config.lcb_z * se

    def _baseline_selection_risk(self, port: str) -> Optional[float]:
        """Port-mean baseline risk on the same rolling facts as rule evidence."""
        losses = list(self.graph.port_base_losses.get(port, ()))
        if not losses:
            return None
        n = len(losses)
        avg = sum(losses) / n
        se = sqrt(sum((e - avg) ** 2 for e in losses) / (n * (n - 1))) if n > 1 else 0.0
        if not self.is_probability_port(port) and len(losses) > 16:
            recent = losses[-16:]
            recent_avg = sum(recent) / len(recent)
            avg = (n * avg + len(recent) * recent_avg) / (n + len(recent))
        return avg + self.config.lcb_z * se

    def _select_port_incumbent(
        self,
        port: str,
        candidates: Mapping[str, Tuple[float, float]],
        baseline_pred: float,
        *, changes: Optional[list] = None, runs=None, local_changes=None,
    ) -> Tuple[float, Optional[str], float]:
        """Pick the highest robust cost-adjusted utility active node for ``port``, or baseline."""
        if not candidates:
            return baseline_pred, None, 0.0

        best_nid: Optional[str] = None
        baseline_risk = self._baseline_selection_risk(port)
        best_score = -float("inf")
        best_pred = baseline_pred
        best_cost = 0.0
        use_local = self.config.enable_local_evidence and runs is not None
        eligible = {} if self.paired_readout is not None or use_local else None
        for nid, (val, f2_cost) in candidates.items():
            nd = self.graph.nodes[nid]
            est_err = self.selection_risk(nd)
            # Abstain if the paired evidence shows persistent harm vs the default.
            # Never block a recovering scalar rule just because of one bad jump.
            if len(nd.selection_losses) >= self.config.consolidate_min_uses and nd.selection_losses:
                diff = [loss - ref for loss, ref in nd.selection_losses]
                n = len(diff)
                avg = sum(diff) / n
                if avg > 0.0 and sum(diff[-16:]) > 0.0:
                    se = sqrt(sum((v - avg) ** 2 for v in diff) / (n * max(1, n - 1)))
                    if avg > self.config.lcb_z * se:
                        continue
            score = -est_err - self.config.cost_weight * f2_cost
            # A mature rule must also beat the trivial port-mean baseline
            # under the same risk estimate. Young rules keep their probation
            # (including shadow evidence) before the baseline can veto them.
            if (baseline_risk is not None
                    and nd.live_uses >= self.config.consolidate_min_uses
                    and score <= -baseline_risk):
                continue
            if eligible is not None:
                eligible[nid] = score
            if score > best_score:
                best_score = score
                best_nid = nid
                best_pred = val
                best_cost = f2_cost
        if self.paired_readout is not None and eligible and best_nid is not None:
            chosen = self.paired_readout.select(self, port, eligible, best_nid, candidates)
            if chosen != best_nid:
                if changes is not None:
                    changes.append((port, best_nid, chosen))
                best_pred, best_nid, best_cost = candidates[chosen][0], chosen, candidates[chosen][1]
        if use_local and (best_nid is None or len(candidates) > 1):
            chosen = local_winner(self.graph, self.config, best_nid, candidates, runs, eligible)
            if chosen != best_nid:
                if local_changes is not None:
                    local_changes.append((port, best_nid, chosen))
                return candidates[chosen][0], chosen, candidates[chosen][1]
        return best_pred, best_nid, best_cost

    def freeze(self, obs_map: Mapping[str, float], *, read_only: bool = False) -> FrozenStep:
        """F1: Evaluate unified Tape graph + episodic memory reads BEFORE any outcome arrives."""
        self.ensure_ready()
        step = self.step_clock
        fact_ref = FactRef(self.ledger.stream, step)

        # 1. Start node_map with external input ports. Missing or non-finite
        # inputs are an explicit error, never a synthetic zero observation.
        node_map: Dict[str, float] = {}
        missing = [nm for nm in self.graph.input_names if nm not in obs_map]
        if missing:
            raise ValueError(f"missing inputs: {', '.join(missing)}")
        bad = []
        for nm in self.graph.input_names:
            val = float(obs_map[nm])
            if not isfinite(val):
                bad.append(nm)
            else:
                node_map[nm] = val
        if bad:
            raise ValueError(f"non-finite inputs: {', '.join(bad)}")
        for name, value in self.graph.workspace.snapshot().items():
            node_map[name] = value

        eval_cost = 0.0
        record = self.research is not None or self.contribution is not None
        rule_runs = [] if record and (not read_only or self.config.enable_local_evidence) else None
        credit_runs = []
        # Default F3 also requires a witnessed edge. Only materialize this
        # short-lived receipt if any active node consumes another rule.
        need_edges = (not read_only and self.contribution is None and
                      any(d in self.graph.nodes for node in self.graph.active_nodes().values() for d in node.deps))
        active_preds_by_port: Dict[str, Dict[str, float]] = {t: {} for t in self.graph.target_names}
        active_costs_by_port: Dict[str, Dict[str, float]] = {t: {} for t in self.graph.target_names}

        # 2. Evaluate all ACTIVE (provisional + consolidated) nodes in DAG topological order
        for nid in self.graph.active_topological_order():
            nd = self.graph.nodes[nid]
            if not self.graph.all_deps_available(nd, node_map) or not self.permitted(nd):
                continue
            val, run = self.graph.evaluate_node_forward(nd, node_map, trace=False)
            c = run.cost * self.config.tape_step_cost
            eval_cost += c
            if val is not None:
                node_map[nid] = val
                port = nd.target_port
                if port in active_preds_by_port:
                    active_preds_by_port[port][nid] = self.bounded(port, val)
                    active_costs_by_port[port][nid] = c
                    capture_pred = active_preds_by_port[port][nid]
                else:
                    # Port-independent computation node: evaluated into the
                    # shared node map and consumed through ordinary deps.
                    capture_pred = val
                if rule_runs is not None or need_edges:
                    receipt = RuleRun.capture(nd, node_map, run, capture_pred, step)
                    if rule_runs is not None:
                        rule_runs.append(receipt)
                    if need_edges:
                        credit_runs.append(receipt)
            elif not read_only:
                nd.faults += 1

        # 2b. Evaluate any dormant upstream assemblies referenced by current shadow nodes
        needed_dormant: set[str] = set()
        stack = [d for nd in self.graph.shadow_nodes().values() for d in nd.deps]
        seen_dep: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in seen_dep:
                continue
            seen_dep.add(cur)
            dep_nd = self.graph.nodes.get(cur)
            if dep_nd is None:
                continue
            if dep_nd.status == "dormant":
                needed_dormant.add(cur)
            if dep_nd.is_active or dep_nd.status == "dormant":
                stack.extend(dep_nd.deps)
        if needed_dormant:
            for nid in self.graph.readable_neural_order():
                if nid not in needed_dormant or nid in node_map:
                    continue
                nd = self.graph.nodes[nid]
                if not self.graph.all_deps_available(nd, node_map) or not self.permitted(nd):
                    continue
                val, run = self.graph.evaluate_node_forward(nd, node_map, trace=False)
                eval_cost += run.cost * self.config.tape_step_cost
                if val is not None:
                    node_map[nid] = val
                elif not read_only:
                    nd.faults += 1

        # 3. Evaluate SHADOW Tape nodes in dependency order. Shared shadow
        # computation nodes feed shadow readout nodes but stay out of node_map
        # so no shadow value can leak into active/formal execution.
        shadow_preds_by_port: Dict[str, Dict[str, float]] = {t: {} for t in self.graph.target_names}
        shadow_costs_by_port: Dict[str, Dict[str, float]] = {t: {} for t in self.graph.target_names}
        unavailable = []
        shadow_nodes = dict(self.graph.shadow_nodes())
        shadow_map = dict(node_map)
        visited_shadow: set[str] = set()
        visiting_shadow: set[str] = set()

        def evaluate_shadow(nid: str) -> None:
            nonlocal eval_cost
            if nid in visited_shadow:
                return
            if nid in visiting_shadow:
                unavailable.append(nid)
                return
            nd = shadow_nodes.get(nid)
            if nd is None:
                return
            visiting_shadow.add(nid)
            for dep in nd.deps:
                if dep in shadow_nodes:
                    evaluate_shadow(dep)
            visiting_shadow.discard(nid)
            visited_shadow.add(nid)
            if not self.graph.all_deps_available(nd, shadow_map) or not self.permitted(nd):
                unavailable.append(nid)
                return
            val, run = self.graph.evaluate_node_forward(nd, shadow_map, trace=False)
            c = run.cost * self.config.tape_step_cost
            eval_cost += c
            if val is None:
                unavailable.append(nid)
                return
            shadow_map[nid] = val
            if nd.target_port in shadow_preds_by_port:
                shadow_preds_by_port[nd.target_port][nid] = self.bounded(nd.target_port, val)
                shadow_costs_by_port[nd.target_port][nid] = c
                if rule_runs is not None:
                    rule_runs.append(RuleRun.capture(
                        nd, shadow_map, run, shadow_preds_by_port[nd.target_port][nid], step))
            # An unbound shadow computation is a support node: it has no
            # output authority or own shadow statistics until a readout that
            # depends on it is promoted.

        for nid in list(shadow_nodes):
            evaluate_shadow(nid)

        # 4. Choose rule prediction + evaluate F1-frozen episodic memory reads per port
        rule_preds: Dict[str, float] = {}
        formal_preds: Dict[str, float] = {}
        baseline_preds: Dict[str, float] = {}
        chosen_nodes: Dict[str, Optional[str]] = {}
        changes = []
        alternatives, local_changes = [], []
        runs = ({r.node: r for r in rule_runs if not r.shadow}
                if self.config.enable_local_evidence else None)
        chosen_costs: Dict[str, float] = {}
        chosen_mem_hits: Dict[str, Optional[MemoryReadHit]] = {}
        shadow_mem_hits: Dict[str, Tuple[MemoryReadHit, ...]] = {}

        for port in self.graph.target_names:
            bpred = float(self.graph.port_mean[port])
            baseline_preds[port] = bpred
            cands = {
                nid: (active_preds_by_port[port][nid], active_costs_by_port[port][nid])
                for nid in active_preds_by_port[port]
            }
            rpred, cnid, ccost = self._select_port_incumbent(
                port, cands, bpred, changes=changes, runs=runs, local_changes=local_changes)
            rpred = self.bounded(port, rpred)
            rule_preds[port] = rpred
            chosen_nodes[port] = cnid
            if (self.contribution is not None or self.config.enable_long_credit) and cnid is not None and not read_only:
                # Pick the deployable substitute before the label, including
                # its own normal abstention and path-conditioned decisions.
                other = {k: v for k, v in cands.items()
                         if not self.graph.depends_on_any(k, (cnid,))}
                value, fallback, _ = self._select_port_incumbent(port, other, bpred, runs=runs)
                alternatives.append((port, cnid, fallback, self.bounded(port, value)))

            # Active episodic memory policies read BEFORE outcome arrives (F1!)
            best_hit: Optional[MemoryReadHit] = None
            for pol in self.readable_policies(port).values():
                hit = self.graph.memory.read_for_policy(pol, node_map, rpred)
                eval_cost += self.graph.memory.read_cost
                if hit is not None:
                    if best_hit is None or hit.distance < best_hit.distance:
                        best_hit = hit

            if best_hit is not None:
                p = best_hit.predicted_value
                formal_preds[port] = self.bounded(port, p)
                chosen_costs[port] = ccost + best_hit.read_cost
                chosen_mem_hits[port] = best_hit
            else:
                formal_preds[port] = rpred
                chosen_costs[port] = ccost
                chosen_mem_hits[port] = None

            # Shadow memory policies also read in shadow mode (zero formal authority!)
            sh_hits: List[MemoryReadHit] = []
            for pol in self.graph.memory.shadow_policies(port).values():
                if not self.permitted(pol):
                    continue
                hit = self.graph.memory.read_for_policy(pol, node_map, rpred)
                eval_cost += self.graph.memory.read_cost
                if hit is not None:
                    sh_hits.append(hit)
            shadow_mem_hits[port] = tuple(sh_hits)

        review = None
        review_failed = False
        if self.regulation is not None:
            review, work, review_failed = self.regulation.review(
                node_map, rule_preds, baseline_preds, chosen_mem_hits, active_preds_by_port, active_costs_by_port,
                read_only=read_only,
            )
            eval_cost += work
            if review is not None and review.operation == "read" and review.vote is False:
                # The unselected memory forecast remains on the private receipt.
                formal_preds[review.port] = rule_preds[review.port]
                chosen_mem_hits[review.port] = None

        passive = None
        if self.passive is not None:
            passive = self.passive.respond(node_map, chosen_mem_hits, shadow_mem_hits)
            eval_cost += passive.cost
        study_forecasts = ()
        if not read_only:
            if self.regulation is not None and self.regulation.study is not None:
                study_forecasts, study_cost = self.regulation.study.freeze(node_map, formal_preds, rule_preds)
                eval_cost += study_cost
            self.total_cost_spent += eval_cost
        frozen = FrozenStep(
            step=step,
            fact_ref=fact_ref,
            node_values=MappingProxyType(dict(node_map)),
            formal_preds=MappingProxyType(formal_preds),
            rule_preds=MappingProxyType(rule_preds),
            baseline_preds=MappingProxyType(baseline_preds),
            chosen_nodes=MappingProxyType(chosen_nodes),
            chosen_costs=MappingProxyType(chosen_costs),
            chosen_memory_hits=MappingProxyType(chosen_mem_hits),
            shadow_memory_hits=MappingProxyType(shadow_mem_hits),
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
            study_forecasts=study_forecasts, readout_changes=tuple(changes),
            rule_runs=tuple(rule_runs or ()) if not read_only else (),
            credit_runs=tuple(credit_runs),
            alternatives=tuple(alternatives), local_changes=tuple(local_changes),
            passive=passive, review=review, review_failed=review_failed,
            unavailable_shadows=tuple(unavailable),
        )
        if not read_only:
            self._pending = frozen
        return frozen

    def advance(self, frozen: FrozenStep, targets: Mapping[str, float]) -> Dict[str, Any]:
        """Consume a prediction and advance temporary Tape state without learning.

        No validation, memory writes, rental, credit, baseline, history or edits.
        Evaluation consumes real compute and a clock tick. Shadow registers also
        advance so a resumed stream cannot silently skip observations.
        """
        if self._pending is not frozen:
            raise RuntimeError("F1 violation: advance() must match the active FrozenStep")
        observed = {p: float(v) for p, v in targets.items() if p in self.graph.target_names}
        if not all(isfinite(v) for v in observed.values()):
            raise ValueError("advance() requires finite observations")
        self.cancel_pending()
        self.step_clock += 1
        cost = 0.0
        errors: Dict[str, float] = {}
        for port, y in observed.items():
            errors[port] = self._selection_loss(port, y, frozen.formal_preds[port])
            for preds in (frozen.active_preds[port], frozen.shadow_preds[port]):
                for nid in preds:
                    node = self.graph.nodes[nid]
                    if node.stateful:
                        run = self.graph.step_node_feedback(node, frozen.node_values, y, trace=False)
                        cost += run.cost * self.config.tape_step_cost
        if frozen.study_forecasts:
            cost += self.regulation.study.advance(frozen, observed)
        self.total_cost_spent += cost
        return {
            "step": frozen.step, "formal_errs": errors, "chosen_nodes": dict(frozen.chosen_nodes),
            "eval_cost": frozen.eval_cost_spent + cost, "total_cost": self.total_cost_spent,
        }

    def _propagate_royalty(self, node: GraphNode, gain: float, edges) -> None:
        """F3: Propagate positive live gain upstream to active dependencies (deduplicated)."""
        if gain <= 0.0 or not node.deps:
            return
        visited: set[str] = {node.node_id}
        frontier: List[Tuple[str, float]] = [(d, gain * self.config.royalty_share)
                                             for d in edges.get(node.node_id, ())]
        while frontier:
            dep_id, amount = frontier.pop(0)
            if dep_id in visited or amount < 1e-6:
                continue
            dep_node = self.graph.nodes.get(dep_id)
            if dep_node is None or not dep_node.is_active:
                continue
            visited.add(dep_id)
            dep_node.royalty_gain += amount
            parents = edges.get(dep_id, ())
            if parents:
                share = amount * self.config.royalty_decay * self.config.royalty_share / len(parents)
                for parent_dep in parents:
                    frontier.append((parent_dep, share))

    def _active_upstream_refs(self) -> set[str]:
        refs: set[str] = set()
        for nd in self.graph.active_nodes().values():
            refs.update(nd.deps)
        return refs

    def _counterfactual_marginal_delta(self, nid: str) -> float:
        """Estimate counterfactual Leave-One-Out capability loss if ``nid`` were removed.

        Evaluates recent settled frames: compares the port's best active error WITH ``nid``
        against best active error WITHOUT ``nid`` (and any downstream nodes depending on ``nid``).
        Positive delta => ``nid`` is load-bearing; delta <= 0 => redundant copy!
        """
        nd = self.graph.nodes.get(nid)
        if nd is None:
            return 0.0
        if nd.target_port is None:
            # Port-independent computation nodes inherit value only through
            # their consumers; _active_upstream_refs protects used ones.
            return max(float(nd.royalty_gain), 0.0)
        if self.contribution is not None:
            return retained_advantage(self.graph, nd, self.config)
        # Upstream dependency of an active downstream node inherits positive load-bearing delta
        if nid in self._active_upstream_refs():
            return max(nd.royalty_gain, 0.25)
        port = nd.target_port
        recent = [f for f in self.graph.history[-24:] if port in f.targets and nid in f.node_values]
        if len(recent) < 4:
            # A just-promoted node has *no* live rows yet. Until the first
            # four arrive, use its conservative paired advantage, never its
            # training score or excitation. Don't revive stale evidence on wakeup.
            if (self.use_shadow_evidence and nd.status == "provisional"
                    and nd.live_uses < 4 and not nd.wake_count
                    and nd.shadow_trials >= self.config.min_shadow_trials):
                _, lcb, _ = _lcb_and_winrate(
                    nd.shadow_gains, z=self.config.lcb_z + (0.25 if nd.edit_kind == "branch" else 0.0)
                )
                return max(0.0, lcb)
            return max(nd.live_gain_sum, 0.0)
        other_active = [k for k in self.graph.active_nodes(port) if k != nid]
        y = np.asarray([f.targets[port] for f in recent], dtype=np.float64)
        def estimate(name):
            return sum(self._selection_loss(port, f.targets[port], f.node_values[name])
                       for f in recent) / len(recent)
        base_mae = sum(self._selection_loss(port, label, self.graph.port_mean[port]) for label in y) / len(y)
        with_mae = estimate(nid)

        best_without = base_mae
        for oid in other_active:
            if all(oid in f.node_values for f in recent):
                o_mae = estimate(oid)
                if o_mae < best_without:
                    best_without = o_mae
            elif self.use_shadow_evidence:
                ond = self.graph.nodes.get(oid)
                if (
                    ond is not None
                    and ond.status == "provisional"
                    and ond.live_uses < 4
                    and not ond.wake_count
                    and ond.shadow_trials >= self.config.min_shadow_trials
                ):
                    _, o_lcb, _ = _lcb_and_winrate(
                        ond.shadow_gains,
                        z=self.config.lcb_z + (0.25 if ond.edit_kind == "branch" else 0.0),
                    )
                    if o_lcb > 0.0:
                        est_o_mae = max(ond.mean_shadow_err, with_mae - o_lcb)
                        if est_o_mae < best_without:
                            best_without = est_o_mae
        return max(0.0, best_without - with_mae)

    def _demote_or_hibernate(self, nd: GraphNode) -> None:
        """Consolidated capabilities hibernate in ``dormant``; unproven provisional nodes evaporate."""
        if nd.status == "consolidated":
            nd.status = "dormant"
        else:
            nd.status = "archived"
        nd.bad_streak = 0

    def _enforce_homeostasis(self) -> List[str]:
        """F5: Enforce per-port & global caps using counterfactual marginal delta + royalty."""
        removed: List[str] = []
        # Port-independent computation nodes survive only through consumers.
        live_consumers = {
            dep
            for nd in self.graph.nodes.values()
            if nd.status in ("shadow", "provisional", "consolidated", "dormant", "active")
            for dep in nd.deps
        }
        for nid, nd in list(self.graph.active_nodes().items()):
            if nd.target_port is None and nid not in live_consumers:
                self._demote_or_hibernate(nd)
                removed.append(nid)
        if removed:
            self.graph.invalidate_topo()
        # Cascade-clean zombie active nodes whose upstream dependencies are no longer active
        evaluable: set[str] = set(self.graph.input_names) | set(self.graph.workspace.names())
        for nid in self.graph.active_topological_order():
            nd = self.graph.nodes[nid]
            if all(d in evaluable for d in nd.deps):
                evaluable.add(nid)
            else:
                self._demote_or_hibernate(nd)
                removed.append(nid)
        if removed:
            self.graph.invalidate_topo()
        refs = self._active_upstream_refs()

        def sort_key(n: GraphNode) -> Tuple[int, int, float, float, float, int]:
            # Protect load-bearing upstream deps & consolidated nodes with positive counterfactual delta;
            # break ties by lower robust_err so freshly woken healthy capabilities beat failing incumbents!
            is_dep = 1 if n.node_id in refs else 0
            delta = self._counterfactual_marginal_delta(n.node_id)
            is_cons = 1 if n.status == "consolidated" else 0
            return (
                is_dep,
                1 if delta > 0.01 else 0,
                round(delta, 4),
                n.total_value + 0.1 * is_cons,
                -n.robust_err,
                n.created_step,
            )

        for port in self.graph.target_names:
            act = list(self.graph.active_nodes(port).values())
            if len(act) > self.config.max_active_per_port:
                act.sort(key=sort_key)
                while len(act) > self.config.max_active_per_port:
                    victim = act.pop(0)
                    if victim.node_id in refs:
                        break
                    self._demote_or_hibernate(victim)
                    removed.append(victim.node_id)

        all_act = list(self.graph.active_nodes().values())
        if len(all_act) > self.config.max_active_nodes:
            refs = self._active_upstream_refs()
            all_act.sort(key=sort_key)
            while len(all_act) > self.config.max_active_nodes:
                victim = all_act.pop(0)
                if victim.node_id in refs:
                    break
                self._demote_or_hibernate(victim)
                removed.append(victim.node_id)

        if removed:
            self.graph.invalidate_topo()
        return removed

    def reactivate(self, nd: GraphNode) -> None:
        if nd.status != "dormant":
            raise ValueError("Only dormant nodes can be reactivated")
        nd.status = "consolidated"
        nd.bad_streak = nd.live_uses = 0
        nd.live_gain_sum = nd.live_cost_sum = 0.0
        nd.live_window_gains.clear()
        nd.wake_count += 1
        if self.regulation:
            self.regulation.evidence.pop(nd.node_id, None)
        self.dormant_wait_steps[nd.target_port] = 0
        self.graph.invalidate_topo()

    def try_wake_dormant(self, port: str) -> List[str]:
        """Low-cost wakeup test for ``dormant`` consolidated capabilities when ``port`` needs help."""
        dormant = self.graph.dormant_nodes(port)
        if not dormant:
            return []
        recent = [f for f in self.graph.history[-6:] if port in f.targets]
        if len(recent) < 5:
            return []

        y = np.asarray([f.targets[port] for f in recent], dtype=np.float64)
        cur_mae = sum(self._selection_loss(port, label, label - f.residuals.get(port, label))
                      for label, f in zip(y, recent)) / len(recent)
        base_mae = sum(self._selection_loss(port, label, self.graph.port_mean[port]) for label in y) / len(y)
        ref_mae = min(cur_mae, base_mae)
        if ref_mae <= 0.02:
            return []

        best_nid: Optional[str] = None
        best_mae = ref_mae
        best_img = None
        best_errs: List[float] = []
        replay_cost = 0.0

        def dormant_value(nid: str, nmap: Dict[str, float], visiting: set[str]) -> bool:
            """Reconstruct a whole dormant dependency chain on one historical row."""
            nonlocal replay_cost
            if nid in nmap:
                return True
            node = self.graph.nodes.get(nid)
            if node is None or node.is_active or node.status != "dormant" or nid in visiting:
                return False
            visiting.add(nid)
            try:
                for dep in node.deps:
                    if dep in self.graph.input_names:
                        if dep not in nmap:
                            return False
                    elif not dormant_value(dep, nmap, visiting):
                        return False
                val, run = self.graph.evaluate_node_forward(node, nmap, trace=False)
                replay_cost += run.cost * self.config.tape_step_cost
                if val is None:
                    return False
                nmap[nid] = val
                return True
            finally:
                visiting.discard(nid)

        for nid, nd in dormant.items():
            if not self.may_restore(nd):
                continue
            errs: List[float] = []
            img = nd.program.tape if nd.stateful else nd.image
            ok = True
            for f in recent:
                nmap = dict(f.node_values)
                # Reconstruct transitive dormant dependencies first; evaluating
                # only direct deps left deeper chains permanently unrecoverable.
                for d in nd.deps:
                    if d in self.graph.input_names:
                        continue
                    if not dormant_value(d, nmap, set()):
                        ok = False
                        break
                if not ok or not self.graph.all_deps_available(nd, nmap):
                    ok = False
                    break
                r_fwd = nd.program.run(nmap, image=img, feedback=False, trace=False)
                replay_cost += r_fwd.cost * self.config.tape_step_cost
                if r_fwd.status != "end":
                    ok = False
                    break
                pred = float(r_fwd.image.cells[nd.program.output])
                if not isfinite(pred) or abs(pred) > 1e7:
                    ok = False
                    break
                errs.append(self._selection_loss(port, float(f.targets[port]), pred))
                if nd.stateful:
                    fb_map = dict(nmap)
                    fb_map["feedback.actual"] = float(f.targets[port])
                    r_fb = nd.program.run(fb_map, image=img, feedback=True, trace=False)
                    replay_cost += r_fb.cost * self.config.tape_step_cost
                    if r_fb.status != "end":
                        ok = False
                        break
                    img = r_fb.image
            if not ok or len(errs) < 5:
                continue
            # Skip first warm-up step for stateful replay
            eval_errs = errs[1:] if nd.stateful and len(errs) > 5 else errs
            cand_mae = float(np.mean(eval_errs))
            if cand_mae < best_mae * 0.70 and (ref_mae - cand_mae) >= 0.05:
                best_mae = cand_mae
                best_nid = nid
                best_img = img
                best_errs = eval_errs

        if replay_cost > 0.0:
            self.charge_cost(replay_cost, phase="kernel", kind="dormant_wakeup_check", target=port)

        if best_nid is None:
            return []

        woken: List[str] = []
        nd = self.graph.nodes[best_nid]
        # Wake the whole dormant dependency closure, dependency-first.
        closure: List[str] = []
        seen_deps: set[str] = set()

        def collect_dormant(cur: str) -> None:
            cur_nd = self.graph.nodes.get(cur)
            if cur_nd is None:
                return
            for dep in cur_nd.deps:
                if dep in seen_deps:
                    continue
                seen_deps.add(dep)
                dep_nd = self.graph.nodes.get(dep)
                if dep_nd is None:
                    continue
                collect_dormant(dep)
                if dep_nd.status == "dormant":
                    closure.append(dep)

        collect_dormant(best_nid)
        for d in closure:
            dep_nd = self.graph.nodes[d]
            dep_nd.status = "consolidated"
            dep_nd.bad_streak = 0
            dep_nd.wake_count += 1
            woken.append(d)

        self.reactivate(nd)
        if nd.stateful and best_img is not None:
            nd.image = best_img
        nd.bad_streak = 0
        nd.recent_errs = list(best_errs)
        nd.selection_losses.clear()
        nd.recent_err_ema = best_mae
        self.graph.port_err_ema[port] = best_mae
        woken.append(best_nid)
        self.graph.invalidate_topo()
        self.ledger.record(
            self.step_clock,
            "kernel",
            "wake_dormant",
            parents=(nd.origin_ref,),
            target=best_nid,
            status="woken",
            details={"port": port, "mae": round(best_mae, 4), "ref_mae": round(ref_mae, 4), "wakes": nd.wake_count},
        )
        return woken

    def _review_keys_available(self, policy: WritePolicy) -> bool:
        """Recheck the key dependencies at settlement in case a prior port retired one."""
        if policy.origin_ref.lane != "review":
            return True
        from .review_candidate import dependency_error
        return not dependency_error(self, policy)

    def _settle_memory_policies(
        self,
        frozen: FrozenStep,
        port: str,
        y: float,
        rpred: float,
        bpred: float,
        step: int,
        promoted: List[str],
        rejected: List[str],
        demoted: List[str],
        edit_outcomes: List[Tuple[str, str, float]],
        edit_outcome_records: Optional[List[Tuple[str, str, str, float]]] = None,
    ) -> float:
        """Settle F3 cross-time credit, F4 promotion, writes, and rent for ``EpisodicMemoryBank``."""
        mem_cost = 0.0
        rule_err = self._selection_loss(port, y, rpred)
        base_err = self._selection_loss(port, y, bpred)
        ref_err = min(rule_err, base_err)

        # 1. Credit active memory hit (if any)
        live_hit = frozen.chosen_memory_hits[port]
        if live_hit is not None:
            mem_err = self._selection_loss(port, y, live_hit.predicted_value)
            gain = (rule_err - mem_err) - self.config.cost_weight * live_hit.read_cost
            self.graph.memory.settle_retrieval_credit(live_hit, gain=gain, step=step, is_live=True)

        # 2. Credit shadow memory hits & check F4 promotion / grace expiration
        sh_hits_map = {h.policy_id: h for h in frozen.shadow_memory_hits[port]}
        for pid, pol in list(self.graph.memory.shadow_policies(port).items()):
            if not self.permitted(pol) or not self._review_keys_available(pol):
                pol.status = "archived"
                self.graph.memory.remove_policy_cases(pid)
                rejected.append(pid)
                continue
            pol.shadow_steps += 1
            hit = sh_hits_map.get(pid)
            if hit is not None:
                mem_err = self._selection_loss(port, y, hit.predicted_value)
                gain = (ref_err - mem_err) - self.config.cost_weight * hit.read_cost
                self.graph.memory.settle_retrieval_credit(hit, gain=gain, step=step, is_live=False)

            # Let shadow policy write newly observed cases during shadow observation!
            _, wcost = self.graph.memory.maybe_write(
                pol, frozen.node_values, actual_y=y, base_pred=rpred, step=step
            )
            mem_cost += wcost

            # Memory policies compete under the same finite-sample discipline as
            # graph rules. Sparse high-residual storage may use a shorter warm-up
            # but still needs a conservative bound, never a single lucky hit.
            mem_z = max(0.8, float(self.config.lcb_z))
            if pol.gate_kind == "high_residual" and 3 <= pol.shadow_hits < 5:
                mean_g, lcb_g, wr = _lcb_and_winrate(pol.shadow_gains, z=mem_z)
                if lcb_g > 0.08 and mean_g >= 0.25 and wr >= 0.99:
                    pol.status = "provisional"
                    promoted.append(pid)
                    edit_outcomes.append(("cultivate_memory", port, max(mean_g, 0.15)))
                    if edit_outcome_records is not None:
                        edit_outcome_records.append((pid, "cultivate_memory", port, max(mean_g, 0.15)))
                    self.ledger.record(
                        step,
                        "kernel",
                        "promote_memory_policy",
                        parents=(pol.origin_ref,),
                        target=pid,
                        status="promoted",
                        details={
                            "port": port,
                            "spec": pol.format(),
                            "mean_gain": round(mean_g, 4),
                            "hits": pol.shadow_hits,
                        },
                    )
                    continue

            if pol.shadow_hits >= 4:
                mean_g, lcb_g, wr = _lcb_and_winrate(pol.shadow_gains, z=mem_z)
                if lcb_g > 0.0 and mean_g >= 0.05 and wr >= 0.75:
                    pol.status = "provisional"
                    promoted.append(pid)
                    edit_outcomes.append(("cultivate_memory", port, max(mean_g, 0.1)))
                    if edit_outcome_records is not None:
                        edit_outcome_records.append((pid, "cultivate_memory", port, max(mean_g, 0.1)))
                    self.ledger.record(
                        step,
                        "kernel",
                        "promote_memory_policy",
                        parents=(pol.origin_ref,),
                        target=pid,
                        status="promoted",
                        details={"port": port, "spec": pol.format(), "mean_gain": round(mean_g, 4)},
                    )
                    continue
                elif pol.shadow_hits >= 8 and (lcb_g <= 0.0 or wr < 0.55):
                    pol.status = "archived"
                    self.graph.memory.remove_policy_cases(pid)
                    rejected.append(pid)
                    edit_outcomes.append(("cultivate_memory", port, -0.02))
                    if edit_outcome_records is not None:
                        edit_outcome_records.append((pid, "cultivate_memory", port, -0.02))
                    continue

            if pol.shadow_steps >= self.graph.memory.grace_steps:
                # A handful of hits without promotion must not reserve a slot forever.
                pol.status = "archived"
                self.graph.memory.remove_policy_cases(pid)
                rejected.append(pid)
                edit_outcomes.append(("cultivate_memory", port, -0.02))
                if edit_outcome_records is not None:
                    edit_outcome_records.append((pid, "cultivate_memory", port, -0.02))

        # 3. Active (provisional/consolidated) memory policies: write, consolidate, or demote
        for pid, pol in list(self.graph.memory.active_policies(port).items()):
            if pol.origin_ref.lane == "review" and pid in promoted:
                # This observation already wrote a shadow case. The new policy
                # could not have produced a live read until the next freeze.
                continue
            if not self.permitted(pol) or not self._review_keys_available(pol):
                pol.status = "dormant" if pol.status == "consolidated" else "archived"
                if pol.status == "archived":
                    self.graph.memory.remove_policy_cases(pid)
                demoted.append(pid)
                continue
            pol.live_steps += 1
            _, wcost = self.graph.memory.maybe_write(
                pol, frozen.node_values, actual_y=y, base_pred=rpred, step=step
            )
            mem_cost += wcost

            if pol.status == "provisional" and pol.live_hits >= 6:
                mean_g, lcb_g, wr = _lcb_and_winrate(pol.live_gains, z=0.8)
                if lcb_g > 0.0 and wr >= 0.65 and pol.net_roi > 0.0:
                    pol.status = "consolidated"

            # Demote/evaporate if live hits are persistently harmful or unpaid past 2x grace
            if pol.live_hits >= 6:
                mean_g, _, wr = _lcb_and_winrate(pol.live_gains[-12:], z=0.8)
                # A frequent small win can hide infrequent, expensive mistakes.
                # A negative upper bound rules out net utility even at a high win rate.
                _, harm_lcb, _ = _lcb_and_winrate([-g for g in pol.live_gains], z=self.config.lcb_z)
                if (mean_g <= -1e-5 and wr < 0.35) or (mean_g < 0.0 and harm_lcb > 0.0):
                    if pol.status == "consolidated":
                        pol.status = "dormant"
                    else:
                        pol.status = "archived"
                        self.graph.memory.remove_policy_cases(pid)
                    demoted.append(pid)
            elif pol.live_steps >= self.graph.memory.grace_steps * 2 and pol.net_roi < -0.08:
                pol.status = "archived"
                self.graph.memory.remove_policy_cases(pid)
                demoted.append(pid)

        return mem_cost

    def _apply_workspace_updates(
        self,
        frozen: FrozenStep,
        settled_targets: Mapping[str, float],
        step: int,
    ) -> float:
        cost = 0.0
        for nd in self.graph.active_nodes().values():
            if not nd.workspace_updates:
                continue
            env = dict(frozen.node_values)
            for port, value in settled_targets.items():
                env[f"feedback.{port}"] = float(value)
            if nd.target_port in settled_targets:
                env["feedback.actual"] = float(settled_targets[nd.target_port])
            for slot_name, expr in nd.workspace_updates:
                if slot_name not in self.graph.workspace.slots:
                    continue
                val = expr.eval_dict(env, atomic_ops=_ATOMS, lifted_ops=None)
                if val is None or not isfinite(float(val)) or abs(float(val)) > 1e12:
                    continue
                write_cost = max(1, expr.size()) * self.config.tape_step_cost
                before = self.graph.workspace.slots[slot_name].value
                self.graph.workspace.write(
                    slot_name, float(val), origin_ref=nd.origin_ref, step=step
                )
                cost += write_cost
                self.ledger.record(
                    step, "kernel", "workspace_write",
                    parents=(nd.origin_ref,), target=slot_name,
                    cost=write_cost,
                    details={"port": nd.target_port, "from": round(before, 6),
                             "to": round(float(val), 6)},
                )
        return cost

    def settle(
        self,
        frozen: FrozenStep,
        targets: Mapping[str, float],
        *,
        external_ref_costs: Optional[Mapping[str, float]] = None,
        external_ref_errs: Optional[Mapping[str, float]] = None,
        allow_internal_edits: bool = True,
    ) -> Dict[str, Any]:
        """Settle all observed target ports under F1-F5, LCB capability gates, and memory royalty."""
        if self._pending is None or self._pending is not frozen:
            raise RuntimeError("F1 violation: settle() must match the active FrozenStep")
        context = self._event_context
        self._event_context = {}
        self._pending = None

        step = frozen.step
        self.step_clock += 1

        promoted: List[str] = []
        consolidated: List[str] = []
        rejected: List[str] = []
        demoted: List[str] = []
        woken: List[str] = []
        edit_outcomes: List[Tuple[str, str, float]] = []
        edit_outcome_records: List[Tuple[str, str, str, float]] = []
        validation_gains: Dict[str, float] = {}
        validation_effects: Dict[str, float] = {}
        packed: List[str] = []
        formal_errs: Dict[str, float] = {}
        residuals: Dict[str, float] = {}
        settled_targets: Dict[str, float] = {}
        fb_cost_total = 0.0

        for port, raw_y in targets.items():
            if port not in frozen.formal_preds or port not in self.graph.target_names:
                continue
            y = float(raw_y)
            if not isfinite(y):
                continue
            settled_targets[port] = y

        # Attribute the frozen decision before any port can change the graph.
        rules = resolve_runs(frozen, settled_targets, self._selection_loss,
                             compare_abstention=self.contribution is not None)
        edges = {}
        if frozen.credit_runs:
            from .origin_credit import _version
            current = {r.node: r for r in frozen.credit_runs if r.node in self.graph.nodes
                       and r.version == tuple(_version(self.graph.nodes[r.node]))}
            edges = {nid: tuple(d for d in r.deps if d in current) for nid, r in current.items()}
        direct = {}
        if self.contribution is not None:
            rows = self.contribution.settle(self, frozen, settled_targets)
            direct = {r.node: r for r in rows if r.role == "direct"}
        retention = self.retention
        if any((self.origin_credit, retention, self.paired_readout, self.fair_review, self.capacity_review)):
            for port, y in settled_targets.items():
                if self.capacity_review is not None:
                    self.capacity_review.on_fact(self, frozen, port, y)
                if self.fair_review is not None:
                    self.fair_review.on_fact(self, frozen, port, y)
                if self.paired_readout is not None:
                    self.paired_readout.on_fact(self, frozen, port, y)
                if self.origin_credit is not None:
                    self.origin_credit.on_fact(self.graph, frozen, port, y, self,
                                               contributions=self.contribution.last if self.contribution else None)
                if retention is not None:
                    retention.on_fact(frozen, port, y)

        for port, y in settled_targets.items():
            fpred = frozen.formal_preds[port]
            rpred = frozen.rule_preds[port]
            bpred = frozen.baseline_preds[port]
            ferr = self._selection_loss(port, y, fpred)
            berr = self._selection_loss(port, y, bpred)
            base_losses = self.graph.port_base_losses.setdefault(port, [])
            base_losses.append(berr)
            del base_losses[:-64]
            formal_errs[port] = ferr
            residuals[port] = y - fpred

            ref_err = float(external_ref_errs[port]) if (external_ref_errs and port in external_ref_errs) else self._selection_loss(port, y, rpred)
            ref_cost = float(external_ref_costs[port]) if (external_ref_costs and port in external_ref_costs) else frozen.chosen_costs[port]
            ref_util = -ref_err - self.config.cost_weight * ref_cost

            # Trigger dormant-wakeup grace window immediately on sudden regime-shift spike
            if self.graph.dormant_nodes(port) and ferr > max(0.15, 1.8 * self.graph.port_err_ema[port]):
                if self.dormant_wait_steps[port] == 0:
                    self.dormant_wait_steps[port] = 5

            # 1. Update ALL active Tape nodes on this port
            chosen_nid = frozen.chosen_nodes[port]
            upstream_refs = self._active_upstream_refs()
            base_err_ema = self.graph.port_base_err_ema[port]

            for nid, pred_v in frozen.active_preds[port].items():
                nd = self.graph.nodes[nid]
                err_v = self._selection_loss(port, y, pred_v)
                self._record_selection_loss(nd, y, pred_v, bpred)
                c_v = frozen.active_costs[port][nid]
                nd.recent_errs.append(err_v)
                if len(nd.recent_errs) > 16:
                    del nd.recent_errs[: len(nd.recent_errs) - 16]

                if nd.live_uses == 0:
                    nd.recent_err_ema = err_v
                    nd.recent_util_ema = -err_v - self.config.cost_weight * c_v
                else:
                    d = self.config.ema_decay
                    nd.recent_err_ema = d * nd.recent_err_ema + (1.0 - d) * err_v
                    nd.recent_util_ema = d * nd.recent_util_ema + (1.0 - d) * (-err_v - self.config.cost_weight * c_v)

                step_gain = (berr - err_v) - self.config.cost_weight * c_v
                hit = frozen.chosen_memory_hits[port]
                used_rule = hit is None or hit.payload_kind == "residual"
                if used_rule and nid == chosen_nid and (self.contribution is None or nid in direct):
                    if self.contribution is not None:
                        step_gain = direct[nid].gain - self.config.cost_weight * c_v
                    nd.live_uses += 1
                    nd.live_cost_sum += c_v
                    nd.live_gain_sum += step_gain
                    nd.live_window_gains.append(step_gain)
                    if len(nd.live_window_gains) > 24:
                        del nd.live_window_gains[: len(nd.live_window_gains) - 24]
                    if self.contribution is None and step_gain > 0.0:
                        self._propagate_royalty(nd, step_gain, edges)

                    # Check Provisional -> Consolidated capability upgrade!
                    if nd.status == "provisional" and nd.live_uses >= self.config.consolidate_min_uses:
                        w_mean, w_lcb, w_wr = _lcb_and_winrate(nd.live_window_gains, z=0.8)
                        if (w_lcb > 0.0 and w_wr >= self.config.consolidate_min_win_rate) or nd.royalty_gain >= 0.5:
                            nd.status = "consolidated"
                            nd.consolidated_windows += 1
                            consolidated.append(nid)
                            # A losing final observation cannot endorse a new branch.
                            for dep_id in edges.get(nid, ()) if step_gain > 0. else ():
                                dep_nd = self.graph.nodes.get(dep_id)
                                if dep_nd is not None and dep_nd.status == "provisional":
                                    dep_nd.status = "consolidated"
                                    consolidated.append(dep_id)
                            self.ledger.record(
                                step,
                                "kernel",
                                "consolidate",
                                parents=(nd.origin_ref,),
                                target=nid,
                                status="consolidated",
                                details={"port": port, "win_rate": round(w_wr, 3), "expr": nd.display()},
                            )

                if nd.stateful:
                    fb_run = self.graph.step_node_feedback(nd, frozen.node_values, y, trace=False)
                    fb_cost_total += fb_run.cost * self.config.tape_step_cost

                # Robust degradation detection (immune to 1-step jumps, fast on real regime shifts!)
                if nid not in upstream_refs and nd.live_uses >= self.config.demote_min_uses:
                    step_bad = err_v > max(base_err_ema, 0.05) * 1.05 and nd.robust_err > max(base_err_ema, 0.05) * 1.06
                    nd.bad_streak = (nd.bad_streak + 1) if step_bad else 0
                    # Trigger dormant-wakeup grace window if dormant nodes exist and active rule is failing
                    if step_bad and self.graph.dormant_nodes(port) and self.dormant_wait_steps[port] == 0:
                        self.dormant_wait_steps[port] = 5
                    win_fail = False
                    if len(nd.live_window_gains) >= 10:
                        _, _, w_wr = _lcb_and_winrate(nd.live_window_gains[-10:], z=0.5)
                        win_fail = w_wr < 0.38 and float(np.mean(nd.live_window_gains[-10:])) < -0.01
                    net_negative = nd.live_gain_sum < -0.4 * max(base_err_ema, 0.25) * nd.live_uses * 0.15
                    sleep = nd.bad_streak >= 4 or win_fail or net_negative
                    review = frozen.review
                    if (review is not None and review.entity == nid and review.operation == "retain"
                            and review.vote is not None and nd.status == "consolidated"):
                        # A validated internal program may replace the bootstrap test.
                        # Do not remove a rule that still wins on paired observations.
                        sleep = not review.vote and sum(a - b for a, b in nd.selection_losses) > 0.
                    if (sleep and self.config.enable_local_evidence
                            and retained_advantage(self.graph, nd, self.config, local_only=True) > 0.):
                        self.contribution.stats["local_retentions"] += 1
                        sleep = False
                    if sleep:
                        self._demote_or_hibernate(nd)
                        demoted.append(nid)
                        if self.graph.dormant_nodes(port):
                            self.dormant_wait_steps[port] = max(self.dormant_wait_steps[port], 5)
                        self.graph.invalidate_topo()

            # Only a real label on this port counts as a missed chance.
            # Expiration releases capacity, without fabricating a prediction loss.
            for nid in frozen.unavailable_shadows:
                nd = self.graph.nodes.get(nid)
                if nd is None or nd.target_port != port or nd.status != "shadow":
                    continue
                nd.faults += 1
                nd.bad_streak += 1
                if nd.bad_streak >= self.config.min_shadow_trials:
                    rejected.append(nid)
                    self.graph.nodes.pop(nid)
                    self.graph.invalidate_topo()
                    self.ledger.record(step, "kernel", "shadow_unavailable", target=nid,
                                       parents=(nd.origin_ref,), details={"missed": nd.bad_streak})

            # 2. Update ALL shadow Tape nodes (F4 statistical LCB + win-rate gate!)
            for nid, spred in frozen.shadow_preds[port].items():
                nd = self.graph.nodes.get(nid)
                if nd is None or nd.status != "shadow":
                    continue
                nd.bad_streak = 0
                serr = self._selection_loss(port, y, spred)
                self._record_selection_loss(nd, y, spred, bpred)
                nd.recent_errs.append(serr)
                del nd.recent_errs[:-16]
                scost = frozen.shadow_costs[port][nid]
                sutil = -serr - self.config.cost_weight * scost
                util_gain = sutil - ref_util

                nd.shadow_trials += 1
                nd.shadow_err_sum += serr
                nd.shadow_ref_err_sum += ref_err
                nd.shadow_cost_sum += scost
                nd.shadow_util_gain_sum += util_gain
                nd.shadow_gains.append(util_gain)

                if nd.stateful:
                    fb_run = self.graph.step_node_feedback(nd, frozen.node_values, y, trace=False)
                    fb_cost_total += fb_run.cost * self.config.tape_step_cost

                if nd.shadow_trials >= self.config.min_shadow_trials:
                    z = self.config.lcb_z + (0.25 if nd.edit_kind == "branch" else 0.0)
                    mean_ug, lcb_ug, win_rate = _lcb_and_winrate(nd.shadow_gains, z=z)
                    mean_serr = nd.mean_shadow_err
                    mean_rerr = nd.shadow_ref_err_sum / nd.shadow_trials
                    if self.config.enable_resource_feedback:
                        # Compare research methods independently of target units.
                        # Raw utility remains available to the cost-aware gate.
                        scale = mean_rerr + mean_serr
                        validation_effects[nid] = (mean_rerr - mean_serr) / scale if scale else 0.
                    scale_floor = max(
                        self.config.min_shadow_util_gain,
                        0.03 * self.graph.port_abs_target_ema[port],
                    )
                    rel_ok = mean_serr <= mean_rerr * (1.0 - self.config.min_shadow_rel_err_drop)
                    gain_arr = np.asarray(nd.shadow_gains, dtype=np.float64)
                    tie_tol = 0.01
                    active_mask = np.abs(gain_arr) > tie_tol
                    n_active = int(np.sum(active_mask))
                    active_win_rate = float(np.mean(gain_arr[active_mask] > 0.0)) if n_active > 0 else 0.0
                    harm_rate = float(np.mean(gain_arr < -tie_tol))
                    local_specialist_ok = (
                        lcb_ug > 0.0
                        and n_active >= 3
                        and active_win_rate >= 0.75
                        and harm_rate <= 0.15
                    )
                    lcb_ok = (
                        (lcb_ug > 0.0 and win_rate >= self.config.min_shadow_win_rate)
                        or local_specialist_ok
                    )
                    # Also allow promotion when F2 cost savings strictly dominate at equal accuracy!
                    cost_saved = ref_cost - (nd.shadow_cost_sum / nd.shadow_trials)
                    accuracy_close = mean_serr <= mean_rerr + 0.05
                    # Only the live editor can request an execution shortcut.
                    # A rescued program always owes a full, independent F4 test.
                    shortcut_win = (nd.origin_ref.lane != "review" and cost_saved > 0.02
                                    and (self.fair_review is None or nid not in self.fair_review.pending)
                                    and accuracy_close and mean_ug > 0.0)
                    def _all_deps_viable(deps: Sequence[str], visiting: set[str] | None = None) -> bool:
                        vis = visiting if visiting is not None else set()
                        for d in deps:
                            if d in self.graph.input_names:
                                continue
                            dep_nd = self.graph.nodes.get(d)
                            if dep_nd is None or (
                                not dep_nd.is_active
                                and dep_nd.status != "dormant"
                                and not (dep_nd.target_port is None and dep_nd.status == "shadow")
                            ):
                                return False
                            if d in vis:
                                return False
                            vis.add(d)
                            if not _all_deps_viable(dep_nd.deps, vis):
                                vis.remove(d)
                                return False
                            vis.remove(d)
                        return True

                    deps_alive = self.may_restore(nd) and _all_deps_viable(nd.deps)

                    passes = deps_alive and ((mean_ug >= scale_floor and rel_ok and lcb_ok) or shortcut_win)
                    capacity = self.capacity_review
                    if passes and capacity is not None:
                        if capacity.request(self, nd, packed):
                            continue
                        passes = capacity.admit(self, nd, demoted)
                    if passes:
                        # Wake any dormant upstream neural assemblies required by this promoted node
                        wake_stack = list(nd.deps)
                        wake_seen: set[str] = set()
                        while wake_stack:
                            did = wake_stack.pop()
                            if did in wake_seen:
                                continue
                            wake_seen.add(did)
                            d_nd = self.graph.nodes.get(did)
                            if d_nd is None:
                                continue
                            if d_nd.status == "dormant":
                                d_nd.status = "consolidated"
                                d_nd.bad_streak = 0
                                d_nd.wake_count += 1
                                woken.append(did)
                            wake_stack.extend(d_nd.deps)
                        nd.status = "provisional"
                        nd.recent_err_ema = mean_serr
                        nd.recent_util_ema = -mean_serr - self.config.cost_weight * nd.mean_f2_cost(
                            self.config.tape_step_cost
                        )
                        # A readout node's promotion validates the shared
                        # computation nodes it depends on; they have no direct
                        # output authority of their own.
                        shared_stack = list(nd.deps)
                        seen_shared: set[str] = set()
                        while shared_stack:
                            dep_id = shared_stack.pop()
                            if dep_id in seen_shared:
                                continue
                            seen_shared.add(dep_id)
                            dep_nd = self.graph.nodes.get(dep_id)
                            if dep_nd is None:
                                continue
                            if dep_nd.target_port is None and dep_nd.status == "shadow":
                                dep_nd.status = "provisional"
                                dep_nd.recent_err_ema = mean_serr
                                dep_nd.recent_util_ema = (
                                    -mean_serr - self.config.cost_weight
                                    * dep_nd.mean_f2_cost(self.config.tape_step_cost)
                                )
                                promoted.append(dep_id)
                                self.ledger.record(
                                    step, "kernel", "promote_shared_computation",
                                    parents=(dep_nd.origin_ref,), target=dep_id,
                                    status="provisional",
                                    details={"via": nid, "expr": dep_nd.display()},
                                )
                            if dep_nd.target_port is None:
                                shared_stack.extend(dep_nd.deps)
                        # A validation window can span multiple paths. Wait
                        # for an actual use before paying its dependencies.
                        self.graph.invalidate_topo()
                        promoted.append(nid)
                        validation_gains[nid] = mean_ug
                        edit_outcomes.append((nd.edit_kind, port, max(mean_ug, 0.05)))
                        edit_outcome_records.append((nid, nd.edit_kind, port, max(mean_ug, 0.05)))
                        self.ledger.record(
                            step,
                            "kernel",
                            "promote",
                            parents=(nd.origin_ref,),
                            target=nid,
                            status="provisional",
                            details={
                                "port": port,
                                "edit": nd.edit_kind,
                                "mean_util_gain": round(mean_ug, 4),
                                "lcb": round(lcb_ug, 4),
                                "win_rate": round(win_rate, 3),
                                "expr": nd.display(),
                            },
                        )
                    elif (self.fair_review is not None and deps_alive and allow_internal_edits
                          and (capacity is None or nid not in capacity.pending)
                          and nd.shadow_trials == self.config.min_shadow_trials
                          and self.fair_review.request(self, nd)):
                        # Delay the unique editor outcome until this trial is resolved.
                        continue
                    elif (deps_alive and self.is_probability_port(port)
                          and nd.shadow_trials < self.config.min_shadow_trials * 3
                          and lcb_ug <= 0. < 2. * mean_ug - lcb_ug):
                        # A rare high-loss outcome can make a small Brier window
                        # inconclusive. Keep observing within the same shadow cap.
                        continue
                    elif (
                        deps_alive
                        and nd.shadow_trials < self.config.min_shadow_trials * 2
                        and mean_ug > 0.0
                        and harm_rate <= 0.15
                        and n_active < 3
                    ):
                        # Non-regressive local specialist hasn't hit enough rare active-slice samples yet: keep observing
                        continue
                    else:
                        rejected.append(nid)
                        validation_gains[nid] = mean_ug
                        edit_outcomes.append((nd.edit_kind, port, -0.02))
                        edit_outcome_records.append((nid, nd.edit_kind, port, -0.02))
                        orphan_stack = list(nd.deps)
                        self.graph.nodes.pop(nid, None)
                        while orphan_stack:
                            dep_id = orphan_stack.pop()
                            dep_nd = self.graph.nodes.get(dep_id)
                            if dep_nd is None or dep_nd.target_port is not None or dep_nd.status != "shadow":
                                continue
                            still_used = any(
                                dep_id in other.deps
                                for other_id, other in self.graph.nodes.items()
                                if other_id != nid and other.status == "shadow"
                            )
                            if not still_used:
                                orphan_stack.extend(dep_nd.deps)
                                self.graph.nodes.pop(dep_id, None)

            # 3. Settle episodic memory credit, promotion, and writes for this port
            fb_cost_total += self._settle_memory_policies(
                frozen,
                port,
                y,
                rpred,
                bpred,
                step,
                promoted,
                rejected,
                demoted,
                edit_outcomes,
                edit_outcome_records,
            )

            self.graph.update_port_baseline(port, y, ferr, base_err=berr)

        # The research learner needs measured gains, separate from bootstrap
        # promotion bonuses or scheduler penalties. No hit means no label.
        for entity, _, _, _ in edit_outcome_records:
            pol = self.graph.memory.policies.get(entity)
            if pol is not None and pol.shadow_gains:
                validation_gains[entity] = sum(pol.shadow_gains) / len(pol.shadow_gains)

        if self.passive is not None and frozen.passive is not None:
            self.passive.settle(frozen, settled_targets, self._selection_loss)

        # 4. Apply explicit post-outcome workspace updates of active rules.
        fb_cost_total += self._apply_workspace_updates(frozen, settled_targets, step)

        # 5. Deduct F2 storage rent on all stored cases & evaporate expired unpaid cases
        rent_cost, _ = self.graph.memory.charge_rent_and_evaporate(step)
        fb_cost_total += rent_cost

        self.total_cost_spent += fb_cost_total
        if self.regulation is not None:
            work = self.regulation.observe(frozen.review, settled_targets, allow_edits=allow_internal_edits,
                                           failed=frozen.review_failed)
            if self.regulation.study is not None:
                work += self.regulation.study.observe(frozen, settled_targets, allow_edits=allow_internal_edits)
            self.total_cost_spent += work
            fb_cost_total += work
            woken.extend(self.regulation.wake(frozen.review, settled_targets, demoted))
        if self.fair_review is not None:
            self.fair_review.resolve(self, promoted, rejected, validation_gains,
                                     edit_outcomes, edit_outcome_records)
        exchanged = (self.capacity_review.finish(self, promoted, rejected)
                     if self.capacity_review is not None else ())
        removed_cap = self._enforce_homeostasis()
        demoted.extend(removed_cap)

        # Record causally settled frame in the unified graph history
        responses = {}
        if frozen.passive is not None:
            for trial in frozen.passive.trials:
                if trial.port in settled_targets and trial.expr.kind == "call" and trial.origin != "memory":
                    responses.setdefault(trial.port, []).append(trial.expr)
        self.graph.record_history(
            step, dict(frozen.node_values), settled_targets, residuals,
            rules=rules,
            responses={name: tuple(exprs) for name, exprs in responses.items()}, **context,
        )

        # 5. Low-cost dormant capability wakeup when any settled port lacks an active node or has high error
        for port in settled_targets:
            if self.dormant_wait_steps[port] > 0:
                self.dormant_wait_steps[port] -= 1
            # Pre-exchange errors cannot justify immediately undoing the
            # exchange. Reconsider on the next observed outcome on this port.
            if port in exchanged:
                continue
            if self.graph.dormant_nodes(port):
                review = frozen.review
                if (review is not None and review.operation == "recall"
                        and review.port == port and review.vote is not None):
                    continue
                needs_help = (not self.graph.active_nodes(port)) or (
                    self.graph.port_err_ema[port] > max(self.graph.port_base_err_ema[port] * 0.45, 0.15)
                )
                if needs_help:
                    just_woken = self.try_wake_dormant(port)
                    woken.extend(just_woken)
                    if just_woken:
                        self.dormant_wait_steps[port] = 0

        if woken:
            demoted.extend(self._enforce_homeostasis())
            woken = [nid for nid in woken if self.graph.nodes[nid].is_active]

        # A reviewed proposal has no live editor pull to settle. Its fresh
        # validation still counts for graph promotion and the retention trace.
        review_records = []
        if retention is not None:
            finished = retention.outcomes(promoted, rejected, validation_gains)
            if finished:
                review_records = [r for r in edit_outcome_records if r[0] in finished]
                edit_outcome_records = [r for r in edit_outcome_records if r[0] not in finished]
                edit_outcomes = [r[1:] for r in edit_outcome_records]
        if self.config.enable_resource_feedback:
            # Do not treat acceptance as a reward. A missing fact has no
            # training target. Memory policies retain their own contract.
            edit_outcome_records = [(nid, kind, port, validation_effects.get(nid, old))
                                    for nid, kind, port, old in edit_outcome_records
                                    if nid in validation_effects or kind == "cultivate_memory"]
            edit_outcomes = [r[1:] for r in edit_outcome_records]
        if self.origin_credit is not None:
            self.origin_credit.prune(self.graph, deferred=self._deferred.values())
        if self.paired_readout is not None:
            self.paired_readout.prune(self.graph)
        if self.research is not None:
            self.research.observe(self.graph, rules, step)

        return {
            "step": step,
            **({"packed": packed} if self.capacity_review is not None else {}),
            **({"review_outcomes": review_records} if retention is not None else {}),
            "formal_errs": formal_errs,
            "residuals": residuals,
            "chosen_nodes": dict(frozen.chosen_nodes),
            "promoted": promoted,
            "consolidated": consolidated,
            "woken": woken,
            "rejected": rejected,
            "demoted": demoted,
            "edit_outcomes": edit_outcomes,
            "edit_outcome_records": edit_outcome_records,
            "validation_gains": validation_gains,
            "eval_cost": frozen.eval_cost_spent + fb_cost_total,
            "total_cost": self.total_cost_spent,
        }

    def defer(self, frozen: FrozenStep, *, port: Optional[str] = None) -> int:
        """Keep a single stateless forecast until its delayed label arrives.

        Execution cost was paid by freeze. Only settlement advances the learning
        clock. No unlabeled replay frame or second forward pass is needed.
        """
        if self._pending is None or frozen is not self._pending:
            raise RuntimeError("F1 violation: defer() must match the active FrozenStep")
        if port is None and len(self.graph.target_names) == 1:
            port = self.graph.target_names[0]
        if port not in self.graph.target_names or self.graph.memory.max_slots or self.graph.memory.policies:
            raise ValueError("Deferred forecasts require one stateless port without episodic memory")
        if self._event_context:
            raise ValueError("Cannot defer an event with a live internal decision")

        def capture(preds, costs):
            rows = []
            for nid, pred in preds[port].items():
                nd = self.graph.nodes[nid]
                if nd.stateful:
                    raise ValueError("Stateful forecasts must settle in sequence")
                rows.append((nid, nd.created_step, pred, costs[port][nid]))
            return tuple(rows)

        if frozen.study_forecasts:
            self.regulation.study.check_defer(frozen.study_forecasts, port)
        active = capture(frozen.active_preds, frozen.active_costs)
        shadows = capture(frozen.shadow_preds, frozen.shadow_costs)
        # Suspend the paired calculation too. Do not re-evaluate it under
        # whatever rules happen to exist when the delayed fact arrives.
        review = frozen.review
        paired = None
        if review is not None:
            inner = self.regulation.model.kernel
            if review.port == port:
                paired = (inner.defer(review.forecast, port="reuse"), review.entity,
                          review.operation, review.value, review.reference, review.cost, review.vote)
            else:
                inner.cancel_pending()
        from .origin_credit import _version

        versions = tuple((nid, *_version(self.graph.nodes[nid])) for nid in dict.fromkeys(
            (*frozen.active_preds[port], *frozen.shadow_preds[port], *frozen.unavailable_shadows))
            if nid in self.graph.nodes)
        key = self._next_deferred_id
        self._deferred[key] = _DeferredPrediction(
            port=port, versions=versions,
            node_values=tuple(frozen.node_values.items()),
            pred=frozen.formal_preds[port], baseline=frozen.baseline_preds[port],
            chosen=frozen.chosen_nodes[port], cost=frozen.chosen_costs[port],
            active=active, shadows=shadows, paired=paired,
            review_failed=frozen.review_failed, unavailable_shadows=frozen.unavailable_shadows,
            eval_cost=frozen.eval_cost_spent,
            study_forecasts=tuple(row for row in frozen.study_forecasts if row[1] == port),
            readout_changes=tuple(row for row in frozen.readout_changes if row[0] == port),
            # A chosen computation can consume active nodes of other ports.
            # Keep their paths without manufacturing outcomes for those ports.
            rule_runs=tuple(r for r in frozen.rule_runs if r.port == port
                            or (self.contribution is not None and not r.shadow)),
            credit_runs=frozen.credit_runs,
            alternatives=tuple(r for r in frozen.alternatives if r[0] == port),
            local_changes=tuple(r for r in frozen.local_changes if r[0] == port),
            passive=frozen.passive,
        )
        self._next_deferred_id += 1
        self._pending = None
        return key

    def discard_deferred(self, key: int) -> None:
        """Release a forecast whose outcome will not be observed."""
        saved = self._deferred.pop(key)
        if saved.paired is not None:
            self.regulation.model.kernel.discard_deferred(saved.paired[0])

    def resume_delayed(self, key: int) -> FrozenStep:
        """Consume one original F1 receipt. Newly proposed rules get no past trials."""
        self.ensure_ready()
        if key not in self._deferred:
            raise RuntimeError("Missing or already consumed deferred forecast")
        saved = self._deferred.pop(key)
        port = saved.port if saved.port is not None else self.graph.target_names[0]

        def field(value):
            return MappingProxyType({port: value})

        from .origin_credit import _version

        versions = {nid: version for nid, *version in saved.versions}

        def current(nid):
            node = self.graph.nodes.get(nid)
            # Old checkpoints recorded only the creation step.
            return node is not None and (not versions or versions.get(nid) == _version(node))

        def retained(rows, *, shadow):
            preds, costs = {}, {}
            for nid, created_step, pred, cost in rows:
                nd = self.graph.nodes.get(nid)
                if not current(nid) or nd.created_step != created_step:
                    continue
                if shadow and self.fair_review is not None and not self.fair_review.accepts_token(nid, key):
                    continue  # the forecast predates the new validation window
                if shadow and self.capacity_review is not None and not self.capacity_review.accepts_token(nid, key):
                    continue
                eligible = nd.status == "shadow" if shadow else nd.is_active
                if eligible:
                    preds[nid], costs[nid] = pred, cost
            return field(MappingProxyType(preds)), field(MappingProxyType(costs))

        active, active_costs = retained(saved.active, shadow=False)
        shadows, shadow_costs = retained(saved.shadows, shadow=True)
        review = None
        if saved.paired is not None:
            token, entity, operation, prediction, ref, cost, vote = saved.paired
            original = self.regulation.model.kernel.resume_delayed(token)
            review = Review(port, entity, operation, prediction, ref, cost, original, vote)
        self._pending = FrozenStep(
            step=self.step_clock, fact_ref=FactRef(self.ledger.stream, self.step_clock),
            node_values=MappingProxyType(dict(saved.node_values)),
            formal_preds=field(saved.pred), rule_preds=field(saved.pred),
            baseline_preds=field(saved.baseline), chosen_nodes=field(saved.chosen),
            chosen_costs=field(saved.cost), chosen_memory_hits=field(None),
            shadow_memory_hits=field(()), shadow_preds=shadows, shadow_costs=shadow_costs,
            active_preds=active, active_costs=active_costs, eval_cost_spent=saved.eval_cost,
            passive=saved.passive, review=review, review_failed=saved.review_failed,
            unavailable_shadows=tuple(n for n in saved.unavailable_shadows
                                      if current(n) and (self.fair_review is None or self.fair_review.accepts_token(n, key))
                                      and (self.capacity_review is None or self.capacity_review.accepts_token(n, key))),
            study_forecasts=saved.study_forecasts,
            readout_changes=saved.readout_changes,
            # Keep the original historical forecast even if this version lost
            # authority. The live prediction maps above still filter its credit.
            rule_runs=saved.rule_runs,
            credit_runs=saved.credit_runs,
            alternatives=saved.alternatives, local_changes=saved.local_changes,
        )
        return self._pending


@dataclass(frozen=True)
class _DeferredPrediction:
    node_values: Tuple[Tuple[str, float], ...]
    pred: float
    baseline: float
    chosen: Optional[str]
    cost: float
    active: Tuple[Tuple[str, int, float, float], ...]
    shadows: Tuple[Tuple[str, int, float, float], ...]
    eval_cost: float
    versions: Tuple[Tuple, ...] = ()
    passive: Optional[PassiveTrace] = None
    port: Optional[str] = None
    paired: Optional[Tuple[int, str, str, float, float, float, Optional[bool]]] = None
    study_forecasts: Tuple[Tuple, ...] = ()
    review_failed: bool = False
    unavailable_shadows: Tuple[str, ...] = ()
    readout_changes: Tuple[Tuple[str, str, str], ...] = ()
    rule_runs: Tuple[RuleRun, ...] = ()
    credit_runs: Tuple[RuleRun, ...] = ()
    alternatives: Tuple[Tuple[str, str, Optional[str], float], ...] = ()
    local_changes: Tuple[Tuple[str, Optional[str], str], ...] = ()
