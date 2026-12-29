"""v4.0 Unified Self-Growing Agent (Streaming Multi-Port Prediction + Closed-Loop Control).

ONE single ``UnifiedGraph`` + ONE ``UnifiedKernel`` (F1-F5) + ONE ``EditScheduler``
serve BOTH:
  1. Single-port or multi-port streaming prediction (``predict`` / ``settle``):
     e.g., 1 target ``("y",)`` or multiple coupled targets ``("dx0", "dx1", "pain")``
     that natively share active grown nodes inside the same DAG.
  2. Closed-loop control (``UnifiedControlAgent``):
      - State deltas ``dx0..dx_{D-1}``, ``pain``, ``dopamine`` and direct reflex ``a_reflex``
       ALL live as ports inside ONE ``UnifiedGraph``!
     - Multi-step lookahead rollout (System-2) runs directly over the graph's own
       active ``dx_j`` and ``pain`` Tape nodes and pays real F2 compute cost.
     - Direct reflex Tape nodes on ``a_reflex`` (System-1) are distilled via the
       exact same ``shortcut`` atomic edit and compete against System-2 rollout
        under a shared utility law combining environmental feedback and F2 cost.
     - A bounded bootstrap planner remains available during cold start.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import isfinite
import os
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..operators import default_atomic_seed
from .activity import ActivityConfig, ActivityField
from .contract import OutcomeContract
from .edits import AtomicGraphEditor, EditScheduler
from .graph import UnifiedGraph
from .kernel import FrozenStep, UnifiedKernel, UnifiedKernelConfig
from .regulation import InternalPolicy
from .learning_core import LearningCore, compute_edit_context
from .memory import EpisodicMemoryBank
from .metacontrol import MetaControlAgent, SelfPlasticityConfig, SelfPlasticityController
from .passive import PassiveConfig, PassiveField
from .rule_experience import RuleRun


_ATOMICS = default_atomic_seed()


class UnifiedSelfGrowingAgent:
    """Single-graph self-growing streaming predictor over 1 or more target ports."""

    def __init__(
        self,
        input_names: Sequence[str],
        target_names: Sequence[str] = ("y",),
        *,
        kernel_config: UnifiedKernelConfig | None = None,
        outcome_contract: OutcomeContract | None = None,
        activity_config: ActivityConfig | None = None,
        passive_config: PassiveConfig | None = None,
        sparse_inputs: bool = False,
        max_history: int = 128,
        min_history: int = 20,
        memory_max_slots: int = 48,
        seed: int = 0,
        stream: str = "v4_unified",
        enable_self_meta: bool = False,
        enable_regulation: Optional[bool] = None,
        enable_paired_study: bool = True,
        enable_candidate_review: bool = False,
        enable_origin_credit: bool = False,
        plasticity_config: SelfPlasticityConfig | None = None,
        shortcut_ports: Sequence[str] = (),
        shared_meta: Optional[MetaControlAgent] = None,
        learning_core: Optional[LearningCore] = None,
    ) -> None:
        self.graph = UnifiedGraph(
            input_names,
            target_names,
            max_history=max_history,
            memory=EpisodicMemoryBank(max_slots=memory_max_slots),
        )
        # Only internal feature vectors may explicitly treat absent features as
        # zero. Public prediction inputs must name every declared input and be
        # finite; silently padding them corrupts rules, memory keys and
        # passive change detection.
        self.sparse_inputs = bool(sparse_inputs)
        eff_activity_cfg = activity_config
        if enable_candidate_review and (enable_regulation is False or not enable_paired_study):
            raise ValueError("Candidate review requires regulation and paired study")
        if (enable_self_meta or enable_candidate_review) and eff_activity_cfg is None:
            eff_activity_cfg = ActivityConfig(independent_growth=False, adaptive_history=True)
        self.kernel = UnifiedKernel(
            self.graph, kernel_config, stream=stream,
            use_shadow_evidence=eff_activity_cfg is not None,
            outcome_contract=outcome_contract,
        )
        if enable_origin_credit:
            from .origin_credit import OriginCredit
            self.kernel.origin_credit = OriginCredit()
        self.scheduler = EditScheduler(seed=seed)
        self.long_credit = None
        if self.kernel.config.enable_long_credit:
            from .long_credit import LongCreditBook
            self.long_credit = LongCreditBook()
        if self.kernel.config.enable_resource_feedback:
            from .resource_policy import ResourcePolicy
            self.scheduler.resources = ResourcePolicy(self.graph.max_history)
        self.activity = ActivityField(eff_activity_cfg, seed) if eff_activity_cfg is not None else None
        self.editor = AtomicGraphEditor(
            self.graph,
            self.kernel,
            self.scheduler,
            min_history=min_history,
            activity=self.activity,
        )
        self.shortcut_ports: set[str] = set(shortcut_ports)
        self.edit_history: List[Tuple[int, str, str]] = []
        self.learning_core: Optional[LearningCore] = learning_core
        eff_shared_meta = shared_meta if shared_meta is not None else (learning_core.meta if learning_core is not None else None)
        if learning_core is not None:
            self.scheduler.meta_strategy = learning_core.strategy
            self.editor.motif_bank = learning_core.motifs
        self.plasticity_ctrl: Optional[SelfPlasticityController] = (
            SelfPlasticityController(
                self,
                plasticity_config if plasticity_config is not None else SelfPlasticityConfig(seed=seed),
                shared_meta=eff_shared_meta,
            )
            if enable_self_meta
            else None
        )
        self.enable_passive(passive_config)
        if enable_regulation is None:
            enable_regulation = enable_self_meta or enable_candidate_review
        if enable_regulation:
            self.kernel.regulation = InternalPolicy(
                self, seed, enable_paired_study=enable_paired_study,
                enable_candidate_review=enable_candidate_review,
            )
        # A caller-owned, potentially shared meta learner keeps its own configuration.
        if passive_config is not None and self.plasticity_ctrl is not None and eff_shared_meta is None:
            self.plasticity_ctrl.meta.meta_agent.enable_passive(passive_config)

    @property
    def passive(self) -> Optional[PassiveField]:
        return self.kernel.passive

    def declare_workspace(self, name: str, initial: float = 0.0):
        """Declare an explicit shared workspace slot before the first settled frame."""
        return self.graph.declare_workspace(name, initial)

    def enable_passive(self, config: Optional[PassiveConfig]) -> None:
        """Attach a private response field to this stream, or disable it between runs."""
        self.kernel.ensure_ready()
        if self.passive is not None and self.kernel._deferred:
            raise RuntimeError("Cannot replace a response field with outstanding forecasts")
        self.kernel.passive = PassiveField(config, self.editor) if config is not None else None

    def _obs_to_map(self, obs: Mapping[str, float] | Sequence[float] | np.ndarray) -> Dict[str, float]:
        names = self.graph.input_names
        if isinstance(obs, Mapping):
            missing = [nm for nm in names if nm not in obs]
            if missing and not self.sparse_inputs:
                raise ValueError(f"missing inputs: {', '.join(missing)}")
            mapping = {nm: float(obs.get(nm, 0.0)) if self.sparse_inputs else float(obs[nm])
                       for nm in names}
        else:
            arr = np.asarray(obs, dtype=np.float64).ravel()
            if self.sparse_inputs:
                if arr.size > len(names):
                    raise ValueError(
                        f"expected at most {len(names)} inputs, got {arr.size}"
                    )
                mapping = {nm: float(arr[i]) if i < arr.size else 0.0
                           for i, nm in enumerate(names)}
            else:
                if arr.size != len(names):
                    raise ValueError(
                        f"expected {len(names)} inputs for {list(names)}, got {arr.size}"
                    )
                mapping = {nm: float(arr[i]) for i, nm in enumerate(names)}
        bad = [nm for nm, value in mapping.items() if not isfinite(value)]
        if bad:
            raise ValueError(f"non-finite inputs: {', '.join(bad)}")
        return mapping

    def predict(self, obs: Mapping[str, float] | Sequence[float] | np.ndarray) -> FrozenStep:
        """F1: Freeze predictions for ALL ports in the unified graph before outcome arrives."""
        return self.kernel.freeze(self._obs_to_map(obs))

    def preview(self, obs: Mapping[str, float] | Sequence[float] | np.ndarray) -> FrozenStep:
        """Read independent predictions without opening a pending step or advancing time."""
        return self.kernel.freeze(self._obs_to_map(obs), read_only=True)

    def advance(self, frozen: FrozenStep, targets: Mapping[str, float] | float) -> Dict[str, Any]:
        """Advance a sequence using revealed observations, keeping learned knowledge frozen."""
        tmap = dict(targets) if isinstance(targets, Mapping) else {self.graph.target_names[0]: float(targets)}
        return self.kernel.advance(frozen, tmap)

    def settle(
        self,
        frozen: FrozenStep,
        targets: Mapping[str, float] | float,
        *,
        allow_edits: bool = True,
        external_ref_costs: Optional[Mapping[str, float]] = None,
        external_ref_errs: Optional[Mapping[str, float]] = None,
        force_think: bool = False,
    ) -> Dict[str, Any]:
        """Settle outcomes under F1-F5, feed F4 outcomes back to ``EditScheduler``, and optionally edit."""
        if isinstance(targets, (int, float, np.floating)):
            tmap = {self.graph.target_names[0]: float(targets)}
        else:
            tmap = dict(targets)

        rep = self.kernel.settle(
            frozen,
            tmap,
            external_ref_costs=external_ref_costs,
            external_ref_errs=external_ref_errs,
            allow_internal_edits=allow_edits,
        )

        if self.scheduler.resources is not None:
            for nid in rep.get("packed", ()):
                self.scheduler.resources.repack(self.graph.nodes[nid])
            # Input features have no discovery version. Refresh only the
            # graph identities, leaving input evidence from validation intact.
            inputs = {d: v for d, v in self.scheduler.node_salience.items() if d in self.graph.input_names}
            self.scheduler.node_salience = inputs | self.scheduler.resources.observe(
                self.graph, self.kernel.contribution.last)
        if self.activity is not None:
            for port in rep["residuals"]:
                self.activity.advance(port)
            for outcome in ("promoted", "rejected"):
                for nid in rep[outcome]:
                    self.activity.feedback(nid, outcome == "promoted", self.kernel)

        outcome_records = rep.get("edit_outcome_records")
        if outcome_records is None:
            outcome_records = [(None, ek, p, r) for ek, p, r in rep["edit_outcomes"]]
        if self.long_credit is not None:
            outcome_records = self.long_credit.observe(self, frozen, tmap, rep, outcome_records)

        if self.kernel.regulation is not None:
            work = self.kernel.regulation.feedback(rep, allow_edits=allow_edits)
            self.kernel.total_cost_spent += work
            rep["eval_cost"] += work
            rep["total_cost"] = self.kernel.total_cost_spent

        # The editor, strategy and study controller share one settlement.
        promoted_set = set(rep.get("promoted", ()))
        for entity_id, edit_kind, port, reward in outcome_records:
            deps: Tuple[str, ...] = ()
            if entity_id is not None and (entity_id in promoted_set or (self.long_credit is not None and reward > 0)):
                nd = self.graph.nodes.get(entity_id)
                if nd is not None and nd.expr_tree is not None and "select" not in nd.expr_tree.called_ops():
                    # Never erase feature selection just because graph credit
                    # now uses live paths. Only straight-line inputs are common
                    # to the entire validation window.
                    deps = tuple(d for d in nd.deps if d in self.graph.input_names)
            scheduler_reward = reward
            if self.long_credit is not None or (self.kernel.config.enable_resource_feedback and edit_kind != "cultivate_memory"):
                scheduler_reward *= self.scheduler.temperature
            self.scheduler.update(port, edit_kind, scheduler_reward, deps=deps)
            if self.learning_core is not None and port not in self.shortcut_ports and entity_id is not None:
                ctx = self.editor.pending_entity_contexts.pop(entity_id, None)
                receipt = self.editor.pending_strategy_receipts.pop(entity_id, None)
                if ctx is not None and receipt is not None:
                    self.learning_core.strategy.update(edit_kind, ctx, reward, receipt=receipt)
                elif ctx is not None:
                    # Direct examples supplied by a caller outside the proposal pipeline.
                    self.learning_core.strategy.update(edit_kind, ctx, reward)
        if self.learning_core is not None:
            for eid, key in list(self.editor.pending_strategy_receipts.items()):
                if self.long_credit is not None and eid in self.long_credit.pending:
                    continue
                candidate = self.graph.nodes.get(eid) or self.graph.memory.policies.get(eid)
                if candidate is None or candidate.status != "shadow":
                    self.learning_core.strategy.discard_proposal(key)
                    self.editor.pending_strategy_receipts.pop(eid)
                    self.editor.pending_entity_contexts.pop(eid, None)

        if self.learning_core is not None:
            for nid in rep.get("promoted", ()):
                mid = self.editor.pending_motifs.pop(nid, None)
                chunk_mids = self.editor.pending_chunk_motifs.pop(nid, ())
                nd = self.graph.nodes.get(nid)
                gain = nd.mean_shadow_util_gain if nd is not None else 0.05
                if mid is not None:
                    self.learning_core.motifs.record_outcome(mid, True, gain)
                for cmid in chunk_mids:
                    self.learning_core.motifs.record_outcome(
                        cmid, True, gain * self.kernel.config.royalty_share
                    )
                if (
                    nd is not None
                    and not nd.stateful
                    and nd.target_port not in self.shortcut_ports
                    and nd.target_port not in self.editor.balanced_sign_ports
                    and nd.shadow_trials > 0
                    and nd.mean_shadow_err < 0.08
                    and nd.mean_shadow_util_gain >= 0.10
                ):
                    self.learning_core.motifs.harvest_from_expr(nd.expr_tree)
            for nid in rep.get("rejected", ()):
                mid = self.editor.pending_motifs.pop(nid, None)
                chunk_mids = self.editor.pending_chunk_motifs.pop(nid, ())
                if mid is not None:
                    self.learning_core.motifs.record_outcome(mid, False, -0.02)
                for cmid in chunk_mids:
                    self.learning_core.motifs.record_outcome(
                        cmid, False, -0.02 * self.kernel.config.royalty_share
                    )
            for nid in rep.get("consolidated", ()):
                nd = self.graph.nodes.get(nid)
                if (
                    nd is not None
                    and not nd.stateful
                    and nd.target_port not in self.shortcut_ports
                    and nd.target_port not in self.editor.balanced_sign_ports
                ):
                    self.learning_core.motifs.harvest_from_expr(nd.expr_tree)

        if self.kernel.config.enable_lifted_operators:
            for nid in rep.get("promoted", ()):
                ids = self.editor.pending_lifted_ops.pop(nid, ())
                if ids:
                    nd = self.graph.nodes.get(nid)
                    gain = nd.mean_shadow_util_gain if nd is not None else 0.0
                    self.editor.lifted_bank.record_outcome(ids, True, gain)
            for nid in rep.get("rejected", ()):
                ids = self.editor.pending_lifted_ops.pop(nid, ())
                if ids:
                    self.editor.lifted_bank.record_outcome(ids, False, -0.02)
            for nid in [*rep.get("promoted", ()), *rep.get("consolidated", ())]:
                nd = self.graph.nodes.get(nid)
                if (
                    nd is not None
                    and not nd.stateful
                    and nd.expr_tree is not None
                    and nd.target_port not in self.shortcut_ports
                    and nd.target_port not in self.editor.balanced_sign_ports
                ):
                    self.editor.lifted_bank.consider(
                        nd.expr_tree, nd.origin_ref,
                        mdl_gain=float(nd.mean_shadow_util_gain),
                    )
            for stale_id in [k for k in self.editor.pending_lifted_ops if k not in self.graph.nodes]:
                self.editor.pending_lifted_ops.pop(stale_id, None)

        if self.editor.pending_entity_contexts:
            live_entities = set(self.graph.nodes.keys()) | set(self.graph.memory.policies.keys())
            if self.long_credit is not None:
                live_entities.update(self.long_credit.pending)
            for stale_id in [k for k in self.editor.pending_entity_contexts if k not in live_entities]:
                self.editor.pending_entity_contexts.pop(stale_id, None)
        if self.editor.pending_motifs:
            for stale_id in [k for k in self.editor.pending_motifs if k not in self.graph.nodes]:
                self.editor.pending_motifs.pop(stale_id, None)
        if self.editor.pending_chunk_motifs:
            for stale_id in [k for k in self.editor.pending_chunk_motifs if k not in self.graph.nodes]:
                self.editor.pending_chunk_motifs.pop(stale_id, None)

        edits_taken: Dict[str, str] = {}
        if allow_edits and self.kernel.regulation is not None and self.kernel.regulation.study is not None:
            self.kernel.regulation.study.start_step(rep["residuals"])
        woken_ports = {
            self.graph.nodes[nid].target_port
            for nid in rep.get("woken", ())
            if nid in self.graph.nodes
        }
        if allow_edits or self.plasticity_ctrl is not None:
            x_vec = (
                np.asarray([frozen.node_values.get(nm, 0.0) for nm in self.graph.input_names], dtype=np.float64)
                if self.plasticity_ctrl is not None
                else None
            )
            # Error-modulated port attention: defer expensive cold-start mutations on a port that
            # just woke a dormant node or is within its 5-step dormant wakeup collection window!
            # Missing or invalid labels are not additional evidence for another search.
            for port in rep["residuals"]:
                u_plast: Optional[float] = None
                mon = None
                ctrl_active = self.plasticity_ctrl is not None and port in self.plasticity_ctrl.monitors
                if ctrl_active:
                    mon = self.plasticity_ctrl.monitors[port]
                    u_plast = self.plasticity_ctrl.begin_step(port, x_vec, frozen, rep)
                # The observation clock advances even when the edit budget is zero.
                waiting = self.kernel.dormant_wait_steps.get(port, 0) > 0 and self.graph.dormant_nodes(port)
                if not allow_edits or port in woken_ports or waiting:
                    if allow_edits:
                        edits_taken[port] = "woken" if port in woken_ports else "wait_dormant"
                    if ctrl_active:
                        self.plasticity_ctrl.finish_step(port, x_vec, allow_meta_edits=allow_edits)
                    continue
                edit_ctx = (
                    compute_edit_context(self.graph, port, mon)
                    if self.learning_core is not None and port not in self.shortcut_ports
                    else None
                )
                act, proposed = self.editor.maybe_edit_port(
                    port,
                    is_shortcut_port=(port in self.shortcut_ports),
                    force_think=force_think,
                    plasticity=u_plast,
                    edit_context=edit_ctx,
                )
                if proposed is not None:
                    eid = proposed.node_id if hasattr(proposed, "node_id") else proposed.policy_id
                    if ctrl_active:
                        self.plasticity_ctrl.note_proposal(port, eid)
                    if edit_ctx is not None and eid in self.editor.pending_entity_contexts:
                        self.editor.pending_strategy_receipts[eid] = self.learning_core.strategy.freeze_proposal(act, edit_ctx)
                if ctrl_active:
                    self.plasticity_ctrl.finish_step(port, x_vec)
                edits_taken[port] = act
                if proposed is not None:
                    self.edit_history.append((frozen.step, port, act))
        rep["edits"] = edits_taken
        if self.activity is not None:
            rep["total_cost"] = self.kernel.total_cost_spent
        return rep

    def summary(self) -> Dict[str, Any]:
        return {
            "graph": self.graph.summary(),
            **({"activity": self.activity.summary()} if self.activity is not None else {}),
            **({"internal": dict(self.kernel.regulation.counts)} if self.kernel.regulation else {}),
            **({"retention": self.kernel.retention.summary()} if self.kernel.retention else {}),
            **({"origin_credit": self.kernel.origin_credit.summary()} if self.kernel.origin_credit else {}),
            **({"fair_review": self.kernel.fair_review.summary()} if self.kernel.fair_review else {}),
            **({"capacity_review": self.kernel.capacity_review.summary()} if self.kernel.capacity_review else {}),
            **({"long_credit": self.long_credit.summary()} if self.long_credit else {}),
            **({"paired_readout": self.kernel.paired_readout.summary()} if self.kernel.paired_readout else {}),
            **({"research": self.kernel.research.summary()} if self.kernel.research else {}),
            **({"contribution": self.kernel.contribution.summary()} if self.kernel.contribution else {}),
            **({"resources": self.scheduler.resources.summary()} if self.scheduler.resources else {}),
            **({"passive": self.passive.summary()} if self.passive is not None else {}),
            **({"self_meta": self.plasticity_ctrl.summary()} if self.plasticity_ctrl is not None else {}),
            "total_cost": round(self.kernel.total_cost_spent, 4),
            "scheduler_probs": {
                p: self.scheduler.action_probs(
                    p,
                    ("idle", "shortcut")
                    if p in self.shortcut_ports
                    else ("idle", "compose", "branch", "wire_prev", "tune", "cultivate_memory"),
                )
                for p in self.graph.target_names
            },
        }

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Persist this streaming agent cleanly as a versioned JSON checkpoint."""
        from .checkpoint import save_checkpoint

        return save_checkpoint(self, path)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "UnifiedSelfGrowingAgent":
        """Load a saved ``UnifiedSelfGrowingAgent`` checkpoint for seamless resume."""
        from .checkpoint import load_checkpoint

        loaded = load_checkpoint(path)
        if not isinstance(loaded, cls):
            raise TypeError(f"Checkpoint at {path} is {type(loaded).__name__}, expected {cls.__name__}")
        return loaded


@dataclass(frozen=True)
class UnifiedControlConfig:
    """Minimal configuration for single-graph closed-loop control (System-2 + emergent System-1)."""

    horizon: int = 3
    lag: int = 0
    max_rollout_seqs: int = 32
    memory_max_slots: int = 48
    jump_filter_z: float = 4.5
    risk_discount: float = 0.85
    cold_start_steps: int = 40
    rollout_cost_scale: float = 0.0005  # Same F2 tape_step_cost scale for multi-step rollout!
    reflex_cost_weight: float = 0.25    # Utility weight on F2 cost for action-mode competition
    explore_eps: float = 0.08
    enable_self_meta: bool = False
    seed: int = 0
    dopamine_weight: float = 1.0  # Converts positive feedback to pain units.
    enable_paired_study: bool = True
    enable_candidate_review: bool = False
    enable_origin_credit: bool = False


@dataclass(frozen=True)
class ControlForecast:
    """Read-only result of a search, recorded before the environmental step."""

    action: int
    risk_by_action: Tuple[Tuple[int, float], ...]
    cost: float
    gap: float
    used: Tuple[str, ...]
    arrival_pain: float
    leaf_value: Optional[float]
    horizon: int


class _RolloutState:
    """Private scratch space for a batch of imagined trajectories."""

    def __init__(self) -> None:
        self.images: Dict[str, List[Any]] = {}
        self.runs: Dict[str, Dict[int, Tuple[RuleRun, float]]] = {}
        self.used: set[str] = set()
        self.extra_cost = 0.0


class UnifiedControlAgent:
    """Closed-loop control running entirely inside ONE ``UnifiedGraph``.

    Ports inside the single unified graph:
      - Inputs: ``s0..s_{D-1}``, optional ``pa0..pa_{lag-1}``, ``a``
      - Targets: ``dx0..dx_{D-1}`` (next-state deltas), ``pain`` (arrival hazard),
        ``dopamine`` (current state/action reward),
        ``a_reflex`` (direct cheap System-1 policy distilled from surviving System-2 actions).

    System-1 (direct Tape reflex) vs System-2 (vectorized multi-step rollout over the graph's
    own grown ``dx_j``, ``pain`` Tape nodes, AND cultivated trap memory) compete under ONE
    unified empirical utility:

        mode_utility = -net_loss_ema - reflex_cost_weight * f2_cost_ema
    """

    def __init__(
        self,
        obs_dim: int,
        action_space: Sequence[int],
        *,
        config: UnifiedControlConfig | None = None,
        kernel_config: UnifiedKernelConfig | None = None,
        activity_config: ActivityConfig | None = None,
        passive_config: PassiveConfig | None = None,
        stream: str = "v4_control",
        shared_meta: Optional[MetaControlAgent] = None,
        learning_core: Optional[LearningCore] = None,
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.action_space: Tuple[int, ...] = tuple(int(a) for a in action_space)
        self.config = config if config is not None else UnifiedControlConfig()
        if not self.action_space or self.config.max_rollout_seqs < 1:
            raise ValueError("control requires actions and a positive rollout budget")
        if not 0.0 <= self.config.risk_discount <= 1.0:
            raise ValueError("risk_discount must be between zero and one")
        if not isfinite(self.config.dopamine_weight) or self.config.dopamine_weight < 0.0:
            raise ValueError("dopamine_weight must be finite and nonnegative")
        self.rng = np.random.default_rng(self.config.seed)
        self.lag = max(0, int(self.config.lag))

        input_names = [
            *(f"s{i}" for i in range(self.obs_dim)),
            *(f"pa{k}" for k in range(self.lag)),
            "a",
        ]
        target_names = [*(f"dx{i}" for i in range(self.obs_dim)), "pain", "a_reflex", "dopamine", "value"]
        kcfg = kernel_config if kernel_config is not None else UnifiedKernelConfig(
            max_active_nodes=max(18, 2 * self.obs_dim + 10),
            max_active_per_port=4,
            min_shadow_trials=8,
            min_shadow_util_gain=0.015,
            tape_step_cost=self.config.rollout_cost_scale,
            cost_weight=self.config.reflex_cost_weight,
        )
        self.agent = UnifiedSelfGrowingAgent(
            input_names,
            target_names,
            kernel_config=kcfg,
            activity_config=activity_config,
            passive_config=passive_config,
            max_history=360,
            min_history=24,
            memory_max_slots=self.config.memory_max_slots,
            seed=self.config.seed,
            stream=stream,
            enable_self_meta=self.config.enable_self_meta,
            enable_paired_study=self.config.enable_paired_study,
            enable_candidate_review=self.config.enable_candidate_review,
            enable_origin_credit=self.config.enable_origin_credit,
            shortcut_ports=("a_reflex",),
            shared_meta=shared_meta,
            learning_core=learning_core,
        )
        self._ep_util_history: List[float] = []
        self._watched_promotions: List[Dict[str, Any]] = []
        self._ratchet_demotions: List[Tuple[str, str, float]] = []
        self.agent.shortcut_ports.add("a_reflex")
        # F1 causality: direct action policy ``a_reflex`` cannot read action ``a`` before ``a`` is chosen!
        self.agent.editor.forbidden_inputs_by_port["a_reflex"] = ("a",)
        # Hazard & state value are functions of the STATE ns, not action/lag queue;
        # settled frames are non-consecutive trajectory samples -> no wire_prev.
        self.agent.editor.forbidden_inputs_by_port["pain"] = ("a", *(f"pa{k}" for k in range(self.lag)))
        self.agent.editor.non_temporal_ports.add("pain")
        self.agent.editor.forbidden_inputs_by_port["value"] = ("a", *(f"pa{k}" for k in range(self.lag)))
        self.agent.editor.non_temporal_ports.add("value")
        self._ctrl_mask = np.ones(self.obs_dim, dtype=np.float64)

        self.total_steps: int = 0
        self._reset_runtime_views()
        eff_h = max(int(self.config.horizon), self.lag + 5 if self.lag else 1)
        depth = min(eff_h, 5) if self.lag else eff_h
        # Decode only budgeted mixed-radix indices, never materialize A**H trajectories.
        size = len(self.action_space) ** depth
        count = min(size, self.config.max_rollout_seqs)
        choices = []
        for i in range(count):
            index = i * (size - 1) // max(count - 1, 1)
            if count == 1 and size > 1:
                index = self.action_space.index(self._tie_order[0]) * (size // len(self.action_space))
            seq = []
            for _ in range(depth):
                index, j = divmod(index, len(self.action_space))
                seq.append(self.action_space[j])
            choices.append(tuple(reversed(seq)) + (seq[0],) * (eff_h - depth))
        self._action_seqs = tuple(choices)

        # Online obs & delta scale trackers (task-agnostic jump filter & fallback normalizer)
        self._obs_count: int = 0
        self._obs_mean = np.zeros(self.obs_dim, dtype=np.float64)
        self._obs_m2 = np.ones(self.obs_dim, dtype=np.float64) * 1e-2
        self._dx_abs_ema = np.zeros(self.obs_dim, dtype=np.float64)
        self._dx_count: int = 0

        # Balanced sparse-pain settlement counters
        self._pain_pos_settled: int = 0
        self._pain_zero_settled: int = 0
        self._episodes_seen: int = 0
        self._feedback_origin: Optional[float] = None
        self._learn_reward = False
        self._reward_scale = 0.0

        # The *_pain_ema checkpoint fields hold net loss when reward is informative.
        self._s2_pain_ema: float = 0.15
        self._s2_cost_ema: float = 0.08
        self._s2_uses: int = 0
        self._s1_pain_ema: Dict[str, float] = {}
        self._s1_cost_ema: Dict[str, float] = {}
        self._s1_uses: Dict[str, int] = {}
        self.system1_steps: int = 0
        self.system2_steps: int = 0

    def _reset_runtime_views(self) -> None:
        self.last_plan: Optional[ControlForecast] = None
        self.last_episode_trace: List[Dict[str, Any]] = []
        # Stable, seeded tie preference. Evaluation never consumes the training RNG.
        self._tie_order = tuple(int(a) for a in np.random.default_rng(self.config.seed).permutation(self.action_space))

    def _build_obs_map(self, state_vec: np.ndarray, pending: Sequence[int], action: Optional[int] = None) -> Dict[str, float]:
        obs_map: Dict[str, float] = {f"s{i}": float(state_vec[i]) for i in range(self.obs_dim)}
        for k in range(self.lag):
            obs_map[f"pa{k}"] = float(pending[k]) if k < len(pending) else 0.0
        obs_map["a"] = float(action) if action is not None else 0.0
        return obs_map

    def _initial_pending(self, env: Any) -> Deque[int]:
        """Use the public pending observation, including an outer adapter delay."""
        queued: List[int] = []
        if self.lag:
            inner = getattr(env, "world", None)
            read = getattr(env, "pending", None)
            if not callable(read) and inner is not None:
                read = getattr(inner, "pending", None)
            if callable(read):
                queued = [int(a) for a in read()]
            # ConnectedWorld itself delays with its first available action.
            default = getattr(env, "action_space", self.action_space)[0]
            queued.extend([int(default)] * (self.lag - len(queued)))
        return deque(queued, maxlen=max(self.lag, 1))

    def _dependency_closure(self, roots: Sequence[str]) -> List[str]:
        """Return active dependency closure of ``roots`` in graph topological order."""
        graph = self.agent.graph
        needed: set = set(roots)
        stack = list(roots)
        while stack:
            cur = stack.pop()
            nd = graph.nodes.get(cur)
            if nd is None:
                continue
            for d in nd.deps:
                if d in graph.nodes and graph.nodes[d].is_active and d not in needed:
                    needed.add(d)
                    stack.append(d)
        return [nid for nid in graph.active_topological_order()
                if nid in needed and self.agent.kernel.permitted(graph.nodes[nid])]

    def _select_rollout_nodes(self) -> Tuple[List[str], List[str], Dict[str, str | tuple]]:
        """Choose each port's incumbent under the kernel's usual evidence and cost policy.

        ``dx_chain`` evaluates on the CURRENT state + action; ``pain_chain`` is evaluated on the
        RESULTING state ``ns`` (hazard is indexed by the state where pain actually occurs).
        """
        graph = self.agent.graph
        chosen_by_port: Dict[str, str | tuple] = {}
        candidates: Dict[str, Dict[str, Tuple[float, float]]] = {}
        evaluable: set[str] = set(graph.input_names)
        for nid in graph.active_topological_order():
            nd = graph.nodes[nid]
            if not self.agent.kernel.permitted(nd) or not all(d in evaluable for d in nd.deps):
                continue
            evaluable.add(nid)
            if nd.target_port == "a_reflex" or (nd.target_port == "value" and nd.status != "consolidated"):
                continue
            # Selection uses error evidence and execution cost before seeing a rollout row.
            cost = nd.mean_f2_cost(self.agent.kernel.config.tape_step_cost)
            candidates.setdefault(nd.target_port, {})[nid] = (0.0, cost)
        for port, options in candidates.items():
            # Only a branch can supply path evidence. Defer these ports until
            # the actual state/action row has been run, even on global abstention.
            if self.agent.kernel.config.enable_local_evidence and any(
                graph.nodes[n].expr_tree is None or "select" in graph.nodes[n].expr_tree.called_ops()
                for n in options
            ):
                chosen_by_port[port] = tuple(options)
                continue
            _, winner, _ = self.agent.kernel._select_port_incumbent(port, options, graph.port_mean[port])
            if winner is not None:
                chosen_by_port[port] = winner

        dx_roots = [nid for port in chosen_by_port if port.startswith("dx") or port == "dopamine"
                    for nid in self._port_roots(chosen_by_port, port)]
        pain_roots = self._port_roots(chosen_by_port, "pain")
        for pol in self.agent.kernel.readable_policies().values():
            if pol.target_port.startswith("dx") or pol.target_port == "dopamine":
                dx_roots.extend(pol.key_names)
            elif pol.target_port == "pain":
                pain_roots.extend(pol.key_names)
        return self._dependency_closure(dx_roots), self._dependency_closure(pain_roots), chosen_by_port

    @staticmethod
    def _port_roots(chosen, port):
        roots = chosen.get(port, ())
        return [roots] if isinstance(roots, str) else list(roots)

    def _eval_chain_batch(
        self, mat: Dict[str, np.ndarray], chain: List[str], B: int,
        branch: Optional[_RolloutState] = None, *, chosen=None,
    ) -> float:
        """Evaluate ``chain`` nodes in-place over a batch of B rows; return per-row F2 cost."""
        row_f2_cost = 0.0
        step_cost = self.agent.kernel.config.tape_step_cost
        invalid: set[str] = set()
        for nid in chain:
            nd = self.agent.graph.nodes[nid]
            if not all(d in mat for d in nd.deps):
                continue
            roots = chosen.get(nd.target_port) if chosen is not None else None
            routed = branch is not None and isinstance(roots, tuple) and nid in roots
            if routed:
                branch.runs[nid] = {}
            else:
                row_f2_cost += nd.mean_f2_cost(step_cost)
            if not routed and not nd.stateful and nd.expr_tree is not None and invalid.isdisjoint(nd.deps):
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    arr = nd.expr_tree.eval_batch(mat, atomic_ops=_ATOMICS, lifted_ops=None)
                if arr is not None:
                    vals = nd.scale * arr + nd.bias
                    if np.all(np.abs(vals) <= 1e9):
                        mat[nid] = vals
                        continue
            # A fault in one candidate must not change how all its siblings are scored.
            out_col = np.full(B, np.nan, dtype=np.float64)
            images = branch.images.setdefault(nid, [nd.image] * B) if branch is not None and nd.stateful else None
            for b in range(B):
                row = {k: float(mat[k][b]) for k in nd.deps}
                run = nd.program.run(row, image=images[b] if images is not None else nd.image, trace=False)
                if routed:
                    row_f2_cost += run.cost * step_cost / B
                if run.status == "end":
                    val = float(run.image.cells[nd.program.output])
                    if isfinite(val) and abs(val) <= 1e9:
                        out_col[b] = val
                        if routed:
                            captured = RuleRun.capture(nd, row, run, self.agent.kernel.bounded(
                                nd.target_port, val), self.agent.kernel.step_clock)
                            branch.runs[nid][b] = (captured, run.cost * step_cost)
            mat[nid] = out_col
            if not np.all(np.isfinite(out_col)):
                invalid.add(nid)
        return row_f2_cost

    def _rollout_port(
        self, port: str, chosen: Dict[str, str | tuple], mat: Dict[str, np.ndarray],
        B: int, branch: Optional[_RolloutState],
    ) -> np.ndarray:
        """Use the same case readout as real prediction, with per-row fallback."""
        nid = chosen.get(port)
        mean = self.agent.graph.port_mean[port]
        valid = None
        owners = None
        if isinstance(nid, tuple):
            base = np.full(B, mean, dtype=np.float64)
            owners = []
            # Repeated prefixes share a selection only when both reached
            # paths and forecasts agree (paired readout can depend on values).
            cache = {}
            for b in range(B):
                rows = {n: branch.runs[n][b] for n in nid
                        if n in mat and b in branch.runs.get(n, {})}
                key = tuple((n, r.path, r.prediction, c) for n, (r, c) in rows.items())
                if key not in cache:
                    cache[key] = self.agent.kernel._select_port_incumbent(
                        port, {n: (r.prediction, c) for n, (r, c) in rows.items()}, mean,
                        runs={n: r for n, (r, _) in rows.items()})
                value, owner, _ = cache[key]
                base[b] = self.agent.kernel.bounded(port, value)
                owners.append(owner)
            valid = np.array([n is not None for n in owners], dtype=bool)
        elif nid is None or nid not in mat:
            base = np.full(B, mean, dtype=np.float64)
        else:
            pred = mat[nid]
            valid = np.isfinite(pred)
            base = np.where(valid, pred, mean)
        if self.agent.graph.memory.policies:
            base, _ = self._eval_memory_port_batch(port, mat, base, branch=branch, rule_used=valid)
        if branch is not None and nid is not None and valid is not None and np.any(valid):
            if owners is not None:
                branch.used.update(owner for owner, used in zip(owners, valid) if used)
            else:
                branch.used.add(nid)
        return base

    def _advance_imagination(
        self, branch: _RolloutState, mat: Dict[str, np.ndarray],
        observed: Dict[str, np.ndarray],
    ) -> None:
        """Route predicted outcomes only to forked Tape images, with no live feedback."""
        for nid, images in branch.images.items():
            node = self.agent.graph.nodes[nid]
            target = observed.get(node.target_port)
            if target is None or nid not in mat:
                continue
            for b, image in enumerate(images):
                if not isfinite(mat[nid][b]):
                    continue
                row = {k: float(mat[k][b]) for k in node.deps}
                row["feedback.actual"] = float(target[b])
                run = node.program.run(row, image=image, feedback=True, trace=False)
                branch.extra_cost += run.cost * self.agent.kernel.config.tape_step_cost
                if run.status == "end":
                    images[b] = run.image

    def _step_dynamics_batch(
        self,
        cur: np.ndarray,
        q_buf: Optional[np.ndarray],
        a_vec: np.ndarray,
        dx_chain: List[str],
        chosen: Dict[str, str | tuple],
        *,
        reward_out: Optional[np.ndarray] = None,
        branch: Optional[_RolloutState] = None,
        advance: bool = True,
    ) -> Tuple[np.ndarray, float]:
        B = cur.shape[0]
        mat: Dict[str, np.ndarray] = {f"s{i}": cur[:, i] for i in range(self.obs_dim)}
        if q_buf is not None:
            for k in range(self.lag):
                mat[f"pa{k}"] = q_buf[:, k]
        mat["a"] = a_vec
        if branch is None and self.agent.kernel.config.enable_local_evidence:
            branch = _RolloutState()
        row_f2_cost = self._eval_chain_batch(mat, dx_chain, B, branch, chosen=chosen)
        feedback: Dict[str, np.ndarray] = {}
        if reward_out is not None:
            # Reward is predicted on the same pre-action frame as the dynamics.
            reward = self._rollout_port("dopamine", chosen, mat, B, branch)
            # Don't let extrapolated polynomial rewards dominate known hazards.
            np.clip(reward, -self._reward_scale, self._reward_scale, out=reward_out)
            feedback["dopamine"] = reward_out
        nxt = np.empty_like(cur)
        for i in range(self.obs_dim):
            port = f"dx{i}"
            delta = self._rollout_port(port, chosen, mat, B, branch)
            feedback[port] = delta
            nxt[:, i] = np.clip(cur[:, i] + delta, -20.0, 20.0)
        if branch is not None and advance and branch.images:
            self._advance_imagination(branch, mat, feedback)
        return nxt, row_f2_cost * B

    def _eval_memory_pain_batch(
        self,
        batch_mat: Mapping[str, np.ndarray],
        base_pain: np.ndarray,
    ) -> Tuple[np.ndarray, bool]:
        """Vectorized ``mem_read`` for all active ``pain`` policies across B rolled-out states."""
        values, hit = self._eval_memory_port_batch("pain", batch_mat, base_pain)
        return np.clip(values, 0.0, 2.0), hit

    def _eval_memory_port_batch(
        self,
        port: str,
        batch_mat: Mapping[str, np.ndarray],
        base: np.ndarray,
        *,
        branch: Optional[_RolloutState] = None,
        rule_used: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, bool]:
        pols = self.agent.kernel.readable_policies(port)
        if not pols:
            return base, False
        B = len(base)
        best_dist = np.full(B, float("inf"), dtype=np.float64)
        out = base.copy()
        owners = np.full(B, -1, dtype=int)
        for idx, (pid, pol) in enumerate(pols.items()):
            if port == "value" and pol.status != "consolidated":
                continue
            if branch is not None:
                branch.extra_cost += B * self.agent.graph.memory.read_cost
            cases = self.agent.graph.memory.cases_for_policy(pid)
            if not cases or any(nm not in batch_mat for nm in pol.key_names):
                continue
            q = np.column_stack([batch_mat[nm] for nm in pol.key_names])  # (B, K)
            c_keys = np.asarray([c.key_vec for c in cases], dtype=np.float64)  # (C, K)
            c_vals = np.asarray([c.value for c in cases], dtype=np.float64)    # (C,)
            inv_scale = 1.0 / np.maximum(pol.key_scale, 1e-4)
            diff = (q[:, None, :] - c_keys[None, :, :]) * inv_scale[None, None, :]
            dists = np.sqrt(np.mean(diff * diff, axis=2))  # (B, C)
            min_idx = np.argmin(dists, axis=1)
            min_d = dists[np.arange(B), min_idx]
            pred = c_vals[min_idx]
            if pol.payload_kind == "residual":
                pred = base + pred
            hit_mask = (min_d <= pol.match_radius) & (min_d < best_dist) & (np.abs(pred) <= 1e7)
            if np.any(hit_mask):
                best_dist[hit_mask] = min_d[hit_mask]
                out[hit_mask] = pred[hit_mask]
                owners[hit_mask] = idx
        for idx, (pid, pol) in enumerate(pols.items()):
            mask = owners == idx
            if np.any(mask):
                if branch is not None:
                    branch.used.add(pid)
                if rule_used is not None and pol.payload_kind != "residual":
                    rule_used[mask] = False
        return out, bool(np.any(owners >= 0))

    def _eval_system1_reflex(self, state_vec: np.ndarray, pending: Sequence[int]) -> Tuple[Optional[int], Optional[str], float]:
        """Evaluate the best active direct Tape node on port ``a_reflex`` (System-1)."""
        act_reflex = self.agent.graph.active_nodes("a_reflex")
        if not act_reflex:
            return None, None, 0.0
        node_map = self._build_obs_map(state_vec, pending, action=0)
        step_units = 0
        candidates: Dict[str, Tuple[float, float]] = {}
        runs = {} if self.agent.kernel.config.enable_local_evidence else None

        for nid in self._dependency_closure(list(act_reflex)):
            nd = self.agent.graph.nodes[nid]
            if not self.agent.graph.all_deps_available(nd, node_map):
                continue
            if nd.target_port == "a_reflex" and self.agent.graph.depends_on_any(nid, ("a",)):
                continue
            val, run = self.agent.graph.evaluate_node_forward(nd, node_map, trace=False)
            step_units += run.cost
            if val is not None:
                node_map[nid] = val
                if nd.target_port == "a_reflex":
                    if runs is not None:
                        val = self.agent.kernel.bounded("a_reflex", val)
                        runs[nid] = RuleRun.capture(nd, node_map, run, val, self.agent.kernel.step_clock)
                    candidates[nid] = (val, run.cost * self.agent.kernel.config.tape_step_cost)

        best_val, best_nid, _ = self.agent.kernel._select_port_incumbent(
            "a_reflex", candidates, self.agent.graph.port_mean["a_reflex"], runs=runs
        )
        if best_nid is None:
            return None, None, step_units * self.agent.kernel.config.tape_step_cost
        chosen_a = min(self.action_space, key=lambda a: abs(float(a) - best_val))
        return int(chosen_a), best_nid, step_units * self.agent.kernel.config.tape_step_cost

    def _plan_system2_rollout(self, state_vec: np.ndarray, pending: Sequence[int]) -> Tuple[int, float]:
        """Vectorized System-2 lookahead: dynamics on (s, a), hazard + trap memory on resulting ns."""
        B = len(self._action_seqs)
        H = len(self._action_seqs[0])
        seq_arr = np.asarray(self._action_seqs, dtype=np.float64)  # (B, H)
        cur = np.repeat(state_vec[None, :], B, axis=0)
        queue = list(pending) + [self.action_space[0]] * max(self.lag - len(pending), 0)
        q_buf = (
            np.repeat(np.asarray(queue[:self.lag], dtype=np.float64)[None, :], B, axis=0)
            if self.lag > 0
            else None
        )
        dx_chain, pain_chain, chosen = self._select_rollout_nodes()
        has_pain_node = "pain" in chosen
        has_pain_mem = bool(self.agent.kernel.readable_policies("pain"))
        has_reward = self._learn_reward and (
            "dopamine" in chosen or bool(self.agent.kernel.readable_policies("dopamine"))
        )
        branch = _RolloutState()
        value_roots = self._port_roots(chosen, "value") if self._learn_reward else []
        if self._learn_reward:
            for policy in self.agent.kernel.readable_policies("value").values():
                if policy.status == "consolidated":
                    value_roots.extend(policy.key_names)
        use_leaf_value = bool(value_roots)
        value_chain = self._dependency_closure(value_roots) if use_leaf_value else []
        reward = np.zeros(B, dtype=np.float64) if has_reward else None
        obs_std = np.sqrt(np.maximum(self._obs_m2 / max(self._obs_count, 1), 1e-2))

        cum_risk = np.zeros(B, dtype=np.float64)
        total_cost = 0.0
        disc = 1.0
        pre_lag_disc = 0.25 if self.lag > 0 else 1.0
        first_pain = None
        v_leaf = None

        for step_i in range(H):
            nxt, c_dx = self._step_dynamics_batch(
                cur, q_buf, seq_arr[:, step_i], dx_chain, chosen, reward_out=reward,
                branch=branch, advance=step_i < H - 1,
            )
            total_cost += c_dx

            # Hazard & trap memory are functions of the RESULTING state ns
            nmat: Dict[str, np.ndarray] = {f"s{i}": nxt[:, i] for i in range(self.obs_dim)}
            c_pain = self._eval_chain_batch(nmat, pain_chain, B, branch, chosen=chosen)
            total_cost += c_pain * B
            pain_vec = np.clip(self._rollout_port("pain", chosen, nmat, B, branch), 0.0, 2.0)
            if step_i == 0:
                first_pain = pain_vec

            # Small normalized controllable-state tiebreaker (never dominates a real hazard signal)
            z = (nxt - self._obs_mean[None, :]) / obs_std[None, :]
            norm_sq = np.mean((z * self._ctrl_mask[None, :]) ** 2, axis=1)
            coef = 0.002 if (has_pain_node or has_pain_mem or has_reward or use_leaf_value) else 0.02
            step_risk = pain_vec + coef * norm_sq
            if reward is not None:
                step_risk -= self.config.dopamine_weight * reward

            w = pre_lag_disc if step_i < self.lag else disc
            cum_risk += w * step_risk
            if step_i >= self.lag:
                disc *= self.config.risk_discount
            if use_leaf_value and step_i == H - 1:
                leaf_missing = [nid for nid in value_chain if nid not in nmat]
                if leaf_missing:
                    c_val = self._eval_chain_batch(nmat, leaf_missing, B, branch, chosen=chosen)
                    total_cost += c_val * B
                v_lim = 20.0 * max(self._reward_scale, 1.0)
                v_leaf = np.clip(self._rollout_port("value", chosen, nmat, B, branch), -v_lim, v_lim)
                cum_risk -= disc * v_leaf

            cur = nxt
            if q_buf is not None:
                if self.lag > 1:
                    q_buf[:, :-1] = q_buf[:, 1:]
                q_buf[:, -1] = seq_arr[:, step_i]

        total_cost += branch.extra_cost
        # Compare distinct actions, not two continuations of the same action.
        best_for_action: Dict[int, int] = {}
        for b, seq in enumerate(self._action_seqs):
            old = best_for_action.get(seq[0])
            if old is None or cum_risk[b] < cum_risk[old]:
                best_for_action[seq[0]] = b
        offset = self._episodes_seen % len(self._tie_order)
        order = self._tie_order[offset:] + self._tie_order[:offset]
        ranked = sorted((a for a in order if a in best_for_action), key=lambda a: cum_risk[best_for_action[a]])
        scores = tuple((a, float(cum_risk[best_for_action[a]])) for a in ranked)
        action = ranked[0]
        best_idx = best_for_action[action]
        self.last_plan = ControlForecast(
            action, scores, total_cost, scores[1][1] - scores[0][1] if len(scores) > 1 else 0.0,
            tuple(sorted(branch.used)), float(first_pain[best_idx]),
            float(v_leaf[best_idx]) if v_leaf is not None else None, H,
        )
        return action, total_cost

    def _update_controllable_inputs(self) -> None:
        """Graph-native controllability: which coordinates can actions actually move?

        Rolls the grown dynamics under each available action from recent settled states;
        coordinates with negligible divergence (external clocks) become gate-only for ``pain`` and
        are masked out of the state tiebreaker. Zero task knowledge.
        """
        graph = self.agent.graph
        if len(self.action_space) < 2:
            return
        # Inferred restrictions expire with the evidence. Never change caller permissions.
        inferred = self.agent.editor.inferred_gate_only
        for port in ("pain", "value"):
            inferred.pop(port, None)
        dx_chain, _, chosen = self._select_rollout_nodes()
        if not any(p.startswith("dx") for p in chosen) and not any(
            pol.target_port.startswith("dx") for pol in self.agent.kernel.readable_policies().values()
        ):
            return
        frames = [f for f in graph.history[-48:] if f.event_kind == "frame" and all(
            f"s{i}" in f.node_values for i in range(self.obs_dim)
        )]
        if len(frames) < 8:
            return
        idx = np.linspace(0, len(frames) - 1, min(12, len(frames)), dtype=int)
        base = np.asarray([[frames[int(j)].node_values[f"s{i}"] for i in range(self.obs_dim)] for j in idx], dtype=np.float64)
        pend0 = (
            np.asarray([[frames[int(j)].node_values.get(f"pa{k}", 0.0) for k in range(self.lag)] for j in idx], dtype=np.float64)
            if self.lag > 0
            else None
        )
        steps = max(self.lag + 4, self.config.horizon)
        finals = []
        for a_const in self.action_space:
            cur = base.copy()
            q = pend0.copy() if pend0 is not None else None
            av = np.full(len(idx), float(a_const), dtype=np.float64)
            branch = _RolloutState()
            for _ in range(steps):
                cur, _ = self._step_dynamics_batch(cur, q, av, dx_chain, chosen, branch=branch)
                if q is not None:
                    if self.lag > 1:
                        q[:, :-1] = q[:, 1:]
                    q[:, -1] = av
            finals.append(cur)
        obs_std = np.sqrt(np.maximum(self._obs_m2 / max(self._obs_count, 1), 1e-2))
        div = np.mean(np.ptp(finals, axis=0), axis=0) / obs_std
        max_div = float(np.max(div))
        if max_div <= 1e-6:
            return
        mask = (div >= 0.002 * max_div).astype(np.float64)
        if float(np.sum(mask)) < 1.0:
            return
        self._ctrl_mask = mask
        # The planning tie-break only uses demonstrated influence. Forbidding
        # a rule operand requires stronger evidence: a learned transition.
        # A missing dx port predicts the same mean under every action by construction.
        unctrl = tuple(f"s{i}" for i in range(self.obs_dim)
                       if mask[i] < 0.5 and f"dx{i}" in chosen)
        inferred["pain"] = unctrl
        if "value" in self.agent.graph.target_names:
            inferred["value"] = unctrl

    def _s2_utility(self) -> float:
        return -self._s2_pain_ema - self.config.reflex_cost_weight * self._s2_cost_ema

    def _s1_utility(self, nid: str) -> float:
        p = self._s1_pain_ema.get(nid, 0.0)
        c = self._s1_cost_ema.get(nid, 0.005)
        return -p - self.config.reflex_cost_weight * c

    def choose_action(
        self,
        state_vec: np.ndarray,
        pending: Sequence[int] = (),
        *,
        train: bool = True,
    ) -> Tuple[int, str, float, Optional[str]]:
        """Select action by letting System-1 (direct Tape) & System-2 (rollout) compete on unified utility."""
        self.last_plan = None
        if train and (self.total_steps < self.config.cold_start_steps or float(self.rng.random()) < self.config.explore_eps):
            return int(self.rng.choice(self.action_space)), "explore", 0.0, None

        # Check if an active System-1 reflex exists in the unified graph
        s1_action, s1_nid, s1_cost = self._eval_system1_reflex(state_vec, pending)
        if s1_action is not None and s1_nid is not None:
            u1 = self._s1_utility(s1_nid)
            u2 = self._s2_utility()
            # An untested shortcut may earn trials in training only.
            prefer_s1 = train if self._s1_uses.get(s1_nid, 0) < 4 else (u1 >= u2)
            if prefer_s1 and not (train and float(self.rng.random()) < 0.08):
                self.agent.kernel.charge_cost(s1_cost, phase="control", kind="system1_reflex", target=s1_nid)
                if train:
                    self.system1_steps += 1
                return s1_action, "system1", s1_cost, s1_nid

        # Otherwise run vectorized System-2 multi-step rollout and charge its real F2 Tape cost!
        if s1_cost:
            self.agent.kernel.charge_cost(s1_cost, phase="control", kind="system1_probe", target="a")
        s2_action, s2_cost = self._plan_system2_rollout(state_vec, pending)
        self.agent.kernel.charge_cost(s2_cost, phase="control", kind="system2_rollout", target="a")
        if train:
            self.system2_steps += 1
        return s2_action, "system2", s2_cost + s1_cost, None

    def _finish_episode(
        self,
        ep_next_states: List[np.ndarray],
        ep_pains: List[float],
        *,
        ep_dopamines: Optional[List[float]] = None,
        decisions: Optional[List[Dict[str, Any]]] = None,
        terminated: bool = False,
    ) -> None:
        """Settle post-episode discounted hazard indexed by the CAUSAL state ``ns`` where pain occurs.

        ``hazard[t] = max(pain[t], gamma * hazard[t+1])`` is the general return-to-go of terminal
        pain; it gives smooth early-warning gradients for smooth hazards AND exact localized
        targets for fatal traps. Pain-free episodes are skipped once a hazard rule exists
        (anti-prevention-paradox: a rule that prevented all pain must not be punished).
        """
        self._episodes_seen += 1
        n = len(ep_next_states)
        if n == 0:
            return
        gamma = float(self.config.risk_discount)
        hazards = np.zeros(n, dtype=np.float64)
        running = 0.0
        for t in range(n - 1, -1, -1):
            running = max(ep_pains[t], gamma * running)
            hazards[t] = running
        total_pain = float(sum(ep_pains))
        has_active_pain = bool(self.agent.graph.active_nodes("pain"))
        if total_pain <= 0.0 and has_active_pain:
            idxs: List[int] = []
        elif n <= 16:
            idxs = list(range(n))
        elif total_pain <= 0.0:
            idxs = np.linspace(0, n - 1, 4, dtype=int).tolist()
        else:
            tail = list(range(n - 8, n))
            head = np.linspace(0, n - 9, 8, dtype=int).tolist()
            idxs = sorted(set(head + tail))

        returns: Optional[np.ndarray] = None
        if self._learn_reward and ep_dopamines is not None and "value" in self.agent.graph.target_names:
            v_lim = 20.0 * max(self._reward_scale, 1.0)
            running_v = 0.0
            if not terminated:
                pv = self.agent.preview(self._build_obs_map(ep_next_states[-1], (), action=0))
                hit = pv.chosen_memory_hits["value"]
                if hit is not None and self.agent.graph.memory.policies[hit.policy_id].status == "consolidated":
                    running_v = float(np.clip(pv.formal_preds["value"], -v_lim, v_lim))
                elif pv.chosen_nodes["value"] in self.agent.graph.consolidated_nodes("value"):
                    running_v = float(np.clip(pv.rule_preds["value"], -v_lim, v_lim))
            returns = np.zeros(n, dtype=np.float64)
            for t in range(n - 1, -1, -1):
                # The arrival state is AFTER transition t. Its value starts at t+1.
                returns[t] = running_v
                r_t = self.config.dopamine_weight * float(ep_dopamines[t]) - float(ep_pains[t])
                running_v = r_t + gamma * running_v

        if decisions is not None:
            for t, decision in enumerate(decisions):
                forecast = decision["plan"]
                if forecast is None:
                    continue
                decision["arrival_error"] = float(hazards[t]) - forecast.arrival_pain
                leaf = t + forecast.horizon - 1
                if returns is not None and forecast.leaf_value is not None and leaf < n:
                    decision["leaf_error"] = float(returns[leaf]) - forecast.leaf_value

        learn_hazard = bool(idxs)
        if not idxs and returns is not None:
            idxs = np.linspace(0, n - 1, min(4, n), dtype=int).tolist()
        for j, t in enumerate(idxs):
            step_targets = {"pain": float(hazards[t])} if learn_hazard else {}
            # A truncated endpoint has no observed future. Do not validate on its own bootstrap.
            if returns is not None and (t < n - 1 or terminated):
                step_targets["value"] = float(returns[t])
            if not step_targets:
                continue
            decision = decisions[t] if decisions is not None else None
            signals = dict(decision["signals"]) if decision is not None else {}
            if decision is not None:
                for name in ("arrival_error", "leaf_error"):
                    if name in decision:
                        signals[name] = decision[name]
            self.agent.kernel.set_event_context(
                origin_step=decision["step"] if decision is not None else None,
                event_kind="arrival", signals=signals,
            )
            frozen = self.agent.predict(self._build_obs_map(ep_next_states[t], (), action=0))
            rep = self.agent.settle(
                frozen,
                step_targets,
                allow_edits=(j == len(idxs) - 1 or ep_pains[t] > 0.5),
            )
            self._watch_promotions(rep)

        if self._episodes_seen % 5 == 0:
            self._update_controllable_inputs()

    def _watch_promotions(self, rep: Mapping[str, Any]) -> None:
        """Both frame and delayed evidence can put a capability on probation."""
        if not self.config.enable_self_meta or not rep.get("promoted"):
            return
        watched = {item["nid"] for item in self._watched_promotions}
        for nid in rep["promoted"]:
            entity = self.agent.graph.nodes.get(nid) or self.agent.graph.memory.policies.get(nid)
            if entity is None or nid in watched or entity.target_port == "a_reflex":
                continue
            self._watched_promotions.append(dict(
                nid=nid, port=entity.target_port, pre_util=0.0, eps_checked=0, ep_utils=[],
            ))

    def _wake_best_dormant(self, port: str, *, exclude: Optional[str] = None) -> Optional[str]:
        """Restore the highest-value dormant capability on ``port`` if present."""
        dormant = {k: n for k, n in self.agent.graph.dormant_nodes(port).items()
                   if self.agent.kernel.may_restore(n)}
        dormant.pop(exclude, None)
        if not dormant:
            return None
        best_nd = max(dormant.values(), key=lambda n: (n.total_value, -n.robust_err))
        stack = [best_nd]
        while stack:
            node = stack.pop()
            if node.status == "dormant":
                self.agent.kernel.reactivate(node)
                stack.extend(self.agent.graph.nodes[d] for d in node.deps if d in self.agent.graph.nodes)
        self.agent.graph.port_err_ema[port] = best_nd.recent_err_ema
        self.agent.graph.invalidate_topo()
        return best_nd.node_id

    def _on_episode_end_ratchet(
        self, ep_steps: int, max_steps: int, ep_pain: float, ep_dopamine: float = 0.0,
        *, used: Optional[set[str]] = None,
    ) -> None:
        """Task-level F5 ratchet: demote harmful newly promoted nodes and feed delta back."""
        if not self.config.enable_self_meta:
            return
        if self._learn_reward:
            # Finishing sooner can be valuable; use the observed net return.
            ep_util = (self.config.dopamine_weight * ep_dopamine - ep_pain) / max(ep_steps, 1)
        else:
            ep_util = float(ep_steps) / float(max(max_steps, 1)) - 0.5 * float(ep_pain)
        self._ep_util_history.append(ep_util)
        if len(self._ep_util_history) > 20:
            del self._ep_util_history[: len(self._ep_util_history) - 20]

        kept: List[Dict[str, Any]] = []
        for item in self._watched_promotions:
            nid = item["nid"]
            nd = self.agent.graph.nodes.get(nid)
            entity = nd or self.agent.graph.memory.policies.get(nid)
            if entity is None or entity.status not in ("provisional", "consolidated", "active"):
                continue
            if used is not None:
                if nid not in used:
                    kept.append(item)
                    continue
                if item["eps_checked"] == 0:
                    previous = self._ep_util_history[-6:-1]
                    item["pre_util"] = float(np.mean(previous)) if previous else ep_util
            item["eps_checked"] += 1
            item["ep_utils"].append(ep_util)
            if item["eps_checked"] < 3:
                kept.append(item)
                continue
            delta = float(np.mean(item["ep_utils"])) - float(item["pre_util"])
            port = str(item["port"])
            if delta < -0.12:
                if nd is not None:
                    self.agent.kernel._demote_or_hibernate(nd)
                    self.agent.graph.invalidate_topo()
                    self._wake_best_dormant(port, exclude=nid)
                elif entity.status == "consolidated":
                    entity.status = "dormant"
                else:
                    entity.status = "archived"
                    self.agent.graph.memory.remove_policy_cases(nid)
                self._ratchet_demotions.append((item["nid"], port, round(delta, 4)))
                if self.agent.plasticity_ctrl is not None:
                    self.agent.plasticity_ctrl.record_task_feedback(port, delta)
            else:
                if self.agent.plasticity_ctrl is not None:
                    self.agent.plasticity_ctrl.record_task_feedback(port, max(delta, 0.0))
        self._watched_promotions = kept

    def _observe_feedback(self, pain: float, dopamine: float) -> None:
        """Activate a second readout when reward carries information beyond hazard.

        For complementary signals (reward + pain constant), ranking by lower pain
        already ranks by higher reward. Learn an independent model as soon as
        that redundancy breaks. Old checkpoints can still run with pain alone.
        """
        if self.config.dopamine_weight == 0.0 or "dopamine" not in self.agent.graph.target_names:
            return
        self._reward_scale = max(self._reward_scale, abs(dopamine))
        total = dopamine + pain
        if self._feedback_origin is None:
            self._feedback_origin = total
        if self._reward_scale > 0.0 and abs(total - self._feedback_origin) > 1e-10:
            self._learn_reward = True

    def run_episode(self, env: Any, *, max_steps: int = 120, train: bool = True) -> Dict[str, Any]:
        """Train in the world or evaluate with fixed knowledge and episode-local registers.

        Evaluation still pays real computation costs. No training budgets, validation
        trials, rule credit, demonstrations or mode estimates are updated.
        """
        self.agent.kernel.ensure_ready()
        saved = [] if train else [(nd, nd.image, nd.faults) for nd in self.agent.graph.nodes.values()]
        self.last_plan = None
        self.last_episode_trace = []
        try:
            return self._run_episode(env, max_steps, train=train)
        finally:
            self.agent.kernel.cancel_pending()
            for nd, image, faults in saved:
                nd.image, nd.faults = image, faults

    def _run_episode(self, env: Any, max_steps: int, *, train: bool) -> Dict[str, Any]:
        s = np.asarray(env.reset(), dtype=np.float64).reshape(-1)
        if s.size != self.obs_dim or not np.all(np.isfinite(s)):
            raise ValueError("invalid initial environment observation")
        pending = self._initial_pending(env)
        used: set[str] = set()
        ep_pain = 0.0
        ep_dopamine = 0.0
        ep_s1 = 0
        ep_s2 = 0
        ep_cost = 0.0
        ep_next_states: List[np.ndarray] = []
        ep_pains: List[float] = []
        ep_dopamines: List[float] = []
        terminated = False
        steps = 0

        for step_idx in range(max_steps):
            if train:
                self._obs_count += 1
                d_obs = s - self._obs_mean
                self._obs_mean += d_obs / self._obs_count
                self._obs_m2 += d_obs * (s - self._obs_mean)

            pend_list = list(pending) if self.lag > 0 else ()
            action, mode, act_cost, s1_nid = self.choose_action(s, pend_list, train=train)
            ep_cost += act_cost
            if mode == "system1":
                ep_s1 += 1
            elif mode == "system2":
                ep_s2 += 1

            obs_map = self._build_obs_map(s, pend_list, action=action)
            signals = {
                "action": float(action), "cost": act_cost, "system1": float(mode == "system1"),
                "system2": float(mode == "system2"), "explore": float(mode == "explore"),
            }
            plan = self.last_plan
            if plan is not None:
                used.update(plan.used)
                signals.update(
                    gap=plan.gap, best_risk=plan.risk_by_action[0][1], search_cost=plan.cost,
                    branch_count=float(len(self._action_seqs)), horizon=float(plan.horizon),
                    arrival_pain=plan.arrival_pain,
                )
                if plan.leaf_value is not None:
                    signals["leaf_value"] = plan.leaf_value
            elif s1_nid is not None:
                used.update(self._dependency_closure([s1_nid]))
            self.agent.kernel.set_event_context(signals=signals)
            frozen = self.agent.predict(obs_map)

            ns_raw, sig, done = env.step(action)
            ns = np.asarray(ns_raw, dtype=np.float64).reshape(-1)
            if ns.size != self.obs_dim or not np.all(np.isfinite(ns)):
                raise ValueError("invalid environment observation")
            pain = float(getattr(sig, "pain", 0.0))
            dopamine = float(getattr(sig, "dopamine", 0.0))
            if not (isfinite(dopamine) and isfinite(pain)):
                raise ValueError("environment feedback must be finite")
            self.last_episode_trace.append(dict(
                step=frozen.step, action=action, mode=mode, plan=plan, signals=signals,
                predictions=dict(frozen.formal_preds), pain=pain, dopamine=dopamine,
            ))
            ep_pain += pain
            ep_dopamine += dopamine
            steps += 1
            if train:
                self._observe_feedback(pain, dopamine)
                ep_next_states.append(ns.copy())
                ep_pains.append(pain)
                ep_dopamines.append(dopamine)
            net_loss = pain - self.config.dopamine_weight * dopamine if self._learn_reward else pain

            # Compare modes in the same units as rollout, after genuine feedback.
            if train and mode == "system2":
                self._s2_uses += 1
                alpha = 0.15 if self._s2_uses >= 6 else 0.35
                self._s2_pain_ema = (1.0 - alpha) * self._s2_pain_ema + alpha * net_loss
                self._s2_cost_ema = (1.0 - alpha) * self._s2_cost_ema + alpha * act_cost
            elif train and mode == "system1" and s1_nid is not None:
                u = self._s1_uses.get(s1_nid, 0) + 1
                self._s1_uses[s1_nid] = u
                alpha = 0.25 if u >= 4 else 0.45
                prev_p = self._s1_pain_ema.get(s1_nid, 0.0)
                prev_c = self._s1_cost_ema.get(s1_nid, act_cost)
                self._s1_pain_ema[s1_nid] = (1.0 - alpha) * prev_p + alpha * net_loss
                self._s1_cost_ema[s1_nid] = (1.0 - alpha) * prev_c + alpha * act_cost
                if u >= 4 and self._s1_pain_ema[s1_nid] > 0.18:
                    nd = self.agent.graph.nodes.get(s1_nid)
                    if nd is not None and nd.is_active:
                        self.agent.kernel._demote_or_hibernate(nd)
                        self.agent.graph.invalidate_topo()

            # Build targets for the SINGLE unified graph:
            # 1. State deltas dx_i (guarded by task-agnostic jump filter after warm-up)
            raw_dx = ns - s
            if train:
                self._dx_count += 1
                for i in range(self.obs_dim):
                    adx = abs(float(raw_dx[i]))
                    clipped = adx if self._dx_count <= 24 else min(adx, 5.0 * max(self._dx_abs_ema[i], 0.05))
                    if self._dx_count == 1:
                        self._dx_abs_ema[i] = clipped
                    else:
                        self._dx_abs_ema[i] = 0.92 * self._dx_abs_ema[i] + 0.08 * clipped

            targets: Dict[str, float] = {}
            for i in range(self.obs_dim):
                adx = abs(float(raw_dx[i]))
                is_jump = (
                    self._dx_count > 24
                    and adx > self.config.jump_filter_z * max(float(self._dx_abs_ema[i]), 0.03)
                )
                if not is_jump:
                    targets[f"dx{i}"] = float(raw_dx[i])

            # Predict reward at the transition where it was observed, including
            # the action and delay queue. Hazard labels remain separate.
            if self._learn_reward:
                targets["dopamine"] = dopamine

            # 2. Direct shortcut reflex target from nonnegative System-2 outcomes.
            ext_costs: Dict[str, float] = {}
            ext_errs: Dict[str, float] = {}
            if mode == "system2" and net_loss <= 0.0:
                targets["a_reflex"] = float(action)
                ext_costs["a_reflex"] = act_cost
                ext_errs["a_reflex"] = 0.0

            if train:
                settle_rep = self.agent.settle(
                    frozen,
                    targets,
                    allow_edits=(step_idx % 3 == 0 or done or net_loss > 0.0),
                    external_ref_costs=ext_costs if ext_costs else None,
                    external_ref_errs=ext_errs if ext_errs else None,
                )
                self._watch_promotions(settle_rep)
            else:
                self.agent.advance(frozen, targets)

            if self.lag > 0:
                pending.append(int(action))
            if train:
                self.total_steps += 1
            s = ns
            if done:
                # An explicit terminal event still counts on the very last allowed step.
                terminated = not bool(getattr(sig, "truncated", False))
                break

        if train:
            self._finish_episode(
                ep_next_states,
                ep_pains,
                ep_dopamines=ep_dopamines,
                decisions=self.last_episode_trace,
                terminated=terminated,
            )
            self._on_episode_end_ratchet(steps, max_steps, ep_pain, ep_dopamine, used=used)
        return {
            "steps": steps,
            "pain": ep_pain,
            "dopamine": ep_dopamine,
            "system1_steps": ep_s1,
            "system2_steps": ep_s2,
            "control_cost": ep_cost,
        }

    def save(self, path: str | os.PathLike[str]) -> Path:
        """Persist this closed-loop control agent as a versioned JSON checkpoint."""
        from .checkpoint import save_checkpoint

        return save_checkpoint(self, path)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> "UnifiedControlAgent":
        """Load a saved ``UnifiedControlAgent`` checkpoint for seamless resume."""
        from .checkpoint import load_checkpoint

        loaded = load_checkpoint(path)
        if not isinstance(loaded, cls):
            raise TypeError(f"Checkpoint at {path} is {type(loaded).__name__}, expected {cls.__name__}")
        return loaded
