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
     - There is ZERO hardcoded System-1/System-2 switching heuristic!
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import product
from math import isfinite
import os
from pathlib import Path
from typing import Any, Deque, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ..operators import default_atomic_seed
from .activity import ActivityConfig, ActivityField
from .edits import AtomicGraphEditor, EditScheduler
from .graph import UnifiedGraph
from .kernel import FrozenStep, UnifiedKernel, UnifiedKernelConfig
from .learning_core import LearningCore, compute_edit_context
from .memory import EpisodicMemoryBank
from .metacontrol import MetaControlAgent, SelfPlasticityConfig, SelfPlasticityController
from .passive import PassiveConfig, PassiveField


_ATOMICS = default_atomic_seed()


class UnifiedSelfGrowingAgent:
    """Single-graph self-growing streaming predictor over 1 or more target ports."""

    def __init__(
        self,
        input_names: Sequence[str],
        target_names: Sequence[str] = ("y",),
        *,
        kernel_config: UnifiedKernelConfig | None = None,
        activity_config: ActivityConfig | None = None,
        passive_config: PassiveConfig | None = None,
        max_history: int = 128,
        min_history: int = 20,
        memory_max_slots: int = 48,
        seed: int = 0,
        stream: str = "v4_unified",
        enable_self_meta: bool = False,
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
        eff_activity_cfg = activity_config
        if enable_self_meta and eff_activity_cfg is None:
            eff_activity_cfg = ActivityConfig(independent_growth=False, adaptive_history=True)
        self.kernel = UnifiedKernel(
            self.graph, kernel_config, stream=stream, use_shadow_evidence=eff_activity_cfg is not None
        )
        self.scheduler = EditScheduler(seed=seed)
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
        # A caller-owned, potentially shared meta learner keeps its own configuration.
        if passive_config is not None and self.plasticity_ctrl is not None and eff_shared_meta is None:
            self.plasticity_ctrl.meta.meta_agent.enable_passive(passive_config)

    @property
    def passive(self) -> Optional[PassiveField]:
        return self.kernel.passive

    def enable_passive(self, config: Optional[PassiveConfig]) -> None:
        """Attach a private response field to this stream, or disable it between runs."""
        self.kernel.ensure_ready()
        if self.passive is not None and self.kernel._deferred:
            raise RuntimeError("Cannot replace a response field with outstanding forecasts")
        self.kernel.passive = PassiveField(config, self.editor) if config is not None else None

    def _obs_to_map(self, obs: Mapping[str, float] | Sequence[float] | np.ndarray) -> Dict[str, float]:
        if isinstance(obs, Mapping):
            return {nm: float(obs.get(nm, 0.0)) for nm in self.graph.input_names}
        arr = np.asarray(obs, dtype=np.float64)
        return {nm: float(arr[i]) if i < len(arr) else 0.0 for i, nm in enumerate(self.graph.input_names)}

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
        )

        if self.activity is not None:
            for port in rep["residuals"]:
                self.activity.advance(port)
            for outcome in ("promoted", "rejected"):
                for nid in rep[outcome]:
                    self.activity.feedback(nid, outcome == "promoted", self.kernel)

        # Feed real F4 promotion / rejection outcomes back into EditScheduler & LearningCore!
        outcome_records = rep.get("edit_outcome_records")
        if outcome_records is None:
            outcome_records = [(None, ek, p, r) for ek, p, r in rep["edit_outcomes"]]
        promoted_set = set(rep.get("promoted", ()))
        for entity_id, edit_kind, port, reward in outcome_records:
            deps: Tuple[str, ...] = ()
            if entity_id is not None and entity_id in promoted_set:
                nd = self.graph.nodes.get(entity_id)
                if nd is not None:
                    deps = nd.deps
            self.scheduler.update(port, edit_kind, reward, deps=deps)
            if self.learning_core is not None and port not in self.shortcut_ports and entity_id is not None:
                ctx = self.editor.pending_entity_contexts.pop(entity_id, None)
                if ctx is not None:
                    self.learning_core.strategy.update(edit_kind, ctx, reward)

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

        if self.editor.pending_entity_contexts:
            live_entities = set(self.graph.nodes.keys()) | set(self.graph.memory.policies.keys())
            for stale_id in [k for k in self.editor.pending_entity_contexts if k not in live_entities]:
                self.editor.pending_entity_contexts.pop(stale_id, None)
        if self.editor.pending_motifs:
            for stale_id in [k for k in self.editor.pending_motifs if k not in self.graph.nodes]:
                self.editor.pending_motifs.pop(stale_id, None)
        if self.editor.pending_chunk_motifs:
            for stale_id in [k for k in self.editor.pending_chunk_motifs if k not in self.graph.nodes]:
                self.editor.pending_chunk_motifs.pop(stale_id, None)

        edits_taken: Dict[str, str] = {}
        woken_ports = {
            self.graph.nodes[nid].target_port
            for nid in rep.get("woken", ())
            if nid in self.graph.nodes
        }
        if allow_edits:
            x_vec = (
                np.asarray([frozen.node_values.get(nm, 0.0) for nm in self.graph.input_names], dtype=np.float64)
                if self.plasticity_ctrl is not None
                else None
            )
            # Error-modulated port attention: defer expensive cold-start mutations on a port that
            # just woke a dormant node or is within its 5-step dormant wakeup collection window!
            # Missing or invalid labels are not additional evidence for another search.
            for port in rep["residuals"]:
                if port in woken_ports:
                    edits_taken[port] = "woken"
                    continue
                if self.kernel.dormant_wait_steps.get(port, 0) > 0 and self.graph.dormant_nodes(port):
                    edits_taken[port] = "wait_dormant"
                    continue
                u_plast: Optional[float] = None
                mon = None
                ctrl_active = self.plasticity_ctrl is not None and port in self.plasticity_ctrl.monitors
                if ctrl_active:
                    mon = self.plasticity_ctrl.monitors[port]
                    u_plast = self.plasticity_ctrl.begin_step(port, x_vec, frozen, rep)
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
        if not isfinite(self.config.dopamine_weight) or self.config.dopamine_weight < 0.0:
            raise ValueError("dopamine_weight must be finite and nonnegative")
        self.rng = np.random.default_rng(self.config.seed)
        self.lag = max(0, int(self.config.lag))

        input_names = [
            *(f"s{i}" for i in range(self.obs_dim)),
            *(f"pa{k}" for k in range(self.lag)),
            "a",
        ]
        target_names = [*(f"dx{i}" for i in range(self.obs_dim)), "pain", "a_reflex", "dopamine"]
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
        # Hazard is a function of the STATE where pain occurs, not of the action/lag queue;
        # its settled frames are post-episode subsamples (non-consecutive) -> no wire_prev.
        self.agent.editor.forbidden_inputs_by_port["pain"] = ("a", *(f"pa{k}" for k in range(self.lag)))
        self.agent.editor.non_temporal_ports.add("pain")
        self._ctrl_mask = np.ones(self.obs_dim, dtype=np.float64)

        self.total_steps: int = 0
        if self.lag > 0:
            eff_h = max(int(self.config.horizon), self.lag + 5)
            d_depth = min(eff_h, 5)
            tail = eff_h - d_depth
            all_seqs = [
                seq + (seq[-1],) * tail
                for seq in product(self.action_space, repeat=d_depth)
            ]
        else:
            all_seqs = list(product(self.action_space, repeat=max(1, self.config.horizon)))
        if len(all_seqs) > self.config.max_rollout_seqs:
            idx = np.linspace(0, len(all_seqs) - 1, self.config.max_rollout_seqs, dtype=int)
            all_seqs = [all_seqs[int(i)] for i in idx]
        self._action_seqs: Tuple[Tuple[int, ...], ...] = tuple(all_seqs)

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

    def _build_obs_map(self, state_vec: np.ndarray, pending: Sequence[int], action: Optional[int] = None) -> Dict[str, float]:
        obs_map: Dict[str, float] = {f"s{i}": float(state_vec[i]) for i in range(self.obs_dim)}
        for k in range(self.lag):
            obs_map[f"pa{k}"] = float(pending[k]) if k < len(pending) else 0.0
        obs_map["a"] = float(action) if action is not None else 0.0
        return obs_map

    def _select_rollout_nodes(self) -> Tuple[List[str], List[str], Dict[str, str]]:
        """Choose each port's incumbent under the kernel's usual evidence and cost policy.

        ``dx_chain`` evaluates on the CURRENT state + action; ``pain_chain`` is evaluated on the
        RESULTING state ``ns`` (hazard is indexed by the state where pain actually occurs).
        """
        graph = self.agent.graph
        chosen_by_port: Dict[str, str] = {}
        candidates: Dict[str, Dict[str, Tuple[float, float]]] = {}
        evaluable: set[str] = set(graph.input_names)
        for nid in graph.active_topological_order():
            nd = graph.nodes[nid]
            if not all(d in evaluable for d in nd.deps):
                continue
            evaluable.add(nid)
            if nd.target_port == "a_reflex":
                continue
            # Selection uses error evidence and execution cost before seeing a rollout row.
            cost = nd.mean_f2_cost(self.agent.kernel.config.tape_step_cost)
            candidates.setdefault(nd.target_port, {})[nid] = (0.0, cost)
        for port, options in candidates.items():
            _, winner, _ = self.agent.kernel._select_port_incumbent(port, options, graph.port_mean[port])
            if winner is not None:
                chosen_by_port[port] = winner

        def closure(roots: List[str]) -> List[str]:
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
            return [nid for nid in graph.active_topological_order() if nid in needed]

        dx_roots = [nid for port, nid in chosen_by_port.items() if port.startswith("dx") or port == "dopamine"]
        pain_roots = [chosen_by_port["pain"]] if "pain" in chosen_by_port else []
        return closure(dx_roots), closure(pain_roots), chosen_by_port

    def _eval_chain_batch(self, mat: Dict[str, np.ndarray], chain: List[str], B: int) -> float:
        """Evaluate ``chain`` nodes in-place over a batch of B rows; return per-row F2 cost."""
        row_f2_cost = 0.0
        step_cost = self.agent.kernel.config.tape_step_cost
        for nid in chain:
            nd = self.agent.graph.nodes[nid]
            if not all(d in mat for d in nd.deps):
                continue
            row_f2_cost += nd.mean_f2_cost(step_cost)
            if not nd.stateful and nd.expr_tree is not None:
                arr = nd.expr_tree.eval_batch(mat, atomic_ops=_ATOMICS, lifted_ops=None)
                if arr is not None:
                    vals = nd.scale * arr + nd.bias
                    if np.all(np.isfinite(vals)):
                        mat[nid] = np.clip(vals, -1e6, 1e6)
                        continue
            out_col = np.empty(B, dtype=np.float64)
            ok = True
            for b in range(B):
                row_map = {k: float(v[b]) for k, v in mat.items()}
                val, _ = self.agent.graph.evaluate_node_forward(nd, row_map, trace=False)
                if val is None:
                    ok = False
                    break
                out_col[b] = val
            if ok:
                mat[nid] = out_col
        return row_f2_cost

    def _step_dynamics_batch(
        self,
        cur: np.ndarray,
        q_buf: Optional[np.ndarray],
        a_vec: np.ndarray,
        dx_chain: List[str],
        chosen: Dict[str, str],
        *,
        reward_out: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, float]:
        B = cur.shape[0]
        mat: Dict[str, np.ndarray] = {f"s{i}": cur[:, i] for i in range(self.obs_dim)}
        if q_buf is not None:
            for k in range(self.lag):
                mat[f"pa{k}"] = q_buf[:, k]
        mat["a"] = a_vec
        row_f2_cost = self._eval_chain_batch(mat, dx_chain, B)
        if reward_out is not None:
            # Reward is predicted on the same pre-action frame as the dynamics.
            base = mat.get(chosen.get("dopamine", ""), None)
            if base is None:
                base = np.full(B, self.agent.graph.port_mean["dopamine"], dtype=np.float64)
            reward, _ = self._eval_memory_port_batch("dopamine", mat, base)
            # Don't let extrapolated polynomial rewards dominate known hazards.
            np.clip(reward, -self._reward_scale, self._reward_scale, out=reward_out)
        nxt = np.empty_like(cur)
        for i in range(self.obs_dim):
            nid_p = chosen.get(f"dx{i}")
            if nid_p is not None and nid_p in mat:
                delta = mat[nid_p]
            else:
                delta = np.full(B, self.agent.graph.port_mean[f"dx{i}"], dtype=np.float64)
            nxt[:, i] = np.clip(cur[:, i] + delta, -20.0, 20.0)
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
    ) -> Tuple[np.ndarray, bool]:
        pols = self.agent.graph.memory.active_policies(port)
        if not pols:
            return base, False
        B = len(base)
        best_dist = np.full(B, float("inf"), dtype=np.float64)
        out = base.copy()
        has_cases = False
        for pid, pol in pols.items():
            cases = self.agent.graph.memory.cases_for_policy(pid)
            if not cases or any(nm not in batch_mat for nm in pol.key_names):
                continue
            has_cases = True
            q = np.column_stack([batch_mat[nm] for nm in pol.key_names])  # (B, K)
            c_keys = np.asarray([c.key_vec for c in cases], dtype=np.float64)  # (C, K)
            c_vals = np.asarray([c.value for c in cases], dtype=np.float64)    # (C,)
            inv_scale = 1.0 / np.maximum(pol.key_scale, 1e-4)
            diff = (q[:, None, :] - c_keys[None, :, :]) * inv_scale[None, None, :]
            dists = np.sqrt(np.mean(diff * diff, axis=2))  # (B, C)
            min_idx = np.argmin(dists, axis=1)
            min_d = dists[np.arange(B), min_idx]
            hit_mask = (min_d <= pol.match_radius) & (min_d < best_dist)
            if np.any(hit_mask):
                best_dist[hit_mask] = min_d[hit_mask]
                matched_vals = c_vals[min_idx[hit_mask]]
                if pol.payload_kind == "residual":
                    out[hit_mask] = base[hit_mask] + matched_vals
                else:
                    out[hit_mask] = matched_vals
        return out, has_cases

    def _eval_system1_reflex(self, state_vec: np.ndarray, pending: Sequence[int]) -> Tuple[Optional[int], Optional[str], float]:
        """Evaluate the best active direct Tape node on port ``a_reflex`` (System-1)."""
        act_reflex = self.agent.graph.active_nodes("a_reflex")
        if not act_reflex:
            return None, None, 0.0
        node_map = self._build_obs_map(state_vec, pending, action=0)
        step_units = 0
        candidates: Dict[str, Tuple[float, float]] = {}

        for nid in self.agent.graph.active_topological_order():
            nd = self.agent.graph.nodes[nid]
            if not self.agent.graph.all_deps_available(nd, node_map):
                continue
            if nd.target_port == "a_reflex" and "a" in nd.deps:
                continue
            val, run = self.agent.graph.evaluate_node_forward(nd, node_map, trace=False)
            step_units += run.cost
            if val is not None:
                node_map[nid] = val
                if nd.target_port == "a_reflex":
                    candidates[nid] = (val, run.cost * self.agent.kernel.config.tape_step_cost)

        best_val, best_nid, _ = self.agent.kernel._select_port_incumbent(
            "a_reflex", candidates, self.agent.graph.port_mean["a_reflex"]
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
        q_buf = (
            np.repeat(np.asarray(pending, dtype=np.float64)[None, :], B, axis=0)
            if self.lag > 0
            else None
        )
        dx_chain, pain_chain, chosen = self._select_rollout_nodes()
        has_pain_node = "pain" in chosen
        has_pain_mem = bool(self.agent.graph.memory.active_policies("pain"))
        has_reward = self._learn_reward and (
            "dopamine" in chosen or bool(self.agent.graph.memory.active_policies("dopamine"))
        )
        reward = np.zeros(B, dtype=np.float64) if has_reward else None
        obs_std = np.sqrt(np.maximum(self._obs_m2 / max(self._obs_count, 1), 1e-2))

        cum_risk = np.zeros(B, dtype=np.float64)
        total_cost = 0.0
        disc = 1.0
        pre_lag_disc = 0.25 if self.lag > 0 else 1.0

        for step_i in range(H):
            nxt, c_dx = self._step_dynamics_batch(
                cur, q_buf, seq_arr[:, step_i], dx_chain, chosen, reward_out=reward
            )
            total_cost += c_dx

            # Hazard & trap memory are functions of the RESULTING state ns
            nmat: Dict[str, np.ndarray] = {f"s{i}": nxt[:, i] for i in range(self.obs_dim)}
            c_pain = self._eval_chain_batch(nmat, pain_chain, B)
            total_cost += c_pain * B
            nid_pain = chosen.get("pain")
            if nid_pain is not None and nid_pain in nmat:
                base_pain = np.clip(nmat[nid_pain], 0.0, 2.0)
            else:
                base_pain = np.full(B, float(np.clip(self.agent.graph.port_mean["pain"], 0.0, 2.0)), dtype=np.float64)
            pain_vec, _ = self._eval_memory_pain_batch(nmat, base_pain)

            # Small normalized controllable-state tiebreaker (never dominates a real hazard signal)
            z = (nxt - self._obs_mean[None, :]) / obs_std[None, :]
            norm_sq = np.mean((z * self._ctrl_mask[None, :]) ** 2, axis=1)
            coef = 0.002 if (has_pain_node or has_pain_mem or has_reward) else 0.02
            step_risk = pain_vec + coef * norm_sq
            if reward is not None:
                step_risk -= self.config.dopamine_weight * reward

            w = pre_lag_disc if step_i < self.lag else disc
            cum_risk += w * step_risk
            if step_i >= self.lag:
                disc *= 0.90

            cur = nxt
            if q_buf is not None:
                if self.lag > 1:
                    q_buf[:, :-1] = q_buf[:, 1:]
                q_buf[:, -1] = seq_arr[:, step_i]

        best_idx = int(np.argmin(cum_risk))
        return int(seq_arr[best_idx, 0]), total_cost

    def _update_controllable_inputs(self) -> None:
        """Graph-native controllability: which coordinates can actions actually move?

        Rolls the grown dynamics under constant first-vs-last action from recent settled states;
        coordinates with negligible divergence (external clocks) become gate-only for ``pain`` and
        are masked out of the state tiebreaker. Zero task knowledge.
        """
        graph = self.agent.graph
        if len(self.action_space) < 2:
            return
        dx_chain, _, chosen = self._select_rollout_nodes()
        if not any(p.startswith("dx") for p in chosen):
            return
        frames = [f for f in graph.history[-48:] if all(f"s{i}" in f.node_values for i in range(self.obs_dim))]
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
        for a_const in (self.action_space[0], self.action_space[-1]):
            cur = base.copy()
            q = pend0.copy() if pend0 is not None else None
            av = np.full(len(idx), float(a_const), dtype=np.float64)
            for _ in range(steps):
                cur, _ = self._step_dynamics_batch(cur, q, av, dx_chain, chosen)
                if q is not None:
                    if self.lag > 1:
                        q[:, :-1] = q[:, 1:]
                    q[:, -1] = av
            finals.append(cur)
        obs_std = np.sqrt(np.maximum(self._obs_m2 / max(self._obs_count, 1), 1e-2))
        div = np.mean(np.abs(finals[0] - finals[1]), axis=0) / obs_std
        max_div = float(np.max(div))
        if max_div <= 1e-6:
            return
        mask = (div >= 0.002 * max_div).astype(np.float64)
        if float(np.sum(mask)) < 1.0:
            return
        self._ctrl_mask = mask
        unctrl = tuple(f"s{i}" for i in range(self.obs_dim) if mask[i] < 0.5)
        self.agent.editor.gate_only_inputs_by_port["pain"] = unctrl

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
        if train and self.total_steps < self.config.cold_start_steps:
            # Diverse biased exploration during cold start explores both walls cleanly
            if len(self.action_space) >= 2:
                mode = self._episodes_seen % 3
                if mode == 1:
                    act = self.action_space[0] if self.rng.random() < 0.78 else self.action_space[-1]
                    return int(act), "explore", 0.0, None
                if mode == 2:
                    act = self.action_space[-1] if self.rng.random() < 0.78 else self.action_space[0]
                    return int(act), "explore", 0.0, None
            return int(self.rng.choice(self.action_space)), "explore", 0.0, None
        if train and float(self.rng.random()) < self.config.explore_eps:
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
        s2_action, s2_cost = self._plan_system2_rollout(state_vec, pending)
        self.agent.kernel.charge_cost(s2_cost, phase="control", kind="system2_rollout", target="a")
        if train:
            self.system2_steps += 1
        return s2_action, "system2", s2_cost, None

    def _finish_episode(self, ep_next_states: List[np.ndarray], ep_pains: List[float]) -> None:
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

        for j, t in enumerate(idxs):
            frozen = self.agent.predict(self._build_obs_map(ep_next_states[t], (), action=0))
            self.agent.settle(
                frozen,
                {"pain": float(hazards[t])},
                allow_edits=(j == len(idxs) - 1 or ep_pains[t] > 0.5),
            )
        if self._episodes_seen % 5 == 0:
            self._update_controllable_inputs()

    def _wake_best_dormant(self, port: str) -> Optional[str]:
        """Restore the highest-value dormant capability on ``port`` if present."""
        dormant = self.agent.graph.dormant_nodes(port)
        if not dormant:
            return None
        best_nd = max(dormant.values(), key=lambda n: (n.total_value, -n.robust_err))
        if any(
            d in self.agent.graph.nodes and self.agent.graph.nodes[d].status == "archived"
            for d in best_nd.deps
        ):
            return None
        for d in best_nd.deps:
            dep_nd = self.agent.graph.nodes.get(d)
            if dep_nd is not None and dep_nd.status == "dormant":
                dep_nd.status = "consolidated"
                dep_nd.bad_streak = 0
                dep_nd.wake_count += 1
        best_nd.status = "consolidated"
        best_nd.bad_streak = 0
        best_nd.live_uses = 0
        best_nd.live_gain_sum = 0.0
        best_nd.live_cost_sum = 0.0
        best_nd.live_window_gains = []
        best_nd.wake_count += 1
        self.agent.graph.port_err_ema[port] = best_nd.recent_err_ema
        self.agent.graph.invalidate_topo()
        return best_nd.node_id

    def _on_episode_end_ratchet(
        self, ep_steps: int, max_steps: int, ep_pain: float, ep_dopamine: float = 0.0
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
            nd = self.agent.graph.nodes.get(item["nid"])
            if nd is None or nd.status != "provisional":
                continue
            item["eps_checked"] += 1
            item["ep_utils"].append(ep_util)
            if item["eps_checked"] < 3:
                kept.append(item)
                continue
            delta = float(np.mean(item["ep_utils"])) - float(item["pre_util"])
            port = str(item["port"])
            if delta < -0.12:
                self.agent.kernel._demote_or_hibernate(nd)
                self.agent.graph.invalidate_topo()
                self._wake_best_dormant(port)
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
        if train:
            return self._run_episode(env, max_steps, train=True)
        saved = [(nd, nd.image, nd.faults) for nd in self.agent.graph.nodes.values()]
        try:
            return self._run_episode(env, max_steps, train=False)
        finally:
            for nd, image, faults in saved:
                nd.image, nd.faults = image, faults

    def _run_episode(self, env: Any, max_steps: int, *, train: bool) -> Dict[str, Any]:
        s = np.asarray(env.reset(), dtype=np.float64).reshape(-1)
        pending: Deque[int] = deque([0] * self.lag, maxlen=max(self.lag, 1))
        ep_pain = 0.0
        ep_dopamine = 0.0
        ep_s1 = 0
        ep_s2 = 0
        ep_cost = 0.0
        ep_next_states: List[np.ndarray] = []
        ep_pains: List[float] = []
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
            frozen = self.agent.predict(obs_map)

            ns_raw, sig, done = env.step(action)
            ns = np.asarray(ns_raw, dtype=np.float64).reshape(-1)
            pain = float(getattr(sig, "pain", 0.0))
            dopamine = float(getattr(sig, "dopamine", 0.0))
            if not (isfinite(dopamine) and isfinite(pain)):
                self.agent.advance(frozen, {})
                raise ValueError("environment feedback must be finite")
            ep_pain += pain
            ep_dopamine += dopamine
            steps += 1
            if train:
                self._observe_feedback(pain, dopamine)
                ep_next_states.append(ns.copy())
                ep_pains.append(pain)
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
            else:
                settle_rep = self.agent.advance(frozen, targets)
            if train and self.config.enable_self_meta and settle_rep.get("promoted"):
                baseline_u = float(np.mean(self._ep_util_history[-5:])) if self._ep_util_history else 0.0
                for nid in settle_rep["promoted"]:
                    nd = self.agent.graph.nodes.get(nid)
                    if nd is not None and nd.status == "provisional" and nd.target_port != "a_reflex":
                        self._watched_promotions.append(
                            {
                                "nid": nid,
                                "port": nd.target_port,
                                "pre_util": baseline_u,
                                "eps_checked": 0,
                                "ep_utils": [],
                            }
                        )

            if self.lag > 0:
                pending.append(int(action))
            if train:
                self.total_steps += 1
            s = ns
            if done:
                break

        if train:
            self._finish_episode(ep_next_states, ep_pains)
            self._on_episode_end_ratchet(steps, max_steps, ep_pain, ep_dopamine)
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
