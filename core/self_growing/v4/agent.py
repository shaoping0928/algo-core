"""v4.0 Unified Self-Growing Agent (Streaming Multi-Port Prediction + Closed-Loop Control).

ONE single ``UnifiedGraph`` + ONE ``UnifiedKernel`` (F1-F5) + ONE ``EditScheduler``
serve BOTH:
  1. Single-port or multi-port streaming prediction (``predict`` / ``settle``):
     e.g., 1 target ``("y",)`` or multiple coupled targets ``("dx0", "dx1", "pain")``
     that natively share active grown nodes inside the same DAG.
  2. Closed-loop control (``UnifiedControlAgent``):
     - State deltas ``dx0..dx_{D-1}``, ``pain``, and direct reflex ``a_reflex``
       ALL live as ports inside ONE ``UnifiedGraph``!
     - Multi-step lookahead rollout (System-2) runs directly over the graph's own
       active ``dx_j`` and ``pain`` Tape nodes and pays real F2 compute cost.
     - Direct reflex Tape nodes on ``a_reflex`` (System-1) are distilled via the
       exact same ``shortcut`` atomic edit and compete against System-2 rollout
       strictly under ONE unified utility law: ``-pain - cost_weight * f2_cost``.
     - There is ZERO hardcoded System-1/System-2 switching heuristic!
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from math import isfinite
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .edits import AtomicGraphEditor, EditScheduler
from .graph import UnifiedGraph
from .kernel import FrozenStep, UnifiedKernel, UnifiedKernelConfig


class UnifiedSelfGrowingAgent:
    """Single-graph self-growing streaming predictor over 1 or more target ports."""

    def __init__(
        self,
        input_names: Sequence[str],
        target_names: Sequence[str] = ("y",),
        *,
        kernel_config: UnifiedKernelConfig | None = None,
        max_history: int = 128,
        min_history: int = 20,
        seed: int = 0,
        stream: str = "v4_unified",
    ) -> None:
        self.graph = UnifiedGraph(input_names, target_names, max_history=max_history)
        self.kernel = UnifiedKernel(self.graph, kernel_config, stream=stream)
        self.scheduler = EditScheduler(seed=seed)
        self.editor = AtomicGraphEditor(
            self.graph,
            self.kernel,
            self.scheduler,
            min_history=min_history,
        )
        self.shortcut_ports: set[str] = set()
        self.edit_history: List[Tuple[int, str, str]] = []

    def _obs_to_map(self, obs: Mapping[str, float] | Sequence[float] | np.ndarray) -> Dict[str, float]:
        if isinstance(obs, Mapping):
            return {nm: float(obs.get(nm, 0.0)) for nm in self.graph.input_names}
        arr = np.asarray(obs, dtype=np.float64)
        return {nm: float(arr[i]) if i < len(arr) else 0.0 for i, nm in enumerate(self.graph.input_names)}

    def predict(self, obs: Mapping[str, float] | Sequence[float] | np.ndarray) -> FrozenStep:
        """F1: Freeze predictions for ALL ports in the unified graph before outcome arrives."""
        return self.kernel.freeze(self._obs_to_map(obs))

    def settle(
        self,
        frozen: FrozenStep,
        targets: Mapping[str, float] | float,
        *,
        allow_edits: bool = True,
        external_ref_costs: Optional[Mapping[str, float]] = None,
        external_ref_errs: Optional[Mapping[str, float]] = None,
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

        # Feed real F4 promotion / rejection outcomes back into the self-learned EditScheduler!
        for edit_kind, port, reward in rep["edit_outcomes"]:
            deps: Tuple[str, ...] = ()
            for nid in rep["promoted"]:
                nd = self.graph.nodes.get(nid)
                if nd is not None and nd.target_port == port and nd.edit_kind == edit_kind:
                    deps = nd.deps
                    break
            self.scheduler.update(port, edit_kind, reward, deps=deps)

        edits_taken: Dict[str, str] = {}
        if allow_edits:
            # Error-modulated port attention: edit settled ports weighted by error (all settled ports
            # with nonzero residual get an opportunity; idle arm suppresses editing when fruitless).
            for port in tmap:
                if port not in self.graph.target_names:
                    continue
                act, proposed = self.editor.maybe_edit_port(
                    port,
                    is_shortcut_port=(port in self.shortcut_ports),
                )
                edits_taken[port] = act
                if proposed is not None:
                    self.edit_history.append((frozen.step, port, act))
        rep["edits"] = edits_taken
        return rep

    def summary(self) -> Dict[str, Any]:
        return {
            "graph": self.graph.summary(),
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


@dataclass(frozen=True)
class UnifiedControlConfig:
    """Minimal configuration for single-graph closed-loop control (System-2 + emergent System-1)."""

    horizon: int = 3
    cold_start_steps: int = 40
    rollout_cost_scale: float = 0.0005  # Same F2 tape_step_cost scale for multi-step rollout!
    reflex_cost_weight: float = 0.25    # Utility weight on F2 cost for action-mode competition
    explore_eps: float = 0.08
    seed: int = 0


class UnifiedControlAgent:
    """Closed-loop control running entirely inside ONE ``UnifiedGraph``.

    Ports inside the single unified graph:
      - Inputs: ``s0..s_{D-1}``, ``a``
      - Targets: ``dx0..dx_{D-1}`` (next-state deltas), ``pain`` (immediate risk),
        ``a_reflex`` (direct cheap System-1 policy distilled from surviving System-2 actions).

    System-1 (direct Tape reflex) vs System-2 (multi-step rollout over the graph's own grown
    ``dx_j`` & ``pain`` Tape nodes) compete under ONE unified empirical utility:

        mode_utility = -pain_ema - reflex_cost_weight * f2_cost_ema

    When a direct ``a_reflex`` Tape node achieves comparable low pain at a fraction of the
    multi-step rollout's F2 compute cost, System-1 takes over automatically. If environment
    physics later shifts and System-1 suffers pain/error, its utility drops below System-2
    and multi-step lookahead automatically reclaims control!
    """

    def __init__(
        self,
        obs_dim: int,
        action_space: Sequence[int],
        *,
        config: UnifiedControlConfig | None = None,
        kernel_config: UnifiedKernelConfig | None = None,
        stream: str = "v4_control",
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.action_space: Tuple[int, ...] = tuple(int(a) for a in action_space)
        self.config = config if config is not None else UnifiedControlConfig()
        self.rng = np.random.default_rng(self.config.seed)

        input_names = [*(f"s{i}" for i in range(self.obs_dim)), "a"]
        target_names = [*(f"dx{i}" for i in range(self.obs_dim)), "pain", "a_reflex"]
        kcfg = kernel_config if kernel_config is not None else UnifiedKernelConfig(
            max_active_nodes=18,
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
            max_history=360,
            min_history=24,
            seed=self.config.seed,
            stream=stream,
        )
        self.agent.shortcut_ports.add("a_reflex")
        # F1 causality: direct action policy ``a_reflex`` cannot read action ``a`` before ``a`` is chosen!
        self.agent.editor.forbidden_inputs_by_port["a_reflex"] = ("a",)

        self.total_steps: int = 0
        self._action_seqs: List[Tuple[int, ...]] = list(
            product(self.action_space, repeat=max(1, self.config.horizon))
        )

        # Unified F2-cost-vs-pain utility trackers: System-2 rollout vs per-node System-1 Tape reflexes
        self._s2_pain_ema: float = 0.15
        self._s2_cost_ema: float = 0.08
        self._s2_uses: int = 0
        self._s1_pain_ema: Dict[str, float] = {}
        self._s1_cost_ema: Dict[str, float] = {}
        self._s1_uses: Dict[str, int] = {}
        self.system1_steps: int = 0
        self.system2_steps: int = 0

    def _eval_graph_once(self, state_vec: np.ndarray, action: int) -> Tuple[np.ndarray, float, float]:
        """Forward-evaluate the unified graph's active ``dx_j`` and ``pain`` Tape nodes (no mutation)."""
        node_map: Dict[str, float] = {f"s{i}": float(state_vec[i]) for i in range(self.obs_dim)}
        node_map["a"] = float(action)
        step_units = 0

        # Evaluate active nodes in topological order
        port_best: Dict[str, Tuple[float, float]] = {}  # port -> (best_err_ema, pred_val)
        for nid in self.agent.graph.active_topological_order():
            nd = self.agent.graph.nodes[nid]
            if nd.target_port == "a_reflex":
                continue
            if not self.agent.graph.all_deps_available(nd, node_map):
                continue
            val, run = self.agent.graph.evaluate_node_forward(nd, node_map, trace=False)
            step_units += run.cost
            if val is not None:
                node_map[nid] = val
                err_key = nd.recent_err_ema if nd.live_uses > 0 else nd.mean_shadow_err
                prev = port_best.get(nd.target_port)
                if prev is None or err_key < prev[0]:
                    port_best[nd.target_port] = (err_key, val)

        next_s = state_vec.copy()
        for i in range(self.obs_dim):
            p = f"dx{i}"
            delta = port_best[p][1] if p in port_best else self.agent.graph.port_mean[p]
            next_s[i] = float(np.clip(state_vec[i] + delta, -20.0, 20.0))

        pain_pred = port_best["pain"][1] if "pain" in port_best else self.agent.graph.port_mean["pain"]
        # Add mild soft penalty on extreme predicted state excursion (purely bounded safety prior on state norm)
        pain_val = float(np.clip(pain_pred, 0.0, 2.0))
        return next_s, pain_val, step_units * self.agent.kernel.config.tape_step_cost

    def _eval_system1_reflex(self, state_vec: np.ndarray) -> Tuple[Optional[int], Optional[str], float]:
        """Evaluate the best active direct Tape node on port ``a_reflex`` (System-1)."""
        act_reflex = self.agent.graph.active_nodes("a_reflex")
        if not act_reflex:
            return None, None, 0.0
        # Build node_map with inputs (a=0.0 placeholder — reflex nodes depend only on state/concepts!)
        node_map: Dict[str, float] = {f"s{i}": float(state_vec[i]) for i in range(self.obs_dim)}
        node_map["a"] = 0.0
        step_units = 0
        best_nid: Optional[str] = None
        best_err = float("inf")
        best_val: Optional[float] = None

        # Evaluate only active nodes needed (topological order)
        for nid in self.agent.graph.active_topological_order():
            nd = self.agent.graph.nodes[nid]
            if not self.agent.graph.all_deps_available(nd, node_map):
                continue
            # Never let a reflex depend on input ``a`` (causal action loop prevention)
            if nd.target_port == "a_reflex" and "a" in nd.deps:
                continue
            val, run = self.agent.graph.evaluate_node_forward(nd, node_map, trace=False)
            step_units += run.cost
            if val is not None:
                node_map[nid] = val
                if nd.target_port == "a_reflex":
                    ek = nd.recent_err_ema if nd.live_uses > 0 else nd.mean_shadow_err
                    if ek < best_err:
                        best_err = ek
                        best_nid = nid
                        best_val = val

        if best_val is None or best_nid is None:
            return None, None, step_units * self.agent.kernel.config.tape_step_cost
        # Snap continuous Tape output to nearest valid discrete action
        chosen_a = min(self.action_space, key=lambda a: abs(float(a) - best_val))
        return int(chosen_a), best_nid, step_units * self.agent.kernel.config.tape_step_cost

    def _plan_system2_rollout(self, state_vec: np.ndarray) -> Tuple[int, float]:
        """System-2 multi-step lookahead rollout over the graph's own active Tape nodes."""
        best_score = float("inf")
        best_action = self.action_space[0]
        total_cost = 0.0
        # Check if any active pain node exists; also use predicted state deviation as tiebreaker
        has_pain_node = bool(self.agent.graph.active_nodes("pain"))

        for seq in self._action_seqs:
            cur = state_vec.copy()
            cum_risk = 0.0
            discount = 1.0
            for a in seq:
                nxt, pain_p, c = self._eval_graph_once(cur, a)
                total_cost += c
                # Minimize predicted pain + tiny state-excursion regularizer when pain is tied
                step_risk = pain_p + (0.02 * float(np.sum(nxt * nxt)) if not has_pain_node else 0.005 * float(np.sum(nxt * nxt)))
                cum_risk += discount * step_risk
                discount *= 0.90
                cur = nxt
            if cum_risk < best_score - 1e-9:
                best_score = cum_risk
                best_action = seq[0]
        return int(best_action), total_cost

    def _s2_utility(self) -> float:
        return -self._s2_pain_ema - self.config.reflex_cost_weight * self._s2_cost_ema

    def _s1_utility(self, nid: str) -> float:
        p = self._s1_pain_ema.get(nid, 0.0)
        c = self._s1_cost_ema.get(nid, 0.005)
        return -p - self.config.reflex_cost_weight * c

    def choose_action(self, state_vec: np.ndarray, *, train: bool = True) -> Tuple[int, str, float, Optional[str]]:
        """Select action by letting System-1 (direct Tape) & System-2 (rollout) compete on unified utility."""
        if train and self.total_steps < self.config.cold_start_steps:
            return int(self.rng.choice(self.action_space)), "explore", 0.0, None
        if train and float(self.rng.random()) < self.config.explore_eps:
            return int(self.rng.choice(self.action_space)), "explore", 0.0, None

        # Check if an active System-1 reflex exists in the unified graph
        s1_action, s1_nid, s1_cost = self._eval_system1_reflex(state_vec)
        if s1_action is not None and s1_nid is not None:
            # Let THIS active reflex node and System-2 compete purely via unified F2-cost-adjusted utility!
            u1 = self._s1_utility(s1_nid)
            u2 = self._s2_utility()
            # Give a brand-new promoted reflex a short fair trial (4 steps), otherwise strictly u1 >= u2
            prefer_s1 = (self._s1_uses.get(s1_nid, 0) < 4) or (u1 >= u2)
            if prefer_s1 and not (train and float(self.rng.random()) < 0.08):
                self.agent.kernel.charge_cost(s1_cost, phase="control", kind="system1_reflex", target=s1_nid)
                self.system1_steps += 1
                return s1_action, "system1", s1_cost, s1_nid

        # Otherwise run System-2 multi-step rollout and charge its real F2 Tape cost!
        s2_action, s2_cost = self._plan_system2_rollout(state_vec)
        self.agent.kernel.charge_cost(s2_cost, phase="control", kind="system2_rollout", target="a")
        self.system2_steps += 1
        return s2_action, "system2", s2_cost, None

    def run_episode(self, env: Any, *, max_steps: int = 120, train: bool = True) -> Dict[str, Any]:
        s = np.asarray(env.reset(), dtype=np.float64)
        ep_pain = 0.0
        ep_s1 = 0
        ep_s2 = 0
        ep_cost = 0.0

        for step_idx in range(max_steps):
            action, mode, act_cost, s1_nid = self.choose_action(s, train=train)
            ep_cost += act_cost
            if mode == "system1":
                ep_s1 += 1
            elif mode == "system2":
                ep_s2 += 1

            obs_map = {f"s{i}": float(s[i]) for i in range(self.obs_dim)}
            obs_map["a"] = float(action)
            frozen = self.agent.predict(obs_map)

            ns_raw, sig, done = env.step(action)
            ns = np.asarray(ns_raw, dtype=np.float64)
            pain = float(getattr(sig, "pain", 0.0))
            ep_pain += pain

            # Update unified System-1 / System-2 utility tracker strictly from observed pain & F2 cost!
            if mode == "system2":
                self._s2_uses += 1
                alpha = 0.15 if self._s2_uses >= 6 else 0.35
                self._s2_pain_ema = (1.0 - alpha) * self._s2_pain_ema + alpha * pain
                self._s2_cost_ema = (1.0 - alpha) * self._s2_cost_ema + alpha * act_cost
            elif mode == "system1" and s1_nid is not None:
                u = self._s1_uses.get(s1_nid, 0) + 1
                self._s1_uses[s1_nid] = u
                alpha = 0.25 if u >= 4 else 0.45
                prev_p = self._s1_pain_ema.get(s1_nid, 0.0)
                prev_c = self._s1_cost_ema.get(s1_nid, act_cost)
                self._s1_pain_ema[s1_nid] = (1.0 - alpha) * prev_p + alpha * pain
                self._s1_cost_ema[s1_nid] = (1.0 - alpha) * prev_c + alpha * act_cost
                # If this reflex suffers repeated pain (e.g. physics flipped!), hibernate if consolidated
                # or archive if provisional so System-2 takes over and a new reflex can grow!
                if u >= 4 and self._s1_pain_ema[s1_nid] > 0.18:
                    nd = self.agent.graph.nodes.get(s1_nid)
                    if nd is not None and nd.is_active:
                        self.agent.kernel._demote_or_hibernate(nd)
                        self.agent.graph.invalidate_topo()

            # Build targets for the SINGLE unified graph:
            # - All state deltas dx_i & pain settle every step
            # - ``a_reflex`` receives System-2's surviving (pain==0) actions as shortcut distillation target!
            targets: Dict[str, float] = {f"dx{i}": float(ns[i] - s[i]) for i in range(self.obs_dim)}
            targets["pain"] = pain
            ext_costs: Dict[str, float] = {}
            ext_errs: Dict[str, float] = {}
            if mode == "system2" and pain == 0.0:
                targets["a_reflex"] = float(action)
                # Reference cost for F4 shadow gate on ``a_reflex`` is System-2's real F2 rollout cost!
                ext_costs["a_reflex"] = act_cost
                ext_errs["a_reflex"] = 0.0

            # IMPORTANT: never let ``a_reflex`` shadow/active nodes read input ``a``!
            # (Guaranteed cleanly by temporarily hiding ``a`` during shortcut editing if needed;
            #  checked inside AtomicGraphEditor via target_port.)
            self.agent.settle(
                frozen,
                targets,
                allow_edits=(train and (step_idx % 3 == 0 or done)),
                external_ref_costs=ext_costs if ext_costs else None,
                external_ref_errs=ext_errs if ext_errs else None,
            )

            self.total_steps += 1
            s = ns
            if done:
                return {
                    "steps": step_idx + 1,
                    "pain": ep_pain,
                    "system1_steps": ep_s1,
                    "system2_steps": ep_s2,
                    "control_cost": ep_cost,
                }

        return {
            "steps": max_steps,
            "pain": ep_pain,
            "system1_steps": ep_s1,
            "system2_steps": ep_s2,
            "control_cost": ep_cost,
        }
