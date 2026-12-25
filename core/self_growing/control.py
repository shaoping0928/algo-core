"""v3.1 Closed-Loop Control Agent over ``core/self_growing`` + v2 ``RidgeWorldModel``.

Connects our Cognitive Von Neumann self-growing core (``UnifiedNodeStore`` +
``ImmutableKernel`` + ``ExperienceProcessor``) directly to ANY ``ConnectedWorld``
(``CartPole``, ``DelayedCartPole``, ``DelayedPendulum``, ``Flappy``, etc.) with
ZERO hardcoded physics or coordinate names:

  1. **Observe**: Anonymous coordinates ``x0..x_{D-1}`` enter ``UnifiedNodeStore`` (v2 ``NodeBank``).
  2. **Predict**: v2 ``RidgeWorldModel`` predicts multi-step state rollouts ``s_{t+1..t+H}``.
  3. **Analyze & Propose (Self-Growth)**: ``SelfGrowingRuntime`` observes real episode-level
     discounted terminal-pain targets and autonomously discovers nonlinear hazard/stability
     expressions (e.g. ``abs(x2)``, ``sq(x2)``, ``add(abs(x2), abs(x0))``), validates them
     through Kernel F4 shadow gate, and lifts them into reusable ``LiftedOperator``s.
  4. **Execute**: Multi-step receding-horizon rollout minimizes predicted hazard + pain.
  5. **Feedback**: Real episode outcomes settle transitions, update v2 ``RidgeWorldModel``,
     settle shadow/active hazard expressions, and route Royalty Credit to ``ExperienceProcessor``.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, replace
from itertools import product
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.arch.reference import RidgeWorldModel
from core.arch.types import Signal, State, StateTransition

from .kernel import KernelConfig
from .operators import ExprNode, LiftedOperator
from .runtime import GrowthConfig, SelfGrowingRuntime


@dataclass(frozen=True)
class ControlConfig:
    """Configuration for v3.1 SelfGrowingControlAgent (strictly task-agnostic)."""

    horizon: int = 5
    lag: int = 0
    gamma: float = 0.92
    risk_discount: float = 0.88
    enable_growth: bool = True
    cold_start_steps: int = 120
    replay_window: int = 1200
    refit_every_episodes: int = 3
    epsilon_explore: float = 0.08
    max_rollout_seqs: int = 64
    seed: int = 0


class SelfGrowingControlAgent:
    """Task-agnostic v3.1 control agent combining v2 ``RidgeWorldModel`` + v3 ``SelfGrowingRuntime``."""

    def __init__(
        self,
        obs_dim: int,
        action_space: Sequence[int],
        *,
        config: ControlConfig | None = None,
        kernel_config: KernelConfig | None = None,
        growth_config: GrowthConfig | None = None,
        stream: str = "v3_control",
    ) -> None:
        self.obs_dim = int(obs_dim)
        self.action_space = tuple(int(a) for a in action_space)
        self.cfg = config if config is not None else ControlConfig()
        self.rng = np.random.default_rng(self.cfg.seed)

        # Borrow v2 RidgeWorldModel directly for multi-step dynamics rollout!
        self.world_model = RidgeWorldModel(
            state_dim=self.obs_dim,
            action_space=self.action_space,
            ridge=1e-4,
            outcomes=False,
            history_dim=self.cfg.lag,
            select_history=(self.cfg.lag > 0),
        )
        self._transitions: List[StateTransition] = []
        self._world_fitted: bool = False

        # Running coordinate scale + World-Model causal controllability mask (zero physics knowledge!)
        self._obs_count: int = 0
        self._obs_mean = np.zeros(self.obs_dim, dtype=np.float64)
        self._obs_m2 = np.ones(self.obs_dim, dtype=np.float64)
        self._ctrl_mask = np.ones(self.obs_dim, dtype=np.float64)

        # v3 Self-Growing Hazard/Stability Engine over anonymous x0..x_{D-1}
        obs_names = [f"x{i}" for i in range(self.obs_dim)]
        kcfg = kernel_config if kernel_config is not None else KernelConfig(
            max_search_trials=160,
            max_active_ops=6,
            max_active_exprs=3,
            min_shadow_trials=8,
            min_shadow_mae_gain=0.02,
            trial_cost=0.001,
            lift_cost=0.04,
            eval_cost=0.0005,
        )
        gcfg = growth_config if growth_config is not None else GrowthConfig(
            enable_lifting=True,
            enable_coverage_nomination=True,
            enable_archive_wake=True,
            enable_experience_dispatch=True,
            enable_bidirectional_bridge=True,
            enable_local_revision=True,
            revision_budget=36,
            calibrate_linear=True,
            min_facts_to_study=24,
            study_cooldown=8,
            study_surprise_threshold=0.05,
            top_k_operands=min(self.obs_dim, 6),
            max_depth=2,
            min_holdout_rel_gain=0.12,
            history_window=96,
            min_ctx_trials=4,
        )
        self.risk_engine = SelfGrowingRuntime(
            obs_names,
            kernel_config=kcfg,
            growth_config=gcfg,
            stream=stream,
        )

        # Ensure rollout horizon sees deep enough past action lag using compact tail-hold macro-sequences
        eff_horizon = max(int(self.cfg.horizon), int(self.cfg.lag) + 6)
        decision_depth = min(eff_horizon, 5)
        tail_hold = eff_horizon - decision_depth
        all_seqs = [
            seq + (seq[-1],) * tail_hold
            for seq in product(self.action_space, repeat=decision_depth)
        ]
        if len(all_seqs) > self.cfg.max_rollout_seqs:
            idx = np.linspace(0, len(all_seqs) - 1, self.cfg.max_rollout_seqs, dtype=int)
            all_seqs = [all_seqs[i] for i in idx]
        self._action_seqs: Tuple[Tuple[int, ...], ...] = tuple(all_seqs)
        self.episodes_seen: int = 0
        self.total_steps: int = 0

    def _update_scale(self, obs: np.ndarray) -> None:
        self._obs_count += 1
        delta = obs - self._obs_mean
        self._obs_mean += delta / self._obs_count
        self._obs_m2 += delta * (obs - self._obs_mean)

    def _update_controllability_mask(self) -> None:
        """Measure multi-step action controllability per coordinate directly from fitted world_model.

        Filters out uncontrollable external clocks (e.g., elapsed time or constant-speed horizontal
        countdowns) that spuriously correlate with discounted terminal pain while offering zero
        control leverage. Strictly task-agnostic (zero physics hardcoding!).
        """
        if not self._world_fitted or len(self._transitions) < 8 or len(self.action_space) < 2:
            return
        std = np.sqrt(np.maximum(self._obs_m2 / max(self._obs_count, 1), 1e-4))
        sample_idx = np.linspace(0, len(self._transitions) - 1, min(16, len(self._transitions)), dtype=int)
        div = np.zeros(self.obs_dim, dtype=np.float64)
        rollout_steps = max(3, self.cfg.lag + 2)
        a_first, a_last = self.action_space[0], self.action_space[-1]
        for idx in sample_idx:
            tr = self._transitions[int(idx)]
            s_a = State(tr.state.vector.copy())
            s_b = State(tr.state.vector.copy())
            h_a = tr.history.copy() if len(tr.history) else np.zeros(0, dtype=np.float64)
            h_b = tr.history.copy() if len(tr.history) else np.zeros(0, dtype=np.float64)
            for _ in range(rollout_steps):
                s_a = self.world_model.predict(s_a, int(a_first), h_a)
                s_b = self.world_model.predict(s_b, int(a_last), h_b)
                if self.cfg.lag > 0:
                    if self.cfg.lag > 1:
                        h_a[:-1] = h_a[1:]
                        h_b[:-1] = h_b[1:]
                    h_a[-1] = float(a_first)
                    h_b[-1] = float(a_last)
            div += np.abs(s_a.vector - s_b.vector) / std
        div /= max(len(sample_idx), 1)
        max_div = float(np.max(div))
        if max_div > 1e-4:
            mask = (div >= 0.03 * max_div).astype(np.float64)
            if float(np.sum(mask)) >= 1.0:
                self._ctrl_mask = mask

    def _norm_obs(self, obs: np.ndarray) -> np.ndarray:
        std = np.sqrt(np.maximum(self._obs_m2 / max(self._obs_count, 1), 1e-4))
        return np.clip((obs - self._obs_mean) / std, -8.0, 8.0) * self._ctrl_mask

    def _eval_hazard(self, obs: np.ndarray) -> float:
        """Evaluate predicted failure hazard for an imagined state (grown expr if active, else v2 linear)."""
        zn = self._norm_obs(obs)
        if self.cfg.enable_growth:
            if self.risk_engine.store.active_exprs():
                nmap = {f"x{i}": float(zn[i]) for i in range(self.obs_dim)}
                val = self.risk_engine.executor.preview(nmap)
                if val is not None:
                    return val
        return float(self.risk_engine.kernel.predict_v2_baseline(zn))

    @staticmethod
    def filter_jump_transitions(transitions: Sequence[StateTransition]) -> List[StateTransition]:
        """Exclude discontinuous teleport/reset jump transitions from smooth world-model fitting.

        Strictly task-agnostic: detects step-delta outliers > 12x robust per-coordinate scale
        so smooth dynamics (e.g. velocity/height integration) are not corrupted by boundary resets.
        """
        n = len(transitions)
        if n < 24:
            return list(transitions)
        deltas = np.asarray(
            [np.abs(tr.next_state.vector - tr.state.vector) for tr in transitions], dtype=np.float64
        )
        med = np.median(deltas, axis=0)
        q75 = np.percentile(deltas, 75, axis=0)
        q25 = np.percentile(deltas, 25, axis=0)
        scale = np.maximum(np.maximum(med, q75 - q25), 1e-4)
        ratios = np.max(deltas / scale, axis=1)
        keep = [tr for tr, r in zip(transitions, ratios) if r <= 12.0]
        return keep if len(keep) >= max(int(0.75 * n), 16) else list(transitions)

    def _sample_explore_action(self) -> int:
        """Duty-cycle diverse exploration during cold-start so asymmetric actuators explore both walls."""
        if len(self.action_space) >= 2 and (not self._world_fitted or self.total_steps < self.cfg.cold_start_steps):
            mode = self.episodes_seen % 3
            if mode == 1:
                return int(self.action_space[0]) if self.rng.random() < 0.80 else int(self.action_space[-1])
            if mode == 2:
                return int(self.action_space[-1]) if self.rng.random() < 0.80 else int(self.action_space[0])
        return int(self.action_space[int(self.rng.integers(0, len(self.action_space)))])

    def select_action(self, obs: np.ndarray, action_history: Sequence[int], *, explore: bool = False) -> int:
        if not self._world_fitted or (explore and (self.total_steps < self.cfg.cold_start_steps or self.rng.random() < self.cfg.epsilon_explore)):
            return self._sample_explore_action()

        hist0 = np.asarray(action_history, dtype=np.float64) if self.cfg.lag > 0 else np.zeros(0, dtype=np.float64)
        best_a = self.action_space[0]
        best_cost = 1e18

        for seq in self._action_seqs:
            st = State(obs.copy())
            h = hist0.copy()
            cost = 0.0
            disc = 1.0
            for step_i, a in enumerate(seq):
                st = self.world_model.predict(st, int(a), h)
                # Only score post-lag states that the chosen action sequence can actually influence!
                if step_i >= self.cfg.lag:
                    cost += disc * self._eval_hazard(st.vector)
                    disc *= self.cfg.gamma
                if self.cfg.lag > 0:
                    if self.cfg.lag > 1:
                        h[:-1] = h[1:]
                    h[-1] = float(a)
            if cost < best_cost:
                best_cost = cost
                best_a = int(seq[0])
        return best_a

    def run_episode(self, env, *, max_steps: int = 500, train: bool = True) -> Dict[str, Any]:
        """Run one episode in ``env``; if ``train=True``, settle transitions & grow hazard rules."""
        obs = np.asarray(env.reset(), dtype=np.float64).reshape(-1)
        hist = deque([self.action_space[0]] * self.cfg.lag, maxlen=max(self.cfg.lag, 1))
        ep_obs: List[np.ndarray] = []
        ep_pains: List[float] = []
        ep_trans: List[StateTransition] = []
        total_dopamine = 0.0
        total_pain = 0.0
        steps = 0

        for step in range(max_steps):
            if train:
                self._update_scale(obs)
            h_arr = np.asarray(list(hist), dtype=np.float64) if self.cfg.lag > 0 else np.zeros(0, dtype=np.float64)
            action = self.select_action(obs, list(hist) if self.cfg.lag > 0 else (), explore=train)
            nxt, signal, done = env.step(action)
            nxt = np.asarray(nxt, dtype=np.float64).reshape(-1)

            ep_obs.append(obs)
            ep_pains.append(float(signal.pain))
            if train:
                ep_trans.append(
                    StateTransition(
                        state=State(obs),
                        action=int(action),
                        next_state=State(nxt),
                        signal=signal,
                        episode=self.episodes_seen,
                        step=step,
                        history=h_arr,
                    )
                )
            total_dopamine += float(signal.dopamine)
            total_pain += float(signal.pain)
            if self.cfg.lag > 0:
                hist.append(int(action))
            obs = nxt
            steps += 1
            if train:
                self.total_steps += 1
            if done:
                break

        if train:
            self.episodes_seen += 1
            self._transitions.extend(ep_trans)
            if len(self._transitions) > self.cfg.replay_window:
                self._transitions = self._transitions[-self.cfg.replay_window :]
            if len(self._transitions) >= max(self.obs_dim * 4, 24) and (
                not self._world_fitted or self.episodes_seen % self.cfg.refit_every_episodes == 0
            ):
                smooth = self.filter_jump_transitions(self._transitions)
                self.world_model.fit(smooth)
                self._world_fitted = True
                self._update_controllability_mask()

            if not self._world_fitted:
                return {
                    "steps": steps,
                    "dopamine": round(total_dopamine, 3),
                    "pain": round(total_pain, 3),
                    "active_hazard_exprs": [],
                }

            # Compute real discounted terminal-pain hazard targets for this episode (strictly post-episode!)
            n = len(ep_obs)
            hazards = np.zeros(n, dtype=np.float64)
            running = 0.0
            for t in range(n - 1, -1, -1):
                running = max(ep_pains[t], self.cfg.risk_discount * running)
                hazards[t] = running
            # Detect unexpected catastrophic termination (active rule predicted low hazard right before pain!)
            unexpected_catastrophe = (
                n > 0
                and ep_pains[-1] > 0.5
                and bool(self.risk_engine.store.active_exprs())
                and self._eval_hazard(ep_obs[-1]) < 0.45 * ep_pains[-1]
            )
            if unexpected_catastrophe:
                self.risk_engine._stagnation_steps = 0
                self.risk_engine._revise_failures_this_regime = 0
            # Subsample up to 16 informative frames (focus more tightly near unexpected catastrophe!)
            if n <= 16:
                idxs = list(range(n))
            else:
                n_tail = 10 if unexpected_catastrophe else 8
                n_head = 16 - n_tail
                tail = list(range(max(0, n - n_tail), n))
                head = np.linspace(0, max(0, n - n_tail - 1), n_head, dtype=int).tolist()
                idxs = sorted(set(head + tail))
            for t in idxs:
                zn = self._norm_obs(ep_obs[t])
                rec = self.risk_engine.predict(zn)
                self.risk_engine.settle(rec, float(hazards[t]))

        return {
            "steps": steps,
            "dopamine": round(total_dopamine, 3),
            "pain": round(total_pain, 3),
            "active_hazard_exprs": [be.expr.format() for be in self.risk_engine.store.active_exprs().values()],
        }

    def export_lifted_operators(self) -> List[LiftedOperator]:
        """Export parameter-slot LiftedOperators ONLY (zero concrete bound exprs or weights!)."""
        out: List[LiftedOperator] = []
        for op in self.risk_engine.store.op_pool.operators.values():
            if op.status in ("active", "archived") and op.counterexamples == 0:
                # The expression tree is immutable. Keep mutable usage counters local.
                out.append(replace(op))
        return out

    def import_lifted_operators(self, ops: Sequence[LiftedOperator]) -> int:
        """Transfer definitions only. Local bindings must still pass shadow verification."""
        runtime = self.risk_engine
        pool = runtime.store.op_pool
        kernel = runtime.kernel
        if not ops:
            return 0
        kernel.ensure_ready()
        ledger = kernel.ledger
        # Lifted names are local to the exporting system. Resolve nested calls only
        # against definitions in this batch, never by looking up a donor ID locally.
        signatures = {}
        ambiguous = set()
        for op in ops:
            key = (op.origin_ref.fact.stream, op.op_id)
            sig = op.canonical_signature()
            if signatures.setdefault(key, sig) != sig:
                ambiguous.add(key)
        local_ids: Dict[Tuple[str, str], str] = {}

        def rebind(node: ExprNode, stream: str) -> ExprNode:
            if node.kind != "call":
                return node
            name = node.value
            if name not in runtime.atomics:
                name = local_ids[stream, name]
                if name not in pool.operators:
                    raise KeyError(name)  # Already evicted by an earlier batch member.
            return ExprNode("call", name, tuple(rebind(arg, stream) for arg in node.args))

        added = 0
        pending = list(ops)
        # Resolve existing matches first when the batch could fill the entire pool.
        # Replaying an oversized export must not churn a full set of matching entries.
        limit = pool.max_active_ops + pool.max_archived_ops
        checking = min(len(pending), len(pool.operators)) >= limit
        matched = set()
        while pending:
            deferred = []
            for op in pending:
                stream = op.origin_ref.fact.stream
                try:
                    body = rebind(op.body, stream)
                except KeyError:
                    deferred.append(op)
                    continue
                local = pool.lookup_signature((op.arity, body.canonical_key()))
                if checking:
                    if local is None:
                        deferred.append(op)
                        continue
                    if local.status != "shadow":
                        matched.add(local.op_id)
                        if len(matched) == limit:
                            return 0
                if local is None:
                    if not pool.can_admit(body):
                        continue
                    # A fresh local address is required even if the streams have the
                    # same name. Donor provenance is audit data, never a credit edge.
                    serial = ledger.kind_count.get("import_operator", 0) + 1
                    op_id = f"TX_OP{serial:03d}"
                    while op_id in pool.operators:
                        serial += 1
                        op_id = f"TX_OP{serial:03d}"
                    origin = ledger.record(
                        kernel.fact_clock, "import", "import_operator",
                        phase="transfer", target=op_id, is_growth_origin=True,
                        parents=tuple(pool.operators[name].origin_ref for name in pool.direct_ids(body)),
                        details={"source_op_id": op.op_id, "source_ref": asdict(op.origin_ref)},
                    )
                    local = LiftedOperator(
                        op_id=op_id, arity=op.arity, body=body, origin_ref=origin.ref,
                        cost=op.cost, newborn_trials_remaining=runtime.gcfg.newborn_trials,
                    )
                    pool.register_shadow(local)
                    pool.promote(local.op_id)
                    added += 1
                key = (stream, op.op_id)
                if key not in ambiguous:
                    local_ids[key] = local.op_id
            if len(deferred) == len(pending):
                if not checking:
                    break  # Missing, ambiguous or cyclic dependencies cannot be transferred.
                checking = False
            pending = deferred
        return added
