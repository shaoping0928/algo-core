"""Unit tests for v3.14 DerivedNode Concept Crystallization & SelfGrowingWorldModel."""
from __future__ import annotations

import unittest
import numpy as np

from core.arch.provenance import FactRef
from core.arch.reference import RidgeWorldModel
from core.arch.types import Signal, State, StateTransition
from core.self_growing import (
    BoundExpression,
    ControlConfig,
    ExprNode,
    GrowthConfig,
    KernelConfig,
    SelfGrowingControlAgent,
    SelfGrowingRuntime,
    SelfGrowingWorldModel,
    UnifiedNodeStore,
)


class _NonlinearBilinearControlEnv:
    """Nonlinear quadratic-polarity control world where per-action linear RidgeWorldModel is blind.

    State: [x0 (position to keep inside [-2, 2]), x1 (continuous field in [-1.45, 1.45])]
    Dynamics:
      x0' = x0 + 0.45 * (2*a - 1) * (1.0 - sq(x1))
      x1' = x1 (slowly changing or resampled across episodes; symmetric so E[(1-x1^2)*x1] == 0!)
    Even per-action linear RidgeWorldModel sees ~0 linear slope wrt x1, whereas SelfGrowingWorldModel
    discovers the exact quadratic/gated action physics select(lt(a, 0.5), ...) over sq(s1) and stabilizes!
    """

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(2, dtype=np.float64)
        self._ep = 0

    def reset(self) -> np.ndarray:
        x0 = float(self.rng.uniform(-0.9, 0.9))
        # Alternate inner (|x1|<=0.4) and outer (|x1|>=1.35) zones so eval fairly tests both polarities!
        mag = float(self.rng.uniform(0.0, 0.4)) if (self._ep % 2 == 0) else float(self.rng.uniform(1.35, 1.55))
        self._ep += 1
        x1 = float(self.rng.choice([-1.0, 1.0]) * mag)
        self.state = np.array([x0, x1], dtype=np.float64)
        return self.state.copy()

    def step(self, action: int):
        u = 1.0 if int(action) == 1 else -1.0
        x0, x1 = float(self.state[0]), float(self.state[1])
        x0_next = x0 + 0.14 * np.sign(x0 + 1e-6) + 0.45 * u * (1.0 - x1 * x1)
        self.state = np.array([x0_next, x1], dtype=np.float64)
        failed = abs(x0_next) > 2.0
        sig = Signal(dopamine=0.0 if failed else 1.0, pain=1.0 if failed else 0.0)
        return self.state.copy(), sig, failed


class TestSelfGrowingConceptsAndWorldModel(unittest.TestCase):
    def test_derived_concept_crystallizes_and_accelerates_phase2_composition(self) -> None:
        """Phase 1 learns x0*x1 -> crystallizes d0 -> Phase 2 reuses d0 to solve sq(x0*x1) + x3."""
        rng = np.random.default_rng(17)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(6)],
            kernel_config=KernelConfig(max_search_trials=160, min_shadow_trials=5),
            growth_config=GrowthConfig.recommended(history_window=56),
            stream="test_v314_concepts",
        )
        # Phase 1: y = x0 * x1 -> promotes rule & crystallizes concept d0 = mul(x0, x1)
        for _ in range(70):
            x = rng.uniform(-1.5, 1.5, size=6)
            rt.settle(rt.predict(x), float(x[0] * x[1]))
        self.assertTrue(len(rt.store.active_derived_names()) >= 1)
        d0_name = rt.store.active_derived_names()[0]

        # Phase 2: y = sq(x0 * x1) + x3 -> reuses d0 directly as add(sq(d0), x3) on Tape!
        tail_errs = []
        for t in range(110):
            x = rng.uniform(-1.5, 1.5, size=6)
            y = float((x[0] * x[1]) ** 2 + x[3])
            rep = rt.settle(rt.predict(x), y)
            if t >= 80:
                tail_errs.append(rep["formal_err"])

        self.assertLess(float(np.mean(tail_errs)), 0.02)
        d0_spec = rt.store.derived_nodes[d0_name]
        # Verify concept node was genuinely reused in Phase 2 and earned real live credit!
        reused = any(
            isinstance(be.expr, ExprNode) and d0_name in be.expr.referenced_vars()
            for be in rt.store.bound_exprs.values()
        )
        self.assertTrue(reused)
        self.assertGreater(d0_spec.uses, 0)
        self.assertGreater(d0_spec.net_gain, 0.0)

    def test_derived_concept_homeostasis_archives_idle_and_protects_in_use(self) -> None:
        """UnifiedNodeStore enforces max_derived_nodes while protecting concepts referenced by active rules."""
        store = UnifiedNodeStore(("x0", "x1", "x2", "x3"), max_derived_nodes=2)
        x0, x1, x2, x3 = (ExprNode("var", f"x{i}") for i in range(4))
        c0 = store.promote_derived_concept(ExprNode("call", "mul", (x0, x1)), FactRef("t", 1).op("s", 0), initial_gain=0.5)
        c1 = store.promote_derived_concept(ExprNode("call", "mul", (x1, x2)), FactRef("t", 2).op("s", 0), initial_gain=0.1)
        self.assertIsNotNone(c0)
        self.assertIsNotNone(c1)
        # Mark c0 as referenced by an active rule so it is protected even if uses == 0
        be = BoundExpression("E1", ExprNode("call", "sq", (ExprNode("var", c0.name),)), FactRef("t", 3).op("s", 0), status="active")
        store.register_bound_expr(be)
        # Promote a third concept -> c1 (idle, lowest gain) must be archived, c0 stays active!
        c2 = store.promote_derived_concept(ExprNode("call", "mul", (x2, x3)), FactRef("t", 4).op("s", 0), initial_gain=0.8)
        self.assertIsNotNone(c2)
        self.assertEqual(set(store.active_derived_names()), {c0.name, c2.name})
        self.assertEqual(store.derived_nodes[c1.name].status, "archived")

    def test_derived_concepts_zero_created_on_pure_noise(self) -> None:
        rng = np.random.default_rng(107)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(6)],
            kernel_config=KernelConfig(max_search_trials=160, min_shadow_trials=5),
            growth_config=GrowthConfig.recommended(history_window=48),
            stream="test_v314_noise_concepts",
        )
        for _ in range(100):
            x = rng.normal(0.0, 1.0, size=6)
            rt.settle(rt.predict(x), float(rng.normal(0.0, 1.0)))
        self.assertEqual(len(rt.store.derived_nodes), 0)

    def test_self_growing_world_model_learns_bilinear_and_piecewise_contact_dynamics(self) -> None:
        """SelfGrowingWorldModel keeps linear Ridge on linear coords and grows exact rules on nonlinear/contact coords."""
        rng = np.random.default_rng(23)
        transitions = []
        for t in range(160):
            s0 = float(rng.uniform(-2.0, 2.0))
            s1 = float(rng.uniform(-2.0, 2.0))
            a = int(rng.choice([-1, 1]))
            # Coord 0: purely linear; Coord 1: bilinear a*s0; Coord 2: piecewise contact switch on s0 < 0
            s2 = float(rng.uniform(-1.5, 1.5))
            ns0 = s0 + 0.5 * s1 + 0.2 * a
            ns1 = s1 + 0.6 * a * s0
            ns2 = s2 + (0.5 * (s1 ** 2) if s0 < 0.0 else -0.5 * abs(s1))
            transitions.append(
                StateTransition(
                    state=State(np.array([s0, s1, s2])),
                    action=a,
                    next_state=State(np.array([ns0, ns1, ns2])),
                    signal=Signal(0.0, 0.0),
                    episode=0,
                    step=t,
                    history=np.zeros(0),
                )
            )

        tr, te = transitions[:120], transitions[120:]
        lin = RidgeWorldModel(state_dim=3, action_space=(-1, 1), ridge=1e-4, outcomes=False)
        lin.fit(tr)
        sg = SelfGrowingWorldModel(state_dim=3, action_space=(-1, 1), ridge=1e-4, outcomes=False)
        sg.fit(tr)

        lin_err = np.mean([np.abs(t.next_state.vector - lin.predict(t.state, t.action, t.history).vector) for t in te], axis=0)
        sg_err = np.mean([np.abs(t.next_state.vector - sg.predict(t.state, t.action, t.history).vector) for t in te], axis=0)

        # Coord 0 stayed pure linear (not in coord_rules); Coord 1 & 2 grown and >5x more accurate than linear Ridge!
        self.assertNotIn(0, sg.coord_rules)
        self.assertIn(1, sg.coord_rules)
        self.assertIn(2, sg.coord_rules)
        self.assertLess(sg_err[0], 1e-4)
        self.assertLess(sg_err[1], lin_err[1] * 0.15)
        self.assertLess(sg_err[2], lin_err[2] * 0.25)

    def test_control_agent_with_growing_world_model_solves_bilinear_sign_flip_world(self) -> None:
        """On a bilinear polarity-flip control world, RidgeWorldModel fails while SelfGrowingWorldModel stabilizes."""
        env_lin = _NonlinearBilinearControlEnv(seed=7)
        ag_lin = SelfGrowingControlAgent(
            obs_dim=2,
            action_space=(0, 1),
            config=ControlConfig(horizon=4, lag=0, enable_growth=True, use_growing_world_model=False, cold_start_steps=80, seed=7),
            stream="ctrl_lin_bi",
        )
        for _ in range(35):
            ag_lin.run_episode(env_lin, max_steps=120, train=True)
        lin_steps = [ag_lin.run_episode(env_lin, max_steps=120, train=False)["steps"] for _ in range(10)]

        env_sg = _NonlinearBilinearControlEnv(seed=7)
        ag_sg = SelfGrowingControlAgent(
            obs_dim=2,
            action_space=(0, 1),
            config=ControlConfig(horizon=4, lag=0, enable_growth=True, use_growing_world_model=True, cold_start_steps=80, seed=7),
            stream="ctrl_sg_bi",
        )
        for _ in range(35):
            ag_sg.run_episode(env_sg, max_steps=120, train=True)
        sg_steps = [ag_sg.run_episode(env_sg, max_steps=120, train=False)["steps"] for _ in range(10)]

        # Linear RidgeWorldModel solves only 1 polarity (~61.6/120, fails outer episodes in <=10 steps);
        # SelfGrowingWorldModel discovers the quadratic/gated polarity physics and stabilizes BOTH (~120/120).
        self.assertGreater(float(np.mean(sg_steps)), float(np.mean(lin_steps)) * 1.8)
        self.assertGreaterEqual(float(np.mean(sg_steps)), 100.0)
        self.assertLessEqual(int(min(lin_steps)), 15)
        self.assertGreaterEqual(int(min(sg_steps)), 80)


if __name__ == "__main__":
    unittest.main()
