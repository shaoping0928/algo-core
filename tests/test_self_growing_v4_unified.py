"""Unit tests for v4.0 Minimal Unified Self-Growing Substrate (F1-F5 + E1-E6 Emergence)."""
from __future__ import annotations

import unittest
import numpy as np

from core.arch.types import Signal
from core.self_growing.v4 import (
    UnifiedControlAgent,
    UnifiedControlConfig,
    UnifiedSelfGrowingAgent,
)


class _SimplePolarityControlEnv:
    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.state = np.zeros(2, dtype=np.float64)
        self._ep = 0
        self.polarity = 1.0

    def reset(self) -> np.ndarray:
        x0 = float(self.rng.uniform(-0.85, 0.85))
        mag = float(self.rng.uniform(0.0, 0.4)) if (self._ep % 2 == 0) else float(self.rng.uniform(1.35, 1.55))
        self._ep += 1
        x1 = float(self.rng.choice([-1.0, 1.0]) * mag)
        self.state = np.array([x0, x1], dtype=np.float64)
        return self.state.copy()

    def step(self, action: int):
        u = 1.0 if int(action) == 1 else -1.0
        x0, x1 = float(self.state[0]), float(self.state[1])
        x0_next = x0 + 0.12 * np.sign(x0 + 1e-6) + self.polarity * 0.45 * u * (1.0 - x1 * x1)
        self.state = np.array([x0_next, x1], dtype=np.float64)
        failed = abs(x0_next) > 2.0
        return self.state.copy(), Signal(dopamine=0.0 if failed else 1.0, pain=1.0 if failed else 0.0), failed


class TestV4MinimalUnifiedSubstrate(unittest.TestCase):
    def test_f1_causal_freeze_violation_raises(self) -> None:
        ag = UnifiedSelfGrowingAgent(["x0", "x1"], ("y",), seed=0)
        f1 = ag.predict([1.0, 2.0])
        with self.assertRaises(RuntimeError):
            ag.predict([3.0, 4.0])
        ag.settle(f1, 1.0)

    def test_pure_noise_zero_false_promotions_and_learns_idle(self) -> None:
        rng = np.random.default_rng(101)
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(10)], ("y",), seed=1, stream="v4_test_noise")
        for _ in range(100):
            x = rng.normal(0.0, 1.0, size=10)
            ag.settle(ag.predict(x), float(rng.normal(0.0, 1.0)))
        self.assertEqual(len(ag.graph.active_nodes("y")), 0)
        probs = ag.scheduler.action_probs("y")
        self.assertGreater(probs["idle"], max(probs[k] for k in ("compose", "branch", "wire_prev", "tune")))

    def test_sparse_64d_bilinear_emergence(self) -> None:
        rng = np.random.default_rng(202)
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(64)], ("y",), seed=2, stream="v4_test_64d")
        tail = []
        for t in range(150):
            x = rng.uniform(-1.5, 1.5, size=64)
            rep = ag.settle(ag.predict(x), float(x[7] * x[41]))
            if t >= 120:
                tail.append(rep["formal_errs"]["y"])
        self.assertLess(float(np.mean(tail)), 0.05)

    def test_conditional_branch_and_multilayer_cross_head_sharing(self) -> None:
        # Conditional branch via general `branch` edit
        rng = np.random.default_rng(303)
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("y",), seed=3, stream="v4_test_branch")
        tail = []
        for t in range(140):
            x = rng.uniform(-2.0, 2.0, size=6)
            y = float(x[1] ** 2) if x[0] < 0.0 else float(-abs(x[1]))
            rep = ag.settle(ag.predict(x), y)
            if t >= 110:
                tail.append(rep["formal_errs"]["y"])
        self.assertLess(float(np.mean(tail)), 0.05)

        # Cross-head concept sharing & F3 royalty inside ONE unified graph
        rng2 = np.random.default_rng(505)
        ag2 = UnifiedSelfGrowingAgent(["s0", "s1", "s2", "a"], ("dx0", "pain"), seed=5, stream="v4_test_xhead")
        tail_p = []
        for t in range(150):
            s0, s1, s2 = rng2.uniform(-1.5, 1.5, size=3)
            a = float(rng2.choice([-1.0, 1.0]))
            dx0 = float(0.6 * s0 * a)
            pain = float(dx0 ** 2 + 0.5 * s2)
            tmap = {"dx0": dx0} if t < 50 else {"dx0": dx0, "pain": pain}
            rep = ag2.settle(ag2.predict([s0, s1, s2, a]), tmap)
            if t >= 120:
                tail_p.append(rep["formal_errs"]["pain"])
        self.assertLess(float(np.mean(tail_p)), 0.05)
        dx0_ids = set(ag2.graph.active_nodes("dx0").keys())
        self.assertTrue(any(any(d in dx0_ids for d in nd.deps) for nd in ag2.graph.active_nodes("pain").values()))
        self.assertGreater(sum(ag2.graph.nodes[nid].royalty_gain for nid in dx0_ids), 0.0)

    def test_zero_template_stateful_wire_prev_emerges_on_accum_and_scale_guard(self) -> None:
        # Accumulator
        rng = np.random.default_rng(411)
        ag = UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("y",), seed=1, stream="v4_test_acc")
        s, tail = 0.0, []
        for t in range(120):
            x = rng.uniform(-1.0, 1.0, size=6)
            s += float(x[1])
            rep = ag.settle(ag.predict(x), s)
            if t >= 95:
                tail.append(rep["formal_errs"]["y"])
        self.assertLess(float(np.mean(tail)), 0.05)

        # Scale drift with x0 == 0 traps (native Tape when=GUARD)
        rng2 = np.random.default_rng(431)
        ag2 = UnifiedSelfGrowingAgent([f"x{i}" for i in range(4)], ("y",), seed=1, stream="v4_test_scale")
        k, tail2 = 2.5, []
        for t in range(130):
            if t > 0 and t % 30 == 0:
                k = -2.0 if k > 0 else 3.0
            x = rng2.uniform(-1.5, 1.5, size=4)
            if t % 17 == 10:
                x[0] = 0.0
            rep = ag2.settle(ag2.predict(x), float(k * x[0]))
            if t >= 95 and (t % 30 != 0):
                tail2.append(rep["formal_errs"]["y"])
        self.assertLess(float(np.mean(tail2)), 0.05)

    def test_unified_control_and_emergent_system1_reflex(self) -> None:
        env = _SimplePolarityControlEnv(seed=601)
        ag = UnifiedControlAgent(
            obs_dim=2,
            action_space=(0, 1),
            config=UnifiedControlConfig(horizon=2, cold_start_steps=40, seed=1),
            stream="v4_test_ctrl",
        )
        for _ in range(35):
            ag.run_episode(env, max_steps=120, train=True)
        eval_eps = [ag.run_episode(env, max_steps=120, train=False) for _ in range(8)]
        mean_steps = float(np.mean([r["steps"] for r in eval_eps]))
        self.assertGreaterEqual(mean_steps, 80.0)


if __name__ == "__main__":
    unittest.main()
