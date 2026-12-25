"""Unit tests for v3.10: Jump-Transition Filtering, Diverse Cold-Start & GrowthConfig.recommended()."""
from __future__ import annotations

import unittest
import numpy as np

from core.arch.types import Signal, State, StateTransition
from core.self_growing import (
    GrowthConfig,
    KernelConfig,
    SelfGrowingControlAgent,
    SelfGrowingRuntime,
)


class TestSelfGrowingControlV310(unittest.TestCase):
    def test_filter_jump_transitions_excludes_discontinuous_teleports(self) -> None:
        """Discontinuous jumps (e.g. pipe-reset teleports) are cleanly excluded from smooth dynamics."""
        rng = np.random.default_rng(7)
        transitions = []
        s = np.zeros(4, dtype=np.float64)
        for t in range(80):
            if t in (25, 55):
                # Huge discontinuous jump on coord 2 (teleport by +5.0 vs smooth delta ~0.05)
                nxt = s.copy()
                nxt[2] += 5.0
            else:
                nxt = s + rng.uniform(-0.05, 0.05, size=4)
            transitions.append(
                StateTransition(
                    state=State(s.copy()),
                    action=int(t % 2),
                    next_state=State(nxt.copy()),
                    signal=Signal(0.0, 0.0),
                    episode=0,
                    step=t,
                    history=np.zeros(0, dtype=np.float64),
                )
            )
            s = nxt

        filtered = SelfGrowingControlAgent.filter_jump_transitions(transitions)
        kept_steps = {tr.step for tr in filtered}
        self.assertNotIn(25, kept_steps)
        self.assertNotIn(55, kept_steps)
        self.assertGreaterEqual(len(filtered), 75)

    def test_recommended_preset_solves_deep_and_post_noise_law(self) -> None:
        """GrowthConfig.recommended() activates the full unified stack cleanly."""
        gcfg = GrowthConfig.recommended(top_k_operands=8, history_window=56)
        self.assertTrue(gcfg.enable_bidirectional_bridge)
        self.assertTrue(gcfg.enable_local_revision)
        self.assertTrue(gcfg.enable_memory_study_gate)

        rng = np.random.default_rng(19)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(10)],
            kernel_config=KernelConfig(max_search_trials=200, min_shadow_trials=4),
            growth_config=gcfg,
            stream="test_v310_rec",
        )
        # Pure noise 100 steps -> brand-new depth-4 law (x1*x2)+(x3*x4) 110 steps!
        for _ in range(100):
            x = rng.uniform(-2.0, 2.0, size=10)
            rt.settle(rt.predict(x), float(rng.normal(0.0, 2.0)))
        tail_errs = []
        for t in range(110):
            x = rng.uniform(-2.0, 2.0, size=10)
            y = float(x[1] * x[2] + x[3] * x[4])
            f = rt.predict(x)
            rt.settle(f, y)
            if t >= 85:
                tail_errs.append(abs(f.formal_pred - y))
        self.assertLess(float(np.mean(tail_errs)), 0.05)


if __name__ == "__main__":
    unittest.main()
