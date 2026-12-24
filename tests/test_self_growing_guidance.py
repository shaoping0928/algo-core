"""Unit tests for v3.4 Guidance Pillars: CooccurrenceGraph, Salient Zero-Crossing Slice & Online Coarse->Fine."""
from __future__ import annotations

import unittest
import numpy as np

from core.self_growing import (
    CooccurrenceGraph,
    GrowthConfig,
    KernelConfig,
    SelfGrowingRuntime,
)


class TestSelfGrowingGuidance(unittest.TestCase):
    def test_cooccurrence_graph_highlights_causal_pair_in_64d_space(self) -> None:
        rng = np.random.default_rng(7)
        names = [f"x{i}" for i in range(64)]
        cg = CooccurrenceGraph(names)
        for _ in range(180):
            x = rng.uniform(-2.0, 2.0, size=64)
            y = float(x[11] * x[29])
            cg.update(x, abs(y))
        top_nodes = cg.top_salient_names(k=6)
        top_pairs = [(a, b) for a, b, _ in cg.top_cooccurring_pairs(k=5)]
        self.assertIn("x11", top_nodes)
        self.assertIn("x29", top_nodes)
        self.assertIn(("x11", "x29"), top_pairs)

    def test_salient_zero_slice_solves_non_injective_b2c_sq(self) -> None:
        """B2c: y = sq(x2*x4 + x5) where inner term changes sign -> solved via salient zero-crossing slice!"""
        rng = np.random.default_rng(22)
        rt = SelfGrowingRuntime(
            [f"x{i}" for i in range(12)],
            kernel_config=KernelConfig(max_search_trials=240, min_shadow_trials=4),
            growth_config=GrowthConfig(enable_bidirectional_bridge=True, top_k_operands=10, history_window=60),
            stream="test_b2c_salient",
        )
        tail_errs = []
        for t in range(120):
            x = rng.uniform(-2.0, 2.0, size=12)
            y = float((x[2] * x[4] + x[5]) ** 2)
            f = rt.predict(x)
            rt.settle(f, y)
            if t >= 90:
                tail_errs.append(abs(f.formal_pred - y))
        self.assertLess(float(np.mean(tail_errs)), 0.05)


if __name__ == "__main__":
    unittest.main()
