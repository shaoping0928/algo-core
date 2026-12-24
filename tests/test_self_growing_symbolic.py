"""Unit tests for v3.2 SymbolicSelfGrowingRuntime (multi-guard pointers, rarity-first
anti-starvation, F1 freeze, F4 shadow precision gate, F5 archive wake & royalty credit)."""
from __future__ import annotations

import random
import unittest

from core.self_growing import SymbolicConfig, SymbolicPointerRule, SymbolicSelfGrowingRuntime


class TestSelfGrowingSymbolic(unittest.TestCase):
    def test_multi_guard_pointer_resolves_3_and_4_point_patterns(self) -> None:
        # Record has ambiguous 2-char prefix "北京" twice ("北京欢乐谷", "北京海洋馆"),
        # only a 3-point match (anchor + 2 guards) disambiguates "北京海" -> "洋"!
        rec1 = tuple("推荐北京欢乐谷游玩")
        rec2 = tuple("推荐北京海洋馆游玩")
        r2 = SymbolicPointerRule(query_offset=-1, memory_offset=1, guards=((-2, -1),))
        r3 = SymbolicPointerRule(query_offset=-1, memory_offset=1, guards=((-3, -2), (-2, -1)))
        ctx = tuple("我想去北京海")
        self.assertEqual(r2.resolve(ctx, (rec1, rec2)), "洋")
        self.assertEqual(r3.resolve(ctx, (rec1, rec2)), "洋")
        # Now make 2-char "京海" ambiguous across two records, only 3-char "北京海" unique!
        rec3 = tuple("南京海滩")
        self.assertIsNone(r2.resolve(ctx, (rec1, rec2, rec3)))
        self.assertEqual(r3.resolve(ctx, (rec1, rec2, rec3)), "洋")

    def test_rarity_first_induction_solves_header_binding_zero_shot_unseen(self) -> None:
        rt = SymbolicSelfGrowingRuntime(
            SymbolicConfig(window=8, max_guards=2, min_shadow_trials=3, min_precision=0.80, max_active_rules=8),
            stream="test_sym_header",
        )
        rng = random.Random(7)
        for ep in range(60):
            e1, e2 = 100 + ep * 4, 101 + ep * 4
            vs = [500 + ep * 4 + k for k in range(4)]
            a1, a2 = rng.sample((10, 11, 12), 2)
            b1, b2 = rng.sample((10, 11, 12), 2)
            recs = ((e1, 1, a1, 2, vs[0], a2, 2, vs[1], 3), (e2, 1, b1, 2, vs[2], b2, 2, vs[3], 3))
            ctx, ans = ((4, e1, a1, 2), vs[0]) if rng.random() < 0.5 else ((4, e1, a2, 2), vs[1])
            f = rt.predict(ctx, recs, baseline=None, freeze=True)
            rt.settle(f, ans)

        # Evaluate frozen on 30 brand-new UNSEEN entity/value IDs
        ok = 0
        for ep in range(30):
            e1, e2 = 9000 + ep * 4, 9001 + ep * 4
            vs = [9500 + ep * 4 + k for k in range(4)]
            a1, a2 = rng.sample((10, 11, 12), 2)
            b1, b2 = rng.sample((10, 11, 12), 2)
            recs = ((e1, 1, a1, 2, vs[0], a2, 2, vs[1], 3), (e2, 1, b1, 2, vs[2], b2, 2, vs[3], 3))
            ctx, ans = ((4, e1, a1, 2), vs[0]) if rng.random() < 0.5 else ((4, e1, a2, 2), vs[1])
            if rt.predict(ctx, recs, baseline=None, freeze=False).formal_pred == ans:
                ok += 1
        self.assertEqual(ok, 30)
        self.assertGreater(len(rt.active_rules()), 0)

    def test_f1_causal_freeze_enforced_on_symbolic_runtime(self) -> None:
        rt = SymbolicSelfGrowingRuntime(stream="test_f1_sym")
        f = rt.predict((1, 2), ((1, 2, 3),), freeze=True)
        with self.assertRaises(RuntimeError):
            rt.predict((1, 2), ((1, 2, 3),), freeze=True)
        rt.settle(f, 3)


if __name__ == "__main__":
    unittest.main()
