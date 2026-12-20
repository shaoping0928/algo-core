from __future__ import annotations

import unittest
import numpy as np

from core.arch.hierarchical_stage import HierarchicalStageController, ScopedEpisodeMemory
from core.arch.peer_knowledge import StandaloneRuleKB
from core.arch.peer_planner import TransitionRuleKB


class TestHierarchicalStage(unittest.TestCase):
    def test_scoped_episode_memory_prevents_cross_regime_hijacking(self) -> None:
        mem = ScopedEpisodeMemory(num_classes=20)
        # Scope 0 has 50 heavy repetitions of key ("s2", 3, 4) -> 10 (e.g. CrossWOZ dominant phrase)
        for _ in range(50):
            mem.record_long_term(0, [("s2", 3, 4)], target=10, also_global=True)
        # Scope 1 has 3 clean observations of the SAME key ("s2", 3, 4) -> 15 (e.g. Story phrase)
        for _ in range(3):
            mem.record_long_term(1, [("s2", 3, 4)], target=15, also_global=True)

        # Querying inside Scope 1 MUST return 15 (completely immune to Scope 0's 50x dominance!)
        p_s1 = mem.predict([("s2", 3, 4)], scope_id=1, allow_global_fallback=False)
        self.assertTrue(p_s1.has_evidence)
        self.assertEqual(p_s1.top1, 15)

        # Querying inside Scope 0 returns 10
        p_s0 = mem.predict([("s2", 3, 4)], scope_id=0, allow_global_fallback=False)
        self.assertEqual(p_s0.top1, 10)

        # Querying inside an unseen OOD Scope 2 with allow_global_fallback=False abstains instead of hijacking!
        p_s2 = mem.predict([("s2", 3, 4)], scope_id=2, allow_global_fallback=False)
        self.assertFalse(p_s2.has_evidence)

        # Within-episode short-term memory overrides long-term cleanly inside the SAME episode
        mem.record_short_term([("s2", 3, 4)], target=18)
        p_ep = mem.predict([("s2", 3, 4)], scope_id=0)
        self.assertEqual(p_ep.top1, 18)

    def test_multistage_handoff_transitions_across_stages_and_stops_cleanly(self) -> None:
        # Tokens: 1=START, 2/3=Stage0 body, 4/5=Stage1 body, 6/7=Stage2(terminal) body, 9=BOUNDARY
        V = 12
        kb = StandaloneRuleKB(num_classes=V, alpha=0.1)
        # Stage-conditioned rules (sub_stage 0 -> 2, 3, 9; sub_stage 1 -> 4, 5, 9; sub_stage 2 -> 6, 7, 9)
        rules = [
            ((("_sub", 0), ("t0", 1)), {2: 30}),
            ((("_sub", 0), ("t0", 2)), {3: 30}),
            ((("_sub", 0), ("t0", 3)), {9: 30}),
            ((("_sub", 1), ("t0", 9)), {4: 30}),
            ((("_sub", 1), ("t0", 4)), {5: 30}),
            ((("_sub", 1), ("t0", 5)), {9: 30}),
            ((("_sub", 2), ("t0", 9)), {6: 30}),
            ((("_sub", 2), ("t0", 6)), {7: 30}),
            ((("_sub", 2), ("t0", 7)), {9: 30}),
        ]
        for cond, tc in rules:
            kb.add_or_update_rule(cond, tc, validated_precision=0.98, validated_support=20, validated_gain_vs_prior=1.5)

        # Level-1/2 stage transition chain: (0, 0) -> (0, 1) -> (0, 2) [terminal]
        t_kb = TransitionRuleKB()
        for _ in range(5):
            t_kb.observe_transition((0, 0), 0, (0, 1))
            t_kb.observe_transition((0, 1), 0, (0, 2))

        ctrl = HierarchicalStageController(
            num_classes=V,
            scoped_kbs={0: kb},
            fallback_kb=kb,
            scoped_memory=ScopedEpisodeMemory(V),
            stage_transition_kb=t_kb,
            terminal_sub_stages={2},
            boundary_tokens={9},
            max_stage_len=10,
            min_stage_len=3,
        )

        def extract_fn(seq):
            t0 = int(seq[-1])
            return {"t0": t0}, [("s1", t0)]

        gen, traces = ctrl.generate_multistage(
            [1], extract_fn, init_macro_stage=0, init_sub_stage=0, max_stages=6, max_total_tokens=40, temperature=0.05,
        )
        # Must transition cleanly Stage 0 [2, 3, 9] -> Stage 1 [4, 5, 9] -> Stage 2 [6, 7, 9] and STOP!
        self.assertEqual(len(traces), 3)
        self.assertEqual([tr.sub_stage for tr in traces], [0, 1, 2])
        self.assertEqual(traces[0].generated_tokens, [2, 3, 9])
        self.assertEqual(traces[1].generated_tokens, [4, 5, 9])
        self.assertEqual(traces[2].generated_tokens, [6, 7, 9])
        self.assertIn("terminal_stage_completed", traces[2].handoff_reason)
        self.assertEqual(gen, [2, 3, 9, 4, 5, 9, 6, 7, 9])


if __name__ == "__main__":
    unittest.main()
