from __future__ import annotations

import unittest
import numpy as np

from core.arch.peer_planner import BidirectionalPeerPlanner, TransitionRuleKB


class TestPeerPlanner(unittest.TestCase):
    def test_action_mask_filters_direct_demands_and_later_steps(self) -> None:
        planner = BidirectionalPeerPlanner()
        kb = planner.transition_kb
        kb.observe_transition((0,), 1, (9,))
        kb.observe_transition((0,), 0, (1,))
        kb.observe_transition((1,), 1, (9,))
        res = planner.plan((0,), [(9,)], [0], use_neural=False)
        self.assertFalse(res.meeting_found)
        self.assertEqual(res.best_action, 0)
        empty = planner.plan((0,), [(9,)], [], use_neural=False)
        self.assertIsNone(empty.best_action)
        self.assertFalse(empty.meeting_found)
        self.assertEqual(empty.forward_nodes_expanded + empty.backward_nodes_expanded, 0)

        kb.observe_transition((1,), 0, (2,))
        kb.observe_transition((2,), 0, (9,))
        res = planner.plan((0,), [(9,)], [0], max_forward_depth=1, max_backward_depth=2)
        self.assertTrue(res.meeting_found)
        self.assertEqual(res.action_plan, [0, 0, 0])
        self.assertEqual(res.state_plan, [(0,), (1,), (2,), (9,)])

    def test_count_expansions_after_an_early_meeting(self) -> None:
        planner = BidirectionalPeerPlanner()
        for s, a, ns in [(0, 0, 9), (0, 1, 1), (1, 1, 2), (2, 1, 3)]:
            planner.transition_kb.observe_transition((s,), a, (ns,))
        res = planner.plan((0,), [(9,)], [0, 1], use_neural=False, max_backward_depth=1)
        self.assertEqual(res.action_plan, [0])
        self.assertEqual(res.backward_nodes_expanded, 1)
        self.assertEqual(res.forward_nodes_expanded, 3)

    def test_pending_states_have_no_reserved_names_or_unverified_meetings(self) -> None:
        planner = BidirectionalPeerPlanner()
        planner.transition_kb.observe_transition((0,), 3, ("FAIL",))
        planner.transition_kb.observe_transition(("FAIL",), 1, (9,))
        planner.transition_kb.observe_transition((0,), 0, (9,))
        result = planner.plan((0,), [(9,)], [0, 1], pending_actions=[3])
        self.assertEqual(result.state_plan, [("FAIL",), (9,)])
        self.assertEqual(result.best_action, 1)
        unknown = planner.plan((0,), [(9,)], [0, 1], pending_actions=[3, 2])
        self.assertFalse(unknown.meeting_found)
        self.assertEqual(unknown.chosen_source, "fallback")

    def _build_two_route_world(self, *, bridge_broken: bool = False):
        """6-step two-route graph:
        Route A (short, 4 steps): (0,) -a0-> (1,) -a0-> (2,) -a0-> (3,) -a0-> (9,) [GOAL]
        Route B (detour, 5 steps): (0,) -a1-> (4,) -a1-> (5,) -a1-> (6,) -a1-> (7,) -a1-> (9,) [GOAL]
        When bridge_broken=True, (1,) -a0-> loops back to (1,) instead of reaching (2,)!
        """
        trans = {
            ((0,), 0): (1,),
            ((1,), 0): (1,) if bridge_broken else (2,),
            ((2,), 0): (3,),
            ((3,), 0): (9,),
            ((0,), 1): (4,),
            ((4,), 1): (5,),
            ((5,), 1): (6,),
            ((6,), 1): (7,),
            ((7,), 1): (9,),
        }
        return trans

    def test_bidirectional_meeting_nn_off_and_efficiency(self) -> None:
        planner = BidirectionalPeerPlanner(step_cost=0.05, goal_reward=1.0)
        trans = self._build_two_route_world(bridge_broken=False)
        for _ in range(3):
            for (s, a), ns in trans.items():
                planner.observe_real_transition(s, a, ns, use_neural=False)

        # Bidirectional (fwd=2, bwd=2) solves 4-step path cleanly with NN completely OFF!
        res_bi = planner.plan(
            (0,), [(9,)], [0, 1],
            max_forward_depth=2, max_backward_depth=2,
            use_neural=False, allow_backward=True,
        )
        self.assertTrue(res_bi.meeting_found)
        self.assertEqual(res_bi.action_plan, [0, 0, 0, 0])
        self.assertEqual(res_bi.state_plan[-1], (9,))
        self.assertGreater(res_bi.demands_generated, 2)
        self.assertEqual(res_bi.meeting_state, (2,))

        # Forward-only at same depth=2 CANNOT even reach the 4-step goal!
        res_fwd_short = planner.plan(
            (0,), [(9,)], [0, 1],
            max_forward_depth=2, max_backward_depth=0,
            use_neural=False, allow_backward=False,
        )
        self.assertFalse(res_fwd_short.meeting_found)

    def test_regime_shift_overcomes_overconfident_poisoned_neural_model_and_swaps_cleanly(self) -> None:
        planner = BidirectionalPeerPlanner(step_cost=0.05, goal_reward=1.0)
        trans_p1 = self._build_two_route_world(bridge_broken=False)
        for _ in range(4):
            for (s, a), ns in trans_p1.items():
                planner.observe_real_transition(s, a, ns, use_neural=False)

        # Poisoned/stale Phase-1 neural world model: ALWAYS predicts old Route A with 98% confidence!
        def stale_nn(s, a, n_s, reg_fn):
            p = np.full(n_s, 0.02 / max(n_s - 1, 1), dtype=np.float64)
            old_ns = trans_p1.get((s, a), s)
            idx = planner.transition_kb._known_states.get(old_ns, 0)
            p[idx] = 0.98
            return p

        # Phase-2 shift: bridge breaks! Feed real feedback on broken edge (1, 0 -> 1) WITHOUT touching stale_nn!
        for _ in range(6):
            planner.observe_real_transition((1,), 0, (1,), neural_predictor=stale_nn, use_neural=True)
            # Also confirm Route B edges still work
            planner.observe_real_transition((0,), 1, (4,), neural_predictor=stale_nn, use_neural=True)

        # Now plan with stale_nn STILL active (and still 98% confident in broken bridge!)
        res_detour = planner.plan(
            (0,), [(9,)], [0, 1],
            max_forward_depth=3, max_backward_depth=3,
            neural_predictor=stale_nn, use_neural=True, allow_backward=True,
        )
        self.assertTrue(res_detour.meeting_found)
        self.assertEqual(res_detour.best_action, 1)
        self.assertEqual(res_detour.action_plan, [1, 1, 1, 1, 1])

        # Export independent JSON knowledge, reload, and attach an adversarial neural heuristic -> still takes detour!
        blob = planner.export_knowledge_json()
        reloaded = BidirectionalPeerPlanner.from_knowledge_json(blob)
        res_swap = reloaded.plan(
            (0,), [(9,)], [0, 1],
            max_forward_depth=3, max_backward_depth=3,
            neural_heuristic=lambda s, a: 10.0 if a == 0 else -10.0,  # Adversarial heuristic pushes broken route!
            use_neural=True, allow_backward=True,
        )
        self.assertTrue(res_swap.meeting_found)
        self.assertEqual(res_swap.best_action, 1)
        self.assertEqual(res_swap.action_plan, [1, 1, 1, 1, 1])

    def test_pending_actions_lag_rollout_plans_from_effective_future_state(self) -> None:
        # World: (0,) -a0-> (1,) -a0-> (2,) -a1-> (9,) [GOAL]; from (2,), a0 goes to (8,) dead-end!
        # With lag=2 and pending=[0, 0] already in flight from s=(0,):
        # the effective state when new action executes is s_eff=(2,), so best_action MUST be 1 (not 0)!
        pl = BidirectionalPeerPlanner(step_cost=0.05, goal_reward=1.0)
        edges = [((0,), 0, (1,)), ((1,), 0, (2,)), ((2,), 1, (9,)), ((2,), 0, (8,)), ((8,), 0, (8,))]
        for _ in range(4):
            for s, a, ns in edges:
                pl.observe_real_transition(s, a, ns, use_neural=False)
        res = pl.plan(
            (0,), [(9,)], [0, 1],
            max_forward_depth=2, max_backward_depth=2,
            pending_actions=[0, 0],
            use_neural=False,
        )
        self.assertTrue(res.meeting_found)
        self.assertEqual(res.best_action, 1)


if __name__ == "__main__":
    unittest.main()
