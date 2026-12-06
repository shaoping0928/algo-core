import unittest

import numpy as np

from core.arch import EdgeBank, FeatureGraph, meet, node_feature
from core.arch.toy import LineWalk


def chain():
    bank = EdgeBank()
    for pos in range(1, 4):
        bank.observe_transition(pos, pos + 1, action=1)
        bank.observe_transition(pos, pos - 1, action=0)
    bank.observe_association(1, 4)
    return bank


class FeatureGraphTests(unittest.TestCase):
    def test_meeting_uses_temporal_edges_and_builds_a_request(self):
        bank = chain()
        before = [edge.support for edge in bank.edges.values()]
        graph = FeatureGraph.from_edge_bank(bank, width=5)
        trace = meet(
            graph, node_feature(1), node_feature(4), depth=4, max_history=4,
        )
        self.assertTrue(trace.reached)
        self.assertAlmostEqual(trace.confidence, 1.0)
        self.assertIn(node_feature(4), trace.meetings)
        self.assertNotIn(node_feature(0), trace.meetings)
        self.assertIsNotNone(trace.request)
        self.assertEqual(trace.request.deadline, 4)
        self.assertTrue(trace.request.desired_mask[4])
        self.assertFalse(trace.request.desired_mask[0])
        self.assertEqual(before, [edge.support for edge in bank.edges.values()])
        self.assertEqual(len(graph.compositions), 1)

    def test_association_does_not_create_a_transition(self):
        bank = EdgeBank()
        bank.observe_association(1, 4)
        graph = FeatureGraph.from_edge_bank(bank, width=5)
        trace = meet(graph, node_feature(1), node_feature(4), depth=1)
        self.assertFalse(trace.reached)
        self.assertEqual(trace.confidence, 0.0)
        self.assertGreater(trace.unknown_mass, 0)

    def test_forward_keeps_a_dead_end_that_the_meeting_drops(self):
        bank = chain()
        graph = FeatureGraph.from_edge_bank(bank, width=5)
        forward = meet(
            graph, node_feature(1), node_feature(4), depth=1, mode="forward",
        )
        both = meet(
            graph, node_feature(1), node_feature(4), depth=1, mode="both",
        )
        self.assertTrue(any(step.feature == node_feature(0) for step in forward.forward))
        self.assertNotIn(node_feature(0), both.meetings)

    def test_reversed_edges_lose_the_goal(self):
        graph = FeatureGraph.from_edge_bank(chain(), width=5)
        real = meet(graph, node_feature(1), node_feature(4), depth=4)
        control = meet(graph.reversed(), node_feature(1), node_feature(4), depth=4)
        self.assertTrue(real.reached)
        self.assertFalse(control.reached)
        self.assertLess(control.confidence, real.confidence)

    def test_line_walk_holdout_prefers_real_edges(self):
        bank = EdgeBank()
        env = LineWalk(length=5, seed=0)
        for episode in range(30):
            env.seed = episode
            obs = env.reset()
            for _ in range(6):
                pos = int(np.argmax(obs))
                action = 1
                obs, signal, done = env.step(action)
                bank.observe_transition(pos, int(np.argmax(obs)), action=action)
                if done:
                    break
        graph = FeatureGraph.from_edge_bank(bank, width=5)
        real_hits = 0
        control_hits = 0
        control = graph.reversed()
        for start in (1, 2, 3):
            real_hits += int(meet(
                graph, node_feature(start), node_feature(4), depth=4,
            ).reached)
            control_hits += int(meet(
                control, node_feature(start), node_feature(4), depth=4,
            ).reached)
        self.assertEqual(real_hits, 3)
        self.assertLess(control_hits, real_hits)


if __name__ == "__main__":
    unittest.main()
