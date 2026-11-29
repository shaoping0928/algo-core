import unittest

import numpy as np

from hierarchical_stage_guidance import HierarchicalStageGuidance


class HierarchicalStageGuidanceTest(unittest.TestCase):
    def test_parent_transition_precedes_child_selection_and_action_ranking(self):
        guide = HierarchicalStageGuidance()
        guide.roots = {0: 10, 1: 10, 2: 20, 3: 20, 4: 30}
        guide.state_counts = np.array([
            [0, 0, 6, 4, 20],
            [0, 0, 8, 30, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
        ])
        guide.action_counts = {
            (0, 7): np.array([0, 0, 4, 0, 2]),
            (0, 8): np.array([0, 0, 0, 4, 2]),
        }
        guide.pool_parent_counts()
        # The first leaf alone prefers parent 30. Its parent prefers 20.
        self.assertEqual(guide.goal(0), (20, 2, (2, 3)))
        self.assertEqual(guide.goal(1), (20, 3, (2, 3)))
        coarse, _ = guide.score(0, (7, 8, 9), fine_weight=0.0)
        refined, goal = guide.score(0, (7, 8, 9))
        self.assertAlmostEqual(coarse[7], coarse[8])
        self.assertGreater(refined[7], refined[8])
        self.assertNotIn(9, refined)
        self.assertEqual(goal["target_stage"], 2)
        self.assertEqual(guide.score(99, (7,)), ({}, None))
