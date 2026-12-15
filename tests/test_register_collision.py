from dataclasses import replace
import unittest

import numpy as np

from core.arch import RegisterConfig
from probes.register_collision import (
    compare, complete, cross_fit, encodings, fit_targets, summary_mean, summary_probe,
)
from tests.test_decision_registers import build


class CollisionTests(unittest.TestCase):
    def setUp(self):
        self.m = build(RegisterConfig(second="adaptive", reinterpret=True,
                                      feedback="observe"))
        self.train = self.m.fit(self.m.collect_round(72))
        self.v = self.m.value
        self.mapping = self.v.state_map
        self.paths = [self.mapping.reinterpret(path) for path in complete(self.train)]

    def test_no_post_action_information_in_keys(self):
        path = self.paths[0]
        keys = encodings(path, self.mapping)
        last = path[-1]
        event = last.state.info["register_view"]
        changed = replace(last.state, info={**last.state.info,
                          "register_view": replace(event, retained=())})
        path[-1] = replace(last, state=changed, action=1-last.action,
                           next_state=path[0].state, signal=path[0].signal)
        self.assertEqual(keys, encodings(path, self.mapping))

    def test_unseen_refinement_falls_back_to_same_action(self):
        path = self.paths[0]
        changed = list(path)
        row = path[-2]
        event = replace(row.state.info["register_view"], query=((99, 0, 4.),))
        changed[-2] = replace(row, state=replace(row.state, info={**row.state.info,
                              "register_view": event}))
        unseen = path[:-1] + [replace(path[-1], action=1-path[-1].action)]
        results = compare([path], [changed, unseen], self.v)
        self.assertEqual(results["unsupported"], 1)
        self.assertEqual(results["lag1_fallback"], 1)
        self.assertEqual(results["lag1_sq"], results["read_sq"])

    def test_final_targets_and_same_design_cross_fit(self):
        projected = self.mapping.reinterpret(self.train)
        targets = fit_targets(self.v, projected)
        self.assertEqual(targets[-1], self.v._reward(projected[-1].signal))
        state = projected[-1].state
        results = cross_fit(self.v, self.v, self.train, self.mapping.transform(state))
        for q in results.values():
            np.testing.assert_allclose(q, self.v.q_values(state), atol=1e-8)
        self.v.tau = 1.
        with self.assertRaises(ValueError):
            fit_targets(self.v, projected)

    def test_mean_excludes_decision_and_omit_excludes_every_copy(self):
        path = self.paths[0]
        np.testing.assert_allclose(summary_mean(path),
                                   np.mean([r.state.vector for r in path[:-1]], axis=0))
        stats = summary_probe([path, path], [path], self.v)
        self.assertEqual(stats["unseen_missing"], 1)
        self.assertEqual(stats["linear_missing"], 0)
