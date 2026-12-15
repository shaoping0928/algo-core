from copy import deepcopy
from dataclasses import replace
import unittest

import numpy as np

from core.arch import RegisterConfig
from core.arch.decision_registers import DecisionRegisters
from core.arch.register_feedback import ResidualStats
from probes.register_impact import SelectedRegisters, assess, components, restrict, role
from tests.test_decision_registers import build, state


class ImpactTests(unittest.TestCase):
    def test_overlapping_changes_are_one_unit(self):
        links = {"a": {1, 2}, "b": {3, 4}, "c": {2, 3}, "d": {5, 6}}
        self.assertEqual(list(components(links)), [
            ({"a", "b", "c"}, {1, 2, 3, 4}), ({"d"}, {5, 6})])
        self.assertEqual(role(2, 2, {1, 2}, {2, 3}), "resident_both")

    def test_savings_on_movers_cannot_hide_losses_on_residents(self):
        # Each row has exactly one actual action. Two actions are supported
        # on repeat visits. A mover leaves 1 and joins 2.
        def row(x, z, action, y):
            return (x, z, "change" if x != z else None, action, y,
                    np.array([.6, .4]), np.array([.4, .6]) if x == z == 2
                    else np.array([.6, .4]))

        fit = [row(1, 1, 5, 0.), row(1, 2, 5, 1.),
               row(2, 2, 5, 0.), row(2, 2, 9, 0.)]
        held = [row(1, 1, 5, 0.)]*4 + fit[1:]
        selected, result = assess(fit, held, (5, 9))
        self.assertEqual(selected["ranking"], {"change"})
        self.assertEqual(selected["protected"], set())
        self.assertEqual(result["components"][0]["degraded"], 1)
        self.assertEqual(result["roles"]["resident_source"]["n"], 4)
        self.assertEqual(result["roles"]["resident_destination"]["n"], 2)
        self.assertEqual(result["roles"]["moved"]["n"], 1)
        # Four source residents gain .25 each, the mover ties, and
        # the destination resident taking action 5 loses .25.
        self.assertAlmostEqual(result["components"][0]["gain"], .75)
        selected, result = assess(fit, held[:-1], (5, 9))
        self.assertEqual(selected["ranking"], set())
        self.assertEqual(result["components"][0]["missing"], 1)
        selected, result = assess(fit, held[:5], (5, 9))
        self.assertEqual(result["components"][0]["missing"], 1)
        selected, result = assess(fit, held + [row(2, 2, 5, 1.)], (5, 9))
        self.assertEqual(selected["ranking"], set())
        self.assertEqual(result["components"][0]["conflicts"], 1)
        selected, result = assess(fit, held + [row(1, 2, 9, 1.)], (5, 9))
        self.assertEqual(selected["component"], set())
        self.assertEqual(result["components"][0]["unknown"], 1)

    def test_activation_uses_contents_and_is_episode_local(self):
        old = DecisionRegisters(RegisterConfig(second="adaptive", feedback="observe"),
                                [(0, 0)])
        a, b, c = [((0, 0, float(i)),) for i in (1, 2, 3)]
        old.retention = {a[0]: .5, b[0]: .3, c[0]: .4}
        new = deepcopy(old)
        new.config = replace(old.config, feedback="paired")
        new.feedback.conditioned[b, a] = {("q", 0): ResidualStats(3, 0.)}
        new.feedback.conditioned[b, c] = {("q", 0): ResidualStats(3, 1.2)}
        rule = SelectedRegisters(old, new, {(c, (a, b))})
        first, second = rule.episode(0), rule.episode(1)
        for i in (1, 2, 3):
            _, e = first.decide(state(i))
        self.assertEqual(e.evicted, 0)
        self.assertTrue(first.model.active)
        self.assertFalse(second.model.active)
        for i in (2, 1, 3):
            _, e = second.decide(state(i))
        self.assertFalse(second.model.active)
        self.assertEqual(e.evicted, 0)
        self.assertFalse(rule.active)
        with self.assertRaises(ValueError):
            rule.episode(2, seed=7)

    def test_refitted_policy_uses_its_own_head_and_no_extra_experience(self):
        old = build(RegisterConfig(second="adaptive", reinterpret=True, feedback="observe"))
        history = old.collect_round(60)
        new = deepcopy(old)
        new.value.state_map.config = replace(new.value.state_map.config, feedback="paired")
        train = old.fit(history)
        new.fit(history)
        trial = restrict(old, new, train, set())
        self.assertIs(trial.value, trial.policy.value)
        self.assertIsNot(trial.value, new.value)
        np.testing.assert_allclose(trial.value.weights, old.value.weights)
        trial.evaluate(3, 500)
        self.assertEqual(len(trial.experience_tree.frames), len(history))
