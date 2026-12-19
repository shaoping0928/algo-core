"""Control review compares decisions on the same root before a single real step."""
from copy import copy
import unittest
from unittest.mock import patch

import numpy as np

from core.arch.control_review import review_control
from tests.test_reflection_system import trained_system
from tests.test_world_rule_review import trained


class ControlAttributionTests(unittest.TestCase):
    def test_return_difference_without_action_changes_cannot_authorize(self):
        run = lambda seed, on: (float(on), True, 0, 4 * int(on))
        report = review_control(run, seed_base=1, pairs_per_window=2)
        for w in report["windows"]:
            self.assertGreater(w["lower_bound"], 0.)
            self.assertEqual((w["controlled_steps"], w["intervention_steps"]), (0, 8))
            self.assertFalse(w["approved"])
        for invalid in (0, False, -1, 2.5):
            with self.assertRaises(ValueError):
                review_control(lambda seed, on: (1., True, int(on), invalid if on else 0),
                               seed_base=1, pairs_per_window=2)

    def test_world_and_monitor_may_intervene_without_changing_an_action(self):
        world, _ = trained()
        monitor, _ = trained_system()
        monitor.world.predict_batch = lambda s, a, h, **kw: a[:, None].astype(float)
        for system, review in ((world, world.review_world_rule_control),
                               (monitor, monitor.review_search_control)):
            with self.subTest(review=review.__name__):
                episodes = []
                factory = system.env_factory

                def count(seed):
                    env = factory(seed)
                    episodes.append(env)
                    return env

                plan = system.policy.last_plan
                before = system.planner.stage_decisions
                frames = len(system.experience_tree.frames)
                # The action preferred by the intervention remains unsafe.
                with patch.object(type(system.value), "decision_batch",
                                  lambda self, x, **kw: (x[:, 0], x[:, 0])), \
                        patch.object(system, "env_factory", count):
                    result = review(seed_base=17200, pairs_per_window=2)
                self.assertFalse(result["approved"])
                for w in result["windows"]:
                    self.assertEqual((w["intervention_steps"], w["controlled_steps"]), (8, 0))
                self.assertEqual([env.step_count for env in episodes], [4] * 8)
                self.assertIs(system.policy.last_plan, plan)
                self.assertEqual(system.planner.stage_decisions, before)
                self.assertEqual(len(system.experience_tree.frames), frames)

    def test_same_prefix_includes_history_and_predecision_cooldown(self):
        system, _ = trained()
        seen = []
        original = type(system.planner).plan

        def trace(planner, state, world, value, objective, actions, history, **kwargs):
            control = world.rule_bank.control
            seen.append((control.allowed(), planner._stage_cooldown_left,
                         tuple(state.as_array()), tuple(history)))
            result = original(planner, state, world, value, objective, actions, history, **kwargs)
            planner._stage_cooldown_left = 5
            return result

        with patch.object(type(system.planner), "plan", trace):
            report = system.review_world_rule_control(seed_base=17400, pairs_per_window=2)
        self.assertTrue(report["approved"])
        self.assertEqual(len(seen), 32 + 16)
        for i, (on, *prefix) in enumerate(seen):
            if on:
                self.assertEqual(seen[i + 1], (False, *prefix))
        self.assertEqual(sum(w["controlled_steps"] for w in report["windows"]), 16)

    def test_shallow_world_copy_reuses_device_without_rebinding_shared_rules(self):
        system, _ = trained()
        model = system.world
        handle = model.gpu = object()
        with patch.object(model.rule_bank, "restore_associations") as restore:
            shadow = copy(model)
        self.assertIs(shadow.gpu, handle)
        self.assertIs(shadow.weights, model.weights)
        restore.assert_not_called()
