"""A useful forecast may guide search only after a separate control review."""
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import SearchMonitorConfig, Signal, SystemConfig, build_search_system
from core.arch.search_monitor import ACTION
from core.arch.search_reflection import RoutingProposal
from tests.test_search_monitor_integration import ActionWorld, BrokenWorld, make_system


def trained_system():
    system = make_system(SearchMonitorConfig(reflection=True))
    warm = system.collect_round(64)
    system.fit(warm)
    rows = system.collect_round(64)
    return system, warm + rows


class ReversingWorld(ActionWorld):
    """Both arms experience a reversal in the second review window."""

    def __init__(self, seed):
        super().__init__(seed)
        self.reverse = seed >= 7204

    def step(self, action):
        obs, signal, done = super().step(action)
        if self.reverse:
            signal = Signal(dopamine=1. - signal.dopamine)
        return obs, signal, done


class ReflectionSystemTests(unittest.TestCase):
    def test_opt_in_enables_factual_monitoring_only_for_this_system(self):
        with self.assertRaises(ValueError):
            SearchMonitorConfig(reflection=True, control=True)
        config = SystemConfig(seed=38, max_episode_steps=4, horizon=2)
        system = build_search_system(ActionWorld, config, node_circuit_gpu=False,
                                     search_monitor=SearchMonitorConfig(reflection=True))
        self.assertFalse(config.experience_tree or config.monitor_operations)
        self.assertIsNotNone(system.experience_tree)
        monitor = system.planner.search_monitor
        self.assertIsNotNone(monitor.reflection)
        self.assertIs(system.operation_monitor.kernel, monitor.kernel)
        self.assertIs(system.beam_monitor.kernel, monitor.kernel)
        self.assertIsNone(make_system(SearchMonitorConfig()).planner.search_monitor.reflection)

    def test_only_new_commits_supply_feedback_and_unverified_rules_cannot_control(self):
        base = make_system(None)
        system = make_system(SearchMonitorConfig(reflection=True), frame_window=2)
        monitor = system.planner.search_monitor
        for learner in (base, system):
            warm = learner.collect_round(64)
            learner.fit(warm)
        self.assertEqual(monitor.reflection.report()["settled"], 0)
        np.testing.assert_array_equal(system.world.weights, base.world.weights)
        # A discovery window and just one validation window cannot promote.
        rows = system.collect_round(32)
        self.assertFalse(any(monitor.reflection.report()["active"].values()))
        cold = system.review_search_control(seed_base=6100, pairs_per_window=2)
        self.assertFalse(cold["approved"])
        self.assertFalse(cold["ledger"])
        rows += system.collect_round(32)
        expected = base.collect_round(64)
        self.assertEqual([row.action for row in rows], [row.action for row in expected])
        self.assertTrue(all(not row.info["search_feedback"]["controlled"] for row in rows))
        report = monitor.reflection.report()
        self.assertEqual(report["settled"], 64)
        self.assertTrue(any(report["active"].values()))
        self.assertIsNone(monitor.reflection.approved_version)
        for name in ("reward", "done"):
            self.assertEqual(monitor.kernel.stats("reflection." + name).feedback_count, 64)
        # Ordinary evaluation, a failed step and refitting old rows cannot
        # contribute fresh labels to the internal rules.
        scores = system.evaluate(worlds=2, seed_base=6200, details=True)
        self.assertEqual(scores["world_net_returns"], [0., 0.])
        self.assertEqual(monitor.reflection.report(), report)
        system.env_factory = BrokenWorld
        with self.assertRaisesRegex(RuntimeError, "action failed"):
            system.collect_round(1)
        self.assertEqual(monitor.reflection.report(), report)
        system.env_factory = ActionWorld
        system.fit(warm + rows)
        self.assertEqual(monitor.reflection.report()["settled"], 64)
        system.reset_run_state()
        self.assertEqual(monitor.reflection.report()["settled"], 0)
        self.assertIsNone(monitor.reflection.approved_version)

    def test_positive_review_can_guide_frozen_search_until_collection_or_fit(self):
        for change, seed in (("collect", 7100), ("fit", 7150)):
            with self.subTest(change=change):
                system, history = trained_system()
                monitor = system.planner.search_monitor
                before = monitor.reflection.report()
                frames = len(system.experience_tree.frames)
                review = system.review_search_control(seed_base=seed, pairs_per_window=2)
                self.assertTrue(review["approved"])
                self.assertEqual(review["version"], system.world.signal_version)
                self.assertEqual(monitor.reflection.approved_version, review["version"])
                self.assertEqual([row["seed"] for row in review["ledger"]], list(range(seed, seed + 8)))
                self.assertEqual(len(review["windows"]), 2)
                self.assertTrue(all(row["lower_bound"] > 0 for row in review["windows"]))
                with self.assertRaises(ValueError):
                    system.evaluate(worlds=2, seed_base=seed + 7)
                scores = system.evaluate(worlds=2, seed_base=seed + 10, details=True)
                self.assertTrue(all(x > 0 for x in scores["world_net_returns"]))
                self.assertEqual(len(system.experience_tree.frames), frames)
                after = monitor.reflection.report()
                for key in ("settled", "active", "forecast_gain", "context"):
                    self.assertEqual(after[key], before[key])
                if change == "collect":
                    row, = system.collect_round(1)
                    self.assertFalse(row.info["search_feedback"]["controlled"])
                    with self.assertRaises(RuntimeError):
                        system.review_search_control(seed_base=seed + 20, pairs_per_window=2)
                else:
                    system.fit(history)
                    with self.assertRaises(ValueError):
                        system.review_search_control(seed_base=seed + 7, pairs_per_window=2)
                self.assertIsNone(monitor.reflection.approved_version)

    def test_reversed_second_window_keeps_learned_rules_in_shadow(self):
        system, _ = trained_system()
        reflection = system.planner.search_monitor.reflection
        before = reflection.report()
        system.evaluate(worlds=2, seed_base=7400)
        for used in (system.config.seed, 7399):
            with self.assertRaises(ValueError):
                system.review_search_control(seed_base=used, pairs_per_window=2)
        system.env_factory = ReversingWorld
        review = system.review_search_control(seed_base=7200, pairs_per_window=2)
        self.assertEqual([w["approved"] for w in review["windows"]], [True, False])
        self.assertLess(review["windows"][1]["mean_gain"], 0.)
        self.assertFalse(review["approved"])
        self.assertIsNone(reflection.approved_version)
        with self.assertRaises(RuntimeError):
            system.review_search_control(seed_base=7250, pairs_per_window=2)
        self.assertEqual(reflection.report()["active"], before["active"])
        self.assertEqual(reflection.report()["settled"], before["settled"])
        system.env_factory = ActionWorld
        scores = system.evaluate(worlds=2, seed_base=7300, details=True)
        self.assertEqual(scores["world_net_returns"], [0., 0.])

    def test_validation_worlds_remain_reserved_after_run_reset(self):
        system, _ = trained_system()
        first = system.config.seed + system._episode_counter
        system.review_search_control(seed_base=first, pairs_per_window=2)
        system.reset_run_state()
        with self.assertRaises(ValueError):
            system.evaluate(worlds=1, seed_base=first)
        with patch.object(system, "env_factory", wraps=ActionWorld) as factory:
            system.collect_round(5)
        self.assertEqual([args[0][0] for args in factory.call_args_list], [first + 8, first + 9])

    def test_identical_explicit_path_is_not_an_intervention(self):
        system, _ = trained_system()
        system.planner.path_tie_break = True
        reflection = system.planner.search_monitor.reflection
        proposal = RoutingProposal(reflection.context, ((0., 1.), (0., 1.)), (ACTION, ACTION))
        with patch.object(reflection, "preview", return_value=proposal):
            report = system.review_search_control(seed_base=8800, pairs_per_window=2)
        self.assertFalse(report["approved"])
        self.assertEqual([w["controlled_steps"] for w in report["windows"]], [0, 0])

    def test_inputs_latched_before_action_and_no_credit_after_failure(self):
        system = make_system(SearchMonitorConfig(reflection=True))
        system.fit(system.collect_round(64))
        monitor = system.planner.search_monitor
        reflection = monitor.reflection
        rows = system.collect_round(8)
        context = [row.info["search_feedback"]["reflection"]["context"] for row in rows]
        self.assertEqual(context[:4], [(0.,) * len(context[0])] * 4)
        self.assertEqual(context[4:], [context[4]] * 4)
        self.assertGreater(context[4][2], 0.)
        self.assertEqual(context[4][4], 4.)
        self.assertEqual(system.experience_tree.frames[-1].search_feedback["reflection"]["context"], context[-1])

        def fail(action):
            self.assertTrue(all(r.pending is not None for r in reflection.learners.values()))
            raise RuntimeError("step failed")

        with patch.object(ActionWorld, "step", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "step failed"):
                system.collect_round(1)
        for learner in reflection.learners.values():
            self.assertIsNone(learner.pending)
            self.assertEqual(learner.clock, 8)
        self.assertEqual(reflection.settled, 8)

    def test_failed_review_releases_trial_control_and_cannot_be_retried(self):
        system, _ = trained_system()
        reflection = system.planner.search_monitor.reflection
        before = reflection.report()

        def fail_treatment_only(seed):
            if reflection.allowed(system.world.signal_version):
                return BrokenWorld(seed)
            return ActionWorld(seed)

        system.env_factory = fail_treatment_only
        with self.assertRaisesRegex(RuntimeError, "action failed"):
            system.review_search_control(seed_base=7500, pairs_per_window=2)
        self.assertFalse(reflection.allowed(system.world.signal_version))
        self.assertEqual(reflection.report(), before)
        system.env_factory = ActionWorld
        with self.assertRaises(RuntimeError):
            system.review_search_control(seed_base=7600, pairs_per_window=2)
        with self.assertRaises(ValueError):
            system.evaluate(worlds=1, seed_base=7507)
