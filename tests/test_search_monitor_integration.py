"""Only executed forecasts earn evidence, including exploratory actions."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from core.arch import SearchMonitorConfig, SystemConfig, build_search_system
from core.arch.experience_tree import ExperienceTree
from core.arch.types import Signal


class ActionWorld:
    obs_dim = 1
    action_space = (0, 1)

    def __init__(self, seed):
        self.step_count = 0

    def reset(self):
        self.step_count = 0
        return np.array([0.])

    def step(self, action):
        self.step_count += 1
        # Report termination only through the explicit environment flag.
        return np.array([float(self.step_count)]), Signal(dopamine=float(action)), self.step_count == 4


class BrokenWorld(ActionWorld):
    def step(self, action):
        raise RuntimeError("action failed")


def make_system(monitor, *, frame_window=0, episode_steps=4, stage_wiring=False, **kwargs):
    config = SystemConfig(max_episode_steps=episode_steps, horizon=2, epsilon=0.,
                          stage_wiring=stage_wiring,
                          experience_tree=True, experience_frame_window=frame_window, seed=38)
    return build_search_system(ActionWorld, config, search_monitor=monitor, node_circuit_gpu=False,
                               n_trees=3, ensemble_rounds=1, beam_width=3, **kwargs)


def decide(system, x, control):
    system.planner.search_monitor.control = control
    with system.evaluation_mode():
        history = np.zeros(0)
        state = system.state(np.array([float(x)]), history)
        system.policy.act(state, history=history)
        return system.policy.last_plan


class SearchMonitorIntegrationTests(unittest.TestCase):
    def test_shadow_leaves_training_and_decisions_unchanged(self):
        base = make_system(None)
        shadow = make_system(SearchMonitorConfig())
        monitor = shadow.planner.search_monitor
        for system in (base, shadow):
            warm = system.collect_round(64)
            self.assertFalse(any("search_feedback" in row.info for row in warm))
            system.fit(warm)
        self.assertEqual(monitor.report()["settled"], 0)
        np.testing.assert_array_equal(shadow.world.weights, base.world.weights)
        expected, rows = base.collect_round(24), shadow.collect_round(24)
        self.assertEqual([row.action for row in rows], [row.action for row in expected])
        self.assertEqual(shadow.policy.last_plan.cost, base.policy.last_plan.cost)
        self.assertTrue(all("search_feedback" not in row.info for row in expected))
        self.assertEqual(monitor.report()["settled"], 24)
        self.assertEqual(monitor.report()["planned"], 24)
        self.assertTrue(all(not r.info["search_feedback"]["controlled"] for r in rows))

    def test_exploration_terminals_and_truncation_credit_only_executed_actions(self):
        system = make_system(SearchMonitorConfig(control=True))
        monitor = system.planner.search_monitor
        system.fit(system.collect_round(64))
        system.behavior.epsilon = 1.
        rows = system.collect_round(26)
        self.assertEqual({r.action for r in rows}, {0, 1})
        self.assertEqual(sum(r.signal.done for r in rows), 6)
        self.assertEqual(monitor.report()["episodes"], 7)
        self.assertEqual(monitor.report()["planned"], 0)
        self.assertEqual(monitor.report()["settled"], len(rows))
        self.assertEqual(len(monitor.kernel.feedback), 2 * len(rows))
        for row in rows:
            record = row.info["search_feedback"]
            self.assertFalse(record["planned"])
            self.assertFalse(record["controlled"])
            self.assertEqual(record["action"], row.action)
            self.assertEqual(record["reward"]["actual"], row.signal.dopamine)
            self.assertEqual(record["done"]["actual"], float(row.step == 3))
            self.assertAlmostEqual(record["reward"]["prediction"], row.action, delta=.1)
        self.assertTrue(all(r.info["search_feedback"]["reward"]["mode"] == 0 for r in rows[:4]))
        system.behavior.epsilon = 0.
        row, = system.collect_round(1)
        record = row.info["search_feedback"]
        plan = system.policy.last_plan
        self.assertTrue(record["planned"] and record["controlled"])
        self.assertEqual(record["reward"]["mode"], 2)
        for name in ("reward", "done"):
            self.assertEqual(record[name]["mode"], plan.components[f"monitor_{name}_mode"])
        self.assertEqual(monitor.report()["planned"], 1)
        self.assertEqual(monitor.report()["settled"], 27)

    def test_tied_actions_change_only_after_obtaining_evidence(self):
        system = make_system(SearchMonitorConfig())
        system.fit(system.collect_round(64))
        monitor = system.planner.search_monitor
        for x in range(4):
            shadow, active = decide(system, x, False), decide(system, x, True)
            self.assertEqual(active.first_action, shadow.first_action)
            self.assertEqual(active.components["monitor_controlled"], 0)
        for row in system.collect_round(4):
            self.assertTrue(row.info["search_feedback"]["planned"])
            self.assertFalse(row.info["search_feedback"]["controlled"])
        system.behavior.epsilon = 1.
        system.collect_round(20)
        shadow, active = decide(system, 0, False), decide(system, 0, True)
        self.assertEqual(active.cost, shadow.cost)
        self.assertEqual((shadow.first_action, active.first_action), (0, 1))
        self.assertEqual(active.components["monitor_reward_mode"], 2)
        self.assertEqual(monitor.report()["settled"], 24)
        self.assertEqual(monitor.report()["planned"], 4)

    def test_explicit_path_retains_order_but_masks_unverified_signals(self):
        for options in (dict(path_tie_break=True), dict(value_aggregation="path"),
                        dict(value_aggregation="path", value_weight=0.)):
            with self.subTest(**options):
                system = make_system(SearchMonitorConfig(), **options)
                system.fit(system.collect_round(64))
                plans = [decide(system, x, True) for x in range(4)]
                # Reference the requested path ordering with both heads silenced.
                self.assertTrue(np.any(system.world.signal_weights))
                system.world.signal_weights.fill(0.)
                for x, plan in enumerate(plans):
                    expected = decide(system, x, False)
                    self.assertEqual(plan.first_action, expected.first_action)
                    self.assertEqual(plan.cost, expected.cost)
                    self.assertEqual(plan.components["edge_return"], 0.)
                    self.assertEqual(plan.components["survival"], 1.)

    def test_stage_wrapper_retains_search_credit_only_for_unchanged_actions(self):
        system = make_system(SearchMonitorConfig(control=True), stage_wiring=True)
        system.fit(system.collect_round(64))
        monitor = system.planner.inner.search_monitor
        system.behavior.epsilon = 1.
        system.collect_round(24)
        system.behavior.epsilon = 0.
        kept, = system.collect_round(1)
        plan = system.policy.last_plan
        record = kept.info["search_feedback"]
        self.assertFalse(plan.components["changed"])
        self.assertTrue(record["planned"] and record["controlled"])
        self.assertEqual(plan.components["monitor_controlled"], 1)
        self.assertEqual(plan.components["monitor_tied_actions"], record["tied_actions"])
        self.assertEqual(record["tied_actions"], 2)
        for i, name in enumerate(("reward", "done")):
            self.assertEqual(plan.search_observation.modes[i], record[name]["mode"])
            self.assertEqual(plan.components[f"monitor_{name}_mode"], record[name]["mode"])

        # With tied outer Q estimates the stage planner chooses 0 over the
        # inner planner's reward-supported action 1.
        system.value.q_values = lambda state: np.zeros(2)
        changed, = system.collect_round(1)
        plan = system.policy.last_plan
        record = changed.info["search_feedback"]
        self.assertEqual((plan.components["local_action"], changed.action), (1, 0))
        self.assertIsNone(plan.search_observation)
        self.assertFalse(any(key.startswith("monitor_") for key in plan.components))
        self.assertFalse(record["planned"])
        self.assertFalse(record["controlled"])
        self.assertEqual(record["tied_actions"], 0)
        self.assertEqual(record["action"], changed.action)
        self.assertAlmostEqual(record["reward"]["prediction"], changed.action, delta=.1)
        self.assertEqual(monitor.report()["planned"], 1)
        self.assertEqual(monitor.report()["settled"], 26)

    def test_refit_frozen_evaluation_and_failed_steps_do_not_settle(self):
        system = make_system(SearchMonitorConfig(control=True), episode_steps=3)
        monitor = system.planner.search_monitor
        warm = system.collect_round(60)
        system.fit(warm)
        rows = system.collect_round(9)
        self.assertEqual(monitor.report()["episodes"], 3)
        self.assertFalse(any(r.signal.done for r in rows))
        old = monitor.report()
        system.fit(warm + rows)
        system.evaluate(worlds=2)
        system.env_factory = BrokenWorld
        with self.assertRaisesRegex(RuntimeError, "action failed"):
            system.collect_round(1)
        self.assertEqual(monitor.report(), old)
        self.assertEqual(len(monitor.kernel.feedback), 18)
        system.env_factory = ActionWorld
        system.collect_round(1)
        self.assertEqual(monitor.report()["settled"], 10)
        system.reset_run_state()
        self.assertEqual(monitor.report()["settled"], 0)
        self.assertFalse(monitor.kernel.feedback)
        self.assertNotIn("search_feedback", system.collect_round(1)[0].info)

    def test_tree_owns_forecasts_across_eviction_and_checkpoint(self):
        system = make_system(SearchMonitorConfig(), frame_window=2)
        system.fit(system.collect_round(64))
        tree = system.experience_tree
        row, = system.collect_round(1)
        idx = len(tree.frames) - 1
        record = row.info["search_feedback"]
        expected = json.loads(json.dumps(record, allow_nan=False))
        record["reward"]["actual"] = -99.
        self.assertEqual(tree.frames[idx].search_feedback, expected)
        system.collect_round(4)
        self.assertEqual(tree.frames[idx].search_feedback, expected)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tree.json"
            tree.save(path)
            restored = ExperienceTree.load(path)
        self.assertEqual(restored.frames[idx].search_feedback, expected)
        self.assertIsNone(restored.frames[0].search_feedback)
