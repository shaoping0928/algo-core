"""Check the optional operation observer through both system factories."""
import unittest

import numpy as np

from core.arch import RegisterConfig, StageRecallConfig, SystemConfig
from core.arch.factory import build_reference_q_system, build_search_system
from core.arch.toy import CueDelayWalk
from tests.test_arch_action_contrast import make_bridge
from tests.test_stage_recall import Stream


def cue_system(enabled):
    return build_reference_q_system(
        lambda seed: CueDelayWalk(seed, delay=5),
        SystemConfig(seed=41, epsilon=.35, experience_tree=True, monitor_operations=enabled),
        registers=RegisterConfig(self_observed_control=True, slots=2, budget=2, exploration=.25),
    )


class OperationSystemTests(unittest.TestCase):
    def test_register_observation_is_passive_and_resets(self):
        base, observed = cue_system(False), cue_system(True)
        self.assertIsNone(base.operation_monitor)
        self.assertIsNone(observed.beam_monitor)
        monitor = observed.operation_monitor
        training = [[], []]
        for _ in range(3):
            for system, history in zip((base, observed), training):
                history.extend(system.collect_round(96))
                system.fit(history)
            before = monitor.report()
            scores = [system.evaluate(worlds=16, seed_base=8000, details=True)
                      for system in (base, observed)]
            self.assertEqual(before, monitor.report())
            np.testing.assert_array_equal(scores[0]["world_net_returns"], scores[1]["world_net_returns"])
            np.testing.assert_array_equal(base.value.weights, observed.value.weights)
        for original, row in zip(*training):
            self.assertEqual(original.action, row.action)
            self.assertEqual(original.info["register_step"], row.info["register_step"])
        gains = [row.info["register_self_supervised_gain"] for row in training[1]
                 if row.info["register_step"].read and row.info["register_self_supervised_gain"] is not None]
        report = monitor.report()
        self.assertEqual(report["frames"], 288)
        reads = report["register_read"]
        self.assertGreater(reads["count"], 0)
        self.assertGreater(reads["unscored"], 0)
        self.assertEqual(reads["count"], len(gains))
        self.assertAlmostEqual(reads["gain_sum"], sum(gains))
        self.assertEqual(len(monitor.kernel.feedback), len(gains))
        observed.reset_run_state()
        self.assertEqual(observed.operation_monitor.report()["frames"], 0)
        self.assertFalse(observed.operation_monitor.kernel.feedback)
        observed.collect_round(1)
        self.assertEqual(observed.operation_monitor.report()["frames"], 1)

    def test_stage_recall_requires_executed_path_and_post_commit_audit(self):
        config = SystemConfig(max_episode_steps=3, horizon=1, stage_search=True,
                              epsilon=0., monitor_operations=True)
        for shadow in (False, True):
            with self.subTest(shadow=shadow):
                system = build_search_system(
                    Stream, config, stage_recall=StageRecallConfig(shadow_only=shadow),
                    node_circuit_gpu=False, n_trees=3, ensemble_rounds=1)
                system.fit(system.collect_round(24))
                # Isolate a known demand with a missing successor prediction.
                # The real planner still selects every action and reads memory.
                system.world.weights.fill(0.)
                target = make_bridge().demand
                system.stage_bridge.plan_stage = lambda source: target
                rows = system.collect_round(24)
                monitor = system.operation_monitor
                self.assertIs(monitor.kernel, system.planner.search_monitor.kernel)
                report = monitor.report()["stage_recall"]
                actual = [r.info["stage_recall_audit"] for r in rows
                          if r.info.get("stage_recall", {}).get(r.action)]
                self.assertGreater(report["queries"], 0)
                self.assertEqual(report["count"], len(actual))
                self.assertEqual(report["gain_sum"], sum(a["baseline_loss"] - a["prediction_loss"]
                                                         for a in actual))
                if shadow:
                    self.assertFalse(actual)
                else:
                    self.assertGreater(report["positive"], 0)
                system.evaluate(worlds=2)
                self.assertEqual(report, monitor.report()["stage_recall"])
