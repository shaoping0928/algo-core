"""Only an executed progress intervention can qualify for stage control."""
import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import SearchMonitorConfig, Signal, SystemConfig, WindowMemory, build_search_system
from core.arch.stage_bridge import StageMacroEdge
from core.arch.stage_forecast import StageForecastConfig
from core.arch.stage_progress import ProgressEvidence
from core.arch.stage_recall import StageRecallConfig
from core.arch.stage_values import ArrivalValue
from tests.test_search_monitor_integration import ActionWorld, BrokenWorld


def make_system(*, mode="validated", cap=4, **options):
    return build_search_system(
        ActionWorld, SystemConfig(seed=19, horizon=2, max_episode_steps=cap, experience_tree=True),
        stage_search=True, stage_value_mode=mode, memory=WindowMemory(1, 2),
        step_stride=1, node_circuit_gpu=False, n_trees=2, ensemble_rounds=1, **options,
    )


def progress_plan(progress, *, changed=True):
    """An action with positive real feedback whenever the trial is enabled."""
    def plan(*args):
        on = progress.enabled
        return SimpleNamespace(first_action=int(on), components=dict(
            monitor_controlled=1, local_action=0, stage_progress=.6,
            stage_progress_change=bool(on and changed), stage_progress_weight=float(on)))
    return plan


class StageControlReviewTests(unittest.TestCase):
    def test_real_planner_can_steer_before_a_hit_only_after_review(self):
        system = make_system()
        bridge = system.stage_bridge
        bridge._obs_dim = bridge._ext_dim = 1
        bridge.admitted = {"jump_0": 1.}
        bridge._jump_thresholds = np.asarray([9.])
        bridge._stage_edges = {"start": [StageMacroEdge(
            "start", "jump_0", 0, 10., True, 1., 1., 4, 4, 4, ArrivalValue(4, 1., 1.))]}
        for _ in range(2):
            bridge.begin_episode(np.zeros(1))
            bridge.record_decision(np.zeros(1), 1, {1: np.array([11.])})
            bridge.observe_step(np.zeros(1), np.array([11.]), Signal(dopamine=1.), False, action=1)
        bridge.begin_episode(np.zeros(1))
        planner = system.planner
        evidence = ProgressEvidence()
        bridge.progress.evidence[bridge.return_key(), planner.horizon, planner.value_gamma] = evidence
        for _ in range(3):
            evidence.observe({0: [(0., 0., 0., 0.)], 1: [(.1, .1, .5, .5)]})

        # One unit per step cannot reach 10 in a two-step rollout.
        def predict(states, actions, histories):
            result = states.copy()
            result[:, 0] += actions
            return result

        with patch.object(system.world, "predict_batch", predict):
            self.assertEqual(system.evaluate(1, 2800)["mean_net_return"], 0.)
            report = system.review_stage_progress_control(seed_base=2810, pairs_per_window=2)
            self.assertTrue(report["approved"])
            self.assertEqual([w["mean_gain"] for w in report["windows"]], [4., 4.])
            result = system.evaluate(1, 2820, details=True)
        self.assertEqual(result["mean_net_return"], 4.)
        self.assertEqual(len(result["stage_events"]), 4)
        for event in result["stage_events"]:
            self.assertFalse(event["hits"])
            self.assertTrue(event["stage_progress_change"])
            self.assertGreater(event["stage_progress"], 0.)
            self.assertEqual(event["stage_bonus"], 0.)

    def test_review_does_not_train_or_change_other_components(self):
        system = make_system(
            node_include_circuit=True, search_monitor=SearchMonitorConfig(reflection=True),
            stage_recall=StageRecallConfig(), stage_forecasts=StageForecastConfig(),
            fast_risk=True, fast_value=True, residual_rules=True, world_rule_review=True)
        system.fit(system.collect_round(64))
        system.collect_round(64)

        def snapshot():
            return tuple(pickle.dumps(v) for v in (
                system.value, system.planner.search_monitor, system.planner.stage_recall.rules,
                system.node_bank, system.world, system.memory, system.experience_tree))

        original = snapshot()
        system.review_stage_progress_control(seed_base=2900, pairs_per_window=2)
        self.assertEqual(snapshot(), original)
        with self.assertRaises(ValueError):
            system.review_search_control(seed_base=2907, pairs_per_window=2)

    def test_positive_windows_only_approve_the_frozen_policy(self):
        system = make_system()
        bridge = system.stage_bridge
        progress = bridge.progress
        self.assertFalse(progress.enabled)
        saved = system.policy.last_plan = object()
        system.memory.update(np.array([12.]))
        memory = system.memory.vector().copy()
        with patch.object(system.planner, "plan", side_effect=progress_plan(progress)):
            report = system.review_stage_progress_control(seed_base=3000, pairs_per_window=2)
            self.assertTrue(report["approved"] and progress.enabled)
            self.assertIsNone(progress.trial)
            self.assertEqual([w["controlled_steps"] for w in report["windows"]], [8, 8])
            self.assertEqual([r["seed"] for r in report["ledger"]], list(range(3000, 3008)))
            self.assertEqual(progress.review, report)
            report["windows"].clear()
            self.assertEqual(len(progress.review["windows"]), 2)
            self.assertIs(system.policy.last_plan, saved)
            np.testing.assert_array_equal(system.memory.vector(), memory)
            self.assertFalse(bridge.read_only)
            self.assertEqual(len(system.experience_tree.frames), 0)
            result = system.evaluate(1, 3100, details=True)
            self.assertEqual(result["mean_net_return"], 4.)
            for event in result["stage_events"]:
                self.assertEqual(event["stage_progress"], .6)
                self.assertTrue(event["stage_progress_change"])
                self.assertEqual(event["stage_progress_weight"], 1.)
        system.collect_round(1)
        self.assertFalse(progress.enabled)
        with self.assertRaises(RuntimeError):
            system.review_stage_progress_control(seed_base=3200, pairs_per_window=2)

    def test_refit_invalidates_permission_and_never_reuses_validation_worlds(self):
        system = make_system()
        progress = system.stage_bridge.progress
        rows = system.collect_round(20)
        system.fit(rows)
        start = system.config.seed + system._episode_counter
        with self.assertRaises(ValueError):
            system.review_stage_progress_control(seed_base=start - 1, pairs_per_window=2)
        with patch.object(system.planner, "plan", side_effect=progress_plan(progress)):
            result = system.review_stage_progress_control(seed_base=start, pairs_per_window=2)
        self.assertTrue(result["approved"] and progress.control)
        system.fit(rows)
        self.assertFalse(progress.control)
        self.assertIsNone(progress.review)
        with self.assertRaises(ValueError):
            system.review_stage_progress_control(seed_base=start + 7, pairs_per_window=2)
        # No intervention on this real planner. A score difference alone is
        # insufficient to unlock steering.
        decisions = system.planner.stage_decisions
        report = system.review_stage_progress_control(seed_base=start + 8, pairs_per_window=2)
        self.assertFalse(report["approved"] or progress.control)
        self.assertEqual(system.planner.stage_decisions, decisions)

    def test_stage_monitor_and_stale_plans_get_no_control_credit(self):
        system = make_system()
        progress = system.stage_bridge.progress
        with patch.object(system.planner, "plan", side_effect=progress_plan(progress, changed=False)):
            report = system.review_stage_progress_control(seed_base=4000, pairs_per_window=2)
        self.assertTrue(all(w["mean_gain"] > 0 for w in report["windows"]))
        self.assertFalse(any(w["controlled_steps"] for w in report["windows"]))
        self.assertFalse(progress.enabled)
        other = make_system()
        progress = other.stage_bridge.progress

        def mismatch(policy, state, history):
            action = int(progress.enabled)
            policy.last_plan = SimpleNamespace(first_action=1 - action, components={"stage_progress_change": True})
            return action

        with patch.object(type(other.policy), "act", mismatch):
            report = other.review_stage_progress_control(seed_base=4100, pairs_per_window=2)
        self.assertFalse(any(w["controlled_steps"] for w in report["windows"]))
        self.assertFalse(progress.enabled)

    def test_second_window_reversal_or_truncation_blocks_progress(self):
        class Reverse(ActionWorld):
            def step(self, action):
                obs, _, done = super().step(action)
                return obs, Signal(dopamine=1. - action), done

        for cap in (4, 3):
            with self.subTest(cap=cap):
                system = make_system(cap=cap)
                progress = system.stage_bridge.progress
                system.env_factory = lambda seed: (ActionWorld if seed < 5004 else Reverse)(seed)
                with patch.object(system.planner, "plan", side_effect=progress_plan(progress)):
                    report = system.review_stage_progress_control(seed_base=5000, pairs_per_window=2)
                self.assertEqual([w["approved"] for w in report["windows"]], [cap == 4, False])
                self.assertFalse(report["approved"] or progress.enabled)
                self.assertIsNone(progress.trial)

    def test_exception_cleans_up_and_reservation_survives_reset(self):
        system = make_system()
        progress = system.stage_bridge.progress
        system.evaluate(1, 6100)
        with self.assertRaises(ValueError):
            system.review_stage_progress_control(seed_base=6099, pairs_per_window=2)
        self.assertIsNone(progress.review)
        start = system.config.seed
        with patch.object(system, "env_factory", side_effect=lambda seed: (
                BrokenWorld(seed) if progress.enabled else ActionWorld(seed))):
            with self.assertRaisesRegex(RuntimeError, "action failed"):
                system.review_stage_progress_control(seed_base=start, pairs_per_window=2)
        self.assertFalse(progress.enabled or system.stage_bridge.read_only)
        self.assertIsNone(progress.trial)
        with self.assertRaises(RuntimeError):
            system.review_stage_progress_control(seed_base=6200, pairs_per_window=2)
        system.reset_run_state()
        with self.assertRaises(ValueError):
            system.evaluate(1, start + 7)
        with patch.object(system, "env_factory", wraps=ActionWorld) as factory:
            system.collect_round(1)
        self.assertEqual(factory.call_args.args[0], start + 8)

    def test_legacy_has_no_progress_fields_or_review(self):
        system = make_system(mode="legacy")
        with self.assertRaisesRegex(ValueError, "validated"):
            system.review_stage_progress_control(seed_base=7000)
        event = system.evaluate(1, 7000, details=True)["stage_events"][-1]
        self.assertFalse(any(key.startswith("stage_progress") for key in event))
