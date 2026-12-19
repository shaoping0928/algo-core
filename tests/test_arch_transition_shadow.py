"""End-to-end shadow-only invariants and action-conditional accounting."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import Signal, SystemConfig, Transition, WindowMemory, build_search_system
from core.arch.experience_tree import ExperienceTree
from core.arch.transition_shadow import TransitionShadow
from core.arch.world import make_flappy_env


def new_system(events=False, jumps=False):
    config = SystemConfig(seed=75, steps_per_round=48, max_episode_steps=12, horizon=4,
                          experience_tree=True, max_history=4)
    return build_search_system(make_flappy_env(lag=2), config, memory=WindowMemory(6, 2),
                               event_rule_shadow=events, dyadic_shadow=jumps,
                               n_trees=2, step_stride=1, beam_width=4, node_circuit_gpu=False)


def example():
    tree = ExperienceTree()
    audit = TransitionShadow(events=True, jumps=True, history_size=2)
    for episode in range(6):
        for step in range(36):
            action = step % 2
            row = Transition(np.array([float(step)]), action, np.array([float(step+1)]),
                             Signal(pain=.2, done=step == 35), episode, step)
            tree.append(row)
            audit.jumps.spans.observe(tree, 0)
    audit.fit(tree)
    return tree, audit


def issue(audit, tree, step, *, action=0, word=(0, 1, 0, 1)):
    plan = SimpleNamespace(shadow_path=tuple((a, .125) for a in word))
    audit.issue(tree, 0, step, [step], [0, 1], action, [step+1], plan)


class ShadowIntegrationTests(unittest.TestCase):
    def test_independent_switches_reproduce_agent_trajectory(self):
        results = []
        for events, jumps in ((False, False), (True, False), (False, True), (True, True)):
            system = new_system(events, jumps)
            data = []
            for _ in range(2):
                system.begin_training_round()
                data.extend(system.collect_round())
                system.fit(data)
            report = system.transition_shadow.report() if events or jumps else None
            metrics = system.evaluate(2, seed_base=7701, details=True)
            pending = metrics.pop("transition_shadow", None)
            if report:
                self.assertEqual(report, system.transition_shadow.report())
                self.assertTrue(pending["frozen"])
                self.assertEqual(events, pending["events"] is not None)
                self.assertEqual(jumps, pending["jumps"] is not None)
                json.dumps(pending, allow_nan=False)
            if events:
                self.assertEqual(96, report["events"]["counts"]["committed"])
                self.assertEqual(sum(metrics["world_steps"]), pending["events"]["counts"]["committed"])
                self.assertEqual(sum(metrics["world_steps"]),
                                 pending["events"]["targets"]["pain"]["scores"]["risk"]["n"])
            if jumps:
                self.assertEqual(2, report["jumps"]["model"]["version"])
                self.assertEqual(96, report["jumps"]["spans"]["levels"]["1"]["built"])
                self.assertEqual(0, report["jumps"]["pending"])
                self.assertIn("4", pending["jumps"]["tracks"]["planned"])
                system.fit(data)
                self.assertEqual(2, system.transition_shadow.jumps.model.version)
            results.append(([(r.action, r.signal, tuple(r.next_obs)) for r in data], metrics))
        self.assertTrue(all(r == results[0] for r in results))

    def test_termination_within_word_excludes_missing_endpoint(self):
        tree, trained = example()
        audit = trained.frozen()
        for t in range(2):
            issue(audit, tree, t, action=t)
            audit.observe_frozen([t+1], Signal(done=t == 1))
        audit.close()
        tracks = audit.report()["jumps"]["tracks"]
        self.assertEqual(1, tracks["planned"]["4"]["counts"]["early_terminal"])
        self.assertEqual(1, tracks["planned"]["4"]["errors"]["done_brier"]["n"])
        self.assertNotIn("step_mse", tracks["planned"]["4"]["errors"])
        self.assertEqual(1, tracks["planned"]["2"]["counts"]["terminal_at_end"])
        self.assertEqual(1, tracks["replay"]["4"]["counts"]["early_terminal"])
        self.assertNotIn("step_mse", tracks["replay"]["4"]["errors"])
        self.assertNotIn("done_brier", tracks["replay"]["4"]["errors"])
        self.assertEqual(1, tracks["recalled"]["32"]["counts"]["early_terminal"])

    def test_action_mismatch_stops_only_fixed_branch(self):
        tree, fitted = example()
        audit = fitted.frozen()
        for t in range(4):
            issue(audit, tree, t, action=0)
            audit.observe_frozen([t+1], Signal())
        audit.close()
        tracks = audit.report()["jumps"]["tracks"]
        self.assertEqual(1, tracks["planned"]["4"]["counts"]["action_mismatch"])
        self.assertEqual({}, tracks["planned"]["4"]["errors"])
        self.assertEqual(1, tracks["replay"]["4"]["counts"]["complete"])
        self.assertLess(tracks["replay"]["4"]["errors"]["composed_vs_step"]["max"], 1e-10)
        self.assertEqual(tracks["replay"]["4"]["errors"]["direct_mse"]["n"],
                         tracks["replay"]["4"]["errors"]["direct_gain_vs_step"]["n"])

    def test_unseen_suffix_cannot_change_earlier_hazard_support(self):
        tree, fitted = example()
        view = fitted.frozen()
        issue(view, tree, 0, word=(0, 99))
        view.observe_frozen([1], Signal())
        issue(view, tree, 1, action=99)
        view.observe_frozen([2], Signal())
        view.close()
        tracks = view.report()["jumps"]["tracks"]
        for name in ("planned", "replay"):
            self.assertEqual(tracks[name]["1"]["errors"]["done_brier"]["n"], 1)
            self.assertNotIn("done_brier", tracks[name]["2"]["errors"])
            self.assertEqual(tracks[name]["2"]["counts"]["unknown_event"], 1)

    def test_early_terminal_in_replay_has_only_observed_prefix_evidence(self):
        tree, fitted = example()
        view = fitted.frozen()
        issue(view, tree, 0)
        view.observe_frozen([9], Signal(done=True))
        view.close()
        record = view.report()["jumps"]["tracks"]["replay"]["32"]
        self.assertEqual(record["errors"]["early_terminal_prefix_miss"]["n"], 1)
        self.assertNotIn("done_brier", record["errors"])
        self.assertNotIn("direct_mse", record["errors"])

    def test_censored_and_missing_forecast_are_not_safe(self):
        tree, fitted = example()
        audit = fitted.frozen()
        with patch.object(audit.events, "predict", return_value=None):
            issue(audit, tree, 0)
            audit.observe_frozen([1], Signal())
            audit.close()
        tracks = audit.report()["jumps"]["tracks"]
        self.assertEqual(1, tracks["planned"]["1"]["counts"]["unknown_event"])
        self.assertEqual(1, tracks["planned"]["4"]["counts"]["truncated"])
        self.assertNotIn("done_brier", tracks["planned"]["1"]["errors"])
        self.assertEqual(1, tracks["replay"]["2"]["counts"]["truncated"])

    def test_aborted_world_does_not_leave_a_prediction(self):
        system = new_system(True, True)
        system.fit(system.collect_round())
        factory = system.env_factory
        env = factory(900)
        step = env.step
        calls = 0

        def fail(a):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError("environment stopped")
            return step(a)

        with patch.object(system, "env_factory", return_value=env), patch.object(env, "step", fail):
            with self.assertRaisesRegex(RuntimeError, "environment stopped"):
                system.collect_round(5)
        monitor = system.transition_shadow
        self.assertIsNone(monitor.events.pending)
        self.assertEqual(monitor.jumps.pending, [])
        self.assertEqual(len(system.collect_round(4)), 4)
        self.assertEqual(54, monitor.events.report()["counts"]["committed"])

    def test_duplicate_address_does_not_open_second_trial(self):
        tree, audit = example()
        report = deepcopy(audit.report())
        with self.assertRaises(ValueError):
            audit.issue(tree, 5, 35, [35], [], 1, [36], None)
        self.assertIsNone(audit._pending)
        self.assertEqual(report, audit.report())
