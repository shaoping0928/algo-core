"""Autonomous event discovery separate from physical and policy credit."""
from dataclasses import replace
import json
import unittest

import numpy as np

from core.arch import Signal, Transition
from core.arch.event_rules import EventRuleMonitor
from core.arch.experience_tree import ExperienceTree


_SAMPLES = [(0, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (1, 0, 0),
            (-1, 0, 0), (0, -1, -1), (0, 0, -1), (0, -1, 0), (0, 0, 0)]


def record(tree, episode, values, order=(0, 1, 2)):
    a, b, c = values
    y = np.array(values, dtype=float)[list(order)]
    row = Transition(np.zeros(3), 0, y, Signal(dopamine=1.6*b, pain=2.5*abs(c),
                                               done=bool(a or b and c)), episode, 0)
    tree.append(row, prediction=y.tolist())
    tree.truncate()
    return tree.frames[-1]


def fitted(order=(0, 1, 2), **kwargs):
    tree = ExperienceTree(frame_window=8)
    for ep, x in enumerate(_SAMPLES * 5):
        record(tree, ep, x, order)
    monitor = EventRuleMonitor(**kwargs)
    monitor.fit(tree)
    return monitor, tree


def settle(monitor, frame, **kwargs):
    monitor.issue(frame.episode, frame.step, frame.before, (), frame.action,
                  frame.prediction, **kwargs)
    monitor.observe(frame)
    monitor.close()


class EventRuleTests(unittest.TestCase):
    def test_discover_counterexamples_after_permuting_columns(self):
        for order in ((0, 1, 2), (2, 0, 1)):
            m, tree = fitted(order)
            self.assertFalse(m.fit(tree))
            formula = m.report()["targets"]["done"]["formula"]
            self.assertIn(" AND ", formula["refinement"])
            self.assertTrue(formula["discovery_hits"])
            self.assertTrue(formula["discovery_contrasts"])
            for i, x in enumerate(_SAMPLES):
                f = record(tree, 50+i, x, order)
                pred = m.predict(f.before, [], 0, f.prediction)
                self.assertEqual(pred["done"] > .5, f.done)
                self.assertAlmostEqual(pred["pain"], f.pain, delta=.1)
                self.assertAlmostEqual(pred["dopamine"], f.reward, delta=.1)
                settle(m, f, risk=0.)
            result = m.report()["targets"]
            scores = result["done"]["scores"]
            self.assertLess(scores["combined"]["mse"], scores["single"]["mse"])
            self.assertGreater(scores["single"]["fn"], 0)
            self.assertEqual(result["pain"]["scores"]["risk"]["n"], 10)
            self.assertNotIn("risk", scores)
            json.dumps(result, allow_nan=False)

    def test_prior_episodes_only_schedule_and_quiet_prefix_keeps_rare_rules(self):
        m, tree = fitted()

        def trial():
            return m.report()["targets"]["done"]["trials"][0]

        self.assertEqual(trial()["windows"], [])
        for i in range(50, 60):
            settle(m, record(tree, i, (0, 0, 0)))
        self.assertEqual(trial()["windows"], [])
        self.assertEqual(trial()["pending"]["hits"], 0)
        settle(m, record(tree, 60, (0, 1, 1)))
        self.assertEqual(len(trial()["windows"]), 1)
        self.assertEqual(trial()["status"], "pending")
        m.fit(tree)
        settle(m, record(tree, 61, (0, 1, 1)))
        self.assertEqual(len(trial()["windows"]), 1)
        settle(m, record(tree, 62, (0, 0, 1)))
        self.assertEqual(trial()["status"], "verified")
        self.assertEqual(trial()["version"], 1)
        self.assertEqual(m.version, 2)

    def test_actual_arrival_cannot_validate_a_wrong_forecast(self):
        m, tree = fitted()
        for i in range(4):
            values = [(0, 1, 1), (0, 0, 0)]
            f = record(tree, 50+i, values[i % 2])
            prediction = list(values[1-i % 2])
            m.issue(f.episode, 0, f.before, [], 0, prediction)
            prediction[:] = f.after
            self.assertTrue(m.observe(f))
            self.assertFalse(m.observe(f))
            m.close()
        result = m.report()["targets"]["done"]
        self.assertEqual(result["scores"]["explained"]["fp"], 0)
        self.assertEqual(result["scores"]["combined"]["fp"], 2)
        self.assertEqual(result["scores"]["combined"]["fn"], 2)
        self.assertEqual(result["trials"][0]["status"], "rejected")

    def test_frozen_scores_reset_without_changing_fitted_evidence(self):
        m, tree = fitted()
        settle(m, record(tree, 50, (0, 1, 1)))
        before = m.report()
        view = m.frozen()
        self.assertIsNone(view.predict([0]*3, [], 0, None))
        self.assertEqual(view.report()["counts"], {})
        with self.assertRaises(RuntimeError):
            view.fit(tree)
        settle(view, replace(tree.frames[0], prediction=None))
        settle(view, tree.frames[1])
        self.assertEqual(view.report()["counts"], dict(committed=2, no_forecast=1, scored=1))
        self.assertFalse(view.report()["targets"]["done"]["trials"])
        self.assertEqual(m.report(), before)

    def test_cancel_on_invalid_frame_and_failures_leave_no_credit(self):
        m, tree = fitted()
        f = record(tree, 50, (0, 1, 0))
        arguments = (50, 0, f.before, [], f.action, f.prediction)
        m.issue(*arguments)
        with self.assertRaises(RuntimeError):
            m.issue(*arguments)
        m.cancel()
        for invalid in (replace(f, episode=49), replace(f, action=1), replace(f, pain=np.nan)):
            m.issue(*arguments)
            with self.assertRaises(ValueError):
                m.observe(invalid)
            self.assertIsNone(m.pending)
        self.assertEqual(m.report()["counts"], {})
        settle(m, f)
        self.assertEqual(m.report()["counts"]["committed"], 1)

    def test_history_is_episode_local_and_never_uses_an_unseen_successor(self):
        tree = ExperienceTree(frame_window=3)
        for ep in range(20):
            for step in range(2):
                row = Transition(np.zeros(1), 1 if step == 0 else ep % 2,
                                 np.zeros(1), Signal(pain=step), ep, step)
                tree.append(row)
            tree.truncate()
        m = EventRuleMonitor(frame_limit=35)
        m.fit(tree)
        self.assertIn("previous_action", m.report()["targets"]["pain"]["formula"]["single"])
        self.assertLess(m.predict([0], [], 1, [0])["pain"], .1)
        self.assertGreater(m.predict([0], [1, 0], 1, [0])["pain"], .9)
        self.assertIsNone(m.predict([0], [1], 1, None))
        no_history = EventRuleMonitor(use_previous=False)
        no_history.fit(tree)
        self.assertNotIn("previous_action",
                         str(no_history.report()["targets"]["pain"]["formula"]))

    def test_unpredictable_signal_copy_is_not_the_best_antecedent(self):
        # Channel 0 explicitly reveals the fact only after the step.
        # Channel 1 has one genuine error, but can be forecast in advance.
        tree = ExperienceTree()
        for ep in range(50):
            terminal = ep % 3 == 0
            hint = float(terminal or ep == 40)
            row = Transition(np.zeros(2), 0, np.array([float(terminal), hint]),
                             Signal(done=terminal), ep, 0)
            tree.append(row, prediction=[0., hint])
            tree.truncate()
        m = EventRuleMonitor()
        m.fit(tree)
        report = m.report()["targets"]["done"]
        self.assertIn("x0", report["unsupported_cuts"][0])
        self.assertIn("x1", report["formula"]["single"])
        self.assertGreater(m.predict([0, 0], [], 0, [0, 1])["done"], .5)

    def test_only_compare_risk_where_the_planner_issued_it(self):
        m, tree = fitted()
        settle(m, record(tree, 50, (0, 1, 1)), risk=.25)
        settle(m, record(tree, 51, (0, 0, 0)))
        scores = m.report()["targets"]["pain"]["scores"]
        self.assertEqual(scores["combined"]["n"], 2)
        for name in ("combined_on_risk", "single_on_risk", "risk"):
            self.assertEqual(scores[name]["n"], 1)

    def test_small_constant_source_and_bounded_retention(self):
        m = EventRuleMonitor(capacity=1)
        tree = ExperienceTree()
        self.assertFalse(m.fit(tree))
        record(tree, 0, (0, 0, 0))
        m.fit(tree)
        self.assertEqual(m.predict([0]*3, [], 0, [0]*3)["done"], 0)
        for i, x in enumerate(_SAMPLES, 1):
            record(tree, i, x)
            m.fit(tree)
        self.assertLessEqual(len(m.report()["targets"]["done"]["trials"]), 2)

