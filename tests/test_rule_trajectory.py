"""Real commands, frozen origins, and independent one-rule ablations."""
import pickle
import unittest

import numpy as np

from core.arch.reference import RidgeWorldModel, WindowMemory
from core.arch.rule_trajectory import audit_rule_trajectories
from core.arch.types import Signal, State, StateTransition
from core.arch.world_rules import WorldRuleBank


def active(world, index, term, score=1.):
    learner = world.rule_bank.learners[index]
    rule = learner._compile(term)
    rule.status = "active"
    learner.expressions[rule.rule_id] = term
    learner.recent[rule.rule_id].append(score)
    return rule


def row(i, before, after, *, action=0, history=(), episode=0, done=False):
    return StateTransition(State(before), action, State(after), Signal(done=done),
                           episode=episode, step=i, history=np.asarray(history))


class RuleTrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.world = RidgeWorldModel(2, (0, 1))
        self.world.weights = np.zeros((5, 2))
        self.world.rule_bank = WorldRuleBank(2, review=True)
        self.rows = [row(0, [2., 0.], [3., 2.]), row(1, [3., 2.], [4., 3.])]

    def test_removes_one_version_and_keeps_fallback_and_other_coordinates(self):
        winner = active(self.world, 0, ("add", "x0", 1.), 2.)
        active(self.world, 0, ("copy", "x0"))
        active(self.world, 1, ("copy", "x0"))
        frozen = pickle.dumps(self.world)
        report = audit_rule_trajectories(self.world, self.rows, horizons=(1, 2))
        self.assertEqual(frozen, pickle.dumps(self.world))
        self.assertFalse(report["control_allowed"])
        self.assertEqual(report["windows"], 1)
        first, backup, other = report["rules"]
        self.assertEqual((first["coordinate"], first["rule_id"], first["version"]),
                         (0, winner.rule_id, winner.version))
        self.assertEqual(first["horizons"]["1"]["gain_by_coordinate"], [1., 0.])
        self.assertEqual(first["horizons"]["2"]["gain_by_coordinate"], [4., 1.])
        self.assertEqual(first["horizons"]["2"]["gain"], 2.5)
        self.assertEqual(backup["horizons"]["2"]["changed"], 0)
        self.assertEqual(other["horizons"]["2"]["gain_by_coordinate"], [0., 9.])
        # The shadow has not silently exposed real planning to these rules.
        pred = self.world.predict_batch(np.ones((1, 2)), np.array([0]))
        np.testing.assert_array_equal(pred, np.zeros((1, 2)))

    def test_actions_update_history_and_memory_without_teacher_forcing(self):
        memory = WindowMemory(1, 2)
        model = RidgeWorldModel(3, (0, 1), history_dim=1, obs_dim=1,
                                memory_step_fn=memory.advance_window)
        model.concept_lag = 1
        model.weights = np.array([[0.], [0.], [1.], [2.], [0.]])
        model.rule_bank = WorldRuleBank(1)
        active(model, 0, ("add", "x1", "baseline"))
        # depth 1: 1 (command) + 2 (old observation) = 3
        # depth 2: 2 (previous action) + 4 (shifted origin) = 6
        # depth 3: 0 + 3 (simulated depth 1, not the observed 9) = 3
        rows = [row(0, [4., 4., 2.], [9., 9., 4.], action=1, history=[0]),
                row(1, [9., 9., 4.], [6., 6., 9.], action=0, history=[1]),
                row(2, [6., 6., 9.], [3., 3., 6.], action=0, history=[0])]
        result = audit_rule_trajectories(model, rows, horizons=(1, 2, 3), scale=[2.])
        stats = result["rules"][0]["horizons"]
        self.assertEqual(stats["1"]["full_mse"], 9.)
        self.assertEqual(stats["2"]["full_mse"], 0.)
        self.assertEqual(stats["2"]["gain"], 4.)
        self.assertEqual(stats["3"]["full_mse"], 0.)
        self.assertEqual(stats["3"]["gain"], 2.25)
        self.assertFalse(memory.frames)

    def test_warmup_terminal_reset_and_gap_are_not_forecast_opportunities(self):
        active(self.world, 0, ("copy", "x1"))
        self.rows[0].state.info["rule_warmup"] = 1
        self.rows.extend([row(2, [4., 3.], [5., 4.], done=True),
                          row(3, [5., 4.], [6., 5.]),
                          row(5, [6., 5.], [7., 6.]),
                          row(6, [7., 6.], [8., 7.], episode=1)])
        result = audit_rule_trajectories(self.world, self.rows, horizons=(1, 2))
        self.assertEqual(result["windows"], 0)
        self.assertFalse(result["rules"][0]["horizons"])
        single = audit_rule_trajectories(self.world, self.rows, horizons=(1,))
        self.assertEqual(single["windows"], 4)
        self.assertEqual(single["episodes"], 2)
        self.assertGreater(single["rules"][0]["horizons"]["1"]["improved"], 0)

    def test_empty_pool_and_invalid_inputs(self):
        report = audit_rule_trajectories(self.world, self.rows, horizons=(1,))
        self.assertEqual(report["rules"], [])
        self.assertEqual(report["windows"], 2)
        for options in (dict(horizons=(2, 1)), dict(horizons=()), dict(scale=[1., 0.])):
            with self.assertRaises(ValueError):
                audit_rule_trajectories(self.world, self.rows, **options)
        self.world.rule_bank.baseline = np.zeros(2)
        with self.assertRaises(ValueError):
            audit_rule_trajectories(self.world, self.rows, horizons=(1,))

    def test_subsequent_learning_and_actions_match_without_diagnostic(self):
        from tests.test_world_rules import ProductWorld, system_for

        def collect(inspect):
            system = system_for()
            training = system.collect_round(96)
            system.fit(training)
            training.extend(system.collect_round(160))
            system.fit(training)
            if inspect:
                # Encode independently held-out observations, with no learner writes.
                sampler = system_for(env=lambda seed: ProductWorld(seed + 10_000))
                rows = sampler.collect_round(32)
                encoded = sampler.encode_transitions(rows, observe_regions=False,
                                                     observe_edges=False)
                report = audit_rule_trajectories(system.world, encoded)
                self.assertTrue(report["rules"])
                self.assertGreater(report["windows"], 0)
            system.behavior.epsilon = 0.
            more = system.collect_round(24)
            system.fit(training + more)
            return [r.action for r in more], system.world.weights, pickle.dumps(system.world.rule_bank)

        before, after = collect(False), collect(True)
        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2], after[2])
