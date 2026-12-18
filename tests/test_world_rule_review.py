"""Check that fitting a one-step rule does not give it control of a beam."""
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import SearchMonitorConfig, Signal, SystemConfig, build_search_system
from tests.test_search_monitor_integration import ActionWorld, BrokenWorld


class CopyWorld(ActionWorld):
    def step(self, action):
        _, signal, done = super().step(action)
        return np.array([float(action)]), signal, done


class Reversed(CopyWorld):
    def step(self, action):
        obs, _, done = super().step(action)
        return obs, Signal(dopamine=1. - action), done


def make_system(reflection=False):
    config = SystemConfig(seed=13, max_episode_steps=4, horizon=1, epsilon=1.,
                          experience_tree=True, experience_frame_window=16)
    return build_search_system(
        CopyWorld, config, residual_rules=True, world_rule_review=True,
        search_monitor=SearchMonitorConfig(reflection=True) if reflection else None,
        step_stride=1, node_circuit_gpu=False, n_trees=3, beam_width=3, ensemble_rounds=1)


def trained(reflection=False):
    system = make_system(reflection)
    warm = system.collect_round(64)
    system.fit(warm)
    # A deliberately uninformative background and a fixed value function
    # isolate how the learned expression affects the actual beam.
    system.world.weights.fill(0.)
    system.value.decision_batch = lambda states: (np.zeros(len(states)), states[:, 0])
    return system, warm + system.collect_round(160)


class WorldRuleReviewTests(unittest.TestCase):
    def test_shadow_identity_survives_archive_without_replacing_deployed_state(self):
        system, rows = trained()
        tree = system.experience_tree
        i = next(i for i, row in enumerate(rows) if row.info.get("rule_feedback", {}).get("selected"))
        frame = tree.frames[i]
        use, = frame.rule_uses
        self.assertEqual(use["coord"], 0)
        self.assertFalse(use["applied"])
        self.assertEqual(frame.prediction[0], use["baseline"])
        self.assertEqual(use["prediction"], frame.after[0])
        model = system.world.rule_bank.learners[0]
        rule = model.library.get_rule(use["rule_id"], use["version"])
        self.assertEqual(rule.metadata["expression"], use["expression"])
        rows[i].info["rule_feedback"]["selected"][0]["rule_id"] = "changed"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "tree.json"
            tree.save(path)
            restored = type(tree).load(path)
            self.assertEqual(restored.frames[i].rule_uses, [use])

    def test_opt_in_and_no_rule_consumes_no_world(self):
        with self.assertRaisesRegex(ValueError, "residual_rules"):
            build_search_system(CopyWorld, world_rule_review=True)
        legacy = build_search_system(CopyWorld, residual_rules=True, node_circuit_gpu=False)
        del legacy.world.rule_bank.control
        legacy.world.rule_bank.apply(np.zeros((1, 1)), [0], np.zeros((1, 1)))
        with self.assertRaisesRegex(ValueError, "world_rule_review"):
            legacy.review_world_rule_control(seed_base=8000)
        system = make_system()
        result = system.review_world_rule_control(seed_base=8000, pairs_per_window=2)
        self.assertEqual(result["reason"], "no_verified_rule")
        self.assertFalse(result["ledger"] or system._review_worlds.validation)
        system.evaluate(worlds=1, seed_base=8000)

    def test_verified_forecast_remains_in_shadow_until_two_positive_windows(self):
        system, rows = trained()
        bank = system.world.rule_bank
        self.assertTrue(any(row.info.get("rule_feedback", {}).get("selected") for row in rows))
        self.assertEqual(system.evaluate(1, 7000)["mean_net_return"], 0.)
        before = pickle.dumps(bank.learners)
        review = system.review_world_rule_control(seed_base=7010, pairs_per_window=2)
        self.assertTrue(review["approved"])
        self.assertEqual([w["controlled_steps"] for w in review["windows"]], [8, 8])
        self.assertEqual([r["seed"] for r in review["ledger"]], list(range(7010, 7018)))
        self.assertEqual(pickle.dumps(bank.learners), before)
        frozen = pickle.dumps(bank)
        self.assertEqual(system.evaluate(1, 7020)["mean_net_return"], 4.)
        self.assertEqual(pickle.dumps(bank), frozen)
        with self.assertRaises(RuntimeError):
            system.review_world_rule_control(seed_base=7030, pairs_per_window=2)
        system.collect_round(1)
        self.assertFalse(bank.control.allowed())
        with self.assertRaises(RuntimeError):
            system.review_world_rule_control(seed_base=7040, pairs_per_window=2)
        system.fit(rows)
        self.assertNotEqual(review["version"], bank.control.version)
        with self.assertRaises(ValueError):
            system.review_world_rule_control(seed_base=7017, pairs_per_window=2)

    def test_refit_revokes_and_reserved_seeds_survive_reset(self):
        system, history = trained()
        first = system.config.seed + system._episode_counter
        result = system.review_world_rule_control(seed_base=first, pairs_per_window=2)
        self.assertTrue(result["approved"])
        system.fit(history)
        self.assertEqual(system.world.rule_bank.control.version, result["version"] + 1)
        self.assertFalse(system.world.rule_bank.control.allowed())
        with patch.object(system, "env_factory", wraps=CopyWorld) as factory:
            system.collect_round(1)
        self.assertEqual(factory.call_args.args[0], first + 8)
        system.reset_run_state()
        with self.assertRaises(ValueError):
            system.evaluate(1, first)

    def test_direct_world_fit_revokes_without_signal_heads(self):
        system, history = trained()
        control = system.world.rule_bank.control
        result = system.review_world_rule_control(seed_base=7500, pairs_per_window=2)
        self.assertTrue(control.allowed())
        self.assertEqual(system.world.signal_version, 0)
        system.world.fit(system.encode_transitions(history))
        self.assertEqual(control.version, result["version"] + 1)
        self.assertFalse(control.allowed())

    def test_authorized_world_does_not_count_toward_search_head_exposure(self):
        system, _ = trained(reflection=True)
        reflection = system._reflection()
        control = system.world.rule_bank.control
        system.review_world_rule_control(seed_base=8400, pairs_per_window=2)
        self.assertTrue(control.allowed())
        self.assertIsNone(reflection.approved_version)
        # Make the monitor eligible for review without changing its routing.
        with patch.object(next(iter(reflection.learners.values())), "ranked_expressions",
                          return_value=iter([("copy", "x0")])):
            result = system.review_search_control(seed_base=8500, pairs_per_window=2)
        self.assertFalse(result["approved"])
        self.assertTrue(all(r["net_return"] == 4. for r in result["ledger"]))
        self.assertTrue(control.allowed())
        self.assertIsNone(reflection.approved_version)

    def test_other_review_and_ordinary_predictions_do_not_authorize_rules(self):
        system, _ = trained(reflection=True)
        reflection = system._reflection()
        prior = reflection.report()
        system.evaluate(1, 8100)
        for reserved in (system.config.seed, 8099):
            with self.assertRaises(ValueError):
                system.review_world_rule_control(seed_base=reserved, pairs_per_window=2)
        # A monitor controls this action and the next factual forecast differs
        # from the background. The action plan itself queried no world rule.
        plan = SimpleNamespace(first_action=1, components={"monitor_controlled": 1})
        with patch.object(system.planner, "plan", return_value=plan):
            report = system.review_world_rule_control(seed_base=8200, pairs_per_window=2)
        self.assertEqual([w["controlled_steps"] for w in report["windows"]], [0, 0])
        self.assertEqual(prior, reflection.report())
        self.assertFalse(report["approved"])
        self.assertFalse(system.world.rule_bank.control.allowed())
        self.assertIsNone(reflection.reviewed_version)
        with patch.object(next(iter(reflection.learners.values())), "ranked_expressions",
                          return_value=iter([("copy", "x0")])):
            with self.assertRaises(ValueError):
                system.review_search_control(seed_base=8201, pairs_per_window=2)

    def test_rule_equal_to_background_is_not_an_intervention(self):
        system, _ = trained()
        def exact(states, actions, histories):
            return np.asarray(actions, dtype=float)[:, None]
        with patch.object(system.world, "_predict_background", side_effect=exact):
            report = system.review_world_rule_control(seed_base=8600, pairs_per_window=2)
        self.assertFalse(report["approved"])
        self.assertFalse(any(r["controlled_steps"] for r in report["ledger"]))

    def test_reversal_and_environment_failure_never_leave_a_permit(self):
        system, _ = trained()
        control = system.world.rule_bank.control
        system.env_factory = lambda seed: (CopyWorld if seed < 7104 else Reversed)(seed)
        result = system.review_world_rule_control(seed_base=7100, pairs_per_window=2)
        self.assertEqual([w["approved"] for w in result["windows"]], [True, False])
        self.assertFalse(control.allowed())
        system, _ = trained()
        control = system.world.rule_bank.control
        system.env_factory = lambda seed: (BrokenWorld if control.allowed() else CopyWorld)(seed)
        with self.assertRaisesRegex(RuntimeError, "action failed"):
            system.review_world_rule_control(seed_base=7300, pairs_per_window=2)
        self.assertFalse(control.allowed())
        with self.assertRaises(RuntimeError):
            system.review_world_rule_control(seed_base=7310, pairs_per_window=2)
        with self.assertRaises(ValueError):
            system.evaluate(1, 7307)
