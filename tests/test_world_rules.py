"""Rule discovery can consume a real transition once, never a beam or replay."""
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import SystemConfig, WindowMemory, build_search_system
from core.arch.sequence_planner import _predict_batch_states
from core.arch.types import Signal
from core.arch.world_rules import WorldRuleBank, _numeric


class ProductWorld:
    obs_dim = 2
    action_space = (0, 1)

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.steps = 0
        self.x = float(self.rng.choice([-1., 1.]))
        return np.array([self.x, 0.])

    def step(self, action):
        self.steps += 1
        y = self.x * action
        self.x = float(self.rng.choice([-1., 1.]))
        done = self.steps == 16
        return np.array([self.x, y]), Signal(done=done), done


def system_for(env=ProductWorld, **kwargs):
    config = SystemConfig(max_episode_steps=16, horizon=2, epsilon=1.,
                          experience_tree=True, seed=38)
    return build_search_system(env, config, residual_rules=True, node_circuit_gpu=False,
                               n_trees=3, ensemble_rounds=1, beam_width=3, **kwargs)


class WorldRuleTests(unittest.TestCase):
    def test_learned_ratio_invalid_inputs_fall_back_per_row(self):
        bank = WorldRuleBank(1)
        learner, = bank.learners
        rng = np.random.default_rng(120)
        for a, b in rng.uniform(.1, 2., size=(96, 2)):
            learner.predict((float(a), float(b), 0.), 0., learn=True)
            learner.settle(float(a/b))
        self.assertIn("div(x0,x1)", learner.active())
        xs = np.array([[1., 3.], [1., 0.], [1., 1e-300], [-4., 2.], [1e-100, 2e-100]])
        out = np.full((len(xs), 1), 7.)
        frozen = pickle.dumps(bank)
        with np.errstate(all="raise"):
            bank.apply(xs, np.zeros(len(xs)), out)
        expected = [learner.predict((*map(float, row), 0.), 7.) for row in xs]
        np.testing.assert_allclose(out[:, 0], [1./3., 7., 7., -2., .5])
        np.testing.assert_allclose(out[:, 0], expected)
        self.assertEqual(frozen, pickle.dumps(bank))

    def test_invalid_observation_cancels_all_pending_coordinates(self):
        bank = WorldRuleBank(2)
        x = np.array([[1., 2.]])
        for bad in ([1.], [1., np.nan], [np.inf, 0.], [1., 1e200], ["bad", 1.]):
            with self.subTest(observed=bad):
                bank.apply(x, [0], np.array([[.4, .7]]), learn=True)
                with self.assertRaises(ValueError):
                    bank.settle(bad)
                self.assertIsNone(bank.baseline)
                self.assertIsNone(bank._issued)
                for learner in bank.learners:
                    self.assertIsNone(learner.pending)
                    self.assertEqual(learner.clock, 0)
                    self.assertFalse(learner.history)
        bank.apply(x, [0], np.zeros((1, 2)), learn=True)
        self.assertEqual(bank.settle([1., 2.])["mse"], 2.5)
        self.assertEqual([l.clock for l in bank.learners], [1, 1])

    def test_late_coordinate_loss_failure_does_not_credit_earlier_rule(self):
        bank = WorldRuleBank(2)
        first, last = bank.learners
        rule = first._compile(("copy", "x0"))
        first.expressions[rule.rule_id] = ("copy", "x0")
        def fail(value, actual):
            raise RuntimeError("loss callback failed")
        original = last.loss
        last.loss = fail
        x = np.array([[1., 2.]])
        bank.apply(x, [0], np.zeros((1, 2)), learn=True)
        with self.assertRaisesRegex(RuntimeError, "loss callback"):
            bank.settle([1., 2.])
        self.assertEqual(first.library.evidence_for(rule.rule_id).tries, 0)
        self.assertFalse(first.session.kernel.feedback)
        self.assertEqual([l.clock for l in bank.learners], [0, 0])
        self.assertTrue(all(l.pending is None for l in bank.learners))
        last.loss = original
        bank.apply(x, [0], np.zeros((1, 2)), learn=True)
        bank.settle([1., 2.])
        self.assertEqual([l.clock for l in bank.learners], [1, 1])
        self.assertEqual(first.library.evidence_for(rule.rule_id).tries, 1)

    def test_vectorized_equality_in_select_handles_literal_and_operand(self):
        columns = (np.array(["left", "right"]), np.array([2., 4.]), np.array([2., 3.]))
        for guard in (("eq", "x0", '$"left"'), ("eq", "x1", "x2")):
            computed = _numeric(("select", guard, "x1", "baseline"), columns, np.zeros(2))
            np.testing.assert_array_equal(computed, [2., 0.])

    def test_hidden_overflow_in_guard_or_unused_arm_only_retries_affected_rows(self):
        inputs = np.array([[-1., 1e200, 9.], [2., 2., 8.], [-3., 4., 7.]])
        square = ("mul", "x1", "x1")
        for expr, expected in (
            (("select", ("le", "x0", 0.), "x0", square), [9., 4., -3.]),
            (("select", ("le", square, 4.), "x0", "baseline"), [9., 2., 0.]),
            (("select", ("eq", square, 4.), "x0", "baseline"), [9., 2., 0.]),
        ):
            with self.subTest(expr=expr):
                bank = WorldRuleBank(1)
                learner, = bank.learners
                for term, score in ((expr, 2.), (("copy", "x2"), 1.)):
                    rule = learner._compile(term)
                    learner.expressions[rule.rule_id] = term
                    rule.status = "active"
                    learner.recent[rule.rule_id].append(score)
                result = np.zeros((3, 1))
                with patch.object(learner, "predict", wraps=learner.predict) as retry:
                    bank.apply(inputs, [0, 0, 0], result)
                    self.assertEqual(retry.call_count, 1)
                np.testing.assert_array_equal(result[:, 0], expected)
                for i, prediction in enumerate(expected):
                    value = np.zeros((1, 1))
                    bank.apply(inputs[i:i+1], [0], value, learn=True)
                    self.assertEqual(value[0, 0], prediction)
                    bank.cancel()

    def test_replay_scores_background_without_giving_it_rule_credit(self):
        system = system_for(online_transition=True)
        warm = system.collect_round(96)
        system.fit(warm)
        rows = system.collect_round(176)
        system.fit(warm + rows)
        report = system.world.replay_gate.report
        held = [r for r in rows if not r.signal.done][-report["validation"]:]
        base_errors = []
        for row in held:
            rule = row.info["rule_feedback"]["selected"][1]
            base_errors.append((rule["baseline"] - row.next_obs[1]) ** 2)
            i = system.experience_tree.frame_range(row.episode, row.step, row.step + 1).start
            self.assertEqual(system.experience_tree.frames[i].prediction[1], rule["prediction"])
        self.assertGreater(np.mean(base_errors), 0.)
        self.assertAlmostEqual(report["live_mse"][1], np.mean(base_errors))

    def test_chosen_actions_only_and_frozen_replay(self):
        system = system_for()
        bank = system.world.rule_bank
        warm = system.collect_round(96)
        self.assertEqual([m.clock for m in bank.learners], [0, 0])
        system.fit(warm)
        rows = system.collect_round(160)
        facts = [r.info["rule_feedback"] for r in rows if not r.signal.done]
        self.assertEqual([m.clock for m in bank.learners], [150, 150])
        self.assertFalse(any("rule_feedback" in r.info for r in rows if r.signal.done))
        selected = [r["selected"][1] for r in facts if 1 in r["selected"]]
        self.assertTrue(selected)
        self.assertGreater(sum(item["gain"] for item in selected), 0.)
        self.assertTrue(any("mul" in item["expression"] for item in selected))
        frozen = pickle.dumps(bank)
        system.fit(warm + rows)
        system.evaluate(worlds=2)
        self.assertEqual(frozen, pickle.dumps(bank))
        self.assertIsNone(bank.baseline)

    def test_frozen_beam_and_executed_forecasts_agree(self):
        bank = WorldRuleBank(1)
        rng = np.random.default_rng(13)
        for i in range(160):
            a, b = rng.uniform(1., 5., 2)
            x = np.array([[a, b, float(i % 2)]])
            v = np.array([[0.]])
            bank.apply(x, [0], v, learn=True)
            bank.settle([a if i % 2 else b])
        self.assertTrue(any("select(" in p for p in bank.learners[0].active()))
        x = np.array([[2., 3., 0.], [2., 3., 1.]])
        base = np.zeros((2, 1))
        with self.assertRaises(ValueError):
            bank.apply(x, [0, 0], base, learn=True)
        bank.apply(x, [0, 0], base)
        np.testing.assert_array_equal(base[:, 0], [3., 2.])
        for i in range(2):
            v = np.zeros((1, 1))
            bank.apply(x[i:i+1], [0], v, learn=True)
            np.testing.assert_array_equal(v[0], base[i])
            self.assertEqual(bank.baseline[0], 0.)
            with self.assertRaises(RuntimeError):
                bank.apply(x[i:i+1], [0], v, learn=True)
            bank.cancel()
        self.assertEqual(bank.learners[0].clock, 160)
        with self.assertRaises(RuntimeError):
            bank.settle([1.])

    def test_window_padding_is_not_factual_history(self):
        system = system_for(memory=WindowMemory(2, 2), world_residual=True,
                            transition_patches=True, concept_growth=True)
        warm = system.collect_round(96)
        system.fit(warm)
        rows = system.collect_round(144)
        self.assertEqual(system.world.rule_bank.learners[0].clock, 9 * 14)
        for r in rows:
            self.assertEqual("rule_feedback" in r.info, r.step > 0 and not r.signal.done)
        system.memory.reset()
        obs = np.array([1., 0.])
        system.memory.update(obs)
        root = system.state(obs, np.zeros(0))
        self.assertEqual(root.info["rule_warmup"], 1)
        system.policy.act(root, history=np.zeros(0))
        self.assertEqual(system.policy.last_plan.states[0].info["rule_warmup"], 0)
        self.assertEqual(root.info["rule_warmup"], 1)
        for depth in range(2):
            states = root.as_array()[None]
            batch = _predict_batch_states(system.world, states, np.array([1]), None, root)
            child = system.world.predict(root, 1, np.zeros(0))
            np.testing.assert_allclose(batch[0], child.as_array())
            np.testing.assert_allclose(batch[0, 2:4], batch[0, :2])
            np.testing.assert_allclose(batch[0, 4:6], states[0, :2])
            self.assertEqual(child.info["rule_warmup"], 0)
            root = child
        self.assertEqual(len(system.memory.frames), 1)

    def test_failed_step_cannot_earn_feedback(self):
        class Broken(ProductWorld):
            def step(self, action):
                raise RuntimeError("no successor")

        system = system_for()
        system.fit(system.collect_round(48))
        system.env_factory = Broken
        with self.assertRaisesRegex(RuntimeError, "no successor"):
            system.collect_round(1)
        bank = system.world.rule_bank
        self.assertIsNone(bank.baseline)
        self.assertTrue(all(m.pending is None and not m.clock for m in bank.learners))
