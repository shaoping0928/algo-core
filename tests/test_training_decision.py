"""End-to-end training choices, frame ownership and subsequent feedback."""
import json
import pickle
from statistics import fmean
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import (AdaptiveRuntime, Node, NodeBank, Signal, SystemConfig, TransitionState,
                       build_reference_system)
from tests.test_search_monitor_integration import ActionWorld


def host(*, rounds=4, replay_size=32, env=ActionWorld, **options):
    config = SystemConfig(seed=38, rounds=rounds, max_episode_steps=4, steps_per_round=8,
                          horizon=1, convergence_validation_worlds=1,
                          replay_size=replay_size, **options)
    return build_reference_system(env, config, node_bank=NodeBank([Node(0, "x", "observed", 0, 1, True)]))


def script(runtime, *choices):
    """Drive the actual offered bindings to exercise rare combinations."""
    decide = runtime.policy.decide
    choices = iter(choices)

    def choose(*args, **kwargs):
        _, _, options, _ = decide(*args, **kwargs)
        expected = next(choices)
        for o in options:
            if (o.kind == "stop" and expected is None) or (
                    o.kind == "call" and o.objects[2:] == expected):
                return o, "test", options, ()
        raise AssertionError((expected, options))

    return patch.object(runtime.policy, "decide", choose)


class TrainingDecisionTests(unittest.TestCase):
    def test_legacy_initial_choice_and_detach(self):
        plain = host()
        expected = plain.run()
        system = host()
        runtime = AdaptiveRuntime(exploration=0.)
        system.enable_training_decisions(runtime)
        actual = system.run()
        for old, new in zip(expected, actual, strict=True):
            self.assertNotIn("training_decision", old)
            self.assertEqual(new["training_decision"]["sources"], {"full": ["replay"]})
            self.assertEqual({k: new[k] for k in old}, old)
        np.testing.assert_array_equal(system.world.weights, plain.world.weights)
        np.testing.assert_array_equal(system.value.value_weights, plain.value.value_weights)
        self.assertEqual(runtime.policy.count, 3)
        self.assertIsNone(runtime.pending)
        self.assertIsNone(actual[-1]["training_decision"]["utility"])
        self.assertFalse(runtime._facts)  # a measured score is not a label for the desired operation
        system.enable_training_decisions(None)
        self.assertNotIn("training_decision", system.run()[0])
        self.assertEqual(runtime.policy.count, 3)

    def test_new_collection_delivers_one_score_and_unseen_outcomes_stay_unknown(self):
        system = host(rounds=3)
        runtime = AdaptiveRuntime(budget=1, cost=.2)
        observed = []

        def score(fresh):
            observed.append([r.episode for r in fresh])
            # Scoring is a read, never a way to edit the training data.
            fresh[0].episode = -1
            return 10. * len(observed)

        system.enable_training_decisions(runtime, score=score)
        with patch.object(system, "evaluate", side_effect=lambda **kw: dict(mean_return=-500.)):
            results = system.run()
        self.assertEqual(observed, [[2]*4 + [3]*4, [4]*4 + [5]*4])
        decisions = [m["training_decision"] for m in results]
        self.assertEqual([d["utility"] for d in decisions], [10., 20., None])
        self.assertEqual([d["feedback_round"] for d in decisions], [1, 2, None])
        self.assertEqual([item[2] for item in runtime.policy.history], [9.8, 19.8])
        self.assertNotIn("fresh.error", runtime.policy.history[0][1])
        self.assertEqual(runtime.policy.history[1][1]["fresh.predicted"], 8)
        self.assertEqual(decisions[0]["feedback"]["rows"], 8)
        self.assertTrue(all(ep >= 0 for d in decisions for spans in d["spans"].values()
                            for ep, *_ in spans))
        self.assertNotIn("mean_return", runtime.policy.bank.input_ids)
        json.dumps(results, allow_nan=False)

    def test_skip_keeps_frames_then_two_heads_can_bind_different_experience(self):
        system = host(experience_tree=True, experience_frame_window=3, provenance="test")
        runtime = AdaptiveRuntime(budget=3)
        system.enable_training_decisions(runtime)
        system.enable_action_decisions(AdaptiveRuntime())
        with script(runtime, ("full", "replay"), None, None,
                    ("value", "age.1"), ("world", "fresh"), ("world", "age.2"), None, None), \
                patch.object(system.world, "fit", wraps=system.world.fit) as world, \
                patch.object(system.value, "fit", wraps=system.value.fit) as value:
            history = system.run()
        self.assertEqual([m["training_rows"] for m in history], [8, 0, 24, 0])
        self.assertEqual([m["replay_rows"] for m in history], [8, 16, 24, 32])
        self.assertEqual(world.call_count, 2)
        self.assertEqual(value.call_count, 2)
        self.assertEqual([r.episode for r in world.call_args.args[0]], [0]*4 + [1]*4 + [4]*4 + [5]*4)
        self.assertEqual([r.episode for r in value.call_args.args[0]], [2]*4 + [3]*4)
        d = history[2]["training_decision"]
        self.assertEqual(d["targets"], {"world": 16, "value": 8})
        self.assertEqual(d["facts"], {"world": [[0, 8], [16, 24]], "value": [[8, 16]]})
        log = system.training_provenance
        self.assertEqual(log.events(1)[-1].kind, "skip")
        self.assertEqual(log.events(2)[-1].details["feedback"], [[24, 32]])
        self.assertEqual(log.events(2)[-1].details["inputs"], d["facts"])
        self.assertEqual(log.events(2)[1].details["inputs"]["selected.value.age.1"], 1.)
        self.assertEqual(log.events(1)[0].details["inputs"]["previous.full.replay"], 1.)
        self.assertEqual(log.events(1)[0].details["inputs"]["fresh.decisions"], 8.)
        self.assertIn("fresh.decision_cost", log.events(1)[0].details["inputs"])
        self.assertFalse(log.events(3))
        self.assertNotIn("receipt", history[-1]["training_decision"])
        self.assertEqual(len(system.experience_tree.frames), 32)
        self.assertEqual(system.action_decisions.policy.count, 32)
        self.assertEqual(runtime.policy.count, 3)
        self.assertTrue(system.experience_tree.provenance.events(31))
        def action_inputs(index):
            events = system.experience_tree.provenance.events(index)
            return next(r.details["inputs"] for r in events if r.ref.lane == "runtime")
        self.assertNotIn("training.selected.full.rows", action_inputs(0))
        self.assertEqual(action_inputs(8)["training.selected.full.rows"], 8.)
        self.assertEqual(action_inputs(16)["training.selected.full.rows"], 0.)
        self.assertEqual(action_inputs(24)["training.selected.world.rows"], 16.)
        self.assertEqual(action_inputs(24)["training.selected.value.age.1"], 1.)
        self.assertNotIn("training.utility", action_inputs(24))
        self.assertEqual(d["utility"], d["feedback"]["reward"] - d["feedback"]["pain"])
        before = pickle.dumps((runtime, log))
        system.evaluate(1)
        self.assertEqual(before, pickle.dumps((runtime, log)))
        system.enable_training_decisions(None)
        self.assertIsNone(system._training_inputs)

    def test_growth_and_failure_sampling_belong_to_full_fit_only(self):
        class Pain(ActionWorld):
            def step(self, action):
                obs, _, done = super().step(action)
                return obs, Signal(pain=float(done)), done

        system = host(rounds=3, env=Pain, replay_size=8, slot_growth=True,
                      failure_replay_fraction=.5, failure_replay_tail_steps=1)
        runtime = AdaptiveRuntime(budget=3)
        system.enable_training_decisions(runtime)
        with script(runtime, ("full", "replay"), None,
                    ("full", "replay"), ("grow", False), None,
                    ("full", "replay"), ("failure", False), None), \
                patch.object(system, "grow_slots") as growth, \
                patch.object(system.world, "fit", wraps=system.world.fit) as world, \
                patch.object(system.value, "fit", wraps=system.value.fit) as value:
            results = system.run()
        self.assertEqual(growth.call_count, 2)
        self.assertEqual({r.episode for r in world.call_args_list[1].args[0]}, {2, 3})
        self.assertEqual({r.episode for r in value.call_args_list[1].args[0]}, {0, 1, 2, 3})
        self.assertEqual({r.episode for r in value.call_args.args[0]}, {4, 5})
        self.assertIsNone(results[-1]["training_decision"]["value_override"])

    def test_convergence_uses_common_population_and_cancels_last_choice(self):
        system = host(adaptive_rounds=True, max_rounds=6, min_rounds=2, value_residual_patience=1)
        runtime = AdaptiveRuntime()
        system.enable_training_decisions(runtime)
        with script(runtime, ("full", "replay"), None, None), \
                patch.object(system, "_value_residual", return_value=0.) as residual:
            system.config.convergence_validation_worlds = 0
            history = system.run()
        self.assertEqual(len(history), 2)
        self.assertEqual(len(residual.call_args.args[0]), 16)
        self.assertEqual(history[1]["training_rows"], 0)
        self.assertIsNone(runtime.pending)
        self.assertEqual(runtime.policy.count, 1)

    def test_action_and_training_have_distinct_feedback_clocks(self):
        system = host()
        runtime = AdaptiveRuntime()
        system.enable_training_decisions(runtime)
        with self.assertRaises(ValueError):
            system.enable_action_decisions(runtime)
        system.enable_training_decisions(None)
        system.enable_action_decisions(runtime)
        with self.assertRaises(ValueError):
            system.enable_training_decisions(runtime)
        system.enable_action_decisions(None)
        system.enable_training_decisions(runtime)
        pending = runtime.issue(TransitionState({"output": 0}))
        with self.assertRaises(RuntimeError):
            system.run()
        self.assertIs(runtime.pending, pending)
        with self.assertRaises(RuntimeError):
            system.enable_training_decisions(None)
        runtime.cancel(pending)

    def test_exception_does_not_credit_or_strand_a_request(self):
        for failure in ("fit", "evaluate", "collect_round", "score"):
            with self.subTest(failure=failure):
                system = host()
                runtime = AdaptiveRuntime()
                before = pickle.dumps(runtime)
                score = (lambda _: float("nan")) if failure == "score" else None
                system.enable_training_decisions(runtime, score=score)
                if failure == "score":
                    with self.assertRaises(ValueError):
                        system.run()
                else:
                    calls = [system.collect_round(8), ValueError()] if failure == "collect_round" else ValueError()
                    with patch.object(system, failure, side_effect=calls), self.assertRaises(ValueError):
                        system.run()
                self.assertIsNone(runtime.pending)
                self.assertEqual(before, pickle.dumps(runtime))

    def test_actual_consequences_can_displace_the_initial_choice(self):
        system = host(rounds=20, replay_size=0)
        runtime = AdaptiveRuntime(budget=1, exploration=1., seed=8, cost=.25)
        # All training actions receive the same measured score. The free
        # stop option should beat every equally effective paid operation.
        system.enable_training_decisions(runtime, score=lambda rows: fmean(1. for _ in rows))
        history = system.run()
        self.assertTrue(history[0]["training_decision"]["targets"])
        self.assertTrue(any(not m["training_decision"]["targets"] for m in history))
        runtime.policy.exploration = 0.
        with patch.object(system, "fit", wraps=system.fit) as fit:
            self.assertTrue(all(not m["training_rows"] for m in system.run()))
            fit.assert_not_called()
