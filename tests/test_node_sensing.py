import pickle
import unittest

from core.arch import ExperienceTree, NodeReasoning, NodeReasoningConfig, SequentialDecisionPolicy
from core.arch.types import Signal, Transition
from probes import node_sensing_probe as probe


class NodeSensingTests(unittest.TestCase):
    def test_content_can_reverse_the_next_choice_on_identical_current_input(self):
        for world, positive in (("positive", True), ("negative", False)):
            run = probe.run(7, world, "both")
            self.assertEqual(run["stats"]["matched"], 128)
            self.assertEqual(run["stats"]["ordinary_changes"], 0)
            self.assertEqual(run["stats"]["second_read"], 64)
            self.assertEqual(run["stats"]["selective_stop"], 64)
            first, second = (run["examples"][key]["steps"] for key in ("1.5", "-1.5"))
            self.assertEqual(first[0], second[0])
            self.assertNotIn("value", first[0]["inputs"])
            self.assertEqual(first[1]["inputs"]["value"], 1.5)
            self.assertEqual(second[1]["inputs"]["value"], -1.5)
            self.assertEqual(first[1]["readings"][:4], second[1]["readings"][:4])
            self.assertEqual(first[1]["action"], "change" if positive else "stop")
            self.assertEqual(second[1]["action"], "stop" if positive else "change")
            for path in (first, second):
                self.assertEqual([s["inputs"]["clock"] for s in path], list(range(len(path))))
                self.assertFalse(any(s["reason"].startswith("probe") for s in path))

    def test_control_uses_same_expression_and_outcomes(self):
        counted = probe.run(7, "positive", "paths")
        sensed = probe.run(7, "positive", "both")
        for key in ("expression", "born", "step", "opportunities", "gain", "extra"):
            self.assertEqual(counted["active"][0][key], sensed["active"][0][key])
        self.assertLess(sensed["stats"]["loss"], counted["stats"]["loss"])
        self.assertEqual(probe.run(7, "always", "both")["stats"]["loss"], 0.)

    def test_internal_reads_are_staged_and_cancelled_without_external_credit(self):
        brain = NodeReasoning(probe.IDS, NodeReasoningConfig(
            window=8, internal_sensing="full", seed=7, sequence_exploration=True))
        tree = ExperienceTree()
        tree.enable_node_history(probe.IDS)
        for ep in range(72):
            x, y = (-1.)**ep, (-1.)**(ep // 2)
            before, now = (x, 0., 0.), (0., y, 0.)
            tree.append(Transition(before, 0, now, Signal(), ep, 0))
            if ep == 71:
                saved = pickle.dumps(brain)
                issued = brain.issue(tree, ep, now, 0, now, learn=True)
                self.assertEqual(len(tree.frames), 2*ep+1)
                self.assertTrue(issued.decisions)
                brain.cancel()
                self.assertEqual(pickle.dumps(brain), saved)
            result = brain.issue(tree, ep, now, 0, now, learn=True)
            tree.append(Transition(now, 0, (0., y, x*y), Signal(done=True), ep, 1),
                        prediction=now)
            trial = brain.settle(tree)
            if result.decisions:
                steps = trial["trials"][0]["internal"]
                self.assertEqual(steps[0]["clock"], 0)
                self.assertNotIn("value", steps[0])
                if len(steps) > 1:
                    self.assertEqual(steps[1]["value"], x)
            self.assertEqual(brain.clock, ep + 1)

    def test_sequence_probe_respects_budget_stops_and_freeze(self):
        policy = SequentialDecisionPolicy(("n",), ("read",), exploration=1., cost=.1)
        lengths = set()
        for _ in range(32):
            actions = []
            trace = policy.run(lambda: ((len(actions),), {"read": ()}),
                               lambda a: (actions.append(a),), budget=3,
                               learn=True, sequence_exploration=True)
            lengths.add(len(actions))
            self.assertAlmostEqual(trace.cost, len(actions)*.1)
            self.assertEqual(trace.steps[-1].action.kind, "stop")
            self.assertIn(trace.steps[-1].reason, ("probe-stop", "budget"))
            policy.settle(trace, 0.)
        self.assertEqual(lengths, {1, 2, 3})
        saved = pickle.dumps(policy)
        def frozen(use_sequence):
            return policy.run(lambda: ((0,), {"read": ()}), lambda a: (), budget=3,
                              sequence_exploration=use_sequence)
        trace = frozen(True)
        self.assertEqual(trace, frozen(False))
        self.assertEqual(trace.steps[0].reason, "greedy")
        self.assertEqual(pickle.dumps(policy), saved)
        trace = policy.run(lambda: ((0,), {}), None, budget=3, learn=True,
                           sequence_exploration=True)
        self.assertEqual(trace.steps[0].reason, "exhausted")
        policy.cancel(trace)

    def test_configuration(self):
        for args in (dict(internal_sensing=True), dict(internal_sensing="invalid"),
                     dict(sequence_exploration=1)):
            with self.assertRaises(ValueError):
                NodeReasoningConfig(**args)
