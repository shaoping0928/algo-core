import pickle
import unittest

from core.arch import ExperienceTree, NodeReasoning, NodeReasoningConfig
from core.arch.node_recall import Operand, Prefix
from core.arch.types import Signal, Transition


def new_stream(**kw):
    ids = (9, 9, 17)
    tree = ExperienceTree(frame_window=kw.pop("frame_window", 0))
    config = NodeReasoningConfig(**kw)
    tree.enable_node_history(ids, capacity=config.capacity)
    return NodeReasoning(ids, config), tree


def episode(brain, tree, *, learn=True, flip=False, local=False):
    ep = tree.next_episode
    x, y = (-1.)**ep, (-1.)**(ep//2)
    cue = (x, 0., 0.)
    now = (0., y, 0.)
    target = y if local else x * y * (-1 if flip else 1)
    tree.append(Transition(cue, 0, now, Signal(), ep, 0))
    issued = brain.issue(tree, ep, now, 0, now, learn=learn)
    tree.append(Transition(now, 0, (0., y, target), Signal(done=True), ep, 1), prediction=now)
    return issued, brain.settle(tree) if learn else None


class NodeReasoningTests(unittest.TestCase):
    def test_previous_stage_and_change_are_as_of_the_exact_prefix(self):
        t = ExperienceTree(frame_window=1)
        frames = [(4.,), (2.,), (0.,), (0.,), (100.,)]
        for i, (x, y) in enumerate(zip(frames, frames[1:])):
            t.append(Transition(x, 0, y, Signal(), 0, i),
                     cut="boundary" if i in (1, 3) else None)
        # The second boundary is already in storage when this old fact is
        # investigated. Its summary must not appear at the earlier address.
        p = Prefix(t, 3, 0, (0.,), 0, 4)
        self.assertEqual(p.read(Operand("stage", 0)), (3., (0, 2)))
        self.assertEqual(p.read(Operand("change", 0)), (2., (1, 2)))
        self.assertEqual(p.read(Operand("lag", 0)), (0., (2, 3)))
        self.assertEqual(Prefix(t, 3, 0, (0.,), 0, 1).read(Operand("change", 0)),
                         (None, None))
        new = Prefix(t, 4, 1, (100.,), 0, 4)
        for kind in ("stage", "change", "lag"):
            self.assertEqual(new.read(Operand(kind, 0)), (None, None))

    def test_separate_proposal_validation_and_paid_use(self):
        brain, tree = new_stream(frame_window=2)
        for i in range(48):
            out, report = episode(brain, tree)
            self.assertEqual(out.prediction[2], 0.)
            if i >= 16:
                trial, = report["trials"]
                self.assertEqual(trial["gain"], 1.)
                self.assertTrue(trial["validating"])
                self.assertEqual(trial["sources"][0][1], (2*i, 2*i+1))
            self.assertEqual(tree.frames[-1].prediction[2], 0.)
        self.assertEqual([(e["step"], e["action"]) for e in brain.events],
                         [(16, "propose"), (48, "active")])
        self.assertEqual(brain.studies[2].policy.count, 0)
        for _ in range(64):
            episode(brain, tree)
        frozen = pickle.dumps(brain)
        out, _ = episode(brain, tree, learn=False)
        self.assertEqual(out.prediction[2], tree.frames[-1].after[2])
        self.assertEqual(out.operations, ("change", "compute", "stop"))
        self.assertEqual(pickle.dumps(brain), frozen)
        # Missing history cannot be read from the preceding episode.
        now = (0., 1., 0.)
        miss = brain.issue(tree, tree.next_episode, now, 0, now)
        self.assertEqual(miss.prediction, now)

    def test_high_cost_changes_use_but_not_the_definition(self):
        brain, tree = new_stream(cost=1.)
        for _ in range(112):
            episode(brain, tree)
        self.assertIn("active", [e["action"] for e in brain.events])
        out, _ = episode(brain, tree, learn=False)
        self.assertEqual(out.operations, ("stop",))
        self.assertEqual(out.prediction[2], 0.)

    def test_invalid_issues_cancellation_and_exactly_one_fact(self):
        brain, tree = new_stream()
        for _ in range(80):
            episode(brain, tree)
        frozen = pickle.dumps(brain)
        ep, now = tree.next_episode, (0., 1., 0.)
        with self.assertRaises(ValueError):
            brain.issue(tree, ep, now, 0, (0., 0., float("nan")), learn=True)
        brain.issue(tree, ep, now, 0, now, learn=True)
        with self.assertRaises(RuntimeError):
            brain.issue(tree, ep, now, 0, now, learn=True)
        brain.cancel()
        self.assertEqual(pickle.dumps(brain), frozen)
        brain.issue(tree, ep, now, 0, now, learn=True)
        with self.assertRaises(ValueError):
            brain.settle(tree)
        self.assertEqual(pickle.dumps(brain), frozen)
        brain.issue(tree, ep, now, 0, now, learn=True)
        tree.append(Transition(now, 1, now, Signal(done=True), ep, 0), prediction=now)
        with self.assertRaises(ValueError):
            brain.settle(tree)
        self.assertEqual(pickle.dumps(brain), frozen)
        episode(brain, tree)
        with self.assertRaises(RuntimeError):
            brain.settle(tree)

    def test_no_authority_from_fit_or_one_lucky_window(self):
        brain, tree = new_stream()
        for i in range(48):
            episode(brain, tree, flip=i >= 32)
        self.assertIn("rejected", [e["action"] for e in brain.events])
        self.assertNotIn("active", [e["action"] for e in brain.events])
        out, _ = episode(brain, tree, learn=False)
        self.assertEqual(out.operations, ())

    def test_reversal_withdraws_old_rule_and_revalidates_the_new_coefficient(self):
        brain, tree = new_stream(window=6, exploration=.25)
        for i in range(192):
            episode(brain, tree, flip=i >= 64)
        transitions = [e for e in brain.events if e["action"] in ("active", "retired")]
        self.assertEqual([e["action"] for e in transitions], ["active", "retired", "active"])
        first, withdrawn, second = transitions
        self.assertEqual(first["expression"], withdrawn["expression"])
        self.assertLess(withdrawn["gain"], 0.)
        self.assertGreaterEqual(second["step"] - withdrawn["step"], 12)
        self.assertIn("(-1.0)", second["expression"])
        forecast, _ = episode(brain, tree, learn=False, flip=True)
        self.assertEqual(forecast.prediction, tuple(tree.frames[-1].after))

    def test_read_last_signed_error_not_current_outcome(self):
        brain, tree = new_stream(frame_window=1)
        now = (0., 0., 0.)
        base = (.5, 0., 0.)
        for ep in range(128):
            sign = (-1.)**ep
            tree.append(Transition(now, 0, now, Signal(), ep, 0), prediction=(0., -sign, 0.))
            prediction = brain.issue(tree, ep, now, 0, base, learn=ep < 96)
            actual = (.5 + sign * .25, 0., 0.)
            tree.append(Transition(now, 0, actual, Signal(done=True), ep, 1), prediction=base)
            if ep < 96:
                brain.settle(tree)
            else:
                self.assertEqual(prediction.prediction, actual)
                self.assertEqual(prediction.operations, ("residual", "compute", "stop"))
        self.assertEqual(brain.events[-1]["expression"], "baseline+(0.25)*copy(residual(x1))")

    def test_local_explanation_and_no_budget_prevent_redundant_reads(self):
        for local in (True, False):
            brain, tree = new_stream(budget=3 if local else 1)
            for _ in range(80):
                episode(brain, tree, local=local)
            self.assertFalse(brain.events)

    def test_sparse_evidence_and_no_advertised_query_step(self):
        from probes.node_reasoning_probe import run
        report = run(7, "original", held=24, full_stream=True)
        scores = report["frozen"]
        self.assertEqual(scores["exact"], 24)
        self.assertEqual(scores["ordinary"]["changed"], 0)
        self.assertEqual(scores["all_steps"]["budget_reads"], 24)
        active, = [e for e in report["events"] if e["action"] == "active"]
        self.assertGreater(active["opportunities"], 2*NodeReasoningConfig().window)

    def test_boundaries_and_config(self):
        for bad in (dict(budget=0), dict(cost=float("nan")), dict(capacity=1),
                    dict(window=1), dict(width=True), dict(exploration=-1)):
            with self.assertRaises(ValueError):
                NodeReasoningConfig(**bad)
        brain, t = new_stream()
        for other in (ExperienceTree(), t):
            if other is t:
                brain = NodeReasoning((9, 17, 9), brain.config)
            with self.assertRaises(ValueError):
                brain.issue(other, 0, (0.,)*3, 0, (0.,)*3, learn=True)
