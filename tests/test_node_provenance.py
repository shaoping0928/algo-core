import pickle
import unittest
from unittest.mock import patch

from core.arch.node_recall import Prefix
from core.arch.provenance import ProvenanceLog
from core.arch.types import Signal, Transition
from tests.test_node_reasoning import episode, new_stream


def forecast(brain, tree, log, *, flip=False, twin=False):
    ep = tree.next_episode
    x, y = (-1.)**ep, (-1.)**(ep//2)
    now = (0., y, 0.)
    tree.append(Transition((x, 0., 0.), 0, now, Signal(), ep, 0))
    baseline = (0., 0., 0.) if twin else now
    issued = brain.issue(tree, ep, now, 0, baseline, learn=True)
    batch = log.collect(len(tree.frames))
    after = (x*y, x*y, 0.) if twin else (0., y, -x*y if flip else x*y)
    tree.append(Transition(now, 0, after, Signal(done=True), ep, 1), prediction=baseline)
    report = brain.settle(tree, provenance=batch)
    log.commit(batch)
    return issued, report


class NodeProvenanceTests(unittest.TestCase):
    def test_two_coordinates_sharing_a_node_and_read_keep_separate_origins(self):
        brain, tree = new_stream(window=6)
        log = ProvenanceLog("demo")
        for _ in range(64):
            forecast(brain, tree, log, twin=True)
        reads = log.users(log.fact(126))
        self.assertEqual({(r.ref.lane, r.target, r.version) for r in reads},
                         {("node.0", 9, 12), ("node.1", 9, 6)})
        for op in reads:
            active = log.get(op.parents[0])
            self.assertEqual((active.kind, active.ref.lane, active.version),
                             ("active", op.ref.lane, op.version))

    def test_validation_activation_and_paid_steps_retain_issue_time_evidence(self):
        brain, tree = new_stream(frame_window=2, internal_sensing="full")
        control = new_stream(frame_window=2, internal_sensing="full")
        log = ProvenanceLog("demo")
        paid = None
        for ep in range(96):
            issued, report = forecast(brain, tree, log)
            self.assertEqual((issued, report), episode(*control))
            if issued.operations == ("change", "compute", "stop"):
                paid = (ep, issued.decisions[0][1])
        self.assertEqual(brain.events, control[0].events)
        self.assertEqual(pickle.dumps(brain.studies[2].policy),
                         pickle.dumps(control[0].studies[2].policy))
        proposal, = log.events(31)
        last, active = log.events(95)
        self.assertEqual((proposal.kind, last.kind, active.kind), ("propose", "validate", "active"))
        self.assertEqual(proposal.reads, tuple((i, i+1) for i in range(1, 31, 2)))
        self.assertEqual(proposal.details["step"], 16)
        self.assertEqual(last.parents, (proposal.ref,))
        self.assertEqual(active.parents, (last.ref,))
        self.assertEqual(last.reads, ((94, 95),))
        self.assertEqual(last.details["reads"][0]["value"], -1.)
        self.assertEqual(last.details["reads"][0]["node_id"], 9)
        self.assertEqual(last.details["precompute"]["slot.0.sign"], -1)
        self.assertEqual(last.cost, 0.)
        self.assertEqual(last.details["gain"], 1.)
        self.assertIsNotNone(paid)
        ep, trace = paid
        read, compute, stop = log.events(2*ep+1)
        self.assertEqual(read.parents, (active.ref,))
        self.assertEqual(compute.parents, (read.ref,))
        self.assertEqual(stop.parents, (compute.ref,))
        self.assertEqual(log.users(log.fact(2*ep)), (read,))
        self.assertEqual(read.reads, ((2*ep, 2*ep+1),))
        self.assertEqual((compute.reads, stop.reads), ((), ()))
        self.assertNotIn("value", read.details["inputs"])
        self.assertEqual(compute.details["inputs"]["value"], (-1.)**ep)
        self.assertNotIn("actual", compute.details)
        self.assertEqual(compute.details["result"], stop.details["actual"])
        self.assertEqual(read.cost + compute.cost + stop.cost, trace.cost)
        for row, step in zip((read, compute, stop), trace.steps, strict=True):
            self.assertEqual((row.ref.lane, row.target, row.version), ("node.2", 17, 16))
            self.assertEqual((row.kind, row.reason), (step.action.kind, step.reason))
            self.assertEqual(row.details["revision"], trace.revision)
            self.assertEqual(row.details["remaining"], step.remaining)
            self.assertEqual(tuple(row.details["readings"].values()), step.action.readings)
            self.assertEqual([(o["kind"], o["value"], o["support"]) for o in row.details["options"]],
                             [(o.kind, o.value, o.support) for o in step.options])

    def test_skipped_and_missing_validation_are_distinct_and_never_reissued(self):
        for passive, expected in ((True, "unread"), (False, "missing")):
            brain, tree = new_stream(passive_inputs=passive)
            for _ in range(16):
                episode(brain, tree)
            ep, now = tree.next_episode, (0., 1., 0.)
            log = ProvenanceLog("demo")
            batch = log.collect(len(tree.frames))
            brain.issue(tree, ep, now, 0, now, learn=True)
            tree.append(Transition(now, 0, now, Signal(done=True), ep, 0), prediction=now)
            with patch.object(Prefix, "read", side_effect=AssertionError):
                brain.settle(tree, provenance=batch)
            row, = batch.operations
            self.assertEqual(row.kind, "validate")
            self.assertEqual((row.parents, row.reads), ((), ()))
            self.assertEqual(row.details["reads"][0]["state"], expected)
            self.assertIsNone(row.details["result"])
            self.assertEqual(row.details["estimate"], 0.)

    def test_replacement_has_its_own_origin_after_eviction_and_restore(self):
        brain, tree = new_stream(window=6, exploration=.25)
        log = ProvenanceLog("demo", capacity=12)
        active, retired = [], []
        for ep in range(192):
            if ep == 62:
                brain = pickle.loads(pickle.dumps(brain))
                log = ProvenanceLog.restore(log.dump(), stop=len(tree.frames))
            forecast(brain, tree, log, flip=ep >= 64)
            for op in log.events(2*ep+1):
                if op.kind == "propose":
                    self.assertFalse(op.parents)
                elif op.kind == "active":
                    active.append(op)
                elif op.kind == "retired":
                    retired.append(op)
                elif op.phase == "decision" and op.ref.index == 0:
                    self.assertEqual(op.parents, (active[-1].ref,))
        self.assertEqual((len(active), len(retired)), (2, 1))
        self.assertEqual(retired[0].version, active[0].version)
        self.assertGreater(active[1].version, active[0].version)
        self.assertEqual(log.status(active[-1].ref), "expired")

    def test_wrong_frame_does_not_learn_or_publish(self):
        brain, tree = new_stream()
        for _ in range(56):
            episode(brain, tree)
        saved = pickle.dumps(brain)
        ep, now = tree.next_episode, (0., 1., 0.)
        batch = ProvenanceLog("demo").collect(len(tree.frames)+1)
        brain.issue(tree, ep, now, 0, now, learn=True)
        tree.append(Transition(now, 0, now, Signal(done=True), ep, 0), prediction=now)
        with self.assertRaises(ValueError):
            brain.settle(tree, provenance=batch)
        self.assertFalse(batch.operations)
        self.assertEqual(pickle.dumps(brain), saved)
