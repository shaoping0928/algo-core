"""Shared identity, persistence, and real host traces."""
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import (EvaluationConfig, ExperienceTree, FactRef, FuzzyPointerConfig, OperationRecord,
                       ProvenanceLog, Signal, StageRecallConfig, State, SystemConfig, Transition)
from core.arch.host_provenance import record_host
from core.arch.stage_bridge import StageBridge
from core.arch.stage_recall import StageRecall
from probes import internal_state_transition_probe as fixture
from probes.operation_provenance_probe import host_trace
from tests.test_arch_experience_tree import row
from tests.test_stage_recall import commit, demand, prefix, train


class ProvenanceTests(unittest.TestCase):
    def test_detached_atomic_publication_and_reverse_lookup(self):
        log = ProvenanceLog("run")
        batch = log.collect(2)
        event = OperationRecord(batch.fact.op("x", 0), "read", reads=((0, 2),),
                                details={"values": [1, 2]})
        batch.add(event)
        self.assertEqual(log.events(2), ())
        with self.assertRaises(ValueError):
            batch.add(event)
        child = OperationRecord(batch.fact.op("x", 1), "compute", parents=(event.ref,))
        batch.add(child)
        with self.assertRaises(ValueError):
            ProvenanceLog("run").commit(batch)
        log.commit(batch)
        event.details["values"].clear()
        log.get(event.ref).details.clear()
        self.assertEqual(log.get(event.ref).details["values"], [1, 2])
        self.assertEqual(log.users(log.fact(1)), (log.get(event.ref),))
        self.assertEqual(log.users(log.fact(2)), ())
        self.assertEqual(log.users(event.ref), (child,))
        with self.assertRaises(ValueError):
            log.commit(batch)
        self.assertEqual(log.status(FactRef("elsewhere", 2)), "foreign")
        self.assertEqual(log.status(batch.fact.op("y", 0)), "unobserved")
        self.assertEqual(log.status(child.ref), "recorded")

    def test_invalid_graph_and_payload_never_publish_partial_batch(self):
        log = ProvenanceLog("run")
        batch = log.collect(2)
        ref = batch.fact.op("proposal", 0)
        for parent in (FactRef("other", 0).op("p", 0), log.fact(3).op("p", 0), ref):
            with self.assertRaises(ValueError):
                batch.add(OperationRecord(ref, "read", parents=(parent,)))
        for read in ((-1, 0), (1, 1), (2, 3)):
            with self.assertRaises(ValueError):
                OperationRecord(ref, "read", reads=(read,))
        batch.add(OperationRecord(ref, "read"))
        batch.add(OperationRecord(batch.fact.op("x", 1), "compute", details={"x": float("nan")}))
        with self.assertRaises(ValueError):
            log.commit(batch)
        self.assertEqual(log.events(2), ())
        with self.assertRaises(ValueError):
            ProvenanceLog(" ", 1)
        with self.assertRaises(ValueError):
            ProvenanceLog("test", 0)

    def test_expired_and_never_recorded_survive_window_and_checkpoint(self):
        tree = ExperienceTree(frame_window=1)
        tree.append(row(0))
        log = tree.enable_provenance("run", capacity=2)
        with self.assertRaises(ValueError):
            tree.enable_provenance("different")
        for i in (1, 2, 3):
            tree.append(row(i))
            batch = log.collect(i)
            if i != 2:
                batch.bind(i + 5)
            batch.add(OperationRecord(batch.fact.op("a", 0), "write"))
            log.commit(batch)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tree.json"
            tree.save(path)
            loaded = ExperienceTree.load(path)
        saved = loaded.provenance
        self.assertEqual(log.dump(), saved.dump())
        self.assertEqual(saved.status(log.fact(1)), "expired")
        self.assertEqual(saved.status(log.fact(0)), "unobserved")
        self.assertEqual(saved.status(log.fact(4)), "unobserved")
        self.assertEqual(loaded.frames[1].step, 1)
        self.assertIsNone(saved.resolve(6))
        self.assertEqual(saved.resolve(8), log.fact(3))
        loaded.append(row(4))
        with self.assertRaises(ValueError):
            saved.commit(saved.collect(3))
        batch = saved.collect(4)
        batch.bind(6)
        with self.assertRaises(ValueError):
            saved.commit(batch)
        saved.commit(saved.collect(4))
        with self.assertRaises(ValueError):
            ProvenanceLog.restore(saved.dump(), stop=4)

    def test_disabled_tree_remains_a_legacy_checkpoint(self):
        tree = ExperienceTree()
        tree.append(row(0))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tree.json"
            tree.save(path)
            self.assertNotIn("provenance", json.loads(path.read_text(encoding="utf8")))
            self.assertIsNone(ExperienceTree.load(path).provenance)

    def test_replay_rejects_foreign_fact_even_when_observations_agree(self):
        tree = ExperienceTree()
        log = tree.enable_provenance("run")
        replay = tree.replay_window(1)
        fact = row(0)
        tree.append(fact)
        fact.info["fact_ref"] = FactRef("unrelated", 0)
        with self.assertRaises(ValueError):
            replay.extend([fact])
        fact.info["fact_ref"] = log.fact(0)
        replay.extend([fact])
        self.assertEqual(replay[0].info["fact_ref"], log.fact(0))

    def test_stage_correct_prediction_needs_actual_planner_path(self):
        for planned in (False, True):
            recall = train()
            tree = prefix(6, window=1)
            log = tree.enable_provenance("stage")
            q = recall.prepare(tree, 6, State([0]), demand())
            if planned:
                q.stage_states(np.zeros((2, 1)), [0, 1])
            q.begin(1, [0.])
            commit(tree, 6, 2, 0., 1, 1.)
            batch = log.collect(2)
            q.settle(tree.frames[-1], provenance=batch)
            record_host(batch, tree, {"stage_recall_audit": q.audit})
            log.commit(batch)
            stage = log.get(batch.fact.op("stage", 0))
            action = log.get(batch.fact.op("action", 0))
            self.assertTrue(stage.details["audit"]["correct"])
            self.assertEqual(stage.status, "trial")
            self.assertEqual(stage.reads, ((0, 1),))
            self.assertEqual(stage.parents, (batch.fact.op("pointer.answer", 0),))
            plan = batch.fact.op("stage.plan", 0)
            self.assertEqual(action.parents, (plan,) if planned else ())
            if planned:
                self.assertEqual(log.get(plan).reads, ((0, 1),))
                self.assertIsNotNone(log.get(plan).details["path"])
            self.assertEqual(log.get(batch.fact.op("pointer.read", 0)).reads, ((0, 1),))
            self.assertIs(log.get(batch.fact.op("pointer.answer", 0)).details["prediction"], True)

    def test_shadow_fuzzy_trial_retains_witness_without_a_planning_edge(self):
        recall = StageRecall(StageRecallConfig(target="observation", shadow_only=True,
                                               fuzzy=FuzzyPointerConfig()), 2, StageBridge())
        tree = ExperienceTree()
        log = tree.enable_provenance("fuzzy")
        for i, (x, action, y) in enumerate([((.98, .2), 1, (1., 1.)),
                                             ((-1., 0.), 1, (-1., -1.)),
                                             ((0., -1.), 0, (1., 0.))]):
            tree.append(Transition(np.asarray(x), action, np.asarray(y), Signal(), 0, i))
        q = recall.prepare(tree, 0, State([1., 0.]), demand())
        q.stage_states(np.zeros((1, 2)), [1])
        q.begin(1, [0., 0.])
        tree.append(Transition(np.array([1., 0.]), 1, np.ones(2), Signal(), 0, 3))
        batch = log.collect(3)
        q.settle(tree.frames[-1], provenance=batch)
        record_host(batch, tree, {"stage_recall_audit": q.audit})
        log.commit(batch)
        stage = log.get(batch.fact.op("stage", 0))
        self.assertEqual((stage.details["source"], stage.reads, stage.parents), ("fuzzy", ((0, 1),), ()))
        self.assertEqual(log.get(batch.fact.op("action", 0)).parents, ())

    def test_host_chain_actual_actions_and_replay(self):
        result = host_trace()
        self.assertEqual(result["matching_frames"], result["restored"])
        self.assertEqual(result["replayed"], 180)
        self.assertEqual(result["visible"], 175)
        self.assertEqual(result["decisions"], dict(keep=7, swap=4, skip=2))
        self.assertEqual(result["updates"], 11)
        self.assertEqual(result["comparison_gains"], [0] * 11)
        self.assertEqual(result["nonvoters"], {"better": 59})
        self.assertEqual(max(item["support"] for item in result["validation"]), 19)
        example = result["example"]
        self.assertEqual([r["kind"] for r in example["chain"]],
                         ["propose", "validate", "active", "stage", "compute", "stop"])
        self.assertEqual(example["chain"][-3]["reads"], ((148, 149),))
        self.assertEqual(example["chain"][-1]["details"]["estimate"], 1)
        self.assertEqual(example["prediction"], [0.])
        self.assertEqual(example["decision_cost"], .02)
        read, answer, stage, action = example["query"]
        self.assertEqual(read["reads"], ((147, 148),))
        self.assertEqual(read["details"]["routes"][0][0]["frame"], 147)
        self.assertEqual(read["details"]["prior"]["hits"], 4)
        self.assertEqual(read["details"]["min_confirmations"], 30)
        self.assertTrue(read["details"]["hit"])
        self.assertFalse(read["details"]["voted"])
        self.assertIsNone(answer["details"]["selected"])
        self.assertEqual((stage["status"], action["parents"]), ("trial", ()))
        last = result["comparisons"][-1]
        self.assertEqual([p["fact"]["index"] for p in last["parents"] if p["lane"] == "pool"],
                         [179, 181])
        review = next(r for r in result["pool"] if r["ref"]["fact"]["index"] == 181)
        self.assertEqual((review["layout"], review["reason"], review["details"]["evaluated"]),
                         ("review", "unresolved", 0))
        self.assertIsNone(review["version"])

    def test_background_evaluation_keeps_its_original_owner(self):
        source = fixture.warm_source()
        with patch.object(fixture, "SystemConfig", partial(SystemConfig, provenance="timing")):
            host = fixture.build_host(source, improvement="live", evaluation=EvaluationConfig())
        rows = host.collect_round(90)
        log = host.experience_tree.provenance
        measured = [r for row in rows for r in log.events(row.info["fact_ref"].index)
                    if r.ref.lane == "pool.feedback" and r.details["measurement"]["closed"]]
        self.assertTrue(measured)
        for event in measured:
            owner, = (log.get(p) for p in event.parents if p.lane == "pool")
            self.assertEqual(owner.version, event.version)
            self.assertEqual(event.details["step"] - owner.details["step"], 24)
