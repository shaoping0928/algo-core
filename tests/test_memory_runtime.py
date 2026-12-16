import unittest

import numpy as np

from core.arch import (
    MemoryContext, MemoryGraph, MemoryKeys, MemoryNode, MemoryRuntime,
    OperationCandidate, RegisterObservation,
)
from core.arch.memory_nodes import NodeContext


def node(uid, parts, *, step=0, schema="x", hidden=(1.0, 0.0)):
    return MemoryNode.from_key(
        uid, "record", hidden, {},
        context=MemoryContext(
            episode=0, step=step, schema=schema,
            nodes=NodeContext(observed=parts),
        ),
    )


class OperationCandidateTests(unittest.TestCase):
    def test_canonical_operations_validate_structure(self):
        read = OperationCandidate.read(2)
        self.assertEqual((read.kind, read.slots, read.cost), ("read", (2,), 1))
        self.assertEqual(OperationCandidate.bypass().cost, 0)
        self.assertEqual(OperationCandidate.merge(1).cost, 2)
        with self.assertRaises(ValueError):
            OperationCandidate("unknown")
        with self.assertRaises(ValueError):
            OperationCandidate("read", (0,), -1)
        with self.assertRaises(ValueError):
            OperationCandidate("read", (0, 0), 1)
        with self.assertRaises(ValueError):
            OperationCandidate("read", (-1,), 1)
        with self.assertRaises(ValueError):
            OperationCandidate("read", (0,), 1, scope="unknown")
        self.assertEqual(OperationCandidate("write", (), 1, scope="store").scope,
                         "store")


class MemoryRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.runtime = MemoryRuntime(2, schema="x")

    def test_observe_is_read_only_and_matches_capture(self):
        a = node(0, ((0, 0, 1.0),))
        self.runtime.execute(OperationCandidate.write(), node=a)
        self.runtime.tick()
        saved = self.runtime.retained()
        view = self.runtime.observe(((0, 0, 1.0),), before=(0, 2))
        expected = RegisterObservation.capture(
            self.runtime.bank, ((0, 0, 1.0),), before=(0, 2), schema="x",
        )
        self.assertEqual(view, expected)
        self.assertEqual(self.runtime.retained(), saved)
        self.assertEqual(view.bindings[0].record, 0)

    def test_execute_covers_write_read_merge_sync_and_bypass(self):
        a = node(0, ((0, 0, 1.0),), step=0)
        b = node(1, ((0, 0, 3.0),), step=1)
        result = self.runtime.execute(OperationCandidate.write(), node=a)
        self.assertTrue(result.written)
        self.assertEqual((result.slot, result.retained), (0, (0,)))
        result = self.runtime.execute(OperationCandidate.write(1), node=b)
        self.assertTrue(result.written)
        self.assertEqual((result.slot, result.retained), (1, (0, 1)))
        view = self.runtime.observe(((0, 0, 2.0),), before=(0, 2))
        candidates = self.runtime.available_candidates(
            view, budget=2, allow_write=True, allow_merge=True,
        )
        self.assertIn(OperationCandidate.bypass(), candidates)
        self.assertIn(OperationCandidate.read(0), candidates)
        self.assertIn(OperationCandidate.read(1), candidates)
        self.assertIn(OperationCandidate.merge(0), candidates)
        self.assertIn(OperationCandidate.write(0), candidates)
        read = self.runtime.execute(OperationCandidate.read(0))
        self.assertEqual(read.content, ((0, 0, 1.0),))
        self.assertEqual(read.origin, (0, 0))
        merged = node(2, ((0, 0, 4.0),), step=2)
        outcome = self.runtime.execute(OperationCandidate.merge(0), node=merged)
        self.assertTrue(outcome.written)
        self.assertEqual(outcome.evicted, 0)
        self.assertEqual(outcome.derived, ((0, 0, 4.0),))
        self.assertEqual(self.runtime.retained(), (2, 1))
        self.assertEqual(self.runtime.execute(OperationCandidate.bypass()).operation,
                         OperationCandidate.bypass())
        synced = self.runtime.execute(
            OperationCandidate.advance(), nodes=[b, merged],
        )
        self.assertEqual(synced.operation.kind, "advance")
        self.assertEqual(set(self.runtime.retained()), {1, 2})

    def test_candidates_respect_budget(self):
        self.runtime.execute(OperationCandidate.write(), node=node(0, ()))
        view = self.runtime.observe((), before=(0, 1))
        candidates = self.runtime.available_candidates(
            view, budget=1, allow_write=True, allow_merge=True,
        )
        self.assertTrue(all(candidate.cost <= 1 for candidate in candidates))
        self.assertNotIn(OperationCandidate.merge(0), candidates)

    def test_runtime_bridges_store_and_working_bank(self):
        store = MemoryGraph()
        runtime = MemoryRuntime(2, schema="x", store=store)
        first = runtime.remember(
            "record",
            keys=MemoryKeys(extra={"focus": [1.0, 0.0]}),
            value={"next": 1},
            context=MemoryContext(
                episode=0, step=0, schema="x",
                nodes=NodeContext(observed=((0, 0, 1.0),)),
            ),
            cache=True,
        )
        second = runtime.remember(
            "record",
            keys=MemoryKeys(extra={"focus": [0.0, 1.0]}),
            value={"next": 2},
            context=MemoryContext(
                episode=0, step=1, schema="x",
                nodes=NodeContext(observed=((0, 0, 2.0),)),
            ),
        )
        self.assertEqual((first.operation.kind, first.operation.scope),
                         ("write", "store"))
        self.assertEqual((first.record, first.slot, first.written), (0, 0, True))
        self.assertEqual((second.record, second.slot, second.written),
                         (1, None, False))
        self.assertEqual(len(store), 2)
        outcome = runtime.retrieve(
            [1.0, 0.0], space="focus", k=2, context={"schema": "x"},
        )
        self.assertEqual((outcome.operation.kind, outcome.operation.scope),
                         ("load", "store"))
        self.assertEqual(outcome.records, (0, 1))
        self.assertEqual(len(outcome.loaded_slots), 2)
        self.assertEqual(runtime.retained(), (0, 1))
        excluded = runtime.retrieve(
            [1.0, 0.0], space="focus", k=2, exclude=(0,),
        )
        self.assertEqual(excluded.records, (1,))
        # The persistent-store mirror and the cached node use the same record.
        runtime.execute(OperationCandidate.read(0))
        self.assertEqual(runtime.last_outcome.record, None)
        self.assertEqual(runtime.last_outcome.content, ((0, 0, 1.0),))


if __name__ == "__main__":
    unittest.main()
