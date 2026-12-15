"""Tests for the fixed-capacity memory register bank."""
from __future__ import annotations

import unittest

import numpy as np

from core.arch.memory_nodes import (
    MemoryContext, MemoryGraph, MemoryKeys, MemoryStats,
)
from core.arch.memory_readout import MemoryReadout
from core.arch.memory_registers import MemoryRegisterBank


def add_node(
    graph, kind, colour, *, net=1.0, episode=None, step=None,
    support=1.0,
):
    return graph.add(
        kind,
        keys=MemoryKeys(extra={"focus": colour}),
        value={"target": "red" if colour[0] else "blue", "net": net},
        context=MemoryContext(episode=episode, step=step),
        stats=MemoryStats(count=1, support=support),
    )


class MemoryRegisterBankTests(unittest.TestCase):
    def test_sync_retains_shared_slots_and_rejects_invalid_changes_atomically(self):
        graph = MemoryGraph()
        a, b, c = [graph.add("frame", [i, 1.]) for i in range(3)]
        bank = MemoryRegisterBank(slots=2)
        bank.sync([a, b])
        bank.tick()
        slot = bank.write(a, pinned=True)
        bank.tick()
        bank.get(a.id)
        for invalid in ([b, c], [a, b, c], [a, a]):
            with self.assertRaises(ValueError):
                bank.sync(invalid)
            self.assertEqual(bank.summary()["nodes"], [a.id, b.id])
        bank.sync([c, a])
        self.assertIs(slot.node, a)
        self.assertEqual((slot.age, slot.hits, slot.pinned), (1, 1, True))
        self.assertEqual((bank.loads, bank.evictions), (3, 1))

    def test_load_query_and_read(self) -> None:
        graph = MemoryGraph()
        red = graph.add(
            "preference", keys=MemoryKeys(extra={"focus": [1.0, 0.0]}),
            value={"net": 1.0},
        )
        blue = graph.add(
            "preference", keys=MemoryKeys(extra={"focus": [0.0, 1.0]}),
            value={"net": 1.0},
        )
        bank = MemoryRegisterBank(slots=2)
        loaded = bank.load(graph, [1.0, 0.0], space="focus", k=2)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(len(bank), 2)
        result = bank.query([1.0, 0.0], space="focus", k=1)
        self.assertEqual(result[0][0].id, red.id)
        self.assertIn(red, bank.read())
        self.assertIs(bank.get(red.id), red)
        self.assertIs(bank.read(loaded[0].id), red)
        with self.assertRaises(KeyError):
            bank.get(999)

    def test_load_returns_final_active_slots(self) -> None:
        graph = MemoryGraph()
        for _ in range(3):
            graph.add(
                "preference",
                keys=MemoryKeys(extra={"focus": [1.0, 0.0]}),
                value={"net": 1.0},
            )
        bank = MemoryRegisterBank(slots=2)
        loaded = bank.load(graph, [1.0, 0.0], space="focus", k=3)
        self.assertEqual(len(loaded), 2)
        self.assertEqual(len(bank), 2)
        self.assertEqual([s.node.id for s in loaded], [0, 1])
        self.assertEqual(bank.summary()["evictions"], 0)

    def test_load_protects_best_hits_with_and_without_pins(self):
        graph = MemoryGraph()
        ranked = [graph.add("frame", key) for key in
                  ([1, 0], [1, 1], [0, 1], [-1, 0])]
        for policy in ("lru", "hits", "support"):
            bank = MemoryRegisterBank(slots=3, policy=policy)
            bank.write(ranked[3], pinned=True)
            bank.write(ranked[2])
            bank.write(ranked[1])
            loaded = bank.load(graph, [1, 0], k=4)
            self.assertEqual([s.node.id for s in loaded], [0, 1, 3])
            self.assertEqual(bank.summary()["evictions"], 1)
            self.assertIs(bank.query([1, 0], k=1)[0][0], ranked[0])

    def test_load_rebuilt_graph_replaces_even_pinned_reused_ids(self):
        old, new = MemoryGraph(), MemoryGraph()
        old.add("frame", [1], {"net": 1})
        old.add("frame", [1], {"net": 1})
        fresh = new.add("frame", [1], {"net": -1})
        bank = MemoryRegisterBank(slots=2)
        bank.load(old, [1], pinned=True)
        bank.load(new, [1])
        self.assertIs(bank.get(0), fresh)
        self.assertEqual(len(bank), 1)
        self.assertLess(MemoryReadout(bank).read([1]).residual()[0], 0)
        bank.write(old.get(0))
        self.assertIs(bank.get(0), old.get(0))

    def test_inactive_nodes_never_read_or_block_a_slot(self):
        graph = MemoryGraph()
        node = graph.add("frame", [1], {"net": 1})
        bank = MemoryRegisterBank(slots=1)
        bank.write(node, pinned=True)
        node.active = False
        self.assertEqual(MemoryReadout(bank).read([1]).gate, 0.0)
        self.assertIsNone(bank.read(0))
        self.assertEqual(bank.read(), [])
        with self.assertRaises(KeyError):
            bank.get(0)
        self.assertIsNone(bank.write(node))
        self.assertIsNotNone(bank.write(graph.add("frame", [1])))

    def test_hit_statistics_count_lookup_requests(self):
        graph = MemoryGraph()
        bank = MemoryRegisterBank(slots=2)
        for key in ([1, 0], [1, 1]):
            bank.write(graph.add("frame", key))
        bank.read(0)
        bank.get(1)
        bank.query([1, 0], k=2)
        bank.query([1, 0], exclude=(0, 1))
        self.assertEqual(bank.summary()["hits"], 3)
        self.assertEqual(bank.summary()["misses"], 1)

    def test_visible_slots_is_read_only_and_filters(self) -> None:
        graph = MemoryGraph()
        allowed = graph.add(
            "frame", [1.0, 0.0],
            context=MemoryContext(episode=0, step=1, schema="x"),
        )
        too_new = graph.add(
            "frame", [1.0, 0.0],
            context=MemoryContext(episode=0, step=2, schema="x"),
        )
        wrong_schema = graph.add(
            "frame", [1.0, 0.0],
            context=MemoryContext(episode=0, step=1, schema="y"),
        )
        inactive = graph.add(
            "frame", [1.0, 0.0],
            context=MemoryContext(episode=0, step=0, schema="x"),
        )
        inactive.active = False
        bank = MemoryRegisterBank(slots=4)
        for node in (allowed, too_new, wrong_schema, inactive):
            bank.write(node, pinned=node is allowed)
        before = bank.summary()
        slots = list(bank.visible_slots((0, 2), schema="x"))
        self.assertEqual([slot.node.id for slot in slots], [allowed.id])
        self.assertEqual(bank.summary(), before)
        self.assertTrue(all(slot.hits == 0 for slot in bank.slots))

    def test_lru_evicts_oldest(self) -> None:
        graph = MemoryGraph()
        first = graph.add(
            "preference", keys=MemoryKeys(extra={"focus": [1.0, 0.0]}),
            value={"net": 1.0},
        )
        second = graph.add(
            "preference", keys=MemoryKeys(extra={"focus": [0.0, 1.0]}),
            value={"net": 1.0},
        )
        third = graph.add(
            "preference", keys=MemoryKeys(extra={"focus": [1.0, 1.0]}),
            value={"net": 1.0},
        )
        bank = MemoryRegisterBank(slots=2, policy="lru")
        bank.load(graph, [1.0, 0.0], space="focus", k=1)
        bank.tick()
        bank.load(graph, [0.0, 1.0], space="focus", k=1)
        bank.tick()
        bank.load(graph, [1.0, 1.0], space="focus", k=1)
        ids = {node.id for node in bank.read()}
        self.assertNotIn(first.id, ids)
        self.assertIn(second.id, ids)
        self.assertIn(third.id, ids)
        self.assertEqual(bank.summary()["evictions"], 1)

    def test_pinned_survives_capacity_pressure(self) -> None:
        graph = MemoryGraph()
        pinned = graph.add("preference", [1.0, 0.0], {"net": 1.0})
        other = graph.add("preference", [0.0, 1.0], {"net": 1.0})
        bank = MemoryRegisterBank(slots=1)
        bank.write(pinned, pinned=True)
        self.assertEqual(bank.write(other), None)
        self.assertEqual([node.id for node in bank.read()], [pinned.id])
        self.assertEqual(bank.summary()["pinned"], 1)

    def test_query_honours_before_and_support(self) -> None:
        graph = MemoryGraph()
        old = add_node(
            graph, "preference", [1.0, 0.0], episode=0, step=2,
        )
        new = add_node(
            graph, "preference", [1.0, 0.0], episode=1, step=0,
        )
        weak = add_node(
            graph, "preference", [1.0, 0.0], episode=0, step=1,
            support=0.1,
        )
        bank = MemoryRegisterBank(slots=3)
        bank.load(graph, [1.0, 0.0], space="focus", k=3)
        result = bank.query(
            [1.0, 0.0], space="focus", k=3, before=(0, 2),
        )
        self.assertEqual([node.id for node, _ in result], [weak.id])
        result = bank.query(
            [1.0, 0.0], space="focus", k=3, before=(1, 0),
        )
        self.assertEqual(
            {node.id for node, _ in result}, {old.id, weak.id},
        )
        result = bank.query(
            [1.0, 0.0], space="focus", k=3, min_support=1.0,
        )
        self.assertNotIn(weak.id, {node.id for node, _ in result})

    def test_readout_can_read_registers(self) -> None:
        graph = MemoryGraph()
        red = graph.add(
            "preference", keys=MemoryKeys(extra={"focus": [1.0, 0.0]}),
            value={"target": "red", "net": 1.0},
        )
        graph.add(
            "preference", keys=MemoryKeys(extra={"focus": [0.0, 1.0]}),
            value={"target": "blue", "net": 1.0},
        )
        bank = MemoryRegisterBank(slots=1)
        bank.load(graph, [1.0, 0.0], space="focus", k=1)
        readout = MemoryReadout(bank, space="focus", label_field="target")
        result = readout.read([1.0, 0.0])
        self.assertEqual(result.labels, {"red": 1.0})
        self.assertEqual(result.nodes, [red.id])

    def test_invalidate_and_clear(self) -> None:
        graph = MemoryGraph()
        node = graph.add("preference", [1.0, 0.0], {"net": 1.0})
        bank = MemoryRegisterBank(slots=2)
        bank.write(node)
        self.assertEqual(len(bank), 1)
        self.assertEqual(bank.invalidate(node_id=node.id), 1)
        self.assertEqual(len(bank), 0)
        bank.write(node)
        bank.clear()
        self.assertEqual(len(bank), 0)


if __name__ == "__main__":
    unittest.main()
