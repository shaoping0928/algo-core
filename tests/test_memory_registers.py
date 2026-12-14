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
        self.assertEqual(bank.summary()["evictions"], 1)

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
