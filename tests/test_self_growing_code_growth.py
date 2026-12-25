"""The probe's proposed words are ordinary programs, validated on future facts."""
import unittest

from core.self_growing import ImmutableKernel, UnifiedNodeStore
from core.self_growing.tape import OPCODES, execute, instruction
from probes.self_growing.code_growth import (
    A, B, CODE, FACT, INITIAL, NODES, ONE, OUT, PORTS, TMP,
    Lane, audit, candidates, play, stream, writer,
)


class CodeGrowthTests(unittest.TestCase):
    def test_candidate_bytes_come_from_executing_the_writer(self):
        source = writer()
        tick = execute(source, start=3, limit=source.size - 3)
        generated, cost = next(candidates(source, 1))
        self.assertEqual(generated.cells, tick.image.cells[:source.address(3)])
        self.assertEqual(cost, tick.cost)
        self.assertNotEqual(generated.word(2), source.word(2))
        self.assertEqual(source.word(2)[1], CODE)
        self.assertTrue(any(s.target == source.address(2) + 1 for s in tick.steps))
        self.assertEqual(INITIAL.size, 1)

    def test_prefix_has_only_original_predictions_and_code_readings(self):
        store = UnifiedNodeStore(PORTS)
        store.bank.register_internal_inputs(NODES)
        kernel = ImmutableKernel(store)
        play(kernel, list(stream(13, 24, "drift")), Lane(INITIAL))
        for row in store.short_term:
            self.assertEqual(row.formal_pred, row.node_map["a"] + row.node_map["b"])
            self.assertEqual(tuple(row.node_map[k] for k in NODES), INITIAL.word(0)[:4])
            origin = kernel.ledger.records[row.origin_ref]
            self.assertEqual(origin.ref.fact.index, row.fact_index)
            self.assertEqual(tuple(p for p, _ in origin.details["reads"]), (A, B))

    def test_different_feedback_induces_different_guard_and_actual_later_writes(self):
        drift = audit("drift", raw=True)
        inputs = audit("inputs", raw=True)
        self.assertEqual([e["inputs"] for e in drift["events"]],
                         [e["inputs"] for e in inputs["events"]])
        for row, sources in ((drift, (FACT, OUT)), (inputs, (B, A))):
            self.assertTrue(row["check"]["adopted"])
            self.assertEqual(row["search"]["code"][1], instruction("sub", TMP, *sources))
            self.assertEqual(row["search"]["code"][2], instruction("sub", CODE, ONE, CODE, when=TMP))
            self.assertLess(row["mae"], row["frozen_mae"])
            self.assertGreater(row["full_cost"], row["search"]["cost"])
            self.assertEqual(row["search"]["candidates"], 4 * (2 * 6 * 6)**2)
            for first, second in zip(row["events"], row["events"][1:]):
                self.assertEqual(first["after"], second["before"])
        self.assertEqual(inputs["validation_entry"][0], OPCODES.index("sub"))
        self.assertEqual(inputs["mae"], 0.)
        error = next(e for e in drift["events"] if e["output"] != e["actual"])
        self.assertNotEqual(error["before"], error["after"])
        self.assertTrue(any(e["output"] == e["actual"] and e["before"] != e["after"]
                            for e in inputs["events"]))

    def test_invalid_or_costlier_shadow_cannot_write_live_code(self):
        stable = audit("stable")
        self.assertEqual(stable["check"]["trial"], 0.)
        self.assertGreater(stable["check"]["trial_cost"], stable["check"]["live_cost"])
        rejected = audit("drift", 20)
        self.assertIsNone(rejected["check"]["trial"])
        for row in (stable, rejected):
            self.assertFalse(row["check"]["adopted"])
            self.assertEqual(row["changes"], 0)
            self.assertEqual(row["mae"], row["baseline_mae"])
