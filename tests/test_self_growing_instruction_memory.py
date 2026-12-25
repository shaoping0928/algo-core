"""Real instruction transitions share input nodes, but have their own clock."""
import json
import unittest
from math import asinh

from core.self_growing.instruction_memory import InstructionMemory
from core.self_growing.nodes import UnifiedNodeStore
from core.self_growing.tape import PC, Tape, execute, instruction


class InstructionMemoryTests(unittest.TestCase):
    def setUp(self):
        store = UnifiedNodeStore(("x",))
        self.bank = store.bank
        self.memory = InstructionMemory(self.bank)
        self.state, _, _ = store.encode_working([99.])

    def test_phases_learn_in_order_and_publish_only_the_last_call(self):
        tape = Tape.assemble([2, -7, 0], [
            instruction("add", 4, 2, 3),
            instruction("neg", 4, 4),
        ])
        prediction = execute(tape, end=1, limit=1)
        feedback = execute(prediction.image, start=1, limit=1)
        records = self.memory.advance(self.state, (prediction, feedback))
        json.dumps(records, allow_nan=False)
        first, last = records
        self.assertEqual([r["action"] for r in records], ["add", "neg"])
        self.assertEqual(first["before"], first["prediction"])
        self.assertEqual(first["after"]["value"], asinh(-5))
        self.assertEqual(last["before"]["value"], first["after"]["value"])
        self.assertEqual(last["after"]["value"], asinh(5))
        self.assertGreater(last["corrected"], 0)
        latest = self.memory.latest
        self.assertEqual(latest["vm.executed.neg"], 1.)
        self.assertEqual(latest["vm.executed.add"], 0.)
        self.assertEqual(latest["vm.error"], last["error"])
        self.assertEqual(latest["vm.prediction.value"], last["prediction"]["value"])
        self.assertEqual(latest["vm.context.before"], -5.)
        self.assertEqual(latest["vm.context.after"], 5.)
        self.assertTrue(all(self.bank.input_node_for(k).internal_only for k in latest))
        self.assertNotIn("vm.error", self.bank.input_values(self.state))
        annotated = self.bank.annotate_inputs(self.state, latest)
        self.assertEqual(self.bank.input_values(annotated)["vm.error"], last["error"])
        self.assertEqual(annotated.as_array().tolist(), [99.])
        with self.assertRaises(TypeError):
            latest["vm.error"] = 0.
        self.assertEqual(self.memory.advance(self.state, ()), ())
        self.assertEqual((latest["vm.age"], self.memory.latest["vm.age"]), (0., 1.))
        self.assertEqual(self.memory.transitions.count, 2)

    def test_guard_and_jump_use_the_actual_fetch_and_read_order(self):
        tape = Tape.assemble([2, 1, 0, 4], [
            instruction("sub", 2, 2, 3),
            instruction("copy", PC, 4, when=2),
            instruction("copy", PC, 5),
            instruction("copy", 3, 999),
        ])
        run = execute(tape, limit=5)
        records = self.memory.advance(self.state, (run,))
        self.assertEqual([r["context"]["pc"] for r in records], [0, 1, 0, 2])
        self.assertEqual([r["context"]["next_pc"] for r in records], [1, 0, 1, 4])
        jump = records[1]
        self.assertEqual(jump["context"]["guard"], 1.)
        self.assertEqual(jump["context"]["a"], 0.)
        self.assertEqual(jump["before"]["jump"], 1.)
        self.assertEqual(jump["after"]["pc"], 0.)
        self.assertEqual(self.memory.transitions.action_counts["copy"], 2)
        self.assertEqual(self.memory.transitions.count, 4)

    def test_rollback_missing_trace_and_skips_cannot_credit_calls(self):
        tape = Tape.assemble([1, 0], [
            instruction("neg", 2, 2),
            instruction("div", 2, 2, 3),
        ])
        good = execute(tape, end=1, limit=1)
        fault = execute(good.image, start=1, limit=1)
        timeout = execute(tape, limit=1)
        skipped = execute(Tape.assemble([0], [instruction("neg", 2, 999, when=2)]), limit=1)
        for phases in ((good, fault), (timeout,), (skipped,), ()):
            self.assertEqual(self.memory.advance(self.state, phases), ())
        with self.assertRaises(ValueError):
            self.memory.advance(self.state, (good, execute(tape, end=1, limit=1, trace=False)))
        self.assertEqual(self.memory.transitions.count, 0)
        self.assertEqual(len(self.memory.transitions.learner.trace), 0)
        self.assertEqual(self.memory.latest, {})

    def test_opposite_signs_and_large_values_remain_learnable(self):
        tape = Tape.assemble([0, 0], [instruction("copy", 3, 2)])
        runs = [execute(tape, inputs={2: x}, limit=1) for x in (1e12, -1e12)]
        records = [self.memory.advance(self.state, (run,))[0]
                   for _ in range(16) for run in runs]
        json.dumps(records, allow_nan=False)
        self.assertEqual(records[0]["prediction"]["value"], 0.)
        for record in records[-2:]:
            self.assertLess(record["error"], .05)
            self.assertEqual(record["corrected"], 0)
        self.assertEqual(self.memory.latest["vm.context.a"], -1e12)

    def test_identical_reads_can_overwrite_opposite_destination_values(self):
        runs = [execute(Tape.assemble([0, x], [instruction("copy", 3, 2)]), limit=1)
                for x in (1e12, -1e12)]
        for _ in range(40):
            records = [self.memory.advance(self.state, (run,))[0] for run in runs]
        for record in records:
            self.assertAlmostEqual(record["prediction"]["value"], 0., delta=.05)
            self.assertEqual(record["corrected"], 0)
