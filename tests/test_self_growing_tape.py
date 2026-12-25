"""Observable effects, isolation and cost of individual instructions."""
import unittest

from core.self_growing.ledger import ProvenanceLedger
from core.self_growing.tape import LEFT, OPCODES, PC, WIDTH, Tape, execute, instruction


class TapeTests(unittest.TestCase):
    def test_false_guard_never_reads_operands_or_attempts_call(self):
        tape = Tape.assemble([0, 7], [
            instruction("div", 3, 3, 2, when=2),
            instruction("copy", 3, 999, when=2),
        ])
        run = execute(tape, limit=2)
        self.assertEqual((run.status, run.cost, run.image.cells[3]), ("end", 2, 7))
        for step in run.steps:
            self.assertEqual(step.reads, ((2, 0),))
            self.assertIsNone(step.target)
        self.assertEqual(execute(tape, inputs={2: 1}, limit=2).status, "fault")

    def test_conditional_jump_can_skip_fetch_and_jump_back(self):
        tape = Tape.assemble([2, 1, 0, 4], [
            instruction("sub", 2, 2, 3),
            instruction("copy", PC, 4, when=2),
            instruction("copy", PC, 5),
            instruction("copy", 3, 999),
        ])
        run = execute(tape, limit=5)
        self.assertEqual([s.pc for s in run.steps], [0, 1, 0, 1, 2])
        self.assertEqual((run.status, run.cost, run.image.cells[:3]), ("end", 9, (4, 0, 0)))
        short = execute(tape, limit=4)
        self.assertEqual((short.status, short.cost, short.image), ("limit", 7, tape))
        for target in (-1, .5, 1, 5):
            bad = execute(tape, inputs={5: target}, start=2, limit=2)
            self.assertEqual((bad.status, bad.image), ("fault", tape))

    def test_code_write_changes_next_fetch_only_in_private_image(self):
        data = [OPCODES.index("mul"), 6, 7]
        second_op = 2 + len(data) + WIDTH
        tape = Tape.assemble(data, [
            instruction("copy", second_op, 2),
            instruction("add", 3, 3, 4),
        ])
        run = execute(tape, limit=3)
        self.assertEqual(run.steps[1].word, instruction("mul", 3, 3, 4))
        self.assertEqual(run.image.word(1), run.steps[1].word)
        self.assertEqual((run.image.cells[3], tape.cells[3]), (42, 6))
        self.assertEqual(execute(tape, start=1, limit=1).image.cells[3], 13)
        self.assertEqual(execute(tape, limit=1).image, tape)

    def test_fault_rolls_back_inputs_writes_and_charges_work(self):
        for invalid in (instruction("copy", LEFT, 3), instruction("copy", 2, 3),
                        instruction("copy", 3, -1), instruction("div", 3, 2, 4),
                        instruction("sq", 3, 2)):
            tape = Tape.assemble([0, 2, 0], [instruction("neg", 3, 3), invalid])
            run = execute(tape, limit=2, inputs={2: 1e8})
            self.assertEqual((run.status, run.image, run.steps[0].after), ("fault", tape, -2))
            self.assertGreater(run.cost, 2)
            self.assertEqual(run.cost, sum(s.cost for s in run.steps))

    def test_inputs_and_execution_bounds_checked_before_fetch(self):
        tape = Tape.assemble([0], [instruction("copy", 2, LEFT)])
        for pos in (PC, LEFT, -1, tape.base):
            with self.assertRaises(ValueError):
                execute(tape, limit=1, inputs={pos: 1})
        for value in (float("inf"), float("nan"), 1e13):
            with self.assertRaises(ValueError):
                execute(tape, limit=1, inputs={2: value})
        for kwargs in (dict(limit=0), dict(limit=True), dict(limit=1, start=-1),
                       dict(limit=1, end=2), dict(limit=1, start=1, end=0)):
            with self.assertRaises(ValueError):
                execute(tape, **kwargs)

    def test_trace_switch_preserves_execution_and_ledger_links_each_step(self):
        tape = Tape.assemble([0], [
            instruction("copy", 2, LEFT),
            instruction("sub", 2, 2, PC),
        ])
        run = execute(tape, limit=4)
        plain = execute(tape, limit=4, trace=False)
        self.assertEqual(run.image.cells[:3], (2, 2, 3))
        self.assertEqual((plain.image, plain.status, plain.cost, plain.steps),
                         (run.image, run.status, run.cost, ()))
        ledger = ProvenanceLedger()
        origin = ledger.record(6, "trial", "propose").ref
        with self.assertRaises(ValueError):
            plain.record(ledger, 7)
        last = run.record(ledger, 7, parent=origin, status="shadow", price=.25)
        self.assertEqual(ledger.ancestors(last), [(ledger.ordered_refs[1], 1), (origin, 2)])
        self.assertEqual(sum(r.cost for r in ledger.records.values()), run.cost * .25)
        self.assertEqual(ledger.records[last].status, "shadow")
        self.assertEqual(ledger.records[last].details["reads"], run.steps[-1].reads)
