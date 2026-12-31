from dataclasses import replace
from unittest import TestCase

from core.self_growing import GrowthConfig, KernelConfig, SelfGrowingRuntime
from core.self_growing.nodes import ShortTermFrame
from core.self_growing.program import RuleProgram
from core.self_growing.program_revision import search_revision
from core.self_growing.tape import ALWAYS, PC, Tape, instruction
from probes.self_growing.retention_experience import BASE, OUT, PARENTS, PORTS, future, observations


class ProgramRevisionTests(TestCase):
    def test_runtime_revises_then_validates_on_new_facts(self):
        ports = tuple((f"p{i}", i) for i in PORTS)
        rt = SelfGrowingRuntime([name for name, _ in ports], growth_config=GrowthConfig.recommended(),
                                kernel_config=KernelConfig(min_shadow_trials=4))
        initial = RuleProgram(Tape.assemble([0] * (BASE - 2), PARENTS[0]), ports, OUT, 2, 2)
        parent = rt.propose_program(initial)
        for x in observations(500, 24):
            if x[7]:
                y = x[x[2]]
            rt.settle(rt.predict([x[pos] for pos in PORTS]), y)
        self.assertTrue(rt.bound_exprs[parent].shadow_verified)
        child = None
        for x, y in future(10500, 5):
            receipt = rt.predict([x[pos] for pos in PORTS])
            report = rt.settle(receipt, y)
            dispatch = report["processor"]
            if dispatch.get("anchor") == parent and dispatch.get("installed"):
                child = rt.bound_exprs[dispatch["installed"]]
                self.assertEqual((child.status, child.shadow_trials, child.image), ("shadow", 0, None))
                origin = rt.kernel.ledger.records[child.origin_ref]
                self.assertEqual(origin.parents, (rt.bound_exprs[parent].origin_ref,))
                self.assertGreater(origin.details["units"], 0)
            if child and receipt.chosen_expr_id == child.expr_id:
                self.assertTrue(child.shadow_verified)
                self.assertEqual(receipt.formal_pred, y)
        self.assertIsNotNone(child)
        self.assertGreater(child.live_uses, 0)

    def test_repair_both_pointer_programs_without_inheriting_replay_state(self):
        ports = tuple((f"p{i}", i) for i in PORTS)
        for flag, words in zip((5, 6), PARENTS, strict=True):
            with self.subTest(flag=flag):
                rows = [ShortTermFrame(i, {name: x[pos] for name, pos in ports}, y, 0., 0.)
                        for i, (x, y) in enumerate(future(10500, flag))]
                parent = RuleProgram(Tape.assemble([0] * (BASE - 2), words), ports, OUT, 2, 2)
                result = search_revision(parent, rows, budget=32, min_gain=.1)
                self.assertEqual((result.edit, result.after), ("guard", 0.))
                self.assertGreater(result.before, 0.)
                self.assertEqual(result.program.tape.word(1), instruction("copy", OUT, 3, when=ALWAYS))
                self.assertEqual(result.program.tape.cells[:BASE], (0,) * BASE)
                self.assertEqual(parent.tape.word(1), words[1])

    def test_holdout_cannot_pick_a_different_edit(self):
        program = RuleProgram(Tape.assemble([0] * 4, [instruction("copy", 5, 2)]),
                              (("x", 2), ("y", 3), ("z", 4)), 5, 1)
        # y and z tie on the prefix. Only z works on the holdout.
        rows = [ShortTermFrame(i, {"x": 0, "y": i if i < 9 else 0, "z": i}, i, 0., 0.)
                for i in range(12)]
        result = search_revision(program, rows, budget=12, min_gain=0.)
        self.assertEqual((result.edit, result.before, result.after), ("source", 10., 10.))
        self.assertEqual((result.trials, result.units), (1, 48))
        self.assertIsNone(result.program)

    def test_feedback_is_delayed_and_prefix_image_continues_on_holdout(self):
        # The second word overwrites the output with the current label only
        # after scoring. The first edit can read the previous label.
        tape = Tape.assemble([0] * 4, [instruction("copy", 5, 2), instruction("copy", 5, 4)])
        program = RuleProgram(tape, (("x", 2), ("feedback.actual", 4)), 5, 1)
        rows = [ShortTermFrame(i, {"x": -20., "feedback.actual": 99.}, i + 1., 0., 0.)
                for i in range(12)]
        result = search_revision(program, rows, budget=1, min_gain=.7)
        self.assertEqual((result.before, result.after, result.units), (31., 1., 96))
        self.assertEqual(result.program.tape.word(0), instruction("copy", 5, 4))
        # The constant from the prefix is 5 and has holdout MAE 6.
        self.assertIsNone(search_revision(program, rows, budget=1, min_gain=.9).program)
        ideal = [replace(r, baseline_pred=r.actual_y) for r in rows]
        self.assertIsNone(search_revision(program, ideal, budget=1, min_gain=0.).program)

    def test_timeout_spends_work_without_a_candidate_or_unbounded_replay(self):
        tape = Tape.assemble([0, 0], [instruction("copy", PC, 2, when=2)])
        program = RuleProgram(tape, (("x", 2),), 3, 1, limit=2)
        rows = [ShortTermFrame(i, {"x": 0.}, 1., 0., 0.) for i in range(12)]
        result = search_revision(program, rows, budget=1, min_gain=0.)
        # Nine skipped guards plus the attempted two-step infinite loop.
        self.assertEqual((result.program, result.trials, result.units), (None, 1, 13))
        self.assertEqual(search_revision(program, rows, budget=0, min_gain=0.).units, 0)
        gap = rows[:4] + rows[5:]
        self.assertEqual(search_revision(program, gap, budget=1, min_gain=0.).units, 0)
