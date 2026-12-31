"""The rule judge sees settled behavior, without port or instruction identities."""
from unittest import TestCase

from core.self_growing import GrowthConfig, KernelConfig, RuleProgram, SelfGrowingRuntime
from core.self_growing.tape import PC, WIDTH, Tape, execute, instruction
from core.self_growing.trace_features import TRACE_NAMES, trace_features


class TraceFeatureTests(TestCase):
    def test_relocation_preserves_accesses_including_self_modification_and_skips(self):
        def run(value, pointer, flag, temp, output, end):
            data = [0] * 6
            data[value - 2], data[pointer - 2], data[end - 2] = 21, value, 6
            tape = Tape.assemble(data, [
                instruction("copy", 8 + WIDTH + 2, pointer),
                instruction("copy", temp, flag),
                instruction("copy", output, pointer, when=flag),
                instruction("add", output, temp, value),
                instruction("copy", PC, end),
                instruction("copy", output, 999),
            ])
            result = execute(tape, limit=5)
            self.assertEqual(result.image.cells[output], 42)
            return trace_features(result)

        observed = run(2, 3, 4, 5, 6, 7)
        self.assertEqual(observed, run(5, 6, 3, 4, 7, 2))
        self.assertEqual(dict(zip(TRACE_NAMES, observed, strict=True)), dict(
            trace_reads=6, trace_sources=5, trace_reused_reads=1, trace_writes=4,
            trace_guards=1, trace_skipped=1, trace_pc_writes=1, trace_code_writes=1,
            trace_ops=2))

    def test_absent_or_partial_trace_is_not_an_identity(self):
        tape = Tape.assemble([1], [instruction("neg", 2, 2), instruction("copy", 2, 999)])
        first = execute(tape, limit=1, end=1)
        fault = execute(first.image, limit=1, start=1)
        self.assertEqual(trace_features((first, fault)), ())
        self.assertEqual(trace_features(execute(tape, limit=1)), ())
        self.assertEqual(trace_features(execute(tape, limit=1, end=1, trace=False)), ())
        self.assertEqual(trace_features(()), ())
        self.assertEqual(trace_features(execute(tape, limit=1, end=0)), (0.,) * len(TRACE_NAMES))

    def test_only_successful_formal_settlement_publishes_both_phases(self):
        rt = SelfGrowingRuntime(("x", "fault"), kernel_config=KernelConfig(min_shadow_trials=1),
                                growth_config=GrowthConfig(min_facts_to_study=999))
        tape = Tape.assemble([0] * 5, [
            instruction("copy", 6, 2), instruction("copy", 5, 6),
            instruction("copy", 2, 3, when=4),  # writing a read-only input rolls back both phases
        ])
        program = RuleProgram(tape, (("x", 2), ("feedback.actual", 3), ("fault", 4)), 6, 1)
        eid = rt.propose_program(program)
        rule = rt.bound_exprs[eid]
        self.assertEqual(rt.settle(rt.predict([3., 0.]), 3.)["promoted"], [eid])
        self.assertEqual(rule.trace_features, ())
        rt.executor.preview({"x": 4., "fault": 0.})
        prediction = rt.predict([4., 0.])
        self.assertEqual(prediction.chosen_expr_id, eid)
        self.assertEqual(rule.trace_features, ())
        rt.settle(prediction, 4.)
        saved = rule.trace_features
        counts = dict(zip(TRACE_NAMES, saved, strict=True))
        self.assertEqual((counts["trace_reused_reads"], counts["trace_writes"],
                          counts["trace_skipped"]), (1, 2, 1))
        report = rt.settle(rt.predict([2., 1.]), 2.)
        self.assertIn(eid, report["execution"]["failed"])
        self.assertEqual(rule.trace_features, saved)
