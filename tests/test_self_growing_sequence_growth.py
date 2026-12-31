"""Check raw instruction discovery independently of the online acceptance gate."""
from unittest import TestCase

from core.self_growing.tape import Tape, execute
from probes.self_growing.sequence_growth import (
    PREFIX, SHADOW, TEST, discover, source_goals, stream, trial,
)
from probes.self_growing.sequence_variants import audit as audit_variants


class SequenceGrowthTests(TestCase):
    def test_intermediate_drop_does_not_authorize_an_incomplete_program(self):
        rows = list(stream(53, 3, distinct=True, decoys=8))
        for mode in ("no_drop", "strict"):
            result = trial(rows, mode, 53)
            self.assertIsNone(result["promoted"])
            self.assertEqual(result["uses"], 0)
        result = trial(rows, "guided", 53)
        self.assertEqual(result["path"], [12, 11, 10, PREFIX])
        self.assertEqual(result["promoted"], PREFIX + SHADOW - 1)
        self.assertEqual((result["uses"], result["correct"]), (TEST, TEST))
        steps = result["first_test"]["steps"]
        self.assertEqual([s["reads"][0][0] for s in steps], [22, 2, 11, 12])
        self.assertEqual(steps[-1]["after"], 7871)
        for a, b in zip(steps, steps[1:]):
            self.assertEqual(a["after"], b["reads"][0][0])

    def test_prefix_determines_nomination_but_cannot_authorize_it(self):
        rows = list(stream(40, 1))
        changed = rows[:PREFIX] + [(x, 0) for x, _ in rows[PREFIX:]]
        a = trial(rows, "guided", 40)
        b = trial(changed, "guided", 40)
        self.assertEqual(a["words"], b["words"])
        self.assertEqual(a["path"], b["path"])
        self.assertEqual(a["correct"], TEST)
        self.assertIsNone(b["promoted"])
        self.assertEqual(b["uses"], 0)

    def test_clean_image_and_relocated_address_fields(self):
        for depth in range(1, 4):
            rows = list(stream(40, depth))
            program, trace = discover(rows[:PREFIX], "guided", seed=40, budget=3)
            self.assertLessEqual(trace["replays"], 13 + 3 * 3)
            self.assertEqual(len(trace["words"]), depth + 1)
            blank = Tape.assemble([0] * (program.output - 1), trace["words"])
            for x, y in rows[PREFIX:]:
                ports = dict(enumerate(x, 2))
                result = execute(blank, inputs=ports, limit=4)
                self.assertEqual(result.status, "end")
                self.assertEqual(result.image.cells[program.output], y)
                goals = source_goals(result.steps, ports, program.output, y)
                # The remaining goal names a source cell, not the value stored there.
                self.assertIn(trace["words"][0][2], goals[blank.base + 2])

    def test_an_address_is_not_an_arbitrary_identifier(self):
        rows = list(stream(40, 2, offset=50))
        candidate, info = discover(rows[:PREFIX], "guided", seed=40, budget=3)
        self.assertIsNone(candidate)
        self.assertGreater(info["vm_units"], 0)

    def test_equal_outputs_can_hide_different_paths_and_edit_neighbors(self):
        result = audit_variants()
        self.assertEqual(result["transfer"]["reference"]["reachable"], {1: 30})
        self.assertEqual(result["transfer"]["value"]["reachable"], {0: 31, 5: 6})
        traces = result["traces"]
        self.assertEqual(traces["edited"]["counts"]["no_writes"], 49)
        self.assertEqual(traces["edited"]["example"]["learned"], 0)
        self.assertEqual(traces["edited"]["example"]["y"], traces["value"]["example"]["y"])
        self.assertEqual(traces["reference"]["example"]["y"], 15)
        self.assertEqual(len(traces["edited"]["example"]["steps"]), 2)
        # A verified Tape is selectable even on a step with two skipped guards.
        # The high study threshold in this probe still suppresses actual edits.
        self.assertTrue(traces["edited"]["example"]["revision_eligible"])
        self.assertFalse(traces["edited"]["example"]["revision_ran"])
