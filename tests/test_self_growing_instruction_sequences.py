"""Minimal raw instruction search and execution through the existing V3 gate."""
import unittest

from core.self_growing.tape import PC
from probes.self_growing.instruction_sequences import PREFIX, SHADOW, TEST, audit, samples


class SequenceTests(unittest.TestCase):
    def assert_used(self, result):
        self.assertEqual(result["promoted"], PREFIX + SHADOW - 1)
        self.assertEqual((result["uses"], result["correct"]), (TEST, TEST))

    def test_condition_can_skip_the_write(self):
        result = audit("skip")
        self.assert_used(result)
        self.assertEqual(result["words"][0][1], PC)
        self.assertIsNone(audit("skip", jumps=False)["words"])

    def test_same_inputs_different_memory_and_one_edit(self):
        refs, vals = (list(samples(task, 13)) for task in ("reference", "value"))
        self.assertEqual([x for x, _ in refs], [x for x, _ in vals])
        self.assertNotEqual(refs, vals)
        ref = audit("reference")
        val = audit("value")
        edit = audit("value", parent=ref["words"])
        for result in (ref, val, edit):
            self.assert_used(result)
        differences = sum(a != b for w, v in zip(ref["words"], edit["words"], strict=True)
                          for a, b in zip(w, v, strict=True))
        self.assertEqual(differences, 1)
        self.assertLess(edit["work"], val["work"])
        for task in ("reference", "value"):
            self.assertIsNone(audit(task, writable_code=False)["words"])


if __name__ == "__main__":
    unittest.main()
