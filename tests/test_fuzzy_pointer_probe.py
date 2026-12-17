import unittest

from probes.fuzzy_pointer_probe import exact_control, fuzzy_control


class FuzzyPointerProbeTests(unittest.TestCase):
    def test_exact_offset_breaks_when_filler_changes_record_length(self):
        result = exact_control()
        self.assertEqual(result["derived_rule"], {
            "query_offset": -3, "memory_offset": 2,
        })
        self.assertEqual(result["accuracy"], 0.0)

    def test_structured_tie_needs_experience_to_select_transferable_element(self):
        result = fuzzy_control(episodes=3, tests=4)
        self.assertEqual(result["cold_hits"], 0)
        self.assertEqual(result["structured_only"]["accuracy"], 0.0)
        self.assertEqual(result["trained"]["accuracy"], 1.0)
        self.assertEqual(result["experience"]["entries"], 2)
        self.assertGreater(result["experience"]["step"], 0)


if __name__ == "__main__":
    unittest.main()
