import unittest

from probes.feature_composition_cycle_probe import run


class FeatureCompositionCycleProbeTests(unittest.TestCase):
    def test_cycle_proposes_validates_reuses_and_recomposes(self):
        result = run(
            train_length=4000,
            discovery_length=1500,
            val_length=1500,
            test_length=1000,
            factor_epochs=2,
        )
        rounds = result["composition_rounds"]
        self.assertGreaterEqual(len(rounds), 2)
        self.assertTrue(any(round_row["promoted"] for round_row in rounds))
        self.assertTrue(result["composition_decisions"])
        self.assertEqual(
            {item["round"] for item in rounds},
            {round_row["round"] for round_row in rounds},
        )
        registry = result["library_registry"]
        active_composed = [
            node for node in registry
            if node["status"] == "active" and node["kind"] == "pair_compose"
        ]
        self.assertTrue(active_composed)
        self.assertTrue(any(
            node["metadata"].get("composition_depth", 0) >= 2
            for node in active_composed
        ))
        self.assertTrue(any(
            node["expression"].count("pair_folded(") >= 2
            for node in active_composed
        ))
        self.assertTrue(any(
            node["metadata"].get("reuse_count", 0) > 0
            for node in active_composed
        ))
        active_keys = {
            node["feature_key"] for node in registry
            if node["status"] == "active"
        }
        self.assertTrue(any(
            any(ancestor in active_keys
                for ancestor in node["metadata"].get("ancestor_keys", []))
            for node in active_composed
        ))
        frozen = result["frozen_test"]
        self.assertLess(
            frozen["deep_features"]["nll"], frozen["base"]["nll"],
        )
        self.assertGreater(
            frozen["deep_features"]["top1"], frozen["base"]["top1"],
        )


if __name__ == "__main__":
    unittest.main()
