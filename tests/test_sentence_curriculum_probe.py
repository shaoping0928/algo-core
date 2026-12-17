import unittest

import numpy as np

from probes.sentence_curriculum_probe import (
    END,
    build_tiers,
    generate_tier_splits,
    run_tier,
)


class SentenceCurriculumProbeTests(unittest.TestCase):
    def test_generator_has_staged_tiers_and_aligned_roles(self):
        tiers = build_tiers(seed=7)
        names = [tier["name"] for tier in tiers]
        self.assertEqual(names, [
            "t0_minimal_sv",
            "t1_svo_recombine",
            "t2_optional_modifier",
            "t3_place_svo",
            "t4_time_place_svo",
            "t5_two_clause_svo",
            "t6_shared_subject",
        ])
        for tier in tiers:
            splits = generate_tier_splits(
                tier, seed=7, train_chars=300, discovery_chars=100,
                val_chars=100, test_chars=100,
            )
            self.assertEqual(
                set(splits),
                {
                    "train", "discovery", "val", "val_combo",
                    "test_iid", "test_combo",
                },
            )
            for split in splits.values():
                self.assertGreater(split["chars"], 0)
                self.assertEqual(
                    len(split["text"]), len(split["roles"]),
                )
                self.assertGreater(split["sentence_count"], 0)
            # reserved validation and test combinations are disjoint pools
            self.assertFalse(
                set(tier.get("val_holdout", [])) & set(tier["allowed"])
            )
            self.assertFalse(
                set(tier.get("val_holdout", [])) & set(tier["holdout"])
            )
            if tier["name"] != "t0_minimal_sv":
                allowed = set(tier["allowed"])
                holdout = set(tier["holdout"])
                self.assertTrue(holdout)
                self.assertTrue(tier.get("val_holdout"))
                self.assertFalse(allowed & holdout)
            # same seed is deterministic, different seed changes stream
            again = generate_tier_splits(
                tier, seed=7, train_chars=300, discovery_chars=100,
                val_chars=100, test_chars=100,
            )
            self.assertEqual(splits["train"]["text"], again["train"]["text"])
            self.assertEqual(splits["val"]["roles"], again["val"]["roles"])
            other = generate_tier_splits(
                tier, seed=8, train_chars=300, discovery_chars=100,
                val_chars=100, test_chars=100,
            )
            self.assertNotEqual(
                splits["train"]["text"], other["train"]["text"],
            )

    def test_optional_modifier_distribution_and_combo_generators(self):
        tiers = {tier["name"]: tier for tier in build_tiers(seed=7)}
        t5 = tiers["t5_two_clause_svo"]
        splits = generate_tier_splits(
            t5, seed=7, train_chars=600, discovery_chars=200,
            val_chars=200, test_chars=200,
        )
        self.assertEqual(len(splits["train"]["roles"]), splits["train"]["chars"])
        self.assertIn("，", splits["train"]["text"])
        self.assertEqual(
            set(t5["holdout"]) & set(t5["allowed"]), set(),
        )
        t6 = tiers["t6_shared_subject"]
        self.assertIn("又", "".join(
            t6["render"]((combo, combo))[0]
            for combo in t6["allowed"][:5]
        ))

    def test_val_combo_uses_disjoint_reserved_combinations(self):
        tier = {
            item["name"]: item for item in build_tiers(seed=7)
        }["t1_svo_recombine"]
        splits = generate_tier_splits(
            tier, seed=7, train_chars=200, discovery_chars=100,
            val_chars=200, test_chars=200,
        )
        val_pool = set(tier["val_holdout"])
        test_pool = set(tier["holdout"])
        self.assertFalse(val_pool & test_pool)
        val_combos = [
            tuple(sentence)
            for sentence in splits["val_combo"]["text"].split(END)
            if sentence
        ]
        test_combos = [
            tuple(sentence)
            for sentence in splits["test_combo"]["text"].split(END)
            if sentence
        ]
        self.assertTrue(val_combos)
        self.assertTrue(test_combos)
        self.assertTrue(all(combo in val_pool for combo in val_combos))
        self.assertTrue(all(combo in test_pool for combo in test_combos))

    def test_run_tier_logs_transitions_and_diagnostics(self):
        tier = build_tiers(seed=7)[0]
        result = run_tier(
            tier, seed=7, train_chars=120, discovery_chars=60,
            val_chars=60, test_chars=60, max_offset=2,
            max_primitive_proposals=2, max_compositions=1,
            composition_rounds=1, factor_epochs=1, factor_batch=64,
            retrain_rounds=2,
        )
        self.assertTrue(
            result["discovery_config"]["include_zero_offset"]
        )
        self.assertEqual(result["discovery_config"]["retrain_rounds"], 2)
        self.assertEqual(len(result["retrain_history"]), 2)
        for round_record in result["retrain_history"]:
            self.assertTrue(
                np.isfinite(round_record["train"]["nll"])
            )
            self.assertEqual(
                set(round_record["validation"]),
                {"val", "val_combo"},
            )
        self.assertIn("val_combo", result["split_stats"])
        active_count = len(result["active_registry"])
        self.assertEqual(
            len(result["active_role_diagnostics"]), active_count,
        )
        audit = result["equivalence_audit"]
        self.assertEqual(audit["active_feature_count"], active_count)
        self.assertEqual(
            audit["pair_count"], active_count * (active_count - 1) // 2,
        )
        self.assertLessEqual(
            audit["equivalent_pair_count"], audit["pair_count"],
        )
        transition_log = result["transition_log"]
        self.assertGreater(transition_log["episode_count"], 0)
        self.assertEqual(
            transition_log["stats"]["meta.feature_primitive_scan@1"][
                "attempts"
            ],
            1,
        )


if __name__ == "__main__":
    unittest.main()
