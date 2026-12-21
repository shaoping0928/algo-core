from __future__ import annotations

import unittest

import numpy as np

from core.arch.hierarchical_stage import ScopedEpisodeMemory
from core.arch.input_adapter import RawSurfaceTextAdapter
from probes.hierarchical_stage_text_probe import (
    ACT_NAMES, PrefixRouter, _fresh_memory, _rule_streams, _scored_prefixes,
)
from probes.multitopic_balanced_full_stack_probe import _disjoint_pools
from probes.unified_text_planning_and_rule_scaling_probe import _genre_windows


class StageProbeTests(unittest.TestCase):
    def test_router_uses_only_observed_input_including_short_docs_and_unknowns(self):
        macro, sub = [], []
        router = PrefixRouter(
            lambda t: macro.append(t) or (0, 0.6),
            lambda t: sub.append(t) or 2,
            macro_len=3, sub_len=2, newline=9,
        )
        docs = [np.array([4, 9, 7, 0, 6, 9, 4]), np.array([4, 1])]
        steps = [(i, router(prefix)) for i, prefix in _scored_prefixes(docs)]
        self.assertEqual(macro, [(4,), (4, 9), (4, 9, 7)])
        self.assertEqual(sub, [(4,)])
        self.assertEqual([i for i, _ in steps], [0, 0, 0, 0, 0, 1])
        user = len(ACT_NAMES)
        self.assertEqual([s for _, (_, s, _) in steps], [user, 2, 2, 2, user, user])

    def test_fit_validation_and_test_have_distinct_encoded_documents(self):
        pools = {
            "train_by_domain": {"stories": ["aa", "aa", "ab", "ba", "a?"]},
            "dev_es_by_domain": {"stories": ["ab", "ba"]},
            "test_topics": [("stories", "", ["ba", "a!"])],
        }
        train, dev = _disjoint_pools(pools, {"a": 1, "b": 2})
        self.assertEqual(train, {"stories": ["aa"]})
        self.assertEqual(dev, {"stories": ["ab"]})

    def test_substage_features_do_not_mutate_flat_arm_or_use_reply_labels(self):
        router = PrefixRouter(lambda t: (0, 1.0), lambda t: t[-1], 24, 10, 9)
        train, dev = _rule_streams(
            RawSurfaceTextAdapter(), {0: [np.array([3, 9, 2])]},
            {0: [np.array([4, 9, 1])]}, router, 10,
        )
        for streams, sub in [(train, 3), (dev, 4)]:
            self.assertEqual(streams[0][0][-1]["_sub_t0"], sub * 10 + 9)
            self.assertNotIn("_sub", streams["flat"][0][-1])
            self.assertEqual(streams["flat"][1], streams[0][1])

    def test_eval_calibration_is_local_but_long_term_records_remain_available(self):
        mem = ScopedEpisodeMemory(5)
        keys = [("s3", 1, 2, 3)]
        mem.record_long_term(0, keys, 2, also_global=True)
        view = _fresh_memory(mem)
        pred = view.predict(keys, scope_id=0)
        view.update_feedback(pred, 2, scope_id=0)
        view.record_short_term(keys, 4)
        other = _fresh_memory(mem)
        self.assertEqual(view._scoped_long[0].ep_total, 1)
        self.assertEqual(other._scoped_long[0].ep_total, 0)
        self.assertEqual(other.predict(keys, scope_id=0).top1, 2)
        self.assertEqual(other.predict(keys, allow_global_fallback=True).top1, 2)

    def test_genre_training_never_consumes_small_test_categories(self):
        stoi = {c: i + 1 for i, c in enumerate("abcde")}
        tr, te = _genre_windows(
            [["c" * 24, "e" * 24, "a" * 24], ["b" * 24]],
            [["c" * 24, "e" * 24], ["d" * 24]], stoi, 80, 1,
        )
        self.assertEqual([y for _, y in te], [0, 1])
        self.assertEqual([a[0] for a, _ in tr], [1, 2])
