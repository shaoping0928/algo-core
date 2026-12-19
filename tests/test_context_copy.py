"""Tests for content-agnostic ContextCopyHead (suffix-match & anchor-pointer copy)."""
from __future__ import annotations

import random
import unittest
import numpy as np

from core.arch import (
    ContextCopyConfig,
    ContextCopyHead,
    anchor_slot_pointers,
    anchor_slot_step,
    suffix_match_pointers,
    suffix_match_step,
)


class TestContextCopyHead(unittest.TestCase):
    def test_suffix_match_stream_and_step_are_causal_and_identical(self) -> None:
        # Stream with repeating 2-gram [3, 4] followed by 5, then [3, 4] again.
        stream = [1, 2, 3, 4, 5, 6, 7, 3, 4, 5, 2, 3, 4, 8]
        ptrs, ctxs = suffix_match_pointers(stream, order=2, max_window=16)
        # Position 3 ends [3,4] for the first time -> no prior match -> ptr=0.
        self.assertEqual(int(ptrs[3]), 0)
        # Position 8 ends [3,4] -> matches pos 3 whose follower is stream[4]=5!
        self.assertEqual(int(ptrs[8]), 5)
        # Position 12 ends [3,4] -> matches pos 8 whose follower is stream[9]=5!
        self.assertEqual(int(ptrs[12]), 5)
        # Stepwise lookup MUST match batch stream lookup at every position!
        for t in range(len(ptrs)):
            sp, sc = suffix_match_step(stream[:t + 1], order=2, max_window=16)
            self.assertEqual(sp, int(ptrs[t]))
            self.assertEqual(sc, int(ctxs[t]))

    def test_anchor_slot_step_matches_stream_and_is_causal(self) -> None:
        stream = [9, 1, 2, 3, 9, 4, 5, 6, 7, 9, 8]
        ptrs = anchor_slot_pointers(stream, anchor=9, occurrence=2, slot_offset=1)
        for t in range(len(ptrs)):
            self.assertEqual(
                anchor_slot_step(stream[:t + 1], anchor=9, occurrence=2, slot_offset=1),
                int(ptrs[t]),
            )
        # At pos 4 (on second anchor 9), occ=1 slot=+1 must be 0 (future!).
        self.assertEqual(anchor_slot_step(stream[:5], anchor=9, occurrence=1, slot_offset=1), 0)
        # At pos 4, occ=2 slot=+1 recovers first sentence start token 1.
        self.assertEqual(anchor_slot_step(stream[:5], anchor=9, occurrence=2, slot_offset=1), 1)

    def test_zero_shot_unseen_entity_variable_length_cross_sentence_copy(self) -> None:
        """Train ONLY on {猫,狗,鸟,鱼}; test ZERO-SHOT on completely unseen {赵,钱,孙,李}."""
        train_subjects = ("猫", "狗", "鸟", "鱼")
        unseen_subjects = ("赵", "钱", "孙", "李")
        places = ("家", "院", "树", "水")
        locs = ("里", "上")
        verbs = ("吃", "看", "找", "追")
        mods = ("", "大", "小", "红", "白")
        objs = ("肉", "虫", "米", "草")

        all_chars = sorted(set(
            "".join(train_subjects) + "".join(unseen_subjects)
            + "".join(places) + "".join(locs) + "".join(verbs)
            + "".join(mods) + "".join(objs) + "在又。"
        ))
        vocab = ["<UNK>"] + all_chars
        ids = {c: i for i, c in enumerate(vocab)}

        def make_stream(subjects, n_pairs, seed):
            rng = random.Random(seed)
            out = []
            s2_positions = []
            for _ in range(n_pairs):
                s = rng.choice(subjects)
                m1 = rng.choice(mods) if rng.random() < 0.5 else ""
                m2 = rng.choice(mods) if rng.random() < 0.5 else ""
                sent1 = f"{s}在{rng.choice(places)}{rng.choice(locs)}{rng.choice(verbs)}{m1}{rng.choice(objs)}。"
                sent2 = f"{s}又在{rng.choice(places)}{rng.choice(locs)}{rng.choice(verbs)}{m2}{rng.choice(objs)}。"
                out.extend(sent1)
                # Position of '。' right before sent2's shared subject S!
                s2_positions.append(len(out) - 1)
                out.extend(sent2)
            return np.asarray([ids[c] for c in out], dtype=np.int64), s2_positions

        train, _ = make_stream(train_subjects, 350, seed=1)
        val, _ = make_stream(train_subjects, 80, seed=2)
        test_unseen, s2_pos = make_stream(unseen_subjects, 120, seed=3)

        # Verify unseen_subjects literally NEVER occurred in train!
        unseen_ids = {ids[s] for s in unseen_subjects}
        self.assertTrue(all(int(t) not in unseen_ids for t in train))

        # Flat unigram base logits (assigns near-zero prior to unseen entities!).
        counts = np.bincount(train[1:], minlength=len(vocab)).astype(np.float64)
        counts[0] = 0.0
        prior = (counts + 1e-4) / (counts.sum() + 1e-4 * len(vocab))
        log_prior = np.log(prior).astype(np.float32)
        base_tr = np.tile(log_prior, (len(train) - 1, 1))
        base_va = np.tile(log_prior, (len(val) - 1, 1))
        base_te = np.tile(log_prior, (len(test_unseen) - 1, 1))

        head = ContextCopyHead(
            vocab,
            ContextCopyConfig(
                suffix_orders=(2, 3),
                include_anchor_copy=True,
                max_anchors=4,
            ),
        )
        head.fit_and_validate(train, base_tr, [(val, base_va)], validation_folds=2, from_logits=True)
        head.freeze()
        # Verify an anchor_copy rule promoted!
        self.assertTrue(
            any(r.kind == "anchor_pointer" for r in head.active_rules),
            f"expected anchor_pointer in {[r.rule_id for r in head.active_rules]}",
        )
        # Snapshot frozen gates to verify immutability during evaluation.
        gates_before = [r.gates.copy() for r in head.active_rules]

        te_probs = head.apply_stream_probs(test_unseen, base_te, from_logits=True)
        # Check zero-shot accuracy on the 120 UNSEEN entities at variable-length S2 positions!
        hits = sum(
            1 for p in s2_pos
            if int(te_probs[p].argmax()) == int(test_unseen[p + 1])
        )
        acc = hits / len(s2_pos)
        self.assertGreaterEqual(acc, 0.98, f"zero-shot unseen entity copy acc={acc:.3f}")

        # Verify frozen immutability & step-mode equivalence.
        for r, gb in zip(head.active_rules, gates_before):
            np.testing.assert_array_equal(r.gates, gb)
        p0 = s2_pos[0]
        step_vec = head.apply_step_probs(test_unseen[:p0 + 1], base_te[p0], from_logits=True)
        np.testing.assert_allclose(step_vec, te_probs[p0], atol=1e-5)

    def test_zero_shot_unseen_kv_suffix_copy(self) -> None:
        """Train on KV pairs; test ZERO-SHOT suffix copy on brand-new unseen KV tokens."""
        vocab = ["<UNK>", "=", ";", "?"] + [f"k{i}" for i in range(16)] + [f"v{i}" for i in range(16)]
        ids = {tok: i for i, tok in enumerate(vocab)}

        def make_kv(keys, vals, n_docs, seed):
            rng = random.Random(seed)
            seq = []
            ans_pos = []
            for _ in range(n_docs):
                ks = rng.sample(keys, 3)
                vs = rng.sample(vals, 3)
                for k, v in zip(ks, vs):
                    seq.extend([ids[k], ids["="], ids[v], ids[";"]])
                q = rng.randrange(3)
                seq.extend([ids["?"], ids[ks[q]], ids["="]])
                ans_pos.append(len(seq) - 1)
                seq.extend([ids[vs[q]], ids[";"]])
            return np.asarray(seq, dtype=np.int64), ans_pos

        train, _ = make_kv([f"k{i}" for i in range(8)], [f"v{i}" for i in range(8)], 120, seed=1)
        val, _ = make_kv([f"k{i}" for i in range(8)], [f"v{i}" for i in range(8)], 30, seed=2)
        test_unseen, ans_pos = make_kv([f"k{i}" for i in range(8, 16)], [f"v{i}" for i in range(8, 16)], 40, seed=3)

        base_tr = np.zeros((len(train) - 1, len(vocab)), dtype=np.float32)
        base_va = np.zeros((len(val) - 1, len(vocab)), dtype=np.float32)
        base_te = np.zeros((len(test_unseen) - 1, len(vocab)), dtype=np.float32)

        head = ContextCopyHead(
            vocab,
            ContextCopyConfig(suffix_orders=(2, 3), include_anchor_copy=False),
        )
        head.fit_and_validate(train, base_tr, [(val, base_va)], validation_folds=2, from_logits=True)
        self.assertTrue(any(r.rule_id == "suffix_copy_o2" for r in head.active_rules))
        te_probs = head.apply_stream_probs(test_unseen, base_te, from_logits=True)
        acc = sum(1 for p in ans_pos if int(te_probs[p].argmax()) == int(test_unseen[p + 1])) / len(ans_pos)
        self.assertEqual(acc, 1.0)


if __name__ == "__main__":
    unittest.main()
