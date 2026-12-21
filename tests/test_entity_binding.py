"""Unit tests for task-agnostic Entity Slot Binding ($X), RelationalFactKB,
Multi-Hop RelationalRuleKB, Anti-Hallucination Guard, and OOD Uncertainty Gate."""
from __future__ import annotations

import json
import unittest

from core.arch.entity_binding import (
    EntityGroundedPeer,
    MultiHopRelationalRule,
    RelationalFactKB,
    RelationalRuleKB,
    SlotBindingMemory,
    SpanTemplate,
    TokenAnchorExtractor,
)
from core.arch.hierarchical_stage import HierarchicalStageController, ScopedEpisodeMemory
from core.arch.peer_knowledge import StandaloneRuleKB


def _build_toy_vocab():
    chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789:-.,/\n ")
    chars += list("推荐去游玩这个景点的地址是在电话八达岭长城延庆区高速号出口北京欢乐谷朝阳区天坛路星辰湖云海区暂未查到。，")
    vocab = ["<unk>"]
    for c in chars:
        if c not in vocab:
            vocab.append(c)
    stoi = {c: i for i, c in enumerate(vocab)}
    return vocab, stoi


def _enc(s: str, stoi: dict[str, int]) -> list[int]:
    return [stoi[c] for c in s]


def _dec(toks, vocab) -> str:
    return "".join(vocab[t] for t in toks)


class TestEntityBindingAndOODGate(unittest.TestCase):
    def test_correction_invalidates_only_dependent_conclusions(self) -> None:
        facts = RelationalFactKB()
        rules = RelationalRuleKB()
        rules.rules.extend([
            MultiHopRelationalRule("r1", "a", "b", "c", validated_precision=0.8),
            MultiHopRelationalRule("r2", "c", "d", "e", validated_precision=1.0),
        ])
        facts.assert_episode_fact((1,), "a", (2,))
        facts.assert_episode_fact((2,), "b", (3,))
        facts.assert_episode_fact((3,), "d", (5,))
        facts.assert_episode_fact((4,), "d", (6,))
        facts.assert_episode_fact((7,), "a", (8,))
        facts.assert_episode_fact((8,), "b", (9,))
        self.assertEqual(rules.infer_into_kb(facts), 3)
        self.assertEqual(rules.infer_into_kb(facts), 0)
        self.assertEqual(facts.query((1,), "e").value, (5,))
        self.assertAlmostEqual(facts.query((1,), "e").confidence, 0.8)

        facts.assert_episode_fact((2,), "b", (4,))
        self.assertFalse(facts.query((1,), "c").found)
        self.assertFalse(facts.query((1,), "e").found)
        self.assertEqual(facts.query((7,), "c").value, (9,))
        rules.infer_into_kb(facts)
        self.assertEqual(facts.query((1,), "c").value, (4,))
        self.assertEqual(facts.query((1,), "e").value, (6,))

        # Explicit observations supersede an inferred intermediate fact.
        facts.assert_episode_fact((1,), "c", (3,))
        self.assertFalse(facts.query((1,), "e").found)
        rules.infer_into_kb(facts)
        self.assertEqual(facts.query((1,), "c").tier, "episode")
        self.assertEqual(facts.query((1,), "e").value, (5,))
        rules.rules[1].active = False
        rules.infer_into_kb(facts)
        self.assertFalse(facts.query((1,), "e").found)

    def test_rule_evidence_not_insertion_order_resolves_conflicts(self) -> None:
        for reverse in (True, False):
            with self.subTest(reverse=reverse):
                facts = RelationalFactKB()
                facts.assert_episode_fact((1,), "a", (2,))
                facts.assert_episode_fact((2,), "b", (3,))
                facts.assert_episode_fact((4,), "l", (1,))
                facts.assert_episode_fact((4,), "r", (5,))
                rules = RelationalRuleKB()
                weak = MultiHopRelationalRule("r1", "a", "b", "c", validated_precision=0.85)
                strong = MultiHopRelationalRule("r2", "l", "r", "c", mode="inv_first", validated_precision=1.0)
                rules.rules.extend([strong, weak] if reverse else [weak, strong])
                self.assertEqual(rules.infer_into_kb(facts), 1)
                self.assertEqual(facts.query((1,), "c").value, (5,))
                weak.validated_precision = 1.0
                rules.infer_into_kb(facts)
                self.assertFalse(facts.query((1,), "c").found)
                weak.validated_support = 4
                rules.infer_into_kb(facts)
                self.assertEqual(facts.query((1,), "c").value, (3,))

    def test_repeated_paths_are_one_piece_of_evidence(self) -> None:
        ctx = [((1,), "a", (2,)), ((2,), "b", (3,))] * 3
        episode = (ctx, [((1,), "c", (3,))])
        rules = RelationalRuleKB()
        self.assertEqual(rules.discover_from_episodes([episode], [episode], min_train_support=2), 0)

    def test_unknown_symbols_never_collapse_to_known_entity_or_value(self) -> None:
        facts = RelationalFactKB()
        facts.record_long_term_fact((1, 2), "r", (4,))
        self.assertFalse(facts.query((1, 0, 2), "r").found)
        facts.assert_episode_fact((1, 0, 2), "r", (9,))
        facts.assert_episode_fact((1, 2), "r", (6, 0, 7))
        self.assertEqual(facts.query((1, 2), "r").value, (4,))

        slot = SlotBindingMemory()
        slot.bind("$X", (1, 2))
        extractor = TokenAnchorExtractor([
            SpanTemplate("entity", "", (3,), (8,)),
            SpanTemplate("relation_assert", "r", (5,), (8,)),
        ])
        result = extractor.scan_causal([3, 1, 0, 2, 8, 5, 6, 7, 8], slot, facts)
        self.assertIsNone(result["active_entity"])
        self.assertEqual(result["extracted_facts"], 0)
        self.assertEqual(facts.query((1, 2), "r").value, (4,))

    def test_zero_shot_entity_slot_binding_episode_override_and_anti_hallucination(self) -> None:
        vocab, stoi = _build_toy_vocab()
        V = len(vocab)
        stops = tuple(stoi[c] for c in ("。", "\n", "，") if c in stoi)
        templates = [
            SpanTemplate("entity", "", tuple(_enc("推荐去", stoi)), (stoi["游"], stoi["。"], stoi["\n"]), min_len=2, max_len=12),
            SpanTemplate("relation_assert", "address", tuple(_enc("地址在", stoi)), stops, min_len=2, max_len=20),
            SpanTemplate("relation_assert", "address", tuple(_enc("地址是", stoi)), stops, min_len=2, max_len=20),
        ]
        extractor = TokenAnchorExtractor(
            templates,
            entity_suffix_markers=[(tuple(_enc("的地址", stoi)), "address")],
        )
        fact_kb = RelationalFactKB(min_long_term_support=1)
        peer = EntityGroundedPeer(
            V, extractor=extractor, fact_kb=fact_kb, boundary_tokens=stops, end_token=stoi["。"],
        )

        # 1. Train-only long-term fact induction: 八达岭长城 -> 延庆区高速号出口
        train_doc = _enc("推荐去八达岭长城游玩。\n地址在延庆区高速号出口。\n", stoi)
        stats = peer.induce_long_term_from_documents([train_doc])
        self.assertGreaterEqual(stats["unique_entity_rel_facts"], 1)

        # Round-trip JSON serialization of RelationalFactKB (zero neural dependency!)
        reloaded_kb = RelationalFactKB.from_dict(json.loads(json.dumps(fact_kb.to_dict())))
        peer.fact_kb = reloaded_kb
        peer.refresh_known_entities()

        # Build a competing generic literal KB that ALWAYS tries to hallucinate "朝阳区天坛路" after "地址在"
        kb = StandaloneRuleKB(V, alpha=1.0)
        fake_seq = _enc("地址在朝阳区天坛路。", stoi)
        tr_f = [{"t0": fake_seq[i]} for i in range(len(fake_seq) - 1)] * 8
        tr_y = [fake_seq[i + 1] for i in range(len(fake_seq) - 1)] * 8
        kb.discover_depth1(tr_f, tr_y, tr_f, tr_y, min_train_support=2, min_val_support=2, min_precision=0.5, min_prior_gain=0.1)

        ctrl = HierarchicalStageController(
            V,
            scoped_kbs={0: kb},
            fallback_kb=kb,
            scoped_memory=ScopedEpisodeMemory(V),
            boundary_tokens={stoi["。"], stoi["\n"]},
            entity_peer=peer,
            unknown_fact_abstention_tokens=_enc("暂未查到。", stoi),
            max_stage_len=24,
            min_stage_len=2,
        )

        def ext_fn(seq):
            return {"t0": int(seq[-1])}, [("s2", int(seq[-2]), int(seq[-1]))] if len(seq) >= 2 else []

        # Case A: Grounded long-term entity (八达岭长城) overrides hallucinating literal KB!
        p_known = _enc("推荐去八达岭长城游玩。\n这个景点地址在", stoi)
        gen_a, tr_a = ctrl.generate_multistage(p_known, ext_fn, init_macro_stage=0, max_stages=1, temperature=0.1, seed=1)
        txt_a = _dec(gen_a, vocab)
        self.assertIn("延庆区高速号出口", txt_a)
        self.assertNotIn("朝阳区", txt_a)
        self.assertGreater(tr_a[0].source_counts.get("entity_binding", 0), 0)

        # Case B: Brand-new 100%-UNSEEN entity (星辰湖) with episode-local assertion -> exact zero-shot recall!
        p_ep = _enc("星辰湖的地址在云海区。\n推荐去星辰湖游玩。\n地址在", stoi)
        gen_b, _ = ctrl.generate_multistage(p_ep, ext_fn, init_macro_stage=0, max_stages=1, temperature=0.1, seed=2)
        self.assertIn("云海区", _dec(gen_b, vocab))

        # Case C: Brand-new 100%-UNSEEN entity (星辰湖) with NO known address -> anti-hallucination abstention!
        p_unk = _enc("推荐去星辰湖游玩。\n地址在", stoi)
        gen_c, tr_c = ctrl.generate_multistage(p_unk, ext_fn, init_macro_stage=0, max_stages=1, temperature=0.1, seed=3)
        txt_c = _dec(gen_c, vocab)
        self.assertIn("暂未查到", txt_c)
        self.assertNotIn("朝阳区", txt_c)
        self.assertEqual(tr_c[0].handoff_reason, "unknown_fact_abstain")

    def test_multihop_relational_rule_discovery_and_zero_shot_unseen_entities(self) -> None:
        # Train episodes teach variable-lifted 2-hop rule: owns($X, $Y) & lives_in($Y, $Z) => located_in($X, $Z)
        # (via inv_first: owned_by($X, $Y) or direct chain: has_owner($X, $Y) & lives_in($Y, $Z))
        train_eps = [
            (
                [((10,), "has_owner", (20,)), ((20,), "lives_in", (30,)), ((11,), "has_owner", (21,)), ((21,), "lives_in", (31,))],
                [((10,), "located_in", (30,)), ((11,), "located_in", (31,))],
            ),
            (
                [((12,), "has_owner", (22,)), ((22,), "lives_in", (32,))],
                [((12,), "located_in", (32,))],
            ),
        ]
        val_eps = [
            (
                [((13,), "has_owner", (23,)), ((23,), "lives_in", (33,))],
                [((13,), "located_in", (33,))],
            ),
        ]
        rkb = RelationalRuleKB()
        added = rkb.discover_from_episodes(train_eps, val_eps, min_train_support=2, min_val_support=1, min_precision=0.95)
        self.assertGreaterEqual(added, 1)

        # Serialize/reload rules purely as JSON
        rkb2 = RelationalRuleKB.from_dict(json.loads(json.dumps(rkb.to_dict())))
        self.assertEqual(len(rkb2.rules), len(rkb.rules))

        # Test on 100%-UNSEEN entity token spans (901, 902, 903) never present in train or val!
        fkb = RelationalFactKB()
        fkb.assert_episode_fact((901, 902), "has_owner", (903, 904))
        fkb.assert_episode_fact((903, 904), "lives_in", (905, 906))
        derived = rkb2.infer_into_kb(fkb)
        self.assertGreaterEqual(derived, 1)
        q = fkb.query((901, 902), "located_in")
        self.assertTrue(q.found)
        self.assertEqual(q.value, (905, 906))
        self.assertEqual(q.tier, "derived")

    def test_ood_uncertainty_gate_switches_to_global_memory_only_on_low_confidence(self) -> None:
        V = 12
        kb_scope0 = StandaloneRuleKB(V, alpha=1.0)
        kb_global = StandaloneRuleKB(V, alpha=1.0)
        kb_global.discover_depth1(
            [{"t0": 3}] * 10, [9] * 10, [{"t0": 3}] * 4, [9] * 4,
            min_train_support=2, min_val_support=2, min_precision=0.5, min_prior_gain=0.1,
        )
        smem = ScopedEpisodeMemory(V)
        for _ in range(8):
            smem.record_long_term(0, [("s2", 1, 2)], 5, also_global=False)
            smem.record_long_term(1, [("s2", 1, 2)], 7, also_global=True)

        ctrl = HierarchicalStageController(
            V,
            scoped_kbs={0: kb_scope0},
            fallback_kb=kb_global,
            scoped_memory=smem,
            ood_margin_threshold=0.5,
        )
        # High confidence -> strictly stays in scope 0 (predicts 5, NOT global 7!)
        p_in, _, tr_in = ctrl.predict_next_symbol({"t0": 2}, [("s2", 1, 2)], macro_stage=0, macro_confidence=0.9)
        self.assertFalse(tr_in["is_ood"])
        self.assertEqual(int(p_in.argmax()), 5)

        # Low confidence (OOD) -> triggers OOD gate and uses global fallback memory (predicts 7!)
        p_ood, _, tr_ood = ctrl.predict_next_symbol({"t0": 2}, [("s2", 1, 2)], macro_stage=0, macro_confidence=0.1)
        self.assertTrue(tr_ood["is_ood"])
        self.assertEqual(int(p_ood.argmax()), 7)


if __name__ == "__main__":
    unittest.main()
