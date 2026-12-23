"""Reproduction: python -m unittest tests.test_discrete_operators -v"""
from dataclasses import FrozenInstanceError
import json
import pickle
from random import Random
import unittest

from core.arch import (
    ContextProfile, MacroRuleController, MacroRuleProposer, RuleBinding,
    RuleLibrary, RuleTransition, TransitionState,
)
from core.arch.peer_planner import BidirectionalPeerPlanner, TransitionRuleKB
from core.arch.transition_operators import TransitionOperatorConfig


def apply(op, state):
    return op.apply(RuleBinding({"state": state}), None)


class DiscreteOperatorTests(unittest.TestCase):
    def test_unseen_two_step_queries_require_frequent_reliable_individual_edges(self):
        # Random symbols remove numeric structure. Each constituent edge was
        # observed independently. One goal for planning, two independent
        # confirmations, then 24 origins without a provided destination.
        totals = {"rare": 0, "noisy": 0, "stable": 0}
        for seed in range(2201, 2217):
            ids = iter(Random(seed).sample(range(10000), 27 * 3))
            triples = list(zip(ids, ids, ids))
            for arm in totals:
                kb = TransitionRuleKB(operator_config=TransitionOperatorConfig())
                for rep in range(9):
                    for i, (a, b, c) in enumerate(triples):
                        kb.observe_transition((a,), 0, (b,))
                        if arm == "rare" and i >= 3 and rep == 8:
                            continue  # Only seven later forecasts.
                        # 6/8 hits. The leading output is unchanged but its credit is too low.
                        conflict = arm == "noisy" and i >= 3 and rep >= 7
                        kb.observe_transition((b,), 1, (a if conflict else c,))
                lib = RuleLibrary()
                planner = BidirectionalPeerPlanner(transition_kb=kb)
                a, _, c = triples[0]
                before = kb.to_dict()
                plan = planner.plan((a,), [(c,)], [1, 0], use_neural=False)
                ops = planner.operators_for_plan(plan)
                self.assertEqual(kb.to_dict(), before)
                self.assertEqual([op.metadata["action"] for op in ops], [0, 1])
                macro = MacroRuleProposer(lib).chain(*(lib.register_atomic(op) for op in ops))
                self.assertEqual(lib.evidence_for(macro.rule_id).tries, 0)
                controller = MacroRuleController(lib)
                profile = ContextProfile(context={"query": (1., 0.)})
                for a, _, c in triples[1:3]:
                    controller.predict(profile, {"state": (a,)}, learn=True)
                    controller.settle((c,))
                self.assertEqual(macro.status, "active")
                for a, b, c in triples[3:]:
                    self.assertEqual(kb.get_rule((b,), 1).mode_next, (c,))
                    result = controller.predict(profile, {"state": (a,)})
                    self.assertEqual(result.value, (c,) if arm == "stable" else None)
                    totals[arm] += int(result.value == (c,))
        self.assertEqual(totals, {"rare": 0, "noisy": 0, "stable": 384})

    def test_plan_cannot_borrow_support_or_reuse_a_stale_mapping(self):
        kb = TransitionRuleKB(operator_config=TransitionOperatorConfig(min_uses=2), shift_decay=0.)
        planner = BidirectionalPeerPlanner(transition_kb=kb)
        for _ in range(3):
            kb.observe_transition((0,), 1, (1,))
            kb.observe_transition((5,), 2, (6,))
        kb.observe_transition((1,), 2, (2,))
        plan = planner.plan((0,), [(2,)], [1, 2], use_neural=False)
        self.assertTrue(plan.meeting_found)
        self.assertEqual(planner.operators_for_plan(plan), ())
        for _ in range(2):
            kb.observe_transition((1,), 2, (2,))
        self.assertEqual(len(planner.operators_for_plan(plan)), 2)
        for _ in range(3):
            kb.observe_transition((1,), 2, (9,))
        self.assertEqual(planner.operators_for_plan(plan), ())

    def test_legacy_and_cold_start_never_borrow_the_first_observation(self):
        old = TransitionRuleKB()
        for _ in range(10):
            old.observe_transition((1,), 3, (2,))
        self.assertNotIn("operator_config", old.to_dict())
        self.assertEqual(TransitionRuleKB.from_dict(old.to_dict()).transition_operators(), ())
        cfg = TransitionOperatorConfig()
        kb = TransitionRuleKB(operator_config=cfg)
        for _ in range(cfg.min_uses):
            rule = kb.observe_transition((1,), 3, (2,))
        self.assertEqual(rule.operator_gains, (1,) * (cfg.min_uses - 1))
        self.assertEqual(kb.transition_operators(), ())
        kb.observe_transition((1,), 3, (2,))
        op, = kb.transition_operators()
        self.assertEqual(apply(op, (1,)).bindings.get("next_state"), (2,))
        self.assertFalse(apply(op, (2,)).success)
        self.assertFalse(op.apply(RuleBinding(), None).success)

    def test_partial_tables_do_not_transfer_credit_between_states_or_actions(self):
        cfg = TransitionOperatorConfig(min_uses=2, window=3, capacity=1)
        kb = TransitionRuleKB(operator_config=cfg)
        for _ in range(4):
            kb.observe_transition((1,), 1, (2,))
            kb.observe_transition(("a",), 2, ("b",))
        kb.observe_transition(("1",), 1, ("unseen",))
        first, = kb.transition_operators()
        self.assertEqual(first.metadata["action"], 1)
        self.assertFalse(apply(first, ("1",)).success)
        for _ in range(3):
            kb.observe_transition((3,), 2, (4,))
        second, = kb.transition_operators()
        self.assertEqual(second.metadata, {"action": 2, "bindings": 2})
        self.assertEqual(apply(second, (3,)).bindings.get("next_state"), (4,))
        self.assertEqual(apply(second, ("a",)).bindings.get("next_state"), ("b",))
        self.assertFalse(apply(second, (1,)).success)

    def test_miss_revokes_and_requalification_changes_snapshot_identity(self):
        cfg = TransitionOperatorConfig(min_uses=2, window=3)
        kb = TransitionRuleKB(operator_config=cfg)
        for _ in range(8):
            rule = kb.observe_transition(("a",), 0, ("b",))
        old, = kb.transition_operators()
        kb.observe_transition(("a",), 0, ("wrong",))
        self.assertEqual(rule.operator_gains, (1, 1, -1))
        self.assertEqual(kb.transition_operators(), ())
        for _ in range(3):
            kb.observe_transition(("a",), 0, ("b",))
        new, = kb.transition_operators()
        self.assertNotEqual(old.rule_id, new.rule_id)
        self.assertEqual(apply(old, ("a",)), apply(new, ("a",)))
        self.assertEqual(pickle.loads(pickle.dumps(old)), old)
        with self.assertRaises(FrozenInstanceError):
            old.apply.targets = ()
        rule.active = False
        self.assertEqual(kb.transition_operators(), ())

    def test_mode_switch_needs_fresh_evidence_and_json_roundtrip(self):
        kb = TransitionRuleKB(operator_config=TransitionOperatorConfig(min_uses=2), shift_decay=0.)
        planner = BidirectionalPeerPlanner(transition_kb=kb)
        for _ in range(3):
            planner.observe_real_transition(("start", 0), 0, ("first",), use_neural=False)
        old, = kb.transition_operators()
        planner.observe_real_transition(("start", 0), 0, ("second",), use_neural=False)
        self.assertEqual(kb.get_rule(("start", 0), 0).operator_gains, ())
        self.assertFalse(kb.transition_operators())
        planner.observe_real_transition(("start", 0), 0, ("second",), use_neural=False)
        clone = BidirectionalPeerPlanner.from_knowledge_json(planner.export_knowledge_json())
        self.assertEqual(clone.transition_kb.to_dict(), kb.to_dict())
        self.assertFalse(clone.transition_kb.transition_operators())
        clone.observe_real_transition(("start", 0), 0, ("second",), use_neural=False)
        new, = clone.transition_kb.transition_operators()
        self.assertNotEqual(old.rule_id, new.rule_id)
        self.assertEqual(apply(old, ("start", 0)).bindings.get("next_state"), ("first",))
        self.assertEqual(apply(new, ("start", 0)).bindings.get("next_state"), ("second",))
        restored = TransitionRuleKB.from_dict(json.loads(json.dumps(clone.transition_kb.to_dict())))
        self.assertEqual(restored.transition_operators(), (new,))

    def test_sorted_json_does_not_transfer_evidence_to_a_tied_alternative(self):
        kb = TransitionRuleKB(operator_config=TransitionOperatorConfig(min_uses=2), shift_decay=1.)
        for target in ("z", "z", "z", "a", "a", "a"):
            kb.observe_transition((0,), 0, (target,))
        data = json.loads(json.dumps(kb.to_dict(), sort_keys=True))
        restored = TransitionRuleKB.from_dict(data)
        self.assertEqual(restored.get_rule((0,), 0).mode_next, ("z",))
        self.assertEqual(restored.to_dict(), kb.to_dict())
        data["rules"][0]["operator_mode"] = ["other"]
        with self.assertRaises(ValueError):
            TransitionRuleKB.from_dict(data)

    def test_chain_requires_separate_feedback_and_never_trains_source(self):
        # Six one-step edges. No two-step label is used to build either operator.
        kb = TransitionRuleKB(operator_config=TransitionOperatorConfig())
        for _ in range(9):
            for start in (0, 3, 6):
                kb.observe_transition((start,), 0, (start + 1,))
                kb.observe_transition((start + 1,), 1, (start + 2,))
        before = kb.to_dict()
        lib = RuleLibrary(min_confirmations=2)
        first, second = [lib.register_atomic(op) for op in kb.transition_operators()]
        atom = RuleTransition(lib, first)
        self.assertEqual(atom.apply(TransitionState({"state": (0,)})).outputs, {"next_state": (1,)})
        self.assertFalse(atom.apply(TransitionState({"state": (8,)})).success)
        macro = MacroRuleProposer(lib).chain(first, second)
        self.assertEqual(macro.status, "candidate")
        ev = lib.evidence_for(macro.rule_id)
        self.assertEqual(ev.tries, 0)
        controller = MacroRuleController(lib)
        query = ContextProfile(context={"query": (1., 0.)})
        for i, x in enumerate((0, 3), 1):
            controller.predict(query, {"state": (x,)}, baseline=(-1,), learn=True)
            controller.settle((x + 2,))
            self.assertEqual(ev.hits, i)
        self.assertEqual(macro.status, "active")
        self.assertEqual(controller.predict(query, {"state": (6,)}).value, (8,))
        self.assertIsNone(controller.predict(query, {"state": (99,)}).value)
        self.assertEqual(kb.to_dict(), before)

    def test_bad_keys_and_forged_history_are_rejected(self):
        with self.assertRaises(TypeError):
            TransitionRuleKB(operator_config=True)
        kb = TransitionRuleKB(operator_config=TransitionOperatorConfig(window=2, min_uses=2))
        for args in [((True,), 0, (1,)), ((1,), 0, (1.,)), ((1,), False, (2,))]:
            with self.assertRaises(ValueError):
                kb.observe_transition(*args)
        self.assertEqual(kb.num_states, 0)
        for _ in range(3):
            kb.observe_transition((1,), 0, (2,))
        op, = kb.transition_operators()
        self.assertFalse(apply(op, (True,)).success)
        for field, value in (("operator_gains", [True, 1]), ("operator_gains", [1, 1, 1]),
                             ("operator_epoch", 0), ("action", True), ("state_key", [True]),
                             ("next_counts", {"[true]": 1.})):
            data = kb.to_dict()
            data["rules"][0][field] = value
            with self.assertRaises(ValueError):
                TransitionRuleKB.from_dict(data)
