"""Exercise both opt-in mechanisms across actual settlement and checkpoint boundaries."""
import unittest
from unittest.mock import patch

from core.self_growing.operators import ExprNode
from core.self_growing.v4 import UnifiedKernelConfig, UnifiedSelfGrowingAgent
from core.self_growing.v4.checkpoint import _enc_streaming_agent
from core.self_growing.v4.paired_study import Evidence
from core.self_growing.v4.review_candidate import register_review
from tests.test_self_growing_v4_paired_study import queue, roundtrip, rule
from tests.test_self_growing_v4_passive import install
from tests.test_self_growing_v4_review_candidate import agent, private_memory, storage


def prepared(*, audit=True, limit=2):
    ag = UnifiedSelfGrowingAgent(
        ["x"], ["y"], enable_candidate_review=True, enable_origin_credit=audit,
        kernel_config=UnifiedKernelConfig(min_shadow_trials=3, max_shadow_per_port=limit),
        min_history=100, memory_max_slots=0,
    )
    study = queue(ag, rule())
    study.pending[0].source = dict(kind="review", port="y", step=0, action="compose", plan={},
                                   axis="focus_tail", dependency_versions={}, fork_id=0)
    return ag


class TestCandidateRetention(unittest.TestCase):
    def test_inconclusive_can_recover_without_reusing_a_single_fact(self):
        ag = prepared()
        for t in range(3):
            ag.settle(ag.predict([0.]), 0.)
            if t < 2:
                self.assertFalse(ag.graph.nodes)
                ag = roundtrip(ag)
        entity, = ag.graph.nodes.values()
        eid = entity.node_id
        self.assertEqual((entity.shadow_trials, entity.status), (0, "shadow"))
        self.assertEqual(ag.kernel.retention.summary()["uncertain"], 1)
        self.assertFalse(ag.kernel.regulation.pending)
        for t, x in enumerate((-1., 1., -1.)):
            if t == 1:
                ag = roundtrip(ag)
            self.assertEqual(ag.graph.nodes[eid].shadow_trials, t)
            fr = ag.predict([x])
            self.assertIsNone(fr.chosen_nodes["y"])
            rep = ag.settle(fr, x, allow_edits=False)
            self.assertFalse(rep["edit_outcomes"] or rep["edit_outcome_records"])
        self.assertEqual(rep["promoted"], [eid])
        self.assertEqual(rep["review_outcomes"][0][0], eid)
        self.assertEqual(ag.kernel.retention.summary()["recovered"], 1)
        self.assertEqual(ag.kernel.origin_credit.summary()["uses"], 0)
        self.assertEqual(ag.kernel.regulation.study.axes["y", "focus_tail"].measured, 1)
        fr = ag.predict([1.])
        self.assertEqual(fr.chosen_nodes["y"], eid)
        ag.settle(fr, 1., allow_edits=False)
        credit = ag.kernel.origin_credit.summary()
        self.assertEqual(credit["review_uses"], 1)
        self.assertEqual(credit["facts"], 7)
        self.assertEqual(credit["examples"]["review"]["recipients"][0]["source"]["fork_id"], 0)
        self.assertGreater(credit["review_origin"], 0.)
        self.assertAlmostEqual(ag.kernel.retention.summary()["net_gain"], credit["allocated"])
        saved = roundtrip(ag)
        self.assertEqual(saved.kernel.origin_credit.export(), ag.kernel.origin_credit.export())
        self.assertEqual(saved.kernel.retention.export(), ag.kernel.retention.export())

    def test_no_promotion_or_accounting_from_preview_evaluation_or_missing_labels(self):
        ag = prepared()
        ag.preview([2.])
        ag.advance(ag.predict([2.]), {"y": 2.})
        ag.settle(ag.predict([1.]), {"y": float("nan")}, allow_edits=False)
        self.assertEqual(ag.kernel.regulation.study.pending[0].n, 0)
        self.assertEqual(ag.kernel.origin_credit.summary()["facts"], 0)
        for x in (1., -1., 1.):
            ag.settle(ag.predict([x]), x, allow_edits=False)
        self.assertFalse(ag.graph.nodes or ag.kernel.retention.pending)
        self.assertEqual(ag.kernel.regulation.study.stats["measured"], 1)
        self.assertEqual(ag.kernel.origin_credit.summary()["issued"], 0)

    def test_neither_past_receipts_nor_second_private_trial_authorize_a_review(self):
        ag = prepared()
        tickets = [ag.kernel.defer(ag.predict([1.])) for _ in range(4)]
        for token in tickets[:3]:
            ag.settle(ag.kernel.resume_delayed(token), 1.)
        nd, = ag.graph.nodes.values()
        self.assertEqual(nd.shadow_trials, 0)
        ag.settle(ag.kernel.resume_delayed(tickets[3]), 1.)
        self.assertEqual(nd.shadow_trials, 0)
        self.assertEqual(ag.kernel.retention.summary()["registered"], 1)
        self.assertEqual(ag.kernel.origin_credit.summary()["issued"], 1)

    def test_capacity_clear_loss_uncertain_limit_and_stale_dependencies(self):
        for why in ("skipped_capacity", "clear_loss", "stale", "uncertain_busy"):
            with self.subTest(why=why):
                ag = prepared(limit=0 if why == "skipped_capacity" else 2)
                tr = ag.kernel.regulation.study.pending[0]
                tr.advantages = [-1.] * 3 if why == "clear_loss" else [0.] * 3
                if why == "stale":
                    tr.source["dependency_versions"] = {"obsolete": 1}
                if why == "uncertain_busy":
                    ag.kernel.retention.offer(tr)
                ag.kernel.retention.offer(tr)
                self.assertEqual(ag.kernel.retention.summary()[why], 1)
                self.assertEqual(len(ag.graph.nodes), int(why == "uncertain_busy"))
                self.assertEqual(len(ag.kernel.retention.pending), len(ag.graph.nodes))

    def test_memory_review_never_evicts_another_policys_cases(self):
        ag = agent(slots=2)
        memory = ag.graph.memory
        incumbent = storage(ag, "v")
        case, _ = memory.maybe_write(incumbent, {"x": 2.}, actual_y=0., base_pred=0., step=0)
        case.credit = -1.
        policy, reason = register_review(ag.kernel, private_memory(), source={"port": "y"})
        self.assertEqual(reason, "registered")
        self.assertEqual(len(memory.cases), 2)
        memory.maybe_write(policy, {"x": -7.}, actual_y=-7., base_pred=0., step=1)
        self.assertIs(memory.cases.get(case.case_id), case)

    def test_audit_only_is_inert_for_live_edits_across_restart(self):
        def train(enabled):
            ag = UnifiedSelfGrowingAgent(["x", "z"], ["y"], enable_origin_credit=enabled, seed=2)
            for step in range(90):
                x, z = step % 7 - 3., step % 5 - 2.
                ag.settle(ag.predict([x, z]), x * z)
                if step == 46:
                    ag = roundtrip(ag)
            snapshot = _enc_streaming_agent(ag)
            if enabled:
                snapshot["kernel"].pop("origin_credit")
                report = ag.kernel.origin_credit.summary()
                self.assertGreater(report["issued"], 0)
                self.assertGreater(report["uses"], 0)
                self.assertEqual(report["last"]["recipients"][0]["source"]["kind"], "live")
            return snapshot
        self.assertEqual(train(True), train(False))

    def test_default_and_incompatible_flags(self):
        ag = UnifiedSelfGrowingAgent(["x"], ["y"])
        self.assertIsNone(ag.kernel.retention)
        self.assertIsNone(ag.kernel.origin_credit)
        for option in ("enable_regulation", "enable_paired_study"):
            with self.assertRaises(ValueError):
                UnifiedSelfGrowingAgent(["x"], ["y"], enable_candidate_review=True, **{option: False})

    def test_same_program_still_consumes_a_unique_discovery_id(self):
        ag = prepared()
        study = ag.kernel.regulation.study
        study.pending.clear()
        study.axes["y", "focus_tail"] = Evidence()
        with patch("core.self_growing.v4.edit_fork.fork_edit", return_value=("compose", rule(), .01)):
            ids = []
            for _ in range(2):
                study.begin("y", "focus_tail", {"focus_tail": 0}, {"focus_tail": 1}, None, False)
                ids.append(study._attempt[0].source["fork_id"])
                study.attempted("y", "compose", rule(), .01)
        self.assertFalse(study.pending)
        self.assertNotEqual(ids[0], ids[1])

    def test_delayed_label_applies_only_to_the_frozen_port(self):
        ag = UnifiedSelfGrowingAgent(["x"], ["a", "b"], memory_max_slots=0,
                                    enable_origin_credit=True, enable_candidate_review=True)
        token = ag.kernel.defer(ag.predict([3.]), port="b")
        rep = ag.settle(ag.kernel.resume_delayed(token), {"a": 10., "b": 3.}, allow_edits=False)
        self.assertEqual(set(rep["residuals"]), {"b"})
        self.assertEqual(ag.kernel.origin_credit.summary()["facts"], 1)

    def test_after_registration_port_isolation_still_controls_the_trial(self):
        ag = agent(min_shadow_trials=2)
        fork = agent()
        for obj in (ag, fork):
            parent = install(obj, ExprNode("var", "x"), port="v")
        candidate = install(fork, ExprNode("var", parent.node_id))
        node, reason = register_review(ag.kernel, candidate, source={"port": "y"})
        self.assertEqual(reason, "registered")
        ag.editor.isolate_target_ports = True
        for x in (-5., 5.):
            fr = ag.predict([x, 0.])
            self.assertNotIn(node.node_id, fr.shadow_preds["y"])
            ag.settle(fr, {"y": x}, allow_edits=False)
        self.assertNotIn(node.node_id, ag.graph.nodes)

    def test_uncertain_review_cannot_bypass_validation_on_cost_alone(self):
        ag = agent(min_shadow_trials=2)
        node, reason = register_review(ag.kernel, rule(), source={"port": "y"})
        self.assertEqual(reason, "registered")
        for x in (2., -2.):
            ag.settle(ag.predict([x, 0.]), {"y": 2.}, allow_edits=False,
                      external_ref_errs={"y": 2.}, external_ref_costs={"y": .5})
        self.assertGreater(sum(node.shadow_gains), 0.)
        self.assertFalse(node.is_active)

    def test_memory_can_only_write_once_and_needs_its_key_to_still_exist(self):
        for invalidate in (False, True):
            ag = agent()
            key = install(ag, ExprNode("var", "x"), port="v")
            mem = private_memory()
            for obj in [*mem.policies.values(), *mem.cases.values()]:
                obj.key_names = (key.node_id,)
            pol, reason = register_review(ag.kernel, mem, source={"port": "y"})
            self.assertEqual(reason, "registered")
            for i, x in enumerate((0., 2., 0., 2.)):
                fr = ag.predict([x, 0.])
                if invalidate and i == 3:
                    key.status = "archived"
                ag.settle(fr, {"y": x + 3.}, allow_edits=False)
            self.assertEqual(pol.status, "archived" if invalidate else "provisional")
            self.assertEqual(pol.live_steps, 0)
