from unittest import TestCase

from core.self_growing import GrowthConfig, RetentionPolicy, SelfGrowingRuntime
from core.self_growing.ledger import ProvenanceLedger
from probes.self_growing.retention_experience import (
    N, TEST, PARENTS, audit, budget_check, current, observations, opportunity, outcome, runtime_trial,
)


class RetentionExperienceTests(TestCase):
    def test_recommended_runtime_and_opt_out(self):
        for mode in ("off", "active", "shadow"):
            rt = SelfGrowingRuntime(["x"], growth_config=GrowthConfig.recommended(retention_mode=mode))
            self.assertEqual(rt.retention.mode if rt.retention else "off", mode)
        self.assertEqual(GrowthConfig.recommended().retention_mode, "active")

    def test_reuse_is_signed_and_deduplicated_within_one_formal_use(self):
        ledger = ProvenanceLedger()
        src = ledger.record(0, "study", "study", is_growth_origin=True).ref
        children = [ledger.record(1, "lift", "lift", parents=(src,), is_growth_origin=True).ref
                    for _ in range(2)]
        consumer = ledger.record(2, "study", "study", is_growth_origin=True).ref
        for gain in (1., -3.):
            ledger.record_use(consumer, children, gain)
        parent = ledger.growth_stats[src]
        self.assertEqual((parent.reuse_uses, parent.reuse_gain, parent.royalty_earned), (2, -2., 0.))
        self.assertEqual(ledger.growth_stats[consumer].reuse_uses, 0)

    def test_private_revision_is_separate_and_does_not_train_before_settlement(self):
        rt, rows = runtime_trial(RetentionPolicy(mode="active"), frames=17)
        pair = rt.retention.pending
        decision = rows[-1]["anchor_decision"]
        self.assertEqual(decision["target"], rows[-1]["processor"]["anchor"])
        self.assertTrue(decision["paired"])
        self.assertEqual(rt.retention.anchor_gate.count, 0)
        self.assertEqual(len(rt.bound_exprs), 2)
        self.assertEqual(len(pair.other.bound_exprs), 3)
        self.assertEqual(pair.other.bound_exprs["E0003"].status, "shadow")
        self.assertIsNone(pair.other.retention.pending)
        self.assertIsNone(rt.retention.fork().pending)
        # Outside intervention breaks the common future and cancels both labels.
        rt.propose_program(rt.bound_exprs["E0001"].expr)
        self.assertIsNone(rt.retention.pending)
        self.assertEqual((rt.retention.anchor_gate.count, rt.retention.gate.count), (0, 0))

    def test_revision_learning_changes_the_actual_anchor_after_relocation(self):
        policy = RetentionPolicy(window=2)
        for i in range(6):
            rt, rows = runtime_trial(policy, swap=bool(i % 2))
            first = rows[16]["anchor_decision"]
            self.assertFalse(first["executed"])
            self.assertFalse(any("anchor_feedback" in r for r in rows[:-1]))
            label = rows[-1]["anchor_feedback"]
            self.assertAlmostEqual(label["gain"], label["reference_error"] - label["alternative_error"]
                                   + label["reference_cost"] - label["alternative_cost"])
            policy = rt.retention.fork()
        self.assertEqual(policy.gate.count, 0)
        self.assertEqual([e["action"] for e in policy.anchor_gate.events], ["proposed", "promoted"])
        for swap in (True, False):
            live, rows = runtime_trial(policy.fork(mode="active"), swap=swap, relocate=True, scale=1.25)
            vote = rows[16]["anchor_decision"]
            self.assertEqual(vote["executed"], not swap)
            self.assertLess(abs(vote["expected"]), 2.)
            revision = rows[16]["processor"]
            self.assertEqual(revision["anchor"], vote["target"])
            child = live.bound_exprs[revision["installed"]]
            self.assertEqual(child.expr.tape.word(0)[2], 2)
            self.assertEqual((child.shadow_trials, child.live_uses), (2, 10))
            source = live.bound_exprs[vote["target"]].origin_ref
            self.assertEqual(live.kernel.ledger.records[child.origin_ref].parents, (source,))
            label = rows[-1]["anchor_feedback"]
            name = "reference" if swap else "alternative"
            growth = label[name + "_growth"]
            self.assertEqual((growth["children"], growth["child_promotions"], growth["child_uses"]),
                             (1, 1, 10))
            self.assertEqual(live.retention.anchor_gate.count, 7)
            self.assertEqual(live.kernel.ledger.growth_stats[source].child_gain, growth["child_gain"])
            self.assertEqual(policy.anchor_gate.count, 6)
        frozen, rows = runtime_trial(policy.fork(mode="frozen"))
        self.assertTrue(rows[16]["anchor_decision"]["executed"])
        self.assertIsNone(frozen.retention.pending)
        self.assertEqual(frozen.retention.shadow_cost, 0.)

    def test_choice_has_no_future_label_and_both_parents_are_accurate(self):
        rows = list(observations(500, N))
        a, b = [current(parent, rows) for parent in PARENTS]
        self.assertEqual(a[:3], b[:3])
        self.assertEqual(a[0], N)
        self.assertNotEqual(a[3:], b[3:])
        pair, readings = opportunity(500, False)
        left, right = outcome(pair, 500, 5)
        self.assertGreater(left, right)
        left, right = outcome(pair, 500, 6)
        self.assertLess(left, right)
        self.assertEqual(opportunity(500, True)[1], tuple(-v for v in readings))

    def test_budget_changes_the_measured_advantage(self):
        zero, one, two = budget_check()
        self.assertEqual(zero[0], zero[1])
        self.assertGreater(one[0], one[1])
        self.assertEqual(two, (TEST, TEST))

    def test_learn_revoke_and_relearn(self):
        runs, events = audit()
        for _, scores, _ in runs:
            self.assertEqual(scores["summary"], [16, 16])
        self.assertEqual(runs[0][1]["trace"], [32, 0])
        self.assertIsNone(runs[1][2])
        self.assertEqual(runs[2][1]["trace"], [0, 32])
        self.assertEqual([e["action"] for e in events if e["action"] in ("promoted", "retired")],
                         ["promoted", "retired", "promoted"])
