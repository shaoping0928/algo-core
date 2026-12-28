"""Long-term attribution must use only immutable, observed V4 predictions."""
from dataclasses import replace
import json
import unittest

import numpy as np

from core.self_growing.operators import ExprNode
from core.self_growing.program import RuleProgram
from core.self_growing.v4.agent import UnifiedSelfGrowingAgent
from core.self_growing.v4.checkpoint import _dec_streaming_agent, _enc_streaming_agent
from core.self_growing.v4.graph import GraphNode, UnifiedGraph
from core.self_growing.v4.kernel import UnifiedKernel, UnifiedKernelConfig
from core.self_growing.v4.memory import EpisodicMemoryBank, WritePolicy
from core.self_growing.v4.origin_credit import OriginCredit


def _rule(kernel, port, *inputs, status="consolidated"):
    expr = ExprNode("var", inputs[0])
    for other in inputs[1:]:
        expr = ExprNode("call", "add", (expr, ExprNode("var", other)))
    program = RuleProgram.compile(expr)
    node = GraphNode(
        kernel.graph.allocate_node_id(), port, program, program.tape, inputs, "compose",
        kernel.charge_cost(0., phase="edit", kind="compose"), expr.format(),
        expr_tree=expr, status=status, created_step=kernel.step_clock,
    )
    assert kernel.graph.register_node(node)
    return node


def _memory(kernel, payload, key="x"):
    bank = kernel.graph.memory
    policy = WritePolicy(
        bank.allocate_policy_id(), "y", (key,), np.ones(1), payload, "always_novel", 0., .01,
        kernel.charge_cost(0., phase="edit", kind="memory"), payload, status="consolidated",
    )
    bank.policies[policy.policy_id] = policy
    bank.maybe_write(policy, {key: 2.}, actual_y=3., base_pred=2., step=0)
    return policy


class TestOriginCredit(unittest.TestCase):
    def check_balance(self, report):
        self.assertAlmostEqual(report["net"], report["allocated"] + report["unassigned"])
        self.assertAlmostEqual(report["allocated"], report["direct"] + report["upstream"] + report["origin"])

    def test_real_edits_and_checkpoint_do_not_change_any_learning_state(self):
        audited, plain = (UnifiedSelfGrowingAgent(("x", "z"), seed=11, enable_origin_credit=flag)
                          for flag in (True, False))
        for i, (x, z) in enumerate(np.random.default_rng(91).normal(size=(120, 2))):
            if i == 62:
                before = audited.kernel.origin_credit.export()
                audited, plain = (_dec_streaming_agent(json.loads(json.dumps(_enc_streaming_agent(a))))
                                  for a in (audited, plain))
                self.assertEqual(before, audited.kernel.origin_credit.export())
            a, b = audited.predict((x, z)), plain.predict((x, z))
            self.assertEqual(a, b)
            self.assertEqual(audited.settle(a, x * z), plain.settle(b, x * z))
        summary = audited.kernel.origin_credit.summary()
        self.check_balance(summary)
        self.assertGreater(summary["uses"], summary["used"])
        self.assertAlmostEqual(summary["unassigned"], 0.)
        state = _enc_streaming_agent(audited)
        state["kernel"].pop("origin_credit")
        self.assertEqual(state, _enc_streaming_agent(plain))

    def test_diamond_identity_signed_uses_and_no_effect_on_live_learning(self):
        g = UnifiedGraph(["x"], ["base", "left", "right", "y"])
        k = UnifiedKernel(g)
        audit = OriginCredit()
        base = _rule(k, "base", "x")
        source = dict(kind="review", fork_id=123, step=0, plan={"budget": 17}, action="compose")
        audit.record_issue(base, source=source)
        source["plan"]["budget"] = 999
        audit.record_issue(base, source=source)
        left = _rule(k, "left", base.node_id)
        right = _rule(k, "right", base.node_id)
        root = _rule(k, "y", left.node_id, right.node_id)
        hidden = _rule(k, "y", "x", status="shadow")
        for node in (left, right, root, hidden):
            audit.record_issue(node, source=dict(kind="live", study_rule="n4", step=0))
        for x, y in ((2., 4.), (1., 4.)):
            frozen = k.freeze({"x": x})
            self.assertEqual(frozen.chosen_nodes["y"], root.node_id)
            before = (k.total_cost_spent, tuple(k.ledger.ordered_refs), repr(g.nodes))
            audit.on_fact(g, frozen, "y", y, k)
            audit.on_fact(g, frozen, "y", y, k)  # replayed bookkeeping
            self.assertEqual(before, (k.total_cost_spent, tuple(k.ledger.ordered_refs), repr(g.nodes)))
            k.settle(frozen, {"y": y})
        report = audit.summary()
        self.check_balance(report)
        self.assertEqual((report["issued"], report["used"], report["uses"]), (5, 4, 8))
        self.assertEqual((report["review_used"], report["review_uses"]), (1, 2))
        self.assertEqual(report["upstream_uses"], 6)
        self.assertLess(report["last"]["net"], 0)
        rows = report["examples"]["upstream"]["recipients"]
        self.assertEqual(len(rows), 4)
        self.assertEqual({r["entity"] for r in rows}, {n.node_id for n in (base, left, right, root)})
        parent, = (r for r in rows if r["entity"] == base.node_id)
        self.assertEqual(parent["source"]["plan"]["budget"], 17)
        self.assertGreater(parent["origin"], 0.)
        self.assertGreater(parent["upstream"], 0.)
        self.assertAlmostEqual(report["allocated"], report["net"])
        self.assertAlmostEqual(report["origin"], report["net"] * k.config.royalty_share)

    def test_memory_replacement_residual_and_veto(self):
        for kind in ("actual", "residual", "veto"):
            with self.subTest(kind=kind):
                g = UnifiedGraph(["x"], ["y"])
                k = UnifiedKernel(g)
                audit = OriginCredit()
                rule = _rule(k, "y", "x")
                policy = _memory(k, "residual" if kind == "residual" else "actual")
                for obj in (rule, policy):
                    audit.record_issue(obj, source=dict(kind="live"))
                fr = k.freeze({"x": 2.})
                if kind == "veto":
                    # The selected read was vetoed after incurring its F2 cost.
                    fr = replace(fr, chosen_memory_hits={"y": None}, formal_preds=fr.rule_preds)
                audit.on_fact(g, fr, "y", 3., k)
                report = audit.summary()
                self.check_balance(report)
                amounts = {r["entity"]: r["direct"] + r["origin"] for r in report["last"]["recipients"]}
                net = fr.formal_preds["y"] - k.config.cost_weight * fr.chosen_costs["y"]
                read_cost = k.config.cost_weight * g.memory.read_cost
                self.assertAlmostEqual(net, report["net"])
                if kind == "actual":
                    self.assertEqual(set(amounts), {policy.policy_id})
                    self.assertAlmostEqual(amounts[policy.policy_id], net)
                elif kind == "residual":
                    self.assertAlmostEqual(amounts[policy.policy_id], 1. - read_cost)
                    self.assertAlmostEqual(amounts[rule.node_id], net - 1. + read_cost)
                else:
                    self.assertEqual(set(amounts), {rule.node_id})
                    self.assertAlmostEqual(report["unassigned"], -read_cost)

    def test_one_rule_both_forecasts_and_supplies_a_memory_key(self):
        g = UnifiedGraph(["x"], ["y"])
        k = UnifiedKernel(g)
        audit = OriginCredit()
        rule = _rule(k, "y", "x")
        policy = _memory(k, "residual", key=rule.node_id)
        audit.record_issue(rule, source=dict(kind="review", fork_id=4))
        audit.record_issue(policy, source=dict(kind="live"))
        audit.on_fact(g, k.freeze({"x": 2.}), "y", 3., k)
        report = audit.summary()
        self.check_balance(report)
        self.assertAlmostEqual(report["allocated"], report["net"])
        self.assertEqual(report["review_direct_uses"], 1)
        self.assertEqual(report["review_upstream_uses"], 1)
        self.assertEqual(report["review_uses"], 1)
        self.assertEqual(len(report["last"]["recipients"]), 2)
        self.assertAlmostEqual(report["origin"], report["net"] * k.config.royalty_share)

    def test_delayed_replacement_does_not_pay_new_version_and_prunes_after_receipt(self):
        g = UnifiedGraph(["x"], ["y"], memory=EpisodicMemoryBank(max_slots=0))
        k = UnifiedKernel(g)
        audit = OriginCredit()
        original = _rule(k, "y", "x")
        audit.record_issue(original, source=dict(kind="live"))
        ticket = k.defer(k.freeze({"x": 3.}))
        k.settle(k.freeze({"x": 1.}), {"y": 1.})
        new = replace(original, created_step=k.step_clock,
                      origin_ref=k.charge_cost(0., phase="edit", kind="replace"))
        g.nodes[new.node_id] = new
        audit.record_issue(new, source=dict(kind="review", fork_id=4))
        audit.prune(g, deferred=k._deferred.values())
        self.assertEqual(audit.summary()["retained"], 2)
        delayed = k.resume_delayed(ticket)
        audit.on_fact(g, delayed, "y", 3., k)
        report = audit.summary()
        self.check_balance(report)
        self.assertGreater(report["unassigned"], 0.)
        self.assertEqual(report["uses"], 0)
        audit.prune(g)
        self.assertEqual(audit.summary()["retained"], 1)
        k.settle(delayed, {"y": 3.})
        audit.on_fact(g, k.freeze({"x": 5.}), "y", 5., k)
        self.assertEqual(audit.summary()["review_uses"], 1)

    def test_archived_dependency_kept_while_reachable_but_never_rebound(self):
        g = UnifiedGraph(["x"], ["part", "y"])
        k = UnifiedKernel(g)
        audit = OriginCredit()
        parent = _rule(k, "part", "x")
        root = _rule(k, "y", parent.node_id)
        for node in (parent, root):
            audit.record_issue(node, source=dict(kind="live"))
        parent.status = "archived"
        root.status = "dormant"
        audit.prune(g)
        self.assertEqual(audit.summary()["retained"], 2)
        new = replace(parent, status="consolidated", origin_ref=k.charge_cost(0., phase="edit", kind="new"))
        g.nodes[parent.node_id] = new
        audit.record_issue(new, source=dict(kind="review"))
        root.status = "consolidated"
        audit.on_fact(g, k.freeze({"x": 1.}), "y", 1., k)
        self.assertEqual(audit.summary()["review_uses"], 0)
        self.assertEqual(audit.summary()["upstream_uses"], 0)
        root.status = new.status = "archived"
        audit.prune(g)
        self.assertEqual(audit.summary()["retained"], 0)

    def test_multitarget_roundtrip_real_losses_and_bounded_window(self):
        g = UnifiedGraph(["x"], ["p", "q"])
        k = UnifiedKernel(g, UnifiedKernelConfig(probability_ports=("p",)))
        audit = OriginCredit()
        for port in g.target_names:
            audit.record_issue(_rule(k, port, "x"), source=dict(kind="live", step=0))
        fr = k.freeze({"x": .25})
        audit.on_fact(g, fr, "p", float("nan"), k)
        audit.on_fact(g, fr, "bad_port", 1., k)
        self.assertEqual(audit.summary()["facts"], 0)
        audit.on_fact(g, fr, "p", 1., k)
        self.assertAlmostEqual(audit.summary()["net"], 1. - .75 ** 2 - k.config.cost_weight * fr.chosen_costs["p"])
        resumed = OriginCredit()
        resumed.restore(json.loads(json.dumps(audit.export(), allow_nan=False)))
        resumed.on_fact(g, fr, "p", 1., k)
        self.assertEqual(audit.export(), resumed.export())
        resumed.on_fact(g, fr, "q", 1., k)
        self.assertEqual(resumed.summary()["facts"], 2)
        k.settle(fr, {"p": 1., "q": 1.})
        for i in range(70):
            fr = k.freeze({"x": float(i % 2)})
            resumed.on_fact(g, fr, "p", float(i % 2), k)
            k.settle(fr, {"p": float(i % 2)})
        self.assertEqual(resumed.summary()["recent_facts"], 64)
        self.assertEqual(resumed.summary()["facts"], 72)
        self.check_balance(resumed.summary())
