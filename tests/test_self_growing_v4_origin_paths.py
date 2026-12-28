"""Audit only the issued versions that participated in a formal computation."""
from dataclasses import replace
import json
import unittest

from core.self_growing.v4.contribution import Contribution
from core.self_growing.v4.origin_credit import OriginCredit, _version
from tests.test_self_growing_v4_origin_credit import _memory
from tests.test_self_growing_v4_passive import install
from tests.test_self_growing_v4_rule_experience import agent, switch, var


def contribution(node, share, *, role="direct", ref=2., loss=0., step=0, port="y"):
    return Contribution(node=node.node_id, version=tuple(_version(node)), step=step,
                        port=port, role=role, share=share, gain=share * (ref - loss),
                        reference_loss=ref, loss=loss)


def branching_agent(memory=0):
    a = agent(("left", "right", "y"), memory=memory)
    left = install(a, var("x"), port="left")
    right = install(a, var("z"), port="right")
    root = install(a, switch("g", left.node_id, right.node_id))
    audit = OriginCredit()
    for node in (left, right, root):
        audit.record_issue(node, source={"kind": "review"})
    return a, audit, left, right, root


class TestOriginPaths(unittest.TestCase):
    def assert_balanced(self, audit):
        report = audit.summary()
        self.assertAlmostEqual(report["net"], report["allocated"] + report["unassigned"])
        self.assertAlmostEqual(report["allocated"], report["origin"] + report["direct"] + report["upstream"])
        return report

    def test_versioned_shares_are_not_redistributed_or_double_counted(self):
        a, audit, left, right, root = branching_agent()
        fr = a.predict([1., 2., 7.])
        paid = contribution(left, .3, role="upstream")
        rows = (contribution(root, .7), paid, paid, contribution(right, .3, role="upstream"),
                contribution(root, 1., port="right"), contribution(root, 1., step=9))
        audit.on_fact(a.graph, fr, "y", 2., a.kernel, contributions=rows)
        summary = self.assert_balanced(audit)
        self.assertEqual(summary["net"], 2.)
        self.assertEqual(summary["review_uses"], 2)
        self.assertEqual((summary["review_direct_uses"], summary["review_upstream_uses"]), (1, 1))
        amounts = {r["entity"]: r["direct"] + r["upstream"] + r["origin"]
                   for r in summary["last"]["recipients"]}
        self.assertEqual(set(amounts), {root.node_id, left.node_id})
        self.assertAlmostEqual(amounts[left.node_id], .6)
        self.assertAlmostEqual(amounts[root.node_id], 1.4)
        resumed = OriginCredit()
        resumed.restore(json.loads(json.dumps(audit.export(), allow_nan=False)))
        resumed.on_fact(a.graph, fr, "y", 2., a.kernel, contributions=rows)
        self.assertEqual(audit.export(), resumed.export())

    def test_negative_marginal_gain_survives_positive_gain_against_mean(self):
        a, audit, left, _, root = branching_agent()
        fr = a.predict([1., 2., 7.])
        # Prediction 2 is better than baseline 0 against y=3, but the
        # competing forecast already has zero error.
        rows = (contribution(root, .6, ref=0., loss=1.),
                contribution(left, .4, role="upstream", ref=0., loss=1.))
        audit.on_fact(a.graph, fr, "y", 3., a.kernel, contributions=rows)
        summary = self.assert_balanced(audit)
        self.assertEqual(summary["net"], -1.)
        self.assertAlmostEqual(summary["origin"], -a.kernel.config.royalty_share)
        self.assertLess(summary["upstream"], 0.)

    def test_no_evidence_is_not_a_baseline_win(self):
        a, audit, *_ = branching_agent()
        audit.on_fact(a.graph, a.predict([1., 2., 7.]), "y", 2., a.kernel, contributions=())
        summary = self.assert_balanced(audit)
        self.assertEqual((summary["net"], summary["uses"], summary["facts"]), (0., 0, 1))

    def test_receipt_of_replaced_root_only_records_unassigned(self):
        a, audit, left, _, root = branching_agent()
        old = a.predict([1., 2., 7.])
        ticket = a.kernel.defer(old, port="y")
        rows = (contribution(root, .6), contribution(left, .4, role="upstream"))
        replacement = replace(root, origin_ref=a.kernel.charge_cost(0., phase="edit", kind="replace"))
        a.graph.nodes[root.node_id] = replacement
        audit.record_issue(replacement, source={"kind": "live"})
        delayed = a.kernel.resume_delayed(ticket)
        audit.on_fact(a.graph, delayed, "y", 2., a.kernel, contributions=rows)
        summary = self.assert_balanced(audit)
        self.assertEqual((summary["net"], summary["uses"], summary["unassigned"]), (2., 0, 2.))

    def test_replaced_parent_cannot_inherit_the_old_source_credit(self):
        a, audit, left, _, root = branching_agent()
        replacement = replace(left, origin_ref=a.kernel.charge_cost(0., phase="edit", kind="replace"))
        a.graph.nodes[left.node_id] = replacement
        audit.record_issue(replacement, source={"kind": "live"})
        fr = a.predict([1., 2., 7.])
        rows = (contribution(root, .6), contribution(replacement, .4, role="upstream"))
        audit.on_fact(a.graph, fr, "y", 2., a.kernel, contributions=rows)
        summary = self.assert_balanced(audit)
        self.assertEqual(summary["upstream_uses"], 0)
        self.assertAlmostEqual(summary["unassigned"], .8)
        self.assertAlmostEqual(summary["allocated"], 1.2)

    def test_memory_owns_only_the_correction_or_the_absolute_result(self):
        for kind in ("actual", "residual"):
            with self.subTest(kind=kind):
                a, audit, left, right, root = branching_agent(memory=8)
                policy = _memory(a.kernel, kind, key=root.node_id)
                audit.record_issue(policy, source={"kind": "live"})
                fr = a.predict([1., 2., 7.])
                rows = (contribution(root, .6, ref=1.5, loss=1.),
                        contribution(left, .4, role="upstream", ref=1.5, loss=1.))
                audit.on_fact(a.graph, fr, "y", 3., a.kernel, contributions=rows)
                summary = self.assert_balanced(audit)
                recipients = summary["last"]["recipients"]
                self.assertEqual({r["entity"] for r in recipients}, {policy.policy_id, left.node_id, root.node_id})
                self.assertEqual(len(recipients), 3)
                self.assertAlmostEqual(summary["unassigned"], 0.)
                self.assertEqual(summary["review_direct_uses"], int(kind == "residual"))
                if kind == "actual":
                    self.assertAlmostEqual(summary["net"], 3. - a.kernel.config.cost_weight * fr.chosen_costs["y"])
                else:
                    self.assertAlmostEqual(summary["net"], .5 + 1. - a.kernel.config.cost_weight * a.graph.memory.read_cost)
