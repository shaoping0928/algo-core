"""Only subsequent observations of actual programs can validate a research attempt."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from core.self_growing.operators import ExprNode
from core.self_growing.v4.agent import UnifiedSelfGrowingAgent
from core.self_growing.v4.checkpoint import _dec_streaming_agent, _enc_streaming_agent
from core.self_growing.v4.edit_fork import _fork
from core.self_growing.v4.kernel import UnifiedKernelConfig
from core.self_growing.v4.rule_experience import PathStats, resolve_runs
from tests.test_self_growing_v4_origin_credit import _memory
from tests.test_self_growing_v4_passive import install


def var(name):
    return ExprNode("var", name)


def switch(g, a, b):
    return ExprNode("call", "select", (var(g), var(a), var(b)))


def agent(ports=("y",), capacity=32, memory=0, **cfg):
    return UnifiedSelfGrowingAgent(["g", "x", "z"], ports, max_history=capacity,
                                    memory_max_slots=memory,
                                    kernel_config=UnifiedKernelConfig(enable_rule_experience=True, **cfg))


def restore(a):
    return _dec_streaming_agent(json.loads(json.dumps(_enc_streaming_agent(a), allow_nan=False)))


class TestRuleExperience(unittest.TestCase):
    def test_true_dependencies_and_same_fact_losses(self):
        a = agent()
        left = install(a, var("x"))
        right = install(a, var("z"))
        root = install(a, switch("g", left.node_id, right.node_id))
        for g in (0., 1.):
            f = a.predict([g, 2., 5.])
            first, other = (left, right) if g else (right, left)
            # Isolate readout attribution from the incumbent's ranking.
            selected = replace(f, chosen_nodes={"y": root.node_id},
                               formal_preds={"y": f.active_preds["y"][root.node_id]})
            rows = {r.run.node: r for r in resolve_runs(selected, {"y": 4.}, a.kernel._selection_loss)}
            self.assertEqual(rows[root.node_id].run.path, (int(1 - g),))
            self.assertEqual(rows[root.node_id].run.deps, ("g", first.node_id))
            self.assertEqual(rows[first.node_id].consumers, (root.node_id,))
            self.assertEqual(rows[other.node_id].consumers, ())
            self.assertEqual(rows[first.node_id].role, "upstream")
            self.assertEqual(rows[other.node_id].role, "alternative")
            self.assertEqual(rows[root.node_id].residual, 2. if g else -1.)
            a.settle(f, 4., allow_edits=False)
        paths = [r for r in a.graph.experience.rule_window("y") if r.node == root.node_id]
        self.assertEqual({p.path: (p.n, p.mean_loss) for p in paths}, {(0,): (1, 2.), (1,): (1, 1.)})

    def test_memory_replacement_and_correction_have_distinct_roles(self):
        for payload, role in (("actual", "alternative"), ("residual", "assisted")):
            with self.subTest(payload=payload):
                a = agent(memory=8)
                install(a, var("x"))
                _memory(a.kernel, payload)
                f = a.predict([1., 2., 0.])
                a.settle(f, 3., allow_edits=False)
                row, = a.graph.history[-1].rules
                self.assertEqual((row.role, row.loss, row.formal_loss), (role, 1., 0.))

    def test_bounded_port_clock_and_disjoint_cover(self):
        a = agent(("y", "p"), capacity=7, probability_ports=("p",))
        install(a, switch("g", "x", "z"))
        install(a, var("g"), port="p")
        raw = {"p": [], "y": []}
        for i in range(33):
            port = "p" if i % 3 else "y"
            target = (0. if i % 2 else 1.) if port == "p" else (5. if i % 2 else 3.)
            a.settle(a.predict([.25 if i % 2 else .75, 3., 5.]), {port: target}, allow_edits=False)
            frame = a.graph.history[-1]
            row, = frame.rules
            self.assertEqual(row.run.port, port)
            if port == "p":
                self.assertEqual(row.loss, row.residual ** 2)
            raw[port].append(PathStats.of(row))
            for count in range(10):
                expect = PathStats.combine(raw[port][-min(7, count):]) if count else ()
                actual = a.graph.experience.rule_window(port, count)
                grouped = {r.key: r for r in actual}
                self.assertEqual(set(grouped), {r.key for r in expect})
                for r in expect:
                    self.assertAlmostEqual(grouped[r.key].baseline_sum, r.baseline_sum)
                    self.assertEqual(replace(grouped[r.key], baseline_sum=r.baseline_sum), r)
        restored = restore(a)
        self.assertEqual(restored.graph.history, a.graph.history)
        self.assertEqual(restored.graph.experience.export(), a.graph.experience.export())

    def test_unknown_labels_private_edits_preview_and_frozen_evaluation(self):
        a = agent()
        install(a, var("x"), status="shadow")
        self.assertIsNone(_fork(a.editor, "y").kernel.research)
        self.assertEqual(a.preview([0., 2., 3.]).rule_runs, ())
        a.advance(a.predict([0., 2., 3.]), 3.)
        a.settle(a.predict([0., 2., 3.]), float("nan"))
        self.assertEqual(a.graph.experience.rule_window("y"), ())
        self.assertFalse(a.kernel.research.recent)
        self.assertFalse(a.kernel.research.pending)

    def test_old_receipt_cannot_be_spent_on_replacement(self):
        for replace_node in (False, True):
            a = agent()
            n = install(a, switch("g", "x", "z"))
            key = a.kernel.defer(a.predict([1., 4., 2.]))
            a = restore(a)
            a.settle(a.predict([0., 4., 2.]), 2., allow_edits=False)
            if replace_node:
                a.graph.nodes[n.node_id].canonical_key += "/new"
            delayed = a.kernel.resume_delayed(key)
            a.settle(delayed, 3., allow_edits=False)
            if replace_node:
                row, = a.graph.history[-1].rules
                self.assertTrue(row.historical_only)
                self.assertEqual(row.run.version[1], n.canonical_key)
                self.assertNotIn(n.node_id, delayed.active_preds["y"])
                self.assertEqual(sum(r.historical_only for r in a.graph.experience.rule_window("y")), 1)
            else:
                row, = a.graph.history[-1].rules
                self.assertFalse(row.historical_only)
                self.assertEqual((row.run.step, row.run.path, row.residual), (0, (0,), -1.))
                self.assertEqual(a.graph.history[-1].step, 1)
            with self.assertRaises(RuntimeError):
                a.kernel.resume_delayed(key)

    def test_pending_observations_survive_resume_and_promotion_is_not_relabelled(self):
        a = agent(min_shadow_trials=2)
        m = a.kernel.research
        tickets = m.prepare(a.graph, "y", ["idle", "branch", "compose", "cultivate_memory"], 0)
        self.assertEqual(set(tickets), {"branch", "compose"})
        n = install(a, switch("g", "x", "z"), status="shadow")
        m.bind(tickets["branch"], n, .2)
        a.settle(a.predict([1., 3., 10.]), 3., allow_edits=False)
        self.assertEqual(m.pending[n.node_id]["n"], 1)
        self.assertEqual(m.summary()["observed"], 0)
        a = restore(a)
        self.assertEqual(a.kernel.research.export(), m.export())
        a.settle(a.predict([0., 3., 10.]), 10., allow_edits=False)
        a.settle(a.predict([0., 3., 10.]), 11., allow_edits=False)
        receipt, = a.kernel.research.recent
        self.assertEqual((receipt["outcome"], receipt["actual"], receipt["n"]), ("observed", 1., 2))
        self.assertEqual(receipt["prediction"], 0.)
        self.assertEqual(a.kernel.research.summary()["pending"], 0)
        self.assertEqual(restore(a).kernel.research.export(), a.kernel.research.export())
        self.assertEqual({(r.path, r.shadow) for r in a.graph.experience.rule_window("y")},
                         {((0,), True), ((1,), True), ((1,), False)})

    def test_removed_candidate_is_censored_empty_search_is_observed(self):
        a = agent()
        m = a.kernel.research
        t = m.prepare(a.graph, "y", ["compose"], 0)["compose"]
        n = install(a, var("x"), status="shadow")
        m.bind(t, n, .01)
        n.created_step += 1
        a.settle(a.predict([1., 2., 3.]), 2., allow_edits=False)
        self.assertEqual((m.censored, len(m.recent)), (1, 0))
        m.bind(m.prepare(a.graph, "y", ["branch"], 1)["branch"], None, .05)
        self.assertEqual(m.summary()["empty"], 1)
        self.assertEqual(m.recent[0]["cost"], .05)
        self.assertEqual(m.forecast.summary()["overall"]["n"], 1)

    def test_old_shadow_outcome_is_retained_but_cannot_train_a_reissued_rule(self):
        a = agent(min_shadow_trials=2)
        m = a.kernel.research
        t = m.prepare(a.graph, "y", ["compose"], 0)["compose"]
        n = install(a, var("x"), status="shadow")
        m.bind(t, n, .01)
        key = a.kernel.defer(a.predict([1., 3., 2.]))
        n.canonical_key += "/changed"
        m.bind(t, n, .02)
        a.settle(a.kernel.resume_delayed(key), 3., allow_edits=False)
        old, = a.graph.history[-1].rules
        self.assertTrue(old.historical_only)
        self.assertEqual(old.run.prediction, 3.)
        self.assertEqual(m.pending[n.node_id]["n"], 0)
        self.assertEqual(n.shadow_trials, 0)
        self.assertEqual((m.censored, len(m.recent)), (1, 0))

    def test_context_reads_current_path_not_inactive_arm_or_later_fact(self):
        a = agent(capacity=7)
        install(a, switch("g", "x", "z"))
        m = a.kernel.research
        for g, target in ((1., 2.), (1., 2.), (0., 5.)):
            a.settle(a.predict([g, 2., 5.]), target, allow_edits=False)
        before = m.prepare(a.graph, "y", ["branch"], 3, ())["branch"]
        self.assertEqual(before["context"], [1., 1 / 7, 1 / 3, 1., 0.])
        a.settle(a.predict([1., 2., 5.]), 2., allow_edits=False)
        after = m.prepare(a.graph, "y", ["branch"], 4, ())["branch"]
        self.assertEqual(after["context"], [1., 3 / 7, 3 / 4, 1., 0.])
        self.assertEqual(before["context"][1], 1 / 7)

    def test_live_search_uses_only_pre_edit_history_and_does_not_steer(self):
        seen, plain = (UnifiedSelfGrowingAgent(["x", "z"], seed=11, memory_max_slots=0,
                          kernel_config=UnifiedKernelConfig(enable_rule_experience=enabled))
                       for enabled in (True, False))
        for i, (x, z) in enumerate(np.random.default_rng(91).normal(size=(100, 2))):
            if i == 42:
                plain, seen = restore(plain), restore(seen)
            a, b = seen.predict([x, z]), plain.predict([x, z])
            self.assertEqual(replace(a, rule_runs=()), b)
            self.assertEqual(seen.settle(a, x * z), plain.settle(b, x * z))
        report = seen.kernel.research.summary()
        self.assertGreater(report["observed"], 0)
        self.assertGreater(report["empty"], 0)
        self.assertEqual(report["forecast"]["overall"]["n"], report["observed"] + report["empty"])
        self.assertFalse(plain.graph.experience.rule_window("y"))
        self.assertFalse(any(frame.rules for frame in plain.graph.history))
        self.assertNotIn("research", plain.summary())

    def test_ticket_frozen_before_action_and_no_credit_for_unchosen_options(self):
        a = agent()
        for i in range(a.editor.min_history):
            a.settle(a.predict([0., i, -i]), float(i), allow_edits=False)
        m = a.kernel.research
        events = []
        issue = m.forecast.issue
        def record(*args):
            events.append(args[1])
            return issue(*args)
        def choose(*args, **kwargs):
            events.append("choice")
            return "branch"
        with patch.object(m.forecast, "issue", side_effect=record), \
                patch.object(a.editor, "_feasible_edits", return_value=("branch", "compose")), \
                patch.object(a.scheduler, "choose_action", side_effect=choose), \
                patch.object(a.editor, "_edit_branch", return_value=None):
            a.editor.maybe_edit_port("y", force_think=True)
        self.assertEqual(events, ["branch", "compose", "choice"])
        self.assertEqual([r["kind"] for r in m.recent], ["branch"])
