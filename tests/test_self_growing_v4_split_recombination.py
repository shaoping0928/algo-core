"""Independent conditional expressions may use spare trials, never extra evidence."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from core.self_growing.operators import ExprNode
from core.self_growing.v4 import PassiveConfig, UnifiedKernelConfig, UnifiedSelfGrowingAgent
from core.self_growing.v4.checkpoint import _dec_streaming_agent, _enc_streaming_agent
from core.self_growing.v4.edit_fork import fork_edit
from core.self_growing.v4 import edits
from core.self_growing.v4.edits import _eval_expr_batch, _improves_split, _SplitWork
from tests.test_self_growing_v4_passive import install


def sample(rng, i):
    x, u, v = rng.uniform(0, 4, 3)
    gate = float(i % 2)
    y = x + u * v + 12 if gate else u - 12
    return [x, u, v, gate], y


def stream(enabled=True, passive=False):
    agent = UnifiedSelfGrowingAgent(
        ["x", "u", "v", "gate"], ["y"], seed=4, passive_config=PassiveConfig() if passive else None,
        kernel_config=UnifiedKernelConfig(enable_residual_split=True, enable_split_recombination=enabled))
    parent = install(agent, ExprNode("var", "x"))
    agent.editor.gate_only_inputs_by_port["y"] = ("gate",)
    rng = np.random.default_rng(21)
    for i in range(96):
        row, y = sample(rng, i)
        values = dict(zip(agent.graph.input_names, row))
        values[parent.node_id] = row[0]
        agent.graph.record_history(i, values, {"y": y}, {"y": y - row[0]})
    agent.kernel.step_clock = 96
    return agent


def branch(agent):
    hint, _ = agent.editor._split_evidence("y")
    node = agent.editor._edit_branch("y", split_hint=hint)
    record, = [r for r in agent.kernel.ledger.records.values() if r.kind == "branch"]
    return node, record.details


class TestRecombination(unittest.TestCase):
    def test_numerical_tie_does_not_buy_new_dependencies(self):
        self.assertFalse(_improves_split(23.783807 - 2.74e-13, 23.783807))
        self.assertFalse(_improves_split(0., 2e-15))
        self.assertTrue(_improves_split(0., .1))
        self.assertTrue(_improves_split(1., np.inf))

    def test_rejected_solves_consume_the_limited_budget(self):
        editor = stream().editor
        a = np.tile([0., 1., 0., 1.], 4)
        b = np.tile([0., 0., 1., 1.], 4)
        mat = {"a": a, "b": b, "c": 1. - b}
        with patch.object(edits, "_fit_linear_2d", return_value=None) as rejected, \
                patch.object(edits, "_fit_affine_1d", wraps=edits._fit_affine_1d) as affine:
            _, _, trials = editor._fit_branch_leaf(mat, a, list(mat), trial_limit=13)
            self.assertGreater(rejected.call_count, 0)
            self.assertEqual(1 + rejected.call_count + affine.call_count, trials)
            self.assertEqual(trials, 13)

    def test_default_checkpoint_roundtrips_without_adding_a_config_key(self):
        agent = stream(False)
        data = _enc_streaming_agent(agent)
        self.assertNotIn("enable_split_recombination", data["kernel"]["config"])
        self.assertFalse(_dec_streaming_agent(data).kernel.config.enable_split_recombination)

    def test_reuse_changes_one_side_only_and_needs_real_future_validation(self):
        old, before = branch(stream(False))
        agent = stream()
        new, after = branch(agent)
        self.assertTrue(after["recombination_cached"])
        self.assertEqual(after["recombination_sides"], ["direct", "correction"])
        self.assertTrue(after["recombination_selected"])
        self.assertNotIn("residual_selected", after)
        self.assertLessEqual(after["recombination_trials"], after["recombination_saved"])
        self.assertEqual(before["trials"], after["trials"] + after["recombination_saved"]
                         - after["recombination_trials"])
        self.assertEqual(old.expr_tree.args[1], new.expr_tree.args[1])
        self.assertEqual(set(new.expr_tree.args[2].referenced_vars()), {"u", "v", "n0"})
        self.assertEqual(len(agent.graph.shadow_nodes()), 1)
        self.assertEqual(new.shadow_trials, 0)
        rng = np.random.default_rng(7)
        for i in range(18):
            x, y = sample(rng, i)
            fr = agent.predict(x)
            if i < agent.kernel.config.min_shadow_trials:
                self.assertNotEqual(fr.chosen_nodes["y"], new.node_id)
                self.assertAlmostEqual(fr.shadow_preds["y"][new.node_id], y)
            else:
                self.assertEqual(fr.chosen_nodes["y"], new.node_id)
                self.assertAlmostEqual(fr.formal_preds["y"], y)
            result = agent.settle(fr, y, allow_edits=False)
            if i + 1 == agent.kernel.config.min_shadow_trials:
                self.assertIn(new.node_id, result["promoted"])

    def test_passive_work_cannot_replace_or_enable_split_work(self):
        for enabled in (False, True):
            agent = stream(enabled, passive=True)
            with patch.object(agent.editor, "_response_branch", return_value=(None, np.inf, 7)):
                _, audit = branch(agent)
            self.assertEqual(audit["response_trials"], 7)
            self.assertEqual(audit.get("recombination_selected", False), enabled)

    def test_no_holdout_lookahead_or_fallback(self):
        agent = stream()
        for row in agent.graph.history[72:]:
            row.targets["y"] = 1e4
        with patch.object(agent.editor, "_register_stateless_candidate",
                          wraps=agent.editor._register_stateless_candidate) as register:
            node, audit = branch(agent)
            register.assert_called_once()
        self.assertIsNone(node)
        self.assertTrue(audit["recombination_selected"])
        self.assertEqual(register.call_args.args[2], branch(stream())[0].expr_tree)
        self.assertFalse(agent.graph.shadow_nodes())

    def test_forbidden_inputs_and_missing_hint(self):
        agent = stream()
        agent.editor.forbidden_inputs_by_port["y"] = ("v",)
        node, _ = branch(agent)
        self.assertIsNotNone(node)
        self.assertNotIn("v", node.deps)
        for side in node.expr_tree.args[1:]:
            self.assertNotIn("gate", side.referenced_vars())
        agent = stream()
        with patch.object(agent.editor, "_recombine_split", side_effect=AssertionError):
            agent.editor._edit_branch("y")
            hint, _ = agent.editor._split_evidence("y")
            agent.editor._edit_branch("y", split_hint=replace(hint, threshold=2.))

    def test_signed_probability_correction_and_duplicate_trial_accounting(self):
        editor = stream().editor
        # A negative adjustment is useful on one side of a probabilistic prediction.
        x = np.arange(40, dtype=float) % 2
        mat = {"x": x, "z": 1. - x}
        target = .1 + .8 * x
        parent = np.full_like(x, .8)
        args = dict(offset=parent, probabilistic=True)
        work = _SplitWork(x > 0)
        original = editor._fit_branch_leaf(mat, target - parent, list(mat), **args)
        expr, loss, used = editor._fit_branch_leaf(mat, target - parent, list(mat), reuse=work, **args)
        self.assertEqual(original, (expr, loss, used + work.saved))
        self.assertGreater(work.saved, 0)
        pred = _eval_expr_batch(expr, mat)
        self.assertLess(pred[0], 0.)
        self.assertAlmostEqual(loss, np.mean((np.clip(parent + pred, 0., 1.) - target) ** 2), places=5)
        for cap in range(1, 15):
            self.assertLessEqual(editor._fit_branch_leaf(
                mat, target - parent, list(mat), trial_limit=cap, **args)[2], cap)

    def test_fork_and_checkpoint(self):
        agent = stream()
        agent.scheduler.eps_explore = 0.
        for arm in agent.editor._feasible_edits("y"):
            agent.scheduler.update("y", arm, 2. if arm == "branch" else 0.)
        saved = _dec_streaming_agent(json.loads(json.dumps(_enc_streaming_agent(agent))))
        self.assertTrue(saved.kernel.config.enable_split_recombination)
        _, node, cost = fork_edit(agent.editor, "y", {}, {"force_think": True})
        self.assertFalse(agent.graph.shadow_nodes())
        for ag in (agent, saved):
            before = ag.kernel.total_cost_spent
            _, live = ag.editor.maybe_edit_port("y", control={}, force_think=True)
            self.assertEqual(node.canonical_key, live.canonical_key)
            self.assertAlmostEqual(ag.kernel.total_cost_spent - before, cost)
            self.assertTrue(ag.kernel.ledger.records[live.origin_ref].details["recombination_selected"])
