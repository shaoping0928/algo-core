"""Contracts for private, bounded subexpression rehearsal in V4."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from core.self_growing.v4 import (
    ActivityConfig,
    UnifiedControlAgent,
    UnifiedKernelConfig,
    UnifiedSelfGrowingAgent,
)


class TestActivity(unittest.TestCase):
    @staticmethod
    def primed(*, change_holdout=False, **options):
        rng = np.random.default_rng(21051)
        agent = UnifiedSelfGrowingAgent(
            ["a", "b", "d"], activity_config=ActivityConfig(exploration=0, **options), seed=51
        )
        for i in range(60):
            a, b, d = x = rng.uniform(-1.5, 1.5, 3)
            y = (a * b) ** 2 + d
            if change_holdout and i >= 45:
                y = -100.0
            agent.settle(agent.predict(x), float(y), allow_edits=False)
        return agent

    def test_only_the_training_winner_sees_validation(self):
        proposals = []
        for changed in (False, True):
            agent = self.primed(change_holdout=changed)
            self.assertEqual(agent.activity.searches, 0)
            editor = agent.editor
            with patch.object(editor, "_register_stateless_candidate",
                              wraps=editor._register_stateless_candidate) as register:
                node = editor._edit_compose("y")
            self.assertEqual(register.call_count, 1)
            proposals.append(register.call_args.args[2:5])
            self.assertEqual(node is None, changed)
            self.assertFalse(agent.graph.active_nodes())
            self.assertFalse(any(s.credit for s in agent.activity.sites["y"].values()))
        self.assertEqual(proposals[0], proposals[1])

    def test_credit_flows_only_after_fresh_outcomes(self):
        agent = self.primed()
        node = agent.editor._edit_compose("y")
        self.assertIn(node.node_id, agent.activity.pending)
        self.assertEqual(node.status, "shadow")
        rng = np.random.default_rng(731)
        for _ in range(agent.kernel.config.min_shadow_trials):
            a, b, d = x = rng.uniform(-1.5, 1.5, 3)
            before = agent.activity.summary()
            frozen = agent.predict(x)
            self.assertEqual(before, agent.activity.summary())
            self.assertIsNone(frozen.chosen_nodes["y"])
            self.assertAlmostEqual(frozen.shadow_preds["y"][node.node_id], (a*b)**2 + d)
            self.assertEqual(agent.activity.accepted, 0)
            agent.settle(frozen, float((a*b)**2 + d), allow_edits=False)
        self.assertEqual(agent.activity.accepted, 1)
        self.assertFalse(agent.activity.pending)
        self.assertIn(node.node_id, agent.graph.active_nodes())
        pool = agent.activity.sites["y"]
        self.assertTrue(any(s.expr.value == "mul" and s.credit > 0 for s in pool.values()))
        records = list(agent.kernel.ledger.records.values())
        credits = [rec for rec in records if rec.kind == "activity_feedback"]
        self.assertEqual(len(credits), 1)
        self.assertIn(node.origin_ref, credits[0].parents)
        self.assertAlmostEqual(agent.predict([2., 3., 1.]).formal_preds["y"], 37.)

    def test_rejected_shadow_has_no_positive_credit(self):
        agent = self.primed()
        node = agent.editor._edit_compose("y")
        for _ in range(agent.kernel.config.min_shadow_trials):
            agent.settle(agent.predict([2., 3., 1.]), 0., allow_edits=False)
        self.assertNotIn(node.node_id, agent.graph.nodes)
        self.assertEqual(agent.activity.rejected, 1)
        self.assertFalse(agent.activity.pending)
        self.assertLess(agent.activity.sites["y"][node.expr_tree.canonical_key()].credit, 0)
        self.assertFalse(any(s.credit > 0 for s in agent.activity.sites["y"].values()))

    def test_full_port_can_admit_a_better_rule_before_its_first_live_use(self):
        # The exact shadow used to be archived on the same frame it was promoted when port is at cap.
        agent = UnifiedSelfGrowingAgent(
            [f"x{i}" for i in range(6)],
            kernel_config=UnifiedKernelConfig(max_active_per_port=1),
            activity_config=ActivityConfig(),
            seed=74,
        )
        rng = np.random.default_rng(21074)
        cols = np.random.default_rng(11074).permutation(6)
        full = False
        for _ in range(170):
            x = rng.uniform(-1.5, 1.5, 6)
            a, b, _, d = x[cols[:4]]
            agent.settle(agent.predict(x), float((a*b)**2 + d))
            size = len(agent.graph.active_nodes("y"))
            self.assertLessEqual(size, agent.kernel.config.max_active_per_port)
            full |= size == agent.kernel.config.max_active_per_port
        self.assertTrue(full)
        chosen = agent.predict(x).chosen_nodes["y"]
        self.assertGreater(agent.graph.nodes[chosen].live_uses, 4)
        self.assertLess(agent.graph.nodes[chosen].robust_err, 1e-6)

    def test_capacity_decay_and_charging(self):
        agent = self.primed(capacity=5, trial_budget=17, decay=0.5)
        field = agent.activity
        agent.editor._edit_compose("y")
        self.assertLessEqual(len(field.sites["y"]), 5)
        self.assertGreater(field.trials, 0)
        self.assertLessEqual(field.trials, 17)
        costs = [rec.cost for rec in agent.kernel.ledger.records.values() if rec.kind == "activity"]
        self.assertEqual(len(costs), 1)
        self.assertGreaterEqual(costs[0], field.trials * agent.kernel.config.trial_cost)
        snapshot = field.summary()
        field.advance("other")
        self.assertEqual(field.summary(), snapshot)
        for _ in range(12):
            field.advance("y")
        self.assertFalse(field.sites["y"])
        json.dumps(agent.summary()["activity"], allow_nan=False)

    def test_final_round_can_be_recalled_but_cannot_bypass_source_filter(self):
        agent = self.primed(rounds=1, capacity=512)
        editor, field = agent.editor, agent.activity
        editor._edit_compose("y")
        self.assertTrue(any(s.expr.depth() >= 3 for s in field.sites["y"].values()))
        editor._edit_compose("y")
        self.assertGreater(field.recalled, 0)
        editor.forbidden_inputs_by_port["y"] = ("a",)
        from core.self_growing.v4 import edits
        with patch.object(edits, "_eval_expr_batch", wraps=edits._eval_expr_batch) as evaluate:
            editor._edit_compose("y")
        self.assertTrue(evaluate.called)
        for call in evaluate.call_args_list:
            self.assertNotIn("a", call.args[0].referenced_vars())

    def test_disabled_and_control_wiring(self):
        self.assertNotIn("activity", UnifiedSelfGrowingAgent(["a"]).summary())
        ctrl = UnifiedControlAgent(2, (0, 1), activity_config=ActivityConfig())
        self.assertIs(ctrl.agent.editor.activity, ctrl.agent.activity)
        self.assertEqual(ctrl.agent.activity.searches, 0)
        with self.assertRaises(ValueError):
            ActivityConfig(capacity=0)
        with self.assertRaises(ValueError):
            ActivityConfig(rounds=5, trial_budget=4)

    def test_unsettled_ports_do_not_consume_exploration_budget(self):
        agent = self.primed()
        for y in (float("nan"), float("inf"), -float("inf")):
            rep = agent.settle(agent.predict([0., 1., 2.]), {"y": y, "unknown": 1.})
            self.assertEqual(rep["edits"], {})
        self.assertFalse(agent.scheduler.arms)
        self.assertEqual(agent.activity.searches, 0)


if __name__ == "__main__":
    unittest.main()
