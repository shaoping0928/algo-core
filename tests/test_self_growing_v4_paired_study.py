"""Causal paired research and earned control of computation."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from core.self_growing.operators import ExprNode
from core.self_growing.v4 import ActivityConfig, UnifiedSelfGrowingAgent, UnifiedKernelConfig
from core.self_growing.v4.checkpoint import _enc_streaming_agent
from core.self_growing.v4.edits import _build_wire_prev_program
from core.self_growing.v4.memory import WritePolicy
from core.self_growing.v4.paired_study import Comparison, Evidence, _private
from tests.test_self_growing_v4_passive import install


def agent(ports=("y",), slots=0, **options):
    return UnifiedSelfGrowingAgent(["x"], ports, activity_config=ActivityConfig(),
                                   kernel_config=UnifiedKernelConfig(min_shadow_trials=2, **options),
                                   enable_regulation=True, memory_max_slots=slots)


def queue(ag, other, port="y"):
    study = ag.kernel.regulation.study
    study.axes[port, "focus_tail"] = Evidence(attempts=1)
    study.pending[0] = Comparison(port, "focus_tail", 1, None, False, .1, .1, other=other)
    study.serial = 1
    return study


def rule(port="y"):
    return install(agent((port,)), ExprNode("var", "x"), port=port)


def roundtrip(ag):
    with TemporaryDirectory() as d:
        return ag.load(ag.save(Path(d) / "pending.json"))


class TestPairedStudy(unittest.TestCase):
    def test_same_future_no_unobserved_credit_or_preview_effect(self):
        ag = agent(("u", "v"))
        study = queue(ag, rule("u"), "u")
        before = json.dumps(_enc_streaming_agent(ag))
        self.assertFalse(ag.preview([4.]).study_forecasts)
        self.assertEqual(before, json.dumps(_enc_streaming_agent(ag)))
        ag.advance(ag.predict([4.]), {"u": 3.})
        ag.settle(ag.predict([2.]), {"v": 3.}, allow_edits=False)
        self.assertEqual(study.pending[0].n, 0)
        fr = ag.predict([2.])
        self.assertEqual(fr.study_forecasts[0][2:4], (fr.formal_preds["u"], 2.))
        ag.settle(fr, {"u": 2.}, allow_edits=False)
        self.assertEqual(study.pending[0].n, 1)
        self.assertFalse(study.axes["u", "focus_tail"].gains)
        loaded = roundtrip(ag)
        for model in (ag, loaded):
            model.settle(model.predict([4.]), {"u": 4.}, allow_edits=False)
            result = model.kernel.regulation.study
            self.assertEqual(result.stats["other_only_won"], 1)
            self.assertEqual(result.last["alternate_error_reduction"], 2.)
            self.assertFalse(result.pending)
            self.assertFalse(model.graph.nodes)
            self.assertFalse(model.kernel.regulation.pending)
        self.assertEqual(loaded.kernel.regulation.study.export(), study.export())

    def test_delayed_preview_is_not_recomputed_and_late_duplicates_are_ignored(self):
        ag = agent(probability_ports=("y",))
        queue(ag, rule())
        ids = [ag.kernel.defer(ag.predict([.5])) for _ in range(3)]
        ag = roundtrip(ag)
        study = ag.kernel.regulation.study
        study.pending[0].other = None
        for token in ids:
            fr = ag.kernel.resume_delayed(token)
            self.assertEqual(fr.study_forecasts[0][3], .5)
            ag.settle(fr, 1., allow_edits=False)
        self.assertEqual(study.stats["measured"], 1)
        self.assertAlmostEqual(study.last["alternate_error_reduction"], .75)
        self.assertFalse(study.pending)

    def test_permission_loss_censors_instead_of_inventing_loss(self):
        ag = agent()
        study = queue(ag, rule())
        ag.editor.forbidden_inputs_by_port["y"] = ("x",)
        ag.settle(ag.predict([7.]), 7., allow_edits=False)
        self.assertEqual(study.stats["censored"], 1)
        self.assertFalse(study.axes["y", "focus_tail"].gains)
        self.assertFalse(study.last)

    def test_memory_branch_reads_and_writes_in_private_only(self):
        ag = agent(slots=5)
        ref = ag.kernel.charge_cost(0., phase="edit", kind="test", target="y")
        pol = WritePolicy("m1", "y", ("x",), np.ones(1), "actual", "always_novel", 0., .1, ref, "k")
        study = queue(ag, _private(pol, ag.graph.memory))
        ag.settle(ag.predict([1.]), 9., allow_edits=False)
        self.assertEqual(len(study.pending[0].other.cases), 1)
        self.assertFalse(ag.graph.memory.cases)
        loaded = roundtrip(ag)
        for model in (ag, loaded):
            f = model.predict([1.])
            self.assertEqual(f.study_forecasts[0][3], 9.)
            model.settle(f, 7., allow_edits=False)
            self.assertFalse(model.graph.memory.cases)
        self.assertEqual(pol.writes_made, 0)
        self.assertEqual(loaded.kernel.regulation.study.export(), study.export())

    def test_one_axis_per_step_and_bounded_pending(self):
        ag = agent(("y", "v"))
        study = ag.kernel.regulation.study
        ag.editor.feasible_actions = ("compose", "branch", "cultivate_memory")
        plan = dict(focus_tail=1, deep_compose=0, trial_budget=36,
                    sparse_surprise=1, passive_priority=1)
        visited = set()
        with patch("core.self_growing.v4.edit_fork.fork_edit", return_value=("branch", None, .1)):
            for i in range(8):
                study.start_step(("y", "v"))
                p = ("y", "v")[i % 2]
                axis, other, estimate, mutate = study.choose(p, plan)
                self.assertEqual([k for k in plan if plan[k] != other[k]], [axis])
                self.assertFalse(mutate)
                visited.add((p, axis))
                study.begin(p, axis, plan, other, estimate, mutate)
                study.attempted(p, "branch", None, .2)
                self.assertIsNone(study.choose(p, plan))
                self.assertIsNone(study.last["alternate_error_reduction"])
                ag.settle(ag.predict([1.]), {"y": 1., "v": 1.}, allow_edits=False)
        self.assertEqual(len(visited), 8)
        self.assertEqual(study.stats["paid_empty"], 8)
        self.assertAlmostEqual(study.stats["empty_cost"], 1.6)
        self.assertEqual(study.stats["both_empty"], 8)
        self.assertFalse(ag.kernel.regulation.model.graph.history)
        study.pending = {i: Comparison("y", "focus_tail", 1, None, False, 0., 0.)
                         for i in range(ag.kernel.config.max_shadow_per_port)}
        study.start_step(("y",))
        self.assertIsNone(study.choose("y", plan))

    def test_budget_changes_only_after_forecast_succeeds_on_subsequent_attempts(self):
        ag = agent()
        policy = ag.kernel.regulation
        ed = ag.editor
        ed.control_context = {"force_think": True}
        ed.feasible_actions = ("compose",)
        ed.bootstrap_control = dict(focus_tail=1, deep_compose=1, trial_budget=72,
                                    sparse_surprise=0, passive_priority=1)
        selected = []

        def cost(plan):
            return plan["trial_budget"] * .001

        def fork(editor, port, plan, context, **kwargs):
            return "compose", None, cost(plan)

        with patch("core.self_growing.v4.edit_fork.fork_edit", side_effect=fork):
            for i in range(15):
                plan = policy.control("y")
                ag.kernel.charge_cost(cost(plan), phase="edit", kind="compose", target="y")
                policy.attempted("y", "compose", None)
                selected.append(plan["trial_budget"])
                ag.settle(ag.predict([i]), i, allow_edits=False)
        # Two paired observations, then two independent forecast checks.
        self.assertEqual(selected, [72] * 14 + [36])
        self.assertEqual(policy.counts["learned_plan"], 1)
        self.assertEqual(policy.study.stats["changed_trial_budget"], 1)
        self.assertGreater(policy.study.stats["switch_net"], 0.)
        self.assertAlmostEqual(ag.kernel.total_cost_spent,
                               policy.study.stats["fork_cost"] + policy.study.stats["empty_cost"])
        self.assertEqual(policy.model.graph.port_count["study"], 0)

    def test_disabling_paired_study_survives_checkpoint(self):
        ag = UnifiedSelfGrowingAgent(["x"], enable_self_meta=True, enable_paired_study=False)
        self.assertIsNone(roundtrip(ag).kernel.regulation.study)

    def test_unadopted_fork_does_not_change_plasticity_cost_or_live_trajectory(self):
        agents = [UnifiedSelfGrowingAgent(["x", "z"], enable_self_meta=True,
                                          enable_paired_study=on, seed=4) for on in (False, True)]
        for x, z in np.random.default_rng(51).normal(size=(60, 2)):
            predictions = [ag.predict([x, z]) for ag in agents]
            self.assertEqual(predictions[0].formal_preds, predictions[1].formal_preds)
            reports = [ag.settle(f, x*z + x*x) for ag, f in zip(agents, predictions)]
            self.assertEqual(reports[0]["edits"], reports[1]["edits"])
            self.assertEqual(agents[0].plasticity_ctrl.plasticity, agents[1].plasticity_ctrl.plasticity)
        off, on = agents
        stats = on.kernel.regulation.study.stats
        self.assertGreater(stats["forks"], 0)
        self.assertNotIn("learned_plan", on.kernel.regulation.counts)
        self.assertEqual(off.edit_history, on.edit_history)
        self.assertAlmostEqual(on.kernel.total_cost_spent - off.kernel.total_cost_spent,
                               sum(stats[k] for k in ("fork_cost", "forecast_cost", "feedback_cost")))

    def test_recurrent_candidate_uses_private_register_and_rejects_out_of_order_labels(self):
        ag = agent()
        node = rule()
        node.program, node.deps, _ = _build_wire_prev_program("add_accum", ExprNode("var", "x"), 2.)
        node.image = node.program.tape
        node.stateful = True
        queue(ag, _private(node, None))
        f = ag.predict([1.])
        self.assertEqual(f.study_forecasts[0][3], 3.)
        with self.assertRaises(ValueError):
            ag.kernel.defer(f)
        ag.settle(f, 8., allow_edits=False)
        self.assertEqual(node.image, node.program.tape)
        model = roundtrip(ag)
        f = model.predict([1.])
        self.assertEqual(f.study_forecasts[0][3], 9.)
        model.settle(f, 9., allow_edits=False)
        self.assertFalse(model.kernel.regulation.study.pending)

    def test_evaluation_advances_register_without_granting_credit(self):
        ag = agent()
        node = rule()
        node.program, node.deps, _ = _build_wire_prev_program("add_accum", ExprNode("var", "x"), 2.)
        node.image = node.program.tape
        node.stateful = True
        study = queue(ag, node)
        ag.advance(ag.predict([1.]), 10.)
        self.assertEqual(study.pending[0].n, 0)
        self.assertFalse(study.axes["y", "focus_tail"].gains)
        self.assertEqual(ag.predict([1.]).study_forecasts[0][3], 11.)
        ag.kernel.cancel_pending()

    def test_comparison_cannot_change_the_cost_label_even_with_a_large_running_total(self):
        ag = agent()
        policy = ag.kernel.regulation
        ag.kernel.total_cost_spent = 1e15
        ag.editor.bootstrap_control = {"focus_tail": 0, "trial_budget": 72}
        policy.control("y")
        ag.kernel.charge_cost(.001, phase="edit", kind="attempt", target="y")
        ag.kernel.charge_cost(.5, phase="research", kind="other", target="y")
        policy.proposed("y", "private-test")
        self.assertEqual(policy.pending["private-test"][2], .001)
        records = ag.kernel.ledger.records
        self.assertEqual([ref.lane for ref, rec in records.items() if rec.kind == "compare_controls"],
                         ["research"])

    def test_short_window_cannot_outvote_a_large_stable_history(self):
        ag = agent()
        stable, lucky = rule(), rule()
        stable.selection_losses = [(.5, 1.)] * 64
        lucky.selection_losses = [(.9, 1.)] * 48 + [(.05, 1.)] * 16
        stable.recent_errs = [.5] * 16
        lucky.recent_errs = [.05] * 16
        self.assertLess(ag.kernel.selection_risk(stable), ag.kernel.selection_risk(lucky))
        lucky.selection_losses = [(.05, 1.)] * 64
        self.assertLess(ag.kernel.selection_risk(lucky), ag.kernel.selection_risk(stable))
