"""A privately evaluated alternative must earn fresh evidence on the live clock."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from core.self_growing.operators import ExprNode
from core.self_growing.v4 import UnifiedKernelConfig, UnifiedSelfGrowingAgent
from core.self_growing.v4.edits import _build_wire_prev_program
from core.self_growing.v4.memory import WritePolicy
from core.self_growing.v4.paired_study import _private
from core.self_growing.v4.review_candidate import register_review
from tests.test_self_growing_v4_passive import install


def agent(slots=4, **config):
    return UnifiedSelfGrowingAgent(["x", "z"], ("y", "v"), memory_max_slots=slots,
                                   kernel_config=UnifiedKernelConfig(**config))


def private_node(name="x"):
    return _private(install(agent(), ExprNode("var", name)), None)


def storage(ag, port="y"):
    mem = ag.graph.memory
    pid = mem.allocate_policy_id()
    ref = ag.kernel.charge_cost(0., phase="edit", kind="test", target=pid)
    pol = WritePolicy(pid, port, ("x",), np.ones(1), "actual", "always_novel", 0., .1, ref, "lookup")
    mem.policies[pid] = pol
    return pol


def private_memory():
    ag = agent()
    pol = storage(ag)
    mem = ag.graph.memory
    for i in range(3):
        case, _ = mem.maybe_write(pol, {"x": float(i)}, actual_y=float(i + 3), base_pred=0., step=i)
        case.hits, case.credit, case.net_gain_sum, case.rent_paid = 9, 10., 8., 4.
    pol.shadow_gains = [10.]
    pol.live_hits = pol.shadow_hits = 3
    pol.royalty_earned = 42.
    pol.status = "consolidated"
    return _private(pol, mem)


class TestReviewCandidate(TestCase):
    def reject(self, ag, candidate, expected):
        graph, k = ag.graph, ag.kernel
        mem = graph.memory

        def snapshot():
            return (graph._next_node_num, mem._next_policy_num, mem._next_case_num,
                    tuple(graph.nodes), tuple(mem.policies), tuple(mem.cases),
                    len(k.ledger.ordered_refs), k.total_cost_spent)

        before = snapshot()
        self.assertEqual(register_review(k, candidate, source={"port": "y"}), (None, expected))
        self.assertEqual(snapshot(), before)

    def test_fresh_origin_no_imported_credit_and_only_future_predictions_count(self):
        ag = agent(min_shadow_trials=4)
        ag.settle(ag.predict([0., 1.]), 0., allow_edits=False)
        private = private_node()
        private.shadow_trials = private.live_uses = private.wake_count = 200
        private.shadow_gains = [30.]
        private.royalty_gain = private.recent_util_ema = 40.
        private.selection_losses = [(0., 4.)]
        ag.editor.on_proposal = Mock()
        source = dict(port="y", step=0, action="compose")
        nd, result = register_review(ag.kernel, private, source=source)
        self.assertEqual(result, "registered")
        self.assertNotEqual(nd.node_id, private.node_id)
        self.assertNotEqual(nd.origin_ref, private.origin_ref)
        self.assertEqual(nd.origin_ref.lane, "review")
        self.assertEqual(nd.created_step, ag.kernel.step_clock)
        source["action"] = "mutated"
        receipt = ag.kernel.ledger.records[nd.origin_ref]
        self.assertEqual((receipt.target, receipt.details["action"]), (nd.node_id, "compose"))
        self.assertEqual((nd.shadow_trials, nd.live_uses, nd.wake_count, nd.royalty_gain), (0, 0, 0, 0.))
        self.assertFalse(nd.shadow_gains or nd.selection_losses or nd.recent_util_ema)
        self.assertFalse(ag.scheduler.arms or ag.editor.pending_strategy_receipts)
        ag.editor.on_proposal.assert_not_called()
        self.reject(ag, private, "duplicate")
        for t, x in enumerate((5., -5., 5., -5.)):
            self.assertEqual((nd.status, nd.shadow_trials), ("shadow", t))
            f = ag.predict([x, 0.])
            self.assertIsNone(f.chosen_nodes["y"])
            self.assertEqual(f.shadow_preds["y"][nd.node_id], x)
            ag.settle(f, {"y": x}, allow_edits=False)
        self.assertEqual(nd.status, "provisional")
        self.assertEqual(private.shadow_gains, [30.])
        self.assertEqual(private.status, "consolidated")

    def test_settled_register_is_retained_without_aliasing_feedback(self):
        ag = agent()
        private = private_node()
        prog, deps, label = _build_wire_prev_program("add_accum", ExprNode("var", "x"), 2.)
        private = replace(private, program=prog, deps=deps, label=label, image=prog.tape,
                          stateful=True, edit_kind="wire_prev", expr_tree=None)
        ag.graph.step_node_feedback(private, {"x": 1.}, 8.)
        nd, reason = register_review(ag.kernel, private, source={"port": "y"})
        self.assertEqual(reason, "registered")
        f = ag.predict([1., 0.])
        self.assertEqual(f.shadow_preds["y"][nd.node_id], 9.)
        ag.settle(f, {"y": 17.}, allow_edits=False)
        self.assertEqual(ag.preview([1., 0.]).shadow_preds["y"][nd.node_id], 18.)
        self.assertEqual(ag.graph.evaluate_node_forward(private, {"x": 1.})[0], 9.)

    def test_no_allocation_if_busy_full_missing_blocked_or_malformed(self):
        ag = agent()
        private = private_node()
        ag.predict([2., 1.])
        self.reject(ag, private, "busy")
        ag.kernel.cancel_pending()
        self.reject(agent(max_shadow_per_port=0), private, "capacity")
        self.reject(ag, private_node("gone"), "dependency")
        self.reject(ag, replace(private, deps=("z",)), "invalid")
        self.reject(ag, replace(private, expr_tree=ExprNode("var", "z")), "invalid")
        ag.editor.gate_only_inputs_by_port["y"] = ("x",)
        self.reject(ag, private, "permission")
        dep = install(ag, ExprNode("var", "z"), port="v")
        fork = agent()
        install(fork, ExprNode("var", "z"), port="v")
        derived = install(fork, ExprNode("var", dep.node_id))
        ag.editor.forbidden_inputs_by_port["v"] = ("z",)
        self.reject(ag, derived, "permission")
        dep.status = "archived"
        self.reject(ag, derived, "dependency")

    def test_last_dag_veto_leaves_no_id_or_receipt(self):
        ag = agent()
        with patch.object(ag.graph, "register_node", return_value=False):
            self.reject(ag, private_node(), "dependency")

    def test_memory_migrates_only_free_cases_and_restarts_all_credit(self):
        ag = agent(slots=2)
        for _ in range(4):
            ag.settle(ag.predict([0., 0.]), {"y": 0.}, allow_edits=False)
        mem = ag.graph.memory
        active = storage(ag, "v")
        active.status = "consolidated"
        kept, _ = mem.maybe_write(active, {"x": 1.}, actual_y=12., base_pred=0., step=3)
        bank = private_memory()
        pol, reason = register_review(ag.kernel, bank, source={"port": "y"})
        self.assertEqual(reason, "registered")
        self.assertEqual(len(mem.cases), 2)
        self.assertIs(mem.cases[kept.case_id], kept)
        case, = mem.cases_for_policy(pol.policy_id)
        self.assertEqual((case.port, case.value, case.created_step, case.last_hit_step), ("y", 5., 4, 4))
        self.assertNotIn(pol.policy_id, bank.policies)
        self.assertNotIn(case.case_id, bank.cases)
        self.assertEqual((case.hits, case.credit, case.net_gain_sum, case.rent_paid), (0, 0., 0., 0.))
        self.assertEqual((pol.status, pol.created_step, pol.shadow_hits, pol.live_hits), ("shadow", 4, 0, 0))
        self.assertFalse(pol.shadow_gains or pol.writes_made or pol.write_cost_paid or pol.royalty_earned)
        next(iter(bank.policies.values())).key_scale[0] = 9.
        for old in bank.cases.values():
            old.key_vec[0] = 50.
        self.assertEqual((case.key_vec[0], pol.key_scale[0]), (2., 1.))
        self.reject(ag, bank, "duplicate")
        f = ag.predict([2., 0.])
        self.assertEqual(f.shadow_memory_hits["y"][0].predicted_value, 5.)
        self.assertIsNone(f.chosen_memory_hits["y"])
        ag.settle(f, {"y": 5.}, allow_edits=False)
        self.assertEqual((pol.shadow_hits, pol.shadow_steps), (1, 1))

    def test_malformed_or_unauthorized_memory_never_changes_the_bank(self):
        bank = private_memory()
        self.reject(agent(slots=0), bank, "capacity")
        ag = agent()
        ag.editor.forbidden_inputs_by_port["y"] = ("x",)
        self.reject(ag, bank, "permission")
        ag.editor.forbidden_inputs_by_port.clear()
        case = next(iter(bank.cases.values()))
        case.value = np.nan
        self.reject(ag, bank, "invalid")
        case.value = 5.
        case.policy_id = "unrelated"
        self.reject(ag, bank, "invalid")
        bank.policies.clear()
        self.reject(ag, bank, "invalid")
