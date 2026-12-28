"""A validation win is not an earned return on the edit which proposed it."""
import unittest

import numpy as np

from core.self_growing.v4 import (LearningCore, SelfPlasticityConfig,
                                  UnifiedKernelConfig, UnifiedSelfGrowingAgent)
from tests.test_self_growing_v4_origin_credit import _memory
from tests.test_self_growing_v4_passive import install
from tests.test_self_growing_v4_rule_experience import restore, var


def agent(*, horizon=3, memory=0, meta=False, ports=("y",), **kwargs):
    cfg = UnifiedKernelConfig(enable_long_credit=True, min_shadow_trials=min(horizon, 2),
                              consolidate_min_uses=horizon, **kwargs)
    return UnifiedSelfGrowingAgent(
        ["x", "z"], ports, kernel_config=cfg, memory_max_slots=memory, enable_self_meta=meta,
        learning_core=LearningCore() if meta else None,
        plasticity_config=SelfPlasticityConfig(window_steps=1))


def settle(a, x, y):
    return a.settle(a.predict([x, 1.]), y, allow_edits=False)


def start(a, *ids):
    # Already validated, as if the previous label just resolved the shadows.
    report = dict(promoted=list(ids), formal_errs={})
    records = [(eid, "compose" if eid in a.graph.nodes else "cultivate_memory", "y", 9.5)
               for eid in ids]
    return a.long_credit.observe(a, None, {}, report, records)


class TestLongCredit(unittest.TestCase):
    def test_original_window_and_strategy_update_once_after_actual_use_with_resume(self):
        a = agent(meta=True)
        node = install(a, var("x"), status="shadow")
        eid = node.node_id
        ctx = np.ones(6)
        a.editor.pending_entity_contexts[eid] = ctx
        a.editor.pending_strategy_receipts[eid] = a.learning_core.strategy.freeze_proposal("compose", ctx)
        policy = a.kernel.regulation
        policy.control("y")
        policy.proposed("y", eid)
        a.plasticity_ctrl.note_proposal("y", eid)
        settle(a, 5., 5.)
        key, = a.plasticity_ctrl.meta._long_keys
        rep = settle(a, -5., -5.)
        self.assertEqual(rep["promoted"], [eid])
        self.assertGreater(rep["validation_gains"][eid], 0.)
        self.assertEqual(rep["long_credit_records"], [])
        self.assertIn(eid, policy.pending)
        self.assertFalse(policy.plans)
        settle(a, 5., 5.)
        self.assertEqual(a.learning_core.strategy.total_pulls(), 0)
        self.assertEqual(a.plasticity_ctrl.meta.settled_count, 0)
        self.assertEqual(a.long_credit.pending[eid].uses, 1)
        clone = a.learning_core.clone()
        self.assertFalse(clone.meta.meta_agent.kernel._deferred)
        self.assertFalse(clone.strategy.strategy_agent.kernel._deferred)
        saved = restore(a)
        self.assertEqual(saved.long_credit.to_dict(), a.long_credit.to_dict())
        self.assertIn(key, saved.plasticity_ctrl.meta._long_keys)
        for learner in (a, saved):
            settle(learner, -5., -5.)
            result, = settle(learner, 5., 5.)["long_credit_records"]
            self.assertEqual(result[:3], (eid, "compose", "y"))
            self.assertGreater(result[-1], 0.)
            self.assertFalse(settle(learner, 5., 5.)["long_credit_records"])
            self.assertEqual(learner.learning_core.strategy.total_pulls(), 1)
            self.assertFalse(learner.editor.pending_strategy_receipts)
            self.assertEqual(learner.plasticity_ctrl.meta.settled_count, 1)
            self.assertEqual(learner.plasticity_ctrl.meta.pos_count, 1)
            self.assertFalse(learner.kernel.regulation.pending)
            self.assertEqual(learner.kernel.regulation.counts["settled_plan"], 1)
            self.assertIn("y", learner.kernel.regulation.plans)
            self.assertNotIn(key, learner.plasticity_ctrl.meta.meta_agent.kernel._deferred)
            self.assertFalse(learner.long_credit.pending)
            self.assertEqual(learner.long_credit.summary()["live_uses"], 3)
        self.assertEqual(a.long_credit.to_dict(), saved.long_credit.to_dict())

    def test_label_clock_ignores_other_ports_preview_and_missing_or_invalid_labels(self):
        a = agent(ports=("y", "other"))
        n = install(a, var("x"))
        self.assertFalse(start(a, n.node_id))
        a.preview([2., 1.])
        settle(a, 2., {})
        settle(a, 2., {"y": float("nan"), "other": 2.})
        self.assertEqual(a.long_credit.pending[n.node_id].observed, 0)
        settle(a, 2., {"y": 2.})
        self.assertEqual(a.long_credit.pending[n.node_id].observed, 1)

    def test_negative_measured_against_frozen_substitute_even_if_selection_changes(self):
        a = agent(horizon=1)
        n, z = install(a, var("x")), install(a, var("z"))
        n.recent_errs, z.recent_errs = [0.], [1.]
        self.assertFalse(start(a, n.node_id, z.node_id))
        f = a.predict([4., 3.])
        self.assertEqual(f.alternatives, (("y", n.node_id, z.node_id, 3.),))
        z.recent_errs = [50.]
        rep = a.settle(f, 3., allow_edits=False)
        effects = {eid: score for eid, _, _, score in rep["long_credit_records"]}
        self.assertEqual(effects, {n.node_id: -1., z.node_id: 0.})
        self.assertEqual(a.long_credit.summary()["unused"], 1)
        self.assertEqual(a.long_credit.summary()["net_gain"], -1.)
        with self.assertRaises(RuntimeError):
            a.settle(f, 3., allow_edits=False)

    def test_direct_memory_preempts_graph_residual_memory_earns_only_its_increment(self):
        for kind in ("actual", "residual"):
            a = agent(horizon=1, memory=8)
            n = install(a, var("x"))
            m = _memory(a.kernel, kind)
            self.assertFalse(start(a, n.node_id, m.policy_id))
            f = a.predict([2., 1.])
            rep = a.settle(f, 3., allow_edits=False)
            effects = {eid: value for eid, _, _, value in rep["long_credit_records"]}
            self.assertGreater(effects[m.policy_id], 0.)
            expected = 1. - a.kernel.config.cost_weight * f.chosen_memory_hits["y"].read_cost
            if kind == "actual":
                self.assertEqual(effects[n.node_id], 0.)
            else:
                self.assertGreater(effects[n.node_id], 0.)
                expected += 2. - a.kernel.config.cost_weight * f.active_costs["y"][n.node_id]
            self.assertAlmostEqual(a.long_credit.summary()["net_gain"], expected)

    def test_changed_version_and_evicted_at_promotion_cannot_cash_validation(self):
        a = agent(horizon=1)
        n = install(a, var("x"))
        start(a, n.node_id)
        n.created_step += 1
        record, = settle(a, 3., 3.)["long_credit_records"]
        self.assertEqual(record[-1], 0.)
        self.assertEqual(a.long_credit.summary()["live_uses"], 0)
        record, = start(a, "removed")
        self.assertEqual(record[-1], 0.)
        self.assertFalse(a.long_credit.pending)

    def test_probability_port_uses_brier_error_with_cost(self):
        a = agent(horizon=1, probability_ports=("y",))
        n = install(a, var("x"))
        start(a, n.node_id)
        f = a.predict([.5, 1.])
        a.settle(f, 1., allow_edits=False)
        self.assertAlmostEqual(a.long_credit.summary()["net_gain"],
                               .75 - a.kernel.config.cost_weight * f.active_costs["y"][n.node_id])

    def test_lost_forecast_never_earns_reward_after_subsequent_replacement(self):
        a = agent(horizon=2)
        n, z = install(a, var("x")), install(a, var("z"))
        n.recent_errs, z.recent_errs = [0.], [1.]
        start(a, n.node_id)
        token = a.kernel.defer(a.predict([3., 2.]))
        z.status = "archived"
        a.graph.invalidate_topo()
        a = restore(a)
        a.settle(a.kernel.resume_delayed(token), 3., allow_edits=False)
        trial = a.long_credit.pending[n.node_id]
        self.assertEqual((trial.uses, trial.observed), (0, 1))
        result, = settle(a, 7., 7.)["long_credit_records"]
        self.assertGreater(result[-1], 0.)
        self.assertLessEqual(result[-1], .5)

    def test_opt_out_keeps_initial_configuration(self):
        a = UnifiedSelfGrowingAgent(["x", "z"])
        install(a, var("x"))
        self.assertIsNone(a.long_credit)
        f = a.predict([2., 1.])
        self.assertFalse(f.alternatives)
        self.assertNotIn("long_credit_records", a.settle(f, 2., allow_edits=False))
