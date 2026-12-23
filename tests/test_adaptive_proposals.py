"""Adaptive discovery may skip work but must always settle the actual facts."""
from dataclasses import replace
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import (AdaptiveProposalConfig, ResidualRuleSearch, TransitionOperatorConfig,
                       build_search_system)
from core.arch.discovery_budget import spare_trials
from core.arch.world_rules import WorldRuleBank
from tests.test_world_rules import ProductWorld, system_for


def make_learner(target=0, **kwargs):
    m = ResidualRuleSearch(window=8, interval=8, target=target, confirmations=2, trials=1,
                           operator_config=TransitionOperatorConfig(),
                           proposal_config=AdaptiveProposalConfig(**kwargs))
    term = ("copy", "x0")
    rule = m._compile(term)
    m.expressions[rule.rule_id] = term
    rule.status = "active"
    m.recent[rule.rule_id].append(1.)
    return m, rule


def feed(m, n, *, error=.01):
    for _ in range(n):
        m.predict((1.,), 0., learn=True)
        m.settle(1. + error)


class AdaptiveProposals(unittest.TestCase):
    def test_verified_uses_continue_and_due_checks_are_read_only(self):
        m, rule = make_learner()
        feed(m, 8)
        self.assertEqual(m.proposal_stats["deferred"], 1)
        self.assertEqual(m.serial, 1)
        self.assertEqual(m.operator_bank.operators()[0].uses, 8)
        before = pickle.dumps(m)
        for _ in range(5):
            self.assertFalse(m.discovery_due())
            m.predict((1.,), 0.)
        self.assertEqual(before, pickle.dumps(m))
        restored = pickle.loads(before)
        feed(restored, 24)
        self.assertEqual(restored.proposal_stats, {"deferred": 3, "searched": 1})
        self.assertEqual(restored.library.evidence_for(rule.rule_id).tries, 32)
        self.assertEqual(restored.operator_bank.operators()[0].uses, 32)

    def test_accuracy_and_credit_are_independent_and_loss_units_do_not_matter(self):
        for scale in (.01, 1., 1000.):
            m, _ = make_learner()
            for _ in range(8):
                m.predict((scale,), 0., learn=True)
                m.settle(2 * scale)
            self.assertEqual(m.proposal_config.assess(m), "inaccurate")
            self.assertEqual(m.proposal_stats["searched"], 1)
        m, _ = make_learner()
        for i in range(8):
            m.predict((1.,), 1. if i % 2 else 0., learn=True)
            m.settle(1.01 if i % 2 == 0 else 1.)
        self.assertEqual(m.proposal_config.assess(m), "low_credit")
        self.assertTrue(m.discovery_due())

    def test_failure_between_ticks_and_new_background_resume_exploration(self):
        m, _ = make_learner(min_positive_rate=.75)
        feed(m, 8)
        feed(m, 1, error=-.55)
        feed(m, 7)
        self.assertEqual(m.proposal_config.assess(m), "counterexample")
        self.assertEqual(m.proposal_stats["searched"], 1)
        feed(m, 8)
        self.assertTrue(m.defer_proposals())
        m.archive.revision += 1
        self.assertTrue(m.discovery_due())
        self.assertEqual(m.proposal_config.assess(m), "insufficient")
        m.history[0] = replace(m.history[0], issued_by=None)
        self.assertFalse(m.defer_proposals())

    def test_only_reserved_work_moves_and_the_donor_never_loses_credit(self):
        strong, _ = make_learner()
        weak, _ = make_learner(1)
        other, _ = make_learner(2)
        for model in (strong, weak, other):
            feed(model, 8, error=.01 if model is strong else 1.)
        self.assertEqual(spare_trials([strong, weak, other]), {weak})
        weak.proposal_stats["last_bonus"] = 8
        self.assertEqual(spare_trials([strong, weak, other]), {other})
        weak.proposal_config = AdaptiveProposalConfig(redistribute=False)
        self.assertEqual(spare_trials([strong, weak]), set())
        self.assertEqual(spare_trials([weak, other]), set())

    def test_world_redistribution_is_optional_and_stays_within_total_budget(self):
        rng = np.random.default_rng(912)
        bank = WorldRuleBank(2, proposal_config=AdaptiveProposalConfig(),
                             operator_config=TransitionOperatorConfig())
        left, right = bank.learners
        for i, x in enumerate(rng.uniform(.5, 1.5, (224, 2)), 1):
            previous = left.serial + right.serial
            out = np.zeros((1, 2))
            bank.apply(x[None], [i % 2], out, learn=True)
            np.testing.assert_array_equal(out, np.zeros((1, 2)))
            bank.settle([x[0]+rng.uniform(-.01, .01), rng.normal()])
            self.assertLessEqual(left.serial + right.serial - previous, left.trials + right.trials)
        self.assertGreater(left.proposal_stats["deferred"], 0)
        self.assertEqual(right.proposal_stats["bonus_slots"], left.proposal_stats["deferred"])
        self.assertGreater(right.proposal_stats["searched"], left.proposal_stats["searched"])
        self.assertFalse(bank.control.allowed())
        bank.refit()
        self.assertFalse(left.defer_proposals())

    def test_property_path_honors_suppression_without_removing_live_properties(self):
        bank = WorldRuleBank(1, properties=True, proposal_config=AdaptiveProposalConfig())
        m, _ = make_learner()
        feed(m, 8)
        with patch.object(m, "available_slots", side_effect=AssertionError("still exploring")):
            bank.properties.discover(m)

    def test_factory_configuration_and_earlier_checkpoints(self):
        cfg = AdaptiveProposalConfig()
        with self.assertRaisesRegex(ValueError, "residual_rules"):
            build_search_system(ProductWorld, world_rule_proposals=cfg)
        bank = system_for(world_rule_proposals=cfg).world.rule_bank
        self.assertIsNotNone(bank.control)
        self.assertTrue(all(m.proposal_config == cfg for m in bank.learners))
        m = ResidualRuleSearch()
        del m.proposal_config, m.proposal_stats
        restored = pickle.loads(pickle.dumps(m))
        self.assertIsNone(restored.proposal_config)
        self.assertEqual(restored.proposal_stats, {})
        for kwargs in (dict(min_uses=False), dict(review_every=0), dict(max_loss_ratio=2.),
                       dict(min_positive_rate=-1), dict(redistribute=1)):
            with self.assertRaises(ValueError):
                AdaptiveProposalConfig(**kwargs)
