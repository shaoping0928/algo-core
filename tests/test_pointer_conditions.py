import pickle
import unittest
from dataclasses import replace
from unittest.mock import patch

from core.arch import DiscoveryConfig, InternalControlConfig
from core.arch.internal_ledger import InternalLedger
from probes.pointer_condition_probe import _controller, _issue, _samples, run


class PointerConditionsTests(unittest.TestCase):
    def test_window_requires_observed_history_and_legal_reads(self):
        control = InternalControlConfig(reflection=True)
        for kwargs in (dict(condition_window=8), dict(condition_window=2, control=control, screen=1),
                       dict(condition_window=8, control=control, history=15),
                       dict(condition_window=True, control=control)):
            with self.assertRaises(ValueError):
                DiscoveryConfig(**kwargs)

    def test_weak_parents_do_not_get_credit_from_the_study(self):
        m = _controller(True)
        events = iter(_samples(7, "alias", 40))
        for _ in range(18):
            records, ctx, actual = next(events)
            _issue(m, records, ctx, learn=True)
            m.observe_result(ctx, actual)
        start = m.rules.discovery_state.study
        self.assertEqual(start.checked, 0)
        for path in start.paths:
            self.assertFalse(m.rules.verified(path))
        records, ctx, actual = next(events)
        _issue(m, records, ctx, learn=True)
        frozen = m.rules.pending[0].condition_forecast
        self.assertEqual(frozen[0], actual)
        self.assertIsNone(m.rules.audit_condition(m.tree, ctx))
        with patch.object(InternalLedger, "append", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                m.observe_result(ctx, actual)
        self.assertIs(m.rules.discovery_state.study, start)
        self.assertEqual(m.rules.pending[0].condition_forecast, frozen)
        m.observe_result(ctx, actual)
        self.assertEqual(m.rules.discovery_state.study.checked, 1)
        self.assertEqual(m.rules.discovery_state.study.blocks, (1, 0))
        # Both trial reads are missing on the next fact. The window advances.
        _issue(m, [(999, 0)], ctx, learn=True)
        m.observe_result(ctx, actual)
        study = m.rules.discovery_state.study
        self.assertEqual((study.checked, study.compared, study.blocks), (2, 1, (1, 0)))
        self.assertIsNone(m.rules.audit_condition(m.tree, ctx))
        with self.assertRaises(ValueError):
            study.observe(20, frozen, None, actual)

    def test_wide_inputs_keep_repeated_columns_and_lock_their_addresses(self):
        m = _controller(True)
        for i, (rows, ctx, y) in enumerate(_samples(17, "alias", 48)):
            ctx = (*ctx, *(("irrelevant", i, k) for k in range(16)))
            _issue(m, rows, ctx, learn=i < 40)
            if i < 40:
                m.observe_result(ctx, y)
                continue
            study = m.rules.discovery_state.study
            self.assertEqual(study.indices, (2, 20))
            before = pickle.dumps(m.rules)
            self.assertEqual(m.rules.audit_condition(m.tree, ctx), y)
            self.assertIsNone(m.rules.audit_condition(m.tree, ctx[:-1]))
            self.assertEqual(before, pickle.dumps(m.rules))

    def test_paired_parent_check_rejects_chance_wins_over_abstention(self):
        result = run(105, "random_target", held=8)
        end = result["milestones"][-1]
        self.assertEqual(end["blocks"], (6, 6))
        self.assertEqual(end["status"], "rejected")
        self.assertEqual(result["frozen"]["audit"]["abstain"], 8)

    def test_no_study_if_review_has_no_spare_operation(self):
        m = _controller(True)
        rules = m.rules
        options = rules.config.discovery
        control = replace(options.control, budget=2)
        rules.config = replace(rules.config, discovery=replace(options, control=control))
        rules.internal_control.config = control
        for records, ctx, y in _samples(7, "alias", 40):
            _issue(m, records, ctx, learn=True)
            m.observe_result(ctx, y)
        self.assertEqual(rules.internal_control.stats["study"], 0)
        self.assertIsNone(rules.discovery_state.study)
