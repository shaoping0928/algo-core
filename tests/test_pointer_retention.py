"""Transactional boundaries for delayed rule-pool decisions."""
import pickle
import unittest
from unittest.mock import patch

from core.arch import (DiscoveryConfig, EdgeBank, InternalControlConfig, PointerSearchConfig,
                       ReferenceRuleController, RelayControlConfig, RetentionConfig)
from core.arch.internal_ledger import InternalLedger
from probes.pointer_subgoal_transfer import _examples, _issue


HORIZON = 4


def learner(mode=None, **kwargs):
    retention = (None if mode is None else
                 RetentionConfig(mode=mode, horizon=HORIZON, min_pairs=1))
    discovery = DiscoveryConfig(operators=("and", "or", "xor"), recursive_subgoals=True,
                                control=InternalControlConfig(), retention=retention)
    return ReferenceRuleController(max_rules=8, path_search=PointerSearchConfig(
        max_hops=1, evaluation="incremental", discovery=discovery, **kwargs))


def teach(model, sample, *, trace=None):
    rows, ctx, actual = sample
    result = _issue(model, rows, ctx, learn=True, trace=trace)
    observation = model.observe_result(ctx, actual)
    return result, observation


class PointerRetentionTests(unittest.TestCase):
    def first_pair(self):
        model = learner("shadow")
        stream = _examples(17, None, None)
        for _ in range(32):
            teach(model, next(stream))
            if model.rules.retention.active is not None:
                self.assertEqual(model.rules.retention.policy.count, 0)
                self.assertIsNone(model.rules.retention.last)
                return model, stream
        self.fail("no paired decision opened")

    def assert_main_equal(self, left, right):
        self.assertEqual(left.evidence, right.evidence)
        self.assertEqual(left.evidence_archive, right.evidence_archive)
        self.assertEqual(left.discovery_state.waiting, right.discovery_state.waiting)
        self.assertEqual(left.internal_control.credits, right.internal_control.credits)
        self.assertEqual(left.internal_control.effects, right.internal_control.effects)
        self.assertEqual(left.internal_control.clock, right.internal_control.clock)

    def test_shadow_preserves_factual_trajectory_and_keeps_previews_out_of_history(self):
        model, plain = learner("shadow"), learner()
        stream = _examples(17, None, None)
        for _ in range(64):
            sample = next(stream)
            self.assertEqual(teach(model, sample, trace={}), teach(plain, sample))
            self.assert_main_equal(model.rules, plain.rules)
            for example in model.rules.discovery_state.history:
                self.assertIsNone(getattr(example.view, "retention_preview", None))
        self.assertGreater(model.rules.retention.policy.count, 0)
        self.assertIsNotNone(model.rules.retention.last)

    def test_frozen_evaluation_and_checkpoint_during_pair(self):
        model, stream = self.first_pair()
        teach(model, next(stream))
        restored = pickle.loads(pickle.dumps(model))
        frozen = pickle.dumps(restored.rules)
        for rows, ctx, _ in list(_examples(17, None, None))[64:72]:
            # Load the same records on both sides so physical tree IDs agree.
            self.assertEqual(_issue(restored, rows, ctx, learn=False),
                             _issue(model, rows, ctx, learn=False))
        self.assertEqual(frozen, pickle.dumps(restored.rules))
        for i in range(1, HORIZON):
            sample = next(stream)
            self.assertEqual(teach(restored, sample), teach(model, sample))
            self.assert_main_equal(restored.rules, model.rules)
            for ctrl in (restored, model):
                self.assertEqual(ctrl.rules.retention.policy.count, int(i == HORIZON - 1))
        self.assertEqual(restored.rules.retention.last, model.rules.retention.last)

    def test_cancel_and_failed_last_fact_do_not_advance_or_pay_twice(self):
        model, stream = self.first_pair()
        rules = model.rules
        for _ in range(HORIZON - 1):
            teach(model, next(stream))
        self.assertEqual(rules.retention.policy.count, 0)
        rows, ctx, actual = next(stream)
        before = pickle.dumps(rules.retention)
        _issue(model, rows, ctx, learn=True)
        model.begin_episode()
        self.assertEqual(before, pickle.dumps(rules.retention))
        _issue(model, rows, ctx, learn=True, trace={})
        pending = rules.pending
        with self.assertRaises(ValueError):
            model.observe_result(ctx + ("unrelated",), actual)
        with patch.object(InternalLedger, "append", side_effect=RuntimeError("abort")):
            with self.assertRaisesRegex(RuntimeError, "abort"):
                model.observe_result(ctx, actual)
        self.assertIs(rules.pending, pending)
        self.assertEqual(before, pickle.dumps(rules.retention))
        model.observe_result(ctx, actual)
        self.assertEqual(rules.retention.policy.count, 1)
        self.assertIsNotNone(rules.retention.last)
        with self.assertRaises(RuntimeError):
            model.observe_result(ctx, actual)
        self.assertEqual(rules.retention.policy.count, 1)

    def test_failed_shadow_settlement_can_retry_with_both_arms_intact(self):
        model, stream = self.first_pair()
        for _ in range(HORIZON - 1):
            teach(model, next(stream))
        rows, ctx, actual = next(stream)
        _issue(model, rows, ctx, learn=True)
        rules = model.rules
        before = pickle.loads(pickle.dumps(rules))
        preview = rules.pending[0].retention_preview
        ledger = preview.internal_control.ledger
        with patch.object(ledger, "append", side_effect=RuntimeError("shadow failed")):
            with self.assertRaisesRegex(RuntimeError, "shadow failed"):
                model.observe_result(ctx, actual)
        self.assert_main_equal(rules, before)
        self.assertEqual(rules.retention.policy.count, 0)
        self.assertIsNotNone(preview.pending)
        self.assertEqual(rules.settle(ctx, actual), before.settle(ctx, actual))
        self.assert_main_equal(rules, before)
        self.assertEqual(rules.retention.last, before.retention.last)
        self.assertEqual(rules.retention.policy.count, 1)

    def test_live_cold_start_cannot_replace_rules_without_completed_evidence(self):
        model, plain = learner("live"), learner()
        stream = _examples(17, None, None)
        for _ in range(32):
            self.assertEqual(model.rules.retention.policy.count, 0)
            sample = next(stream)
            self.assertEqual(teach(model, sample), teach(plain, sample))
            self.assert_main_equal(model.rules, plain.rules)
            if model.rules.retention.active is not None:
                break
        else:
            self.fail("live cold start never opened a comparison")

    def test_one_observation_for_both_arms_even_with_single_use_content(self):
        model, stream = self.first_pair()
        contents = model.tree.content
        seen = set()

        def once(node):
            self.assertNotIn(node.id, seen)
            seen.add(node.id)
            return iter(contents(node))

        model.tree.content = once
        rows, ctx, actual = next(stream)
        _issue(model, rows, ctx, learn=True)
        view = model.rules.pending[0]
        other = view.retention_preview.pending[0]
        self.assertEqual(view.records, other.records)
        self.assertEqual(view.read_tokens, 4)
        self.assertEqual(len(seen), 3)
        model.observe_result(ctx, actual)

    def test_external_associations_are_shared_but_credit_is_local(self):
        model = learner("shadow", relay_width=5, relay_beam=8, relay_control=RelayControlConfig())
        rules = model.rules
        stream = _examples(17, None, None)
        for _ in range(16):
            teach(model, next(stream))
            if rules.retention.active:
                break
        self.assertIsNotNone(rules.retention.active)
        bank = EdgeBank()
        rules.bind_associations(bank, (7, 8, 9, 10, 11))
        bank.observe_association(7, 8)
        rows, ctx, _ = next(stream)
        _issue(model, rows, ctx, learn=True)
        view = rules.pending[0]
        preview = view.retention_preview
        self.assertIsNot(preview.relay_policy, rules.relay_policy)
        self.assertTrue(view.relays.session.associations)
        self.assertEqual(view.relays.session.associations, preview.pending[0].relays.session.associations)

    def test_live_swaps_roles_without_reversing_the_credit_sign(self):
        live, shadow = (learner(mode, evidence_capacity=16) for mode in ("live", "shadow"))
        # This stream produces a different number of hits on the two arms.
        stream = _examples(17, None, None)
        for _ in range(50):
            sample = next(stream)
            self.assertEqual(teach(live, sample)[0], teach(shadow, sample)[0])
            rt = live.rules.retention
            if rt.active and rt.active.applied:
                break
        else:
            self.fail("no learned action")
        outgoing, incoming = rt.active.choice.action.objects
        self.assertIn(incoming, live.rules.evidence)
        self.assertNotIn(incoming, live.rules.evidence_archive)
        self.assertNotIn(outgoing, live.rules.evidence)
        self.assertTrue(live.rules.evidence_archive[outgoing].needs_recheck)
        self.assertFalse(live.rules.verified(incoming))
        self.assertNotIn(incoming, live.rules.discovery_state.waiting)
        self.assert_main_equal(live.rules, shadow.rules.retention.active.shadow)
        self.assert_main_equal(shadow.rules, rt.active.shadow)
        keep_hits = swap_hits = 0
        for _ in range(HORIZON):
            sample = next(stream)
            keep_hits += int(teach(shadow, sample)[0].value is sample[2])
            swap_hits += int(teach(live, sample)[0].value is sample[2])
            self.assertEqual(len(live.rules.evidence), 8)
            self.assertTrue(live.rules.evidence.keys().isdisjoint(live.rules.evidence_archive))
        result = live.rules.retention.last
        self.assertEqual(result, shadow.rules.retention.last)
        self.assertEqual((result.baseline, result.alternative), (keep_hits, swap_hits))
        self.assertNotEqual(keep_hits, swap_hits)
        self.assertEqual(result.gain, swap_hits - keep_hits)

    def test_reuse_transfers_only_settled_policy(self):
        m, stream = self.first_pair()
        for _ in range(HORIZON + 1):
            teach(m, next(stream))
        other = learner("live")
        source = m.rules.retention
        other.rules.reuse_retention_policy(source)
        self.assertIsNone(other.rules.retention.active)
        self.assertEqual(other.rules.retention.policy.count, 1)
        self.assertEqual(other.rules.evidence, {})
        self.assertFalse(other.rules.discovery_state.history)
        self.assertEqual(other.rules.internal_control.clock, 0)
        old = pickle.dumps(source)
        for sample in list(_examples(18, None, None))[:24]:
            teach(other, sample)
        self.assertGreater(other.rules.retention.policy.count, 1)
        self.assertEqual(old, pickle.dumps(source))
        with self.assertRaises(ValueError):
            learner().rules.reuse_retention_policy(source)

    def test_invalid_config(self):
        for opts in (dict(horizon=0), dict(min_pairs=True), dict(max_candidates=0),
                     dict(capacity=1, min_pairs=2), dict(exploration=2), dict(mode="forced")):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                RetentionConfig(**opts)
        with self.assertRaises(TypeError):
            DiscoveryConfig(retention=True)
