"""A one-fact observation is part of the original decision window."""
import pickle
import unittest
from itertools import islice
from unittest.mock import patch

from core.arch import RetentionConfig
from probes.pointer_retention_probe import controller, run, stream
from probes.pointer_subgoal_transfer import _issue
from tests.test_pointer_retention import teach


class DeferredDecisionTests(unittest.TestCase):
    def waiting(self, seed):
        model = controller("parity", "live", defer=True)
        samples = stream("parity", seed)
        for _ in range(12):
            teach(model, next(samples))
            trial = model.rules.retention.active
            if trial:
                self.assertTrue(trial.waiting)
                self.assertIsNone(trial.shadow)
                self.assertFalse(trial.applied)
                return model, samples
        self.fail("missing deferred proposal")

    def test_probe_precedes_feedback_and_never_votes_or_buys_a_hit(self):
        model, samples = self.waiting(2001)
        rules = model.rules
        old, new = rules.retention.active.choice.action.objects
        rows, ctx, actual = next(samples)
        pred = _issue(model, rows, ctx, learn=True, trace={})
        view = rules.pending[0]
        self.assertEqual(pred.value, actual)  # reconsider even without a new error
        self.assertEqual(view.retention_probe, (actual, actual))
        self.assertNotIn(new, rules.pending[3])
        model.observe_result(ctx, actual)
        trial = rules.retention.active
        self.assertEqual(trial.review.action.objects, (old, new))
        self.assertEqual(trial.review.action.readings[-6:], (1, 1, 1, 1, 0, 0))
        self.assertEqual(trial.elapsed, 1)
        self.assertEqual(trial.shared_hit, 1)
        self.assertNotIn(new, rules.evidence)
        entry = trial.shadow.evidence[new]
        self.assertEqual((entry.hits, entry.misses), (0, 0))
        for arm in (rules, trial.shadow):
            self.assertFalse(hasattr(arm.discovery_state.history[-1].view, "retention_probe"))
        for sample in islice(samples, 7):
            teach(model, sample)
        rt = rules.retention
        self.assertEqual(rt.last.baseline, rt.last_review.baseline + 1)
        self.assertEqual(rt.last.gain, 0)

    def test_pending_review_is_cancellable_frozen_and_checkpointable(self):
        model, samples = self.waiting(1000)
        rules = model.rules
        rows, ctx, actual = next(samples)
        before = pickle.dumps(rules)
        _issue(model, rows, ctx, learn=False)
        self.assertEqual(before, pickle.dumps(rules))
        _issue(model, rows, ctx, learn=True)
        model.begin_episode()
        self.assertEqual(before, pickle.dumps(rules))
        _issue(model, rows, ctx, learn=True)
        restored = pickle.loads(pickle.dumps(model))
        with self.assertRaises(ValueError):
            model.observe_result(ctx, None)
        self.assertTrue(rules.retention.active.waiting)
        for m in (model, restored):
            m.observe_result(ctx, actual)
        for sample in islice(samples, 6):
            self.assertEqual(teach(model, sample), teach(restored, sample))
        self.assertEqual(rules.retention.active.elapsed, 7)
        self.assertEqual(rules.retention.policy.count, 0)
        rows, ctx, actual = next(samples)
        _issue(model, rows, ctx, learn=True)
        with patch.object(rules.retention.policy, "updated", side_effect=RuntimeError("abort")):
            with self.assertRaisesRegex(RuntimeError, "abort"):
                model.observe_result(ctx, actual)
        self.assertEqual(rules.retention.review_policy.count, 0)
        model.observe_result(ctx, actual)
        teach(restored, (rows, ctx, actual))
        rt = rules.retention
        self.assertEqual(rt.last, restored.rules.retention.last)
        self.assertEqual(rt.last_review, restored.rules.retention.last_review)
        self.assertEqual((rt.policy.count, rt.review_policy.count), (1, 1))
        self.assertEqual(rt.last_reason, "warmup")
        # The unselected follow-up was beneficial. Do not credit the parent.
        self.assertGreater(rt.last_review.gain, 0)
        self.assertEqual(rt.last.gain, 0)

    def test_ineligible_pair_keeps_deadline_without_a_fake_review(self):
        for seed, reason in ((5, "verified"), (17, "entered"), (23, "retired")):
            with self.subTest(reason):
                model, samples = self.waiting(seed)
                for i, sample in enumerate(islice(samples, 8), 1):
                    teach(model, sample)
                    rt = model.rules.retention
                    if i < 8:
                        self.assertEqual(rt.active.reason, reason)
                        self.assertEqual(rt.active.elapsed, i)
                        self.assertIsNone(rt.active.shadow)
                        self.assertFalse(rt.active.applied)
                self.assertIsNone(rt.active)
                self.assertEqual(rt.last_reason, reason)
                self.assertEqual(rt.last.gain, 0)
                self.assertEqual((rt.policy.count, rt.review_policy.count), (1, 0))
                self.assertIsNone(rt.last_review)

    def test_one_pending_definition_survives_reserve_loss_with_original_credit_sources(self):
        model, samples = self.waiting(16)
        rules = model.rules
        decision = rules.retention.active
        _, candidate = decision.choice.action.objects
        self.assertNotIn(candidate, rules.discovery_state.waiting)
        self.assertNotIn(candidate, rules.evidence)
        self.assertNotIn(candidate, rules.internal_control.sources)
        self.assertTrue(decision.sources)
        self.assertEqual({s.step for s in decision.sources}, {rules.internal_control.clock})
        teach(model, next(samples))
        trial = rules.retention.active
        self.assertIsNotNone(trial.review)
        self.assertIn(candidate, trial.shadow.evidence)
        self.assertEqual(trial.shadow.internal_control.sources[candidate], decision.sources)
        self.assertNotIn(candidate, rules.internal_control.sources)
        self.assertNotIn(candidate, rules.evidence)

    def test_live_and_shadow_share_policy_but_only_live_executes_review(self):
        source = None
        for seed in range(1000, 1005):
            _, source, _ = run("parity", seed, "shadow", source=source, defer=True,
                               exploration=1., evaluate=False)
        original = pickle.dumps(source)
        live, shadow = (controller("parity", mode, source=source, defer=True)
                        for mode in ("live", "shadow"))
        samples = stream("parity", 2001)
        for sample in islice(samples, 5):
            self.assertEqual(teach(live, sample), teach(shadow, sample))
        pair = live.rules.retention.active
        self.assertTrue(pair.waiting)
        outgoing, incoming = pair.choice.action.objects
        self.assertIn(outgoing, live.rules.evidence)
        self.assertNotIn(incoming, live.rules.evidence)
        with self.assertRaises(RuntimeError):
            live.rules.reuse_retention_policy(source)
        applied = kept = 0
        for i, sample in enumerate(islice(samples, 8)):
            applied += int(teach(live, sample)[0].value is sample[2])
            kept += int(teach(shadow, sample)[0].value is sample[2])
            if i == 0:
                self.assertTrue(live.rules.retention.active.applied)
                self.assertFalse(shadow.rules.retention.active.applied)
                self.assertIn(incoming, live.rules.evidence)
                self.assertNotIn(outgoing, live.rules.evidence)
                self.assertIn(outgoing, shadow.rules.evidence)
        result = live.rules.retention
        self.assertEqual((result.last.baseline, result.last.alternative), (kept, applied))
        self.assertEqual(result.last, shadow.rules.retention.last)
        self.assertEqual(result.last_review, shadow.rules.retention.last_review)
        self.assertEqual(result.last.gain, result.last_review.gain)
        self.assertNotEqual(result.last.gain, 0)
        self.assertEqual(original, pickle.dumps(source))
        with self.assertRaises(ValueError):
            controller("parity", "live", source=source, defer=False)

    def test_config_and_stopped_review(self):
        for opts in (dict(defer=1), dict(defer=True, horizon=1), dict(defer=True, max_candidates=1)):
            with self.assertRaises(ValueError):
                RetentionConfig(**opts)
        model, samples = self.waiting(1000)
        _, ctx, actual = next(samples)
        model.rules.forecast(None, ctx, baseline=-1, learn=True)
        model.observe_result(ctx, actual)
        self.assertEqual(model.rules.retention.active.reason, "stopped")
