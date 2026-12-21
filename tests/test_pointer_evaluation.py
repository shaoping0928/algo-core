"""Knowledge, incremental authority and observable operating conditions."""
import pickle
import random
import unittest
from unittest.mock import patch

from core.arch import PointerPath, PointerSearchConfig, ReferenceRuleController
from core.arch.rule_evaluation import TrialWindow, review_usage
from tests.test_pointer_search import load, teach


def model(mode="conditional", *, capacity=4, **kwargs):
    config = PointerSearchConfig(evaluation=mode, max_hops=1, max_specializations=0, **kwargs)
    return ReferenceRuleController(path_search=config, max_rules=capacity)


class UsageTests(unittest.TestCase):
    def test_shared_wins_are_not_new_coverage(self):
        ctrl = model("incremental")
        load(ctrl, (1, 2, 3))
        narrow = PointerPath(-2, (2,))
        broad = PointerPath(-1, (1,))
        for _ in range(9):
            teach(ctrl, (1, 2), 3, baseline=0)
        for _ in range(3):
            teach(ctrl, (9, 2), 0, baseline=0)
        rules = ctrl.rules
        # Both paths retain their actual successes as knowledge.
        self.assertTrue(all(rules.verified(p) for p in (narrow, broad)))
        use = rules.usage_review()
        self.assertTrue(use[narrow, None].admitted)
        self.assertEqual(use[narrow, None].extra_wins, 8)
        review = use[broad, None]
        self.assertEqual((review.wins, review.losses), (8, 3))
        self.assertEqual((review.extra_wins, review.extra_losses), (0, 3))
        self.assertFalse(review.admitted)
        self.assertEqual(ctrl.forecast((1, 2), baseline=0).value, 3)
        self.assertEqual(ctrl.forecast((9, 2), baseline=0).value, 0)
        # Withholding authority never disables shadow observations.
        for _ in range(5):
            teach(ctrl, (9, 2), 3, baseline=0)
        self.assertTrue(rules.usage_review()[broad, None].admitted)
        self.assertEqual(ctrl.forecast((9, 2), baseline=0).value, 3)

    def test_condition_is_learned_in_either_direction(self):
        for helpful, harmful in (((1, 2), (9, 2)), ((9, 2), (1, 2))):
            with self.subTest(helpful=helpful):
                ctrl = model(capacity=1)
                load(ctrl, (1, 2, 3))
                teach(ctrl, (2,), 3, baseline=0)
                for _ in range(7):
                    teach(ctrl, helpful, 3, baseline=0)
                for _ in range(3):
                    teach(ctrl, harmful, 0, baseline=0)
                self.assertEqual(ctrl.forecast(helpful, baseline=0).value, 3)
                self.assertEqual(ctrl.forecast(harmful, baseline=0).value, 0)
                # No token identities are stored in either condition.
                load(ctrl, (11, 12, 13))
                self.assertEqual(ctrl.forecast(tuple(x+10 for x in helpful), baseline=10).value, 13)
                self.assertEqual(ctrl.forecast(tuple(x+10 for x in harmful), baseline=10).value, 10)

    def test_no_comparator_does_not_authorize_overriding_a_real_prediction(self):
        ctrl = model()
        load(ctrl, (1, 2))
        for _ in range(5):
            teach(ctrl, (1,), 2)
        self.assertEqual(ctrl.predict((1,)), 2)
        self.assertEqual(ctrl.forecast((1,), baseline=0).value, 0)
        for actual, baseline in ((2, 2), (3, 0)):
            teach(ctrl, (1,), actual, baseline)
        review, = ctrl.rules.usage_review().values()
        self.assertEqual((review.extra_wins, review.extra_losses, review.admitted), (0, 0, False))
        for _ in range(2):
            teach(ctrl, (1,), 2, baseline=0)
        self.assertEqual(ctrl.forecast((1,), baseline=0).value, 2)

    def test_frozen_read_cancel_and_atomic_retry(self):
        ctrl = model()
        load(ctrl, (1, 2, 3))
        teach(ctrl, (2,), 3, baseline=0)
        rules = ctrl.rules
        path = PointerPath(-1, (1,))
        before = pickle.dumps(rules)
        ctrl.forecast((1, 2), baseline=0, learn=True)
        ctrl.begin_episode()
        self.assertEqual(before, pickle.dumps(rules))
        load(ctrl, (1, 2, 3))
        ctrl.forecast((1, 2), baseline=0, learn=True)
        ctrl.focus(ctrl.remember_leaf((9, 2, 3)))
        frozen = pickle.dumps(rules)
        ctrl.forecast((1, 2), baseline=0)
        self.assertEqual(frozen, pickle.dumps(rules))
        with patch("core.arch.pointer_search._propose", side_effect=RuntimeError("rollback")):
            with self.assertRaises(RuntimeError):
                ctrl.observe_result((1, 2), 3)
        self.assertEqual(frozen, pickle.dumps(rules))
        ctrl.observe_result((1, 2), 3)
        self.assertEqual(rules._usage_step, 1)
        self.assertEqual(rules.evidence[path].usage.matched, 1)
        self.assertEqual(rules.evidence[path].usage.wins, 1)
        with self.assertRaises(RuntimeError):
            ctrl.observe_result((1, 2), 3)

    def test_expiry_and_replacement_are_bounded(self):
        history = TrialWindow()
        for step in range(1, 18):
            history = history.record(step, 3, 1, True, False)
        self.assertEqual(history.wins, 7)
        self.assertEqual(history.at(20, 3), TrialWindow(20))
        options = dict(step=17, width=3, conditional=False, unopposed=False, confirmations=2)
        a = review_usage([("a", history), ("b", history)], **options)
        self.assertEqual(sum(x.extra_wins for x in a.values()), 3)
        self.assertTrue(a["a", None].admitted)
        self.assertFalse(a["b", None].admitted)
        b = review_usage([("b", history)], **options)
        self.assertTrue(b["b", None].admitted)

    def test_invalid_policy(self):
        for args in (dict(evaluation="unknown"), dict(evaluation=False),
                     dict(evaluation="incremental", evaluation_window=1, min_confirmations=2),
                     dict(evaluation_window=0), dict(evaluation_window=True)):
            with self.assertRaises(ValueError):
                PointerSearchConfig(**args)

    def test_conflict_losses_count_even_if_the_new_rule_was_neutral_against_baseline(self):
        for arbitration in (False, True):
            with self.subTest(arbitration=arbitration):
                ctrl = model("incremental", capacity=2, reliability_arbitration=arbitration)
                ctx = (42, 1)
                def run(row, target, n):
                    load(ctrl, row)
                    for _ in range(n):
                        teach(ctrl, ctx, target, baseline=0)
                run((1, 2), 2, 1)
                run((2, 1), 2, 1)
                run((2, 1, 2), 2, 20 if arbitration else 5)
                run((3, 1, 2), 2, 4)
                run((3, 1), 3, 2)
                if arbitration:
                    run((1, 2), 4, 5)
                usage = ctrl.rules.usage_review()
                self.assertTrue(usage[PointerPath(-1, (1,)), None].admitted)
                b = usage[PointerPath(-1, (-1,)), None]
                # The extra path rescues two positions but loses four through
                # arbitration or forced abstention. Both count against it.
                self.assertEqual((b.extra_wins, b.extra_losses, b.admitted), (2, 4, False))
                load(ctrl, (3, 1, 2))
                self.assertEqual(ctrl.forecast(ctx, baseline=0).value, 2)

    def test_dormant_knowledge_cannot_block_all_new_trials(self):
        ctrl = model(capacity=1, evidence_capacity=2)
        load(ctrl, (1, 2))
        teach(ctrl, (1,), 2, baseline=0)
        for _ in range(3):
            teach(ctrl, (1,), 2, baseline=2)
        teach(ctrl, (1,), 3, baseline=3)
        old = PointerPath(-1, (1,))
        self.assertTrue(ctrl.rules.verified(old))
        self.assertFalse(ctrl.rules.usage_review()[old, True].admitted)
        load(ctrl, (11, 10))
        for _ in range(3):
            teach(ctrl, (10,), 11, baseline=0)
        self.assertIn(old, ctrl.rules.evidence_archive)
        self.assertEqual(ctrl.forecast((10,), baseline=0).value, 11)

    def test_observed_fields_can_lie_on_both_sides_of_the_read_slot(self):
        ctrl = model()
        load(ctrl, (1, 2, 3, 4))
        teach(ctrl, (4,), 3, baseline=0)
        ctrl.forecast((1, None, 4), baseline=0, learn=True)
        self.assertTrue(ctrl.rules.pending[0].trial_conditions[PointerPath(-1, (-1,))])
        ctrl.begin_episode()
        load(ctrl, (1, 2, 8, 4))
        ctrl.forecast((9, None, 4), baseline=0, learn=True)
        self.assertFalse(ctrl.rules.pending[0].trial_conditions[PointerPath(-1, (-1,))])

    def test_bitset_review_matches_explicit_factual_vote_replay(self):
        # Check the compact window against raw per-step votes, including
        # neutral trials, conflicting outputs, missing votes and expiry.
        rng = random.Random(708)
        histories = {k: TrialWindow() for k in range(7)}
        events = []
        width = 79
        for step in range(1, 151):
            actual = rng.randrange(4)
            base = rng.choice((None, 0, 1, 2))
            groups, votes = {}, {}
            for k, history in histories.items():
                if rng.random() < .3:
                    continue
                condition = rng.choice((False, True))
                value = actual if rng.random() < .4 else rng.randrange(4)
                gain = int(value == actual) - int(base == actual)
                histories[k] = history.record(step, width, gain, condition,
                                              base is None, groups.setdefault(value, len(groups)))
                votes[k, condition] = value
            events.append((base, actual, votes))
        for unopposed in (False, True):
            for arbiter in (None, lambda votes: max(votes, key=lambda item: item[0])):
                ranked = review_usage(histories.items(), step=step, width=width,
                                      conditional=True, unopposed=unopposed,
                                      confirmations=1, arbitrate=arbiter)
                def outcomes(accepted):
                    result = []
                    for base, actual, votes in events[-width:]:
                        if (base is None) != unopposed:
                            continue
                        eligible = {key: votes[key] for key in accepted if key in votes}
                        prediction = base
                        if eligible and (arbiter or len(set(eligible.values())) == 1):
                            prediction = eligible[max(eligible)]
                        result.append(prediction == actual)
                    return result
                accepted = set()
                for key, score in ranked.items():
                    old, new = outcomes(accepted), outcomes(accepted | {key})
                    delta = [b - a for a, b in zip(old, new)]
                    self.assertEqual((score.extra_wins, score.extra_losses),
                                     (delta.count(1), delta.count(-1)))
                    self.assertEqual(score.admitted, sum(delta) >= 1)
                    if score.admitted:
                        accepted.add(key)
