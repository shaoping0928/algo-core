import unittest

from core.arch import EdgeBank
from core.arch.stage_demand import (
    Composition,
    PredictedSuccessor,
    ScopedNode,
    StageLedger,
    StageLink,
    wire_factor_demand,
)
from core.arch.stage_feedback import (
    Candidate,
    FactorBelief,
    GoalTrace,
    StageBelief,
    WiringBelief,
    absolute_error,
    goal_from_demand,
    guided_action,
    proposed_factors,
    settle,
    settle_all,
)


HEIGHT, ALIGN, ALIGN_X = 0, 1, 2
DRIFT, CROSSING = 4, 5


def success(native=1.0):
    return GoalTrace(
        CROSSING, 0.0, (ALIGN,), 1, (HEIGHT, ALIGN),
        (HEIGHT, ALIGN), CROSSING, native,
    )


def failure():
    return GoalTrace(
        CROSSING, 1.0, (ALIGN,), 1, (HEIGHT, ALIGN),
        (HEIGHT, ALIGN), None, 0.0,
    )


def candidates():
    return (
        Candidate(0, 1.0, (HEIGHT,)),
        Candidate(1, 0.2, (HEIGHT, ALIGN)),
    )


class StageFeedbackTests(unittest.TestCase):
    def test_update_follows_the_prediction_error(self):
        low = WiringBelief()
        raised, up = settle(low, success(), rate=0.5, clip=1.0)
        self.assertTrue(up.applied)
        self.assertGreater(up.error, 0.0)
        self.assertAlmostEqual(up.value_delta, 0.5)
        self.assertAlmostEqual(raised.value_of(CROSSING), 0.5)
        self.assertAlmostEqual(raised.factor_of(CROSSING, ALIGN).credit, 0.5)
        self.assertEqual(low.value_of(CROSSING), 0.0)

        high = WiringBelief(
            (StageBelief(CROSSING, 1.0, 0),),
            (FactorBelief(CROSSING, ALIGN, 0, 0, 0, 1.0),),
        )
        lowered, down = settle(high, failure(), rate=0.5, clip=1.0)
        self.assertLess(down.error, 0.0)
        self.assertAlmostEqual(down.value_delta, -0.5)
        self.assertAlmostEqual(lowered.value_of(CROSSING), 0.5)
        self.assertAlmostEqual(lowered.factor_of(CROSSING, ALIGN).credit, 0.5)
        self.assertEqual(high.value_of(CROSSING), 1.0)

        again, second = settle(raised, success(), rate=0.5, clip=1.0)
        self.assertLess(abs(second.error), abs(up.error))
        self.assertAlmostEqual(again.value_of(CROSSING), 0.75)

    def test_a_huge_return_cannot_move_the_value_past_the_clip(self):
        _belief, update = settle(WiringBelief(), success(native=100.0), rate=0.5, clip=1.0)
        self.assertAlmostEqual(update.error, 1.0)
        self.assertAlmostEqual(update.value_delta, 0.5)

    def test_unwired_unrelated_and_censored_samples_do_not_move_credit(self):
        book = StageLedger(
            (
                ScopedNode(HEIGHT, "height", "instant", 0, 1),
                ScopedNode(ALIGN, "align", "instant", 1, 2),
                ScopedNode(DRIFT, "drift", "stage", key_signal="drift"),
                ScopedNode(CROSSING, "crossing", "stage", key_signal="crossing"),
            ),
            (Composition(CROSSING, (ALIGN,), 4, 1.0),),
            (StageLink(DRIFT, CROSSING, (ALIGN,), 4, 1.0, 0.0),),
        )
        demand = wire_factor_demand(
            book, CROSSING, 3.0, (),
            (
                PredictedSuccessor(0, (HEIGHT,), 1.0),
                PredictedSuccessor(1, (HEIGHT, ALIGN), 0.2),
            ),
        )
        prior = WiringBelief()
        skipped, unwired = settle(prior, goal_from_demand(
            demand, 0, (HEIGHT, ALIGN), CROSSING, 1.0,
        ))
        self.assertFalse(unwired.applied)
        self.assertEqual(unwired.reason, "unwired")
        self.assertEqual(skipped.factors, ())
        self.assertEqual(skipped.value_of(CROSSING), 0.0)

        wired, update = settle(prior, goal_from_demand(
            demand, 1, (HEIGHT, ALIGN, 99), CROSSING, 1.0,
        ), rate=1.0)
        self.assertEqual(update.factor_ids, (ALIGN,))
        self.assertIn(99, update.ignored_nodes)
        self.assertIn(HEIGHT, update.ignored_nodes)
        self.assertIsNone(wired.factor_of(CROSSING, HEIGHT))
        self.assertIsNone(wired.factor_of(CROSSING, 99))
        self.assertAlmostEqual(wired.factor_of(CROSSING, ALIGN).credit, 1.0)

        censored = success()
        censored = GoalTrace(
            CROSSING, 0.0, (ALIGN,), 1, (ALIGN,), (ALIGN,), None, -5.0,
            role="censored", censored=True,
        )
        imagined = GoalTrace(
            CROSSING, 0.0, (ALIGN,), 1, (ALIGN,), (ALIGN,), None, -5.0,
            role="imagined",
        )
        held, censored_update = settle(wired, censored, rate=1.0)
        held, imagined_update = settle(held, imagined, rate=1.0)
        self.assertFalse(censored_update.applied)
        self.assertFalse(imagined_update.applied)
        self.assertAlmostEqual(held.value_of(CROSSING), wired.value_of(CROSSING))
        self.assertAlmostEqual(
            held.factor_of(CROSSING, ALIGN).credit,
            wired.factor_of(CROSSING, ALIGN).credit,
        )

    def test_a_missing_factor_is_the_only_one_penalized(self):
        prior = WiringBelief(
            (StageBelief(CROSSING, 1.0, 2),),
            (
                FactorBelief(CROSSING, ALIGN, 2, 2, 2, 0.4),
                FactorBelief(CROSSING, ALIGN_X, 2, 2, 2, 0.4),
            ),
        )
        goal = GoalTrace(
            CROSSING, 1.0, (ALIGN, ALIGN_X), 1, (ALIGN, ALIGN_X),
            (HEIGHT, ALIGN), CROSSING, 1.0,
        )
        updated, change = settle(prior, goal, rate=1.0, clip=1.0)
        self.assertEqual(change.reason, "factor_missing")
        self.assertEqual(change.factor_ids, (ALIGN_X,))
        self.assertEqual(change.value_delta, 0.0)
        self.assertAlmostEqual(updated.value_of(CROSSING), 1.0)
        self.assertAlmostEqual(updated.factor_of(CROSSING, ALIGN).credit, 0.4)
        self.assertAlmostEqual(updated.factor_of(CROSSING, ALIGN_X).credit, -0.6)
        self.assertIsNone(updated.factor_of(CROSSING, HEIGHT))

    def test_later_episode_changes_the_proposed_factor_and_the_guided_action(self):
        self.assertEqual(guided_action(WiringBelief(), CROSSING, candidates()), 0)
        learned = settle_all(
            WiringBelief(), (success(), success(), success()), rate=1.0, clip=1.0,
        )
        self.assertEqual(proposed_factors(learned, CROSSING), (ALIGN,))
        self.assertEqual(guided_action(learned, CROSSING, candidates()), 1)

        confident = WiringBelief(
            (StageBelief(CROSSING, 1.0, 1),),
            (FactorBelief(CROSSING, ALIGN, 1, 1, 1, 1.0),),
        )
        self.assertEqual(guided_action(confident, CROSSING, candidates()), 1)
        discouraged = settle_all(confident, (failure(),), rate=1.0, clip=1.0)
        self.assertEqual(proposed_factors(discouraged, CROSSING), ())
        self.assertEqual(guided_action(discouraged, CROSSING, candidates()), 0)

    def test_holdout_error_falls_after_the_training_goals(self):
        train = tuple(success() for _ in range(6))
        holdout = tuple(success() for _ in range(4))
        initial = WiringBelief()
        updated = settle_all(initial, train, rate=0.5, clip=1.0)
        self.assertLess(absolute_error(updated, holdout), absolute_error(initial, holdout))
        self.assertAlmostEqual(absolute_error(initial, holdout), 1.0)
        self.assertLess(absolute_error(updated, holdout), 0.05)

    def test_two_factors_share_one_stage_update(self):
        goal = GoalTrace(
            CROSSING, 0.0, (ALIGN, ALIGN_X), 1, (ALIGN, ALIGN_X),
            (ALIGN, ALIGN_X), CROSSING, 1.0,
        )
        updated, change = settle(WiringBelief(), goal, rate=1.0, clip=1.0)
        self.assertAlmostEqual(change.value_delta, 1.0)
        self.assertAlmostEqual(updated.value_of(CROSSING), 1.0)
        self.assertAlmostEqual(updated.factor_of(CROSSING, ALIGN).credit, 1.0)
        self.assertAlmostEqual(updated.factor_of(CROSSING, ALIGN_X).credit, 1.0)

    def test_feedback_does_not_write_the_edge_bank(self):
        bank = EdgeBank()
        bank.observe_transition(HEIGHT, ALIGN, action=1)
        before = [
            (edge.source, edge.target, edge.support)
            for edge in bank.edges.values()
        ]
        settle_all(WiringBelief(), (success(), failure()), rate=1.0)
        after = [
            (edge.source, edge.target, edge.support)
            for edge in bank.edges.values()
        ]
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
