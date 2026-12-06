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
from core.arch.stage_rank import (
    ActionAccount,
    ActionOutcome,
    Situation,
    TransitionCase,
    compare_paired,
    rank_situation,
)


HEIGHT, ALIGN, ALIGN_X = 0, 1, 2
DRIFT, CROSSING = 4, 5


def ledger(support=6, confidence=1.0, factors=(ALIGN,), members=(ALIGN,)):
    nodes = (
        ScopedNode(HEIGHT, "height", "instant", 0, 1),
        ScopedNode(ALIGN, "align", "instant", 1, 2),
        ScopedNode(ALIGN_X, "align_x", "instant", 2, 3),
        ScopedNode(DRIFT, "drift", "stage", key_signal="drift"),
        ScopedNode(CROSSING, "crossing", "stage", key_signal="crossing"),
    )
    return StageLedger(
        nodes,
        (Composition(CROSSING, tuple(members), support, confidence),),
        (StageLink(DRIFT, CROSSING, tuple(factors), support, 1.0, 0.0),),
    )


def trace(book=None, stage_value=3.0, successors=None):
    if successors is None:
        successors = (
            PredictedSuccessor(0, (HEIGHT,), 1.0),
            PredictedSuccessor(1, (HEIGHT, ALIGN), 0.2),
        )
    return wire_factor_demand(
        ledger() if book is None else book,
        CROSSING, stage_value, (), successors,
    )


def cases(with_hits, without_hits, count=6, factor=ALIGN):
    rows = []
    for index in range(count):
        rows.append(TransitionCase((factor,), index < with_hits))
        rows.append(TransitionCase((), index < without_hits))
    return tuple(rows)


def accounts(*pairs):
    return tuple(ActionAccount(action, cost, risk) for action, cost, risk in pairs)


class StageRankTests(unittest.TestCase):
    def test_reorder_names_the_stage_factor_and_successor(self):
        decision = rank_situation(
            trace(), accounts((0, 0.0, 0.0), (1, 0.0, 0.0)),
            cases(6, 0),
        )
        self.assertEqual(decision.committed_action, 0)
        self.assertEqual(decision.shadow_action, 1)
        self.assertTrue(decision.changed)
        self.assertEqual(len(decision.scores), 2)
        risen = next(item for item in decision.changes if item.action == 1)
        self.assertEqual(risen.stage_id, CROSSING)
        self.assertEqual(risen.factor_ids, (ALIGN,))
        self.assertEqual(risen.cause_action, 1)
        self.assertIn(ALIGN, risen.successor_nodes)
        self.assertLess(risen.shadow_rank, risen.local_rank)
        fallen = next(item for item in decision.changes if item.action == 0)
        self.assertEqual(fallen.cause_action, 1)
        self.assertEqual(fallen.factor_ids, (ALIGN,))
        self.assertIn(ALIGN, fallen.successor_nodes)

    def test_unsupported_or_nonlifting_factor_keeps_the_local_order(self):
        flat = accounts((0, 0.0, 0.0), (1, 0.0, 0.0))
        lifting = cases(6, 0)
        unsupported = rank_situation(
            trace(ledger(support=0, confidence=0.0)), flat, lifting,
        )
        tied = rank_situation(trace(), flat, cases(3, 3))
        thin = rank_situation(trace(), flat, cases(3, 0, count=3), min_support=4)
        self.assertFalse(unsupported.changed)
        self.assertEqual(unsupported.committed_action, unsupported.shadow_action)
        self.assertEqual(unsupported.changes, ())
        self.assertFalse(tied.changed)
        self.assertFalse(thin.changed)
        self.assertTrue(all(not item.lifts for item in tied.lifts))
        self.assertTrue(all(not item.lifts for item in thin.lifts))

    def test_low_confidence_and_high_cost_do_not_outrank_local_value(self):
        weak = rank_situation(
            trace(ledger(confidence=0.1)),
            accounts((0, 0.0, 0.0), (1, 0.0, 0.0)),
            cases(6, 0),
        )
        costly = rank_situation(
            trace(),
            accounts((0, 0.0, 0.0), (1, 5.0, 0.0)),
            cases(6, 0),
        )
        self.assertFalse(weak.changed)
        self.assertAlmostEqual(weak.scores[1].uncertainty_cost, 2.7)
        self.assertLess(weak.scores[1].shadow_score, weak.scores[0].local_score)
        self.assertFalse(costly.changed)
        self.assertLess(costly.scores[1].shadow_score, costly.scores[0].shadow_score)

    def test_two_successors_that_share_the_factor_keep_local_order(self):
        successors = (
            PredictedSuccessor(0, (ALIGN,), 1.0),
            PredictedSuccessor(1, (ALIGN,), 0.2),
            PredictedSuccessor(2, (HEIGHT,), 0.9),
        )
        decision = rank_situation(
            trace(successors=successors),
            accounts((0, 0.0, 0.0), (1, 0.0, 0.0), (2, 0.0, 0.0)),
            cases(6, 0),
        )
        by_action = {row.action: row for row in decision.scores}
        self.assertLess(by_action[0].shadow_rank, by_action[1].shadow_rank)
        self.assertLess(by_action[1].shadow_rank, by_action[2].shadow_rank)
        self.assertEqual(decision.committed_action, 0)
        self.assertEqual(decision.shadow_action, 0)
        risen = next(item for item in decision.changes if item.action == 1)
        self.assertEqual(risen.cause_action, 1)
        self.assertEqual(risen.factor_ids, (ALIGN,))
        self.assertIn(ALIGN, risen.successor_nodes)
        fallen = next(item for item in decision.changes if item.action == 2)
        self.assertEqual(fallen.cause_action, 0)
        self.assertIn(ALIGN, fallen.successor_nodes)

    def test_one_factor_that_does_not_lift_blocks_the_conjunction(self):
        book = ledger(factors=(ALIGN, ALIGN_X), members=(ALIGN, ALIGN_X))
        successors = (PredictedSuccessor(1, (ALIGN, ALIGN_X), 0.2),
                      PredictedSuccessor(0, (HEIGHT,), 1.0))
        both = cases(6, 0, factor=ALIGN) + cases(3, 3, factor=ALIGN_X)
        decision = rank_situation(
            trace(book, successors=successors),
            accounts((0, 0.0, 0.0), (1, 0.0, 0.0)),
            both,
        )
        self.assertFalse(decision.changed)
        self.assertEqual(decision.changes, ())

    def test_paired_outcomes_improve_only_when_the_factor_lifts(self):
        def situations(evidence):
            rows = []
            for _ in range(10):
                rows.append(Situation(
                    trace(),
                    accounts((0, 0.1, 0.1), (1, 0.0, 0.0)),
                    evidence,
                    (
                        ActionOutcome(0, False, 0.4, 0.5),
                        ActionOutcome(1, True, 0.1, 0.1),
                    ),
                ))
            return tuple(rows)

        lifted = compare_paired(situations(cases(6, 0)))
        flat = compare_paired(situations(cases(3, 3)))
        self.assertEqual(lifted.reorders, 10)
        self.assertEqual(lifted.local_reached, 0.0)
        self.assertEqual(lifted.shadow_reached, 1.0)
        self.assertLess(lifted.shadow_cost, lifted.local_cost)
        self.assertLess(lifted.shadow_risk, lifted.local_risk)
        self.assertEqual(lifted.reorders, len(lifted.changes) // 2)
        self.assertTrue(all(item.factor_ids == (ALIGN,) for item in lifted.changes))
        self.assertEqual(flat.reorders, 0)
        self.assertEqual(flat.local_reached, flat.shadow_reached)
        self.assertEqual(flat.local_cost, flat.shadow_cost)
        self.assertEqual(flat.local_risk, flat.shadow_risk)
        self.assertEqual(flat.changes, ())

    def test_ranking_does_not_write_the_edge_bank(self):
        bank = EdgeBank()
        bank.observe_transition(HEIGHT, ALIGN, action=1)
        before = [
            (edge.source, edge.target, edge.support)
            for edge in bank.edges.values()
        ]
        rank_situation(
            trace(), accounts((0, 0.0, 0.0), (1, 0.0, 0.0)), cases(6, 0),
        )
        after = [
            (edge.source, edge.target, edge.support)
            for edge in bank.edges.values()
        ]
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
