import unittest

import numpy as np

from core.arch import (
    EdgeBank,
    Frame,
    PredictedSuccessor,
    ScopedNode,
    StageLedger,
    SystemConfig,
    build_reference_system,
    replay_nodes,
    wire_factor_demand,
)
from core.arch.stage_demand import Composition, StageLink
from core.arch.toy import LineWalk


HEIGHT = 0
SPEED = 1
ALIGN = 2
ALIGN_X = 3
DRIFT = 4
CROSSING = 5


def nodes():
    return (
        ScopedNode(HEIGHT, "height", "instant", 0, 1),
        ScopedNode(SPEED, "speed", "instant", 1, 2),
        ScopedNode(ALIGN, "align", "instant", 2, 3),
        ScopedNode(ALIGN_X, "align_x", "instant", 3, 4),
        ScopedNode(DRIFT, "drift", "stage", key_signal="drift"),
        ScopedNode(CROSSING, "crossing", "stage", key_signal="crossing"),
    )


def ledger(factors=(ALIGN,), members=(ALIGN,), support=5, weight=0.9,
           uncertainty=0.0, confidence=0.8):
    return StageLedger(
        nodes(),
        (Composition(CROSSING, tuple(members), support, confidence),),
        (StageLink(
            DRIFT, CROSSING, tuple(factors), support, weight, uncertainty,
        ),),
    )


def successors():
    return (
        PredictedSuccessor(0, (HEIGHT, SPEED), local_value=1.0),
        PredictedSuccessor(1, (HEIGHT, ALIGN), local_value=0.2),
    )


class StageDemandTests(unittest.TestCase):
    def test_replay_reproduces_instant_and_stage_nodes(self):
        book = ledger()
        frames = (
            Frame((HEIGHT,), "drift", vector=(1.0, 0.0, 0.0, 0.0)),
            Frame((HEIGHT, SPEED), "drift", vector=(1.0, 0.5, 0.0, 0.0)),
            Frame((HEIGHT, ALIGN), "crossing", vector=(1.0, 0.5, 1.0, 0.0)),
        )
        first = replay_nodes(book, frames)
        second = replay_nodes(book, frames)
        self.assertEqual(first, second)
        self.assertEqual([step.stage.name for step in first], [
            "drift", "drift", "crossing",
        ])
        self.assertEqual([step.cut for step in first], [True, False, True])
        self.assertEqual(
            [node.name for node in first[2].instants], ["height", "align"],
        )
        align = first[2].readings[1]
        self.assertEqual((align.start, align.stop, align.value), (2, 3, 1.0))

    def test_imagined_reset_and_censored_steps_are_not_writable(self):
        frames = (
            Frame((), "drift", role="commit", dopamine=1.0),
            Frame((), "drift", role="imagined"),
            Frame((), "drift", role="reset"),
            Frame((), "crossing", role="censored", done=True, pain=1.0),
            Frame((), "crossing", role="terminal", done=True, dopamine=1.0),
        )
        steps = replay_nodes(ledger(), frames)
        self.assertEqual(
            [step.writable for step in steps],
            [True, False, False, False, True],
        )
        self.assertEqual(steps[3].pain, 1.0)
        self.assertFalse(steps[3].writable)

    def test_unknown_signal_and_instant_stay_unknown(self):
        steps = replay_nodes(ledger(), (
            Frame((HEIGHT, 99), "other"),
        ))
        self.assertIsNone(steps[0].stage)
        self.assertTrue(steps[0].unknown_signal)
        self.assertEqual(steps[0].unknown_instants, (99,))
        self.assertEqual(steps[0].instants[0].name, "height")

    def test_value_passes_only_when_the_successor_has_the_factor(self):
        trace = wire_factor_demand(
            ledger(), CROSSING, 3.0, (), successors(),
        )
        self.assertEqual(
            [item.factor_id for item in trace.required_factors], [ALIGN],
        )
        self.assertEqual(trace.required_factors[0].evidence, "composition+transition")
        self.assertEqual([item.action for item in trace.wired], [1])
        self.assertEqual(trace.unmet_factors, ())
        self.assertEqual(trace.next_queries, ())
        self.assertEqual(trace.unknown_factors, ())
        self.assertFalse(trace.scores[0].satisfied)
        self.assertEqual(trace.scores[0].unmet, (ALIGN,))
        self.assertAlmostEqual(trace.required_factors[0].confidence, 0.8)
        self.assertAlmostEqual(trace.scores[0].value_passed, 0.0)
        self.assertAlmostEqual(trace.scores[0].candidate_value, 1.0)
        self.assertTrue(trace.scores[1].satisfied)
        self.assertAlmostEqual(trace.scores[1].value_passed, 3.0)
        self.assertAlmostEqual(trace.scores[1].candidate_value, 3.2)
        self.assertEqual(len(trace.scores), len(successors()))
        self.assertFalse(hasattr(trace, "request"))

    def test_dropping_or_shuffling_the_factor_stops_the_value(self):
        book = ledger()
        dropped = wire_factor_demand(
            book.without_factor(ALIGN), CROSSING, 3.0, (), successors(),
        )
        shuffled = wire_factor_demand(
            book.with_composition_members(CROSSING, (HEIGHT,)),
            CROSSING, 3.0, (), successors(),
        )
        self.assertEqual(dropped.required_factors, ())
        self.assertEqual(dropped.unknown_factors, ())
        self.assertTrue(all(score.value_passed == 0.0 for score in dropped.scores))
        self.assertEqual(shuffled.required_factors, ())
        self.assertEqual(shuffled.unknown_factors, (ALIGN,))
        self.assertTrue(all(score.value_passed == 0.0 for score in shuffled.scores))
        original = wire_factor_demand(book, CROSSING, 3.0, (), successors())
        self.assertAlmostEqual(original.scores[1].value_passed, 3.0)

    def test_unsupported_factor_stays_unknown(self):
        trace = wire_factor_demand(
            ledger(support=0, weight=1.0, confidence=0.0),
            CROSSING, 3.0, (), successors(),
        )
        self.assertEqual(trace.required_factors, ())
        self.assertEqual(trace.unknown_factors, (ALIGN,))
        self.assertTrue(all(score.value_passed == 0.0 for score in trace.scores))
        self.assertEqual(trace.next_queries, ())

    def test_held_factor_is_not_charged_to_the_action(self):
        trace = wire_factor_demand(
            ledger(), CROSSING, 3.0, (ALIGN,), successors(),
        )
        self.assertEqual(trace.required_factors, ())
        self.assertEqual(trace.wired, ())
        self.assertTrue(all(score.value_passed == 0.0 for score in trace.scores))

    def test_two_factors_pass_one_stage_value(self):
        book = ledger(factors=(ALIGN, ALIGN_X), members=(ALIGN, ALIGN_X),
                      weight=1.0, uncertainty=0.0, confidence=0.5)
        both = wire_factor_demand(book, CROSSING, 4.0, (), (
            PredictedSuccessor(1, (ALIGN, ALIGN_X), local_value=0.0),
        ))
        one = wire_factor_demand(book, CROSSING, 4.0, (), (
            PredictedSuccessor(0, (ALIGN,), local_value=0.0),
        ))
        self.assertAlmostEqual(both.scores[0].value_passed, 4.0)
        self.assertEqual(len(both.wired), 2)
        self.assertEqual(
            sum(score.value_passed for score in both.scores), 4.0,
        )
        self.assertAlmostEqual(one.scores[0].value_passed, 0.0)
        self.assertEqual(one.scores[0].unmet, (ALIGN_X,))
        self.assertEqual(one.next_queries, (ALIGN_X,))

    def test_known_factor_passes_the_stage_value_once(self):
        certain = wire_factor_demand(
            ledger(weight=1.0, uncertainty=0.0, confidence=1.0),
            CROSSING, 4.0, (), successors(),
        )
        weak = wire_factor_demand(
            ledger(weight=1.0, uncertainty=0.75, confidence=1.0),
            CROSSING, 4.0, (), successors(),
        )
        none = wire_factor_demand(
            ledger(weight=1.0, uncertainty=1.0, confidence=1.0),
            CROSSING, 4.0, (), successors(),
        )
        self.assertAlmostEqual(certain.required_factors[0].confidence, 1.0)
        self.assertAlmostEqual(certain.scores[1].value_passed, 4.0)
        self.assertAlmostEqual(weak.required_factors[0].confidence, 0.25)
        self.assertAlmostEqual(weak.scores[1].value_passed, 4.0)
        self.assertEqual(none.required_factors, ())
        self.assertEqual(none.unknown_factors, (ALIGN,))
        self.assertAlmostEqual(none.scores[1].value_passed, 0.0)

    def test_no_successor_leaves_the_factor_as_the_next_query(self):
        trace = wire_factor_demand(
            ledger(), CROSSING, 3.0, (), (
                PredictedSuccessor(0, (HEIGHT,), local_value=0.4),
            ),
        )
        self.assertEqual(trace.wired, ())
        self.assertEqual(trace.unmet_factors, (ALIGN,))
        self.assertEqual(trace.next_queries, (ALIGN,))
        self.assertAlmostEqual(trace.scores[0].value_passed, 0.0)

    def test_replay_and_wiring_do_not_write_the_edge_bank_or_planner(self):
        bank = EdgeBank()
        bank.observe_transition(HEIGHT, ALIGN, action=1)
        bank.observe_association(DRIFT, CROSSING)
        before = [
            (edge.source, edge.target, edge.kind, edge.support, edge.weight)
            for edge in bank.edges.values()
        ]
        book = ledger()
        replay_nodes(book, (Frame((ALIGN,), "crossing", vector=(0.0, 0.0, 1.0, 0.0)),))
        wire_factor_demand(book, CROSSING, 3.0, (), successors())
        after = [
            (edge.source, edge.target, edge.kind, edge.support, edge.weight)
            for edge in bank.edges.values()
        ]
        self.assertEqual(before, after)

        system = build_reference_system(LineWalk, SystemConfig(seed=0, horizon=2))
        state = system.state(np.eye(5)[1], np.zeros(0))
        history = np.zeros(0)

        def planned():
            plan = system.planner.plan(
                state, system.world, system.value, system.objective,
                system.action_space, history,
            )
            return plan.first_action, float(plan.cost)

        first = planned()
        wire_factor_demand(book, CROSSING, 3.0, (), successors())
        self.assertEqual(planned(), first)

    def test_scope_and_evidence_contracts_reject_mixed_records(self):
        with self.assertRaises(ValueError):
            ScopedNode(1, "height", "instant", 0, 1, key_signal="drift")
        with self.assertRaises(ValueError):
            ScopedNode(1, "drift", "stage", state_start=0, state_stop=1,
                       key_signal="drift")
        mixed = (
            ScopedNode(1, "height", "instant", 0, 1),
            ScopedNode(2, "drift", "stage", key_signal="drift"),
        )
        with self.assertRaises(ValueError):
            StageLedger(mixed, (Composition(2, (2,), 1, 1.0),), ())
        with self.assertRaises(ValueError):
            replay_nodes(ledger(), (Frame((SPEED,), "drift", vector=(0.0,)),))


if __name__ == "__main__":
    unittest.main()
