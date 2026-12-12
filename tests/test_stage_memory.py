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
from core.arch.stage_memory import (
    StageStep,
    Trajectory,
    admit_signals,
    boundary_separation,
    build_memory,
    expand_for_demand,
    predict_transitions,
    transition_examples,
)


HEIGHT, ALIGN, HAZARD = 0, 1, 2
INSTANTS = (HEIGHT, ALIGN, HAZARD)


def step(height, align, hazard, signals, role="commit"):
    return StageStep(
        ((HEIGHT, height), (ALIGN, align), (HAZARD, hazard)),
        tuple(signals),
        role,
    )


def episode(kind, noisy_label=True):
    if kind == "fail":
        drift = (0.2, 0.0, 0.0)
        later = (0.2, 0.0, 1.0)
        name = "fail"
    else:
        drift = (0.8, 1.0, 0.0)
        later = (0.8, 1.0, 1.0)
        name = "cross"
    steps = [step(0.5, 0.5, 0.5, ())]
    steps.extend(step(*drift, ("drift",)) for _ in range(4))
    if noisy_label:
        steps[2] = step(*drift, ("drift", "tag"))
    steps.extend(step(*later, (name,)) for _ in range(2))
    return Trajectory(tuple(steps))


def split(count=8):
    train = tuple(episode(kind) for kind in ("fail", "cross") for _ in range(count))
    holdout = tuple(episode(kind) for kind in ("fail", "cross") for _ in range(count))
    return train, holdout


class StageMemoryTests(unittest.TestCase):
    def test_transition_signal_uses_own_post_state_even_on_first_frame(self):
        def transition(a, b, on=True):
            return StageStep(((0, a),), ("edge",) if on else (), next_readings=((0, b),))

        def separation(*steps):
            return boundary_separation((Trajectory(steps),), "edge", (0,))

        self.assertEqual(separation(transition(0, 0, False), transition(0, 10)), 10)
        self.assertEqual(separation(transition(0, 10, False), transition(10, 10)), 0)
        self.assertEqual(separation(transition(0, 10), transition(10, 12)), 10)
        self.assertEqual(separation(transition(0, 10), transition(10, 9, False),
                                    transition(9, 7)), 6)

    def test_summary_predicts_the_next_stage_and_the_name_does_not(self):
        train, holdout = split()
        report = predict_transitions(train, holdout, INSTANTS)
        admitted = {cut.key_signal for cut in report.cuts if cut.admitted}
        self.assertEqual(admitted, {"drift", "fail", "cross"})
        tag = next(cut for cut in report.cuts if cut.key_signal == "tag")
        self.assertFalse(tag.admitted)
        self.assertLess(tag.holdout_separation, 0.5)
        cross = next(cut for cut in report.cuts if cut.key_signal == "cross")
        self.assertGreaterEqual(cross.train_separation, 0.5)
        self.assertGreaterEqual(cross.holdout_separation, 0.5)
        self.assertEqual(report.summary_accuracy, 1.0)
        self.assertEqual(report.name_accuracy, 0.5)
        self.assertEqual(report.shuffled_accuracy, 0.0)
        self.assertGreater(report.summary_accuracy, report.name_accuracy)
        self.assertGreater(report.summary_accuracy, report.shuffled_accuracy)

    def test_a_label_without_a_state_change_does_not_become_a_stage(self):
        train, holdout = split()
        cuts = admit_signals(train, holdout, INSTANTS)
        admitted = {
            cut.key_signal: cut.holdout_separation
            for cut in cuts
            if cut.admitted
        }
        memory = build_memory((episode("fail"),), admitted, INSTANTS)
        self.assertEqual(
            [segment.key_signal for segment in memory.segments],
            ["drift", "fail"],
        )
        tagged = Trajectory(tuple(
            step(0.2, 0.0, 0.0, ("tag",)) for _ in range(4)
        ))
        empty = build_memory((tagged,), admitted, INSTANTS)
        self.assertEqual(empty.segments, ())

    def test_holdout_must_repeat_the_cut(self):
        train = (Trajectory((
            step(0.0, 0.0, 0.0, ()),
            step(1.0, 0.0, 0.0, ("spike",)),
            step(1.0, 0.0, 0.0, ("spike",)),
        )),)
        holdout = (Trajectory((
            step(0.0, 0.0, 0.0, ()),
            step(0.0, 0.0, 0.0, ("spike",)),
            step(0.0, 0.0, 0.0, ("spike",)),
        )),)
        cuts = admit_signals(train, holdout, INSTANTS)
        self.assertEqual(len(cuts), 1)
        self.assertGreaterEqual(cuts[0].train_separation, 0.5)
        self.assertEqual(cuts[0].holdout_separation, 0.0)
        self.assertFalse(cuts[0].admitted)
        memory = build_memory(holdout, {}, INSTANTS)
        self.assertEqual(memory.segments, ())

    def test_unread_children_stay_closed_until_a_demand_names_them(self):
        train, holdout = split(1)
        cuts = admit_signals(train, holdout, INSTANTS)
        admitted = {
            cut.key_signal: cut.holdout_separation
            for cut in cuts
            if cut.admitted
        }
        memory = build_memory((episode("cross", noisy_label=False),), admitted, INSTANTS)
        closed = memory.read(0)
        self.assertEqual(closed.key_signal, "drift")
        self.assertEqual(closed.expanded, ())
        self.assertEqual(closed.summary, (0.8, 1.0, 0.0))
        named = memory.read(0, (ALIGN,))
        self.assertEqual(named.expanded, ((ALIGN, 1.0),))
        siblings = memory.read(0, (HEIGHT, HAZARD))
        self.assertEqual(siblings.expanded, ((HEIGHT, 0.8), (HAZARD, 0.0)))
        self.assertNotIn(ALIGN, [node_id for node_id, _value in siblings.expanded])
        self.assertEqual(memory.read(0, (99,)).expanded, ())

    def test_factor_demand_opens_only_the_required_child(self):
        nodes = (
            ScopedNode(HEIGHT, "height", "instant", 0, 1),
            ScopedNode(ALIGN, "align", "instant", 1, 2),
            ScopedNode(HAZARD, "hazard", "instant", 2, 3),
            ScopedNode(4, "drift", "stage", key_signal="drift"),
            ScopedNode(5, "cross", "stage", key_signal="cross"),
        )
        book = StageLedger(
            nodes,
            (Composition(5, (ALIGN,), 4, 0.8),),
            (StageLink(4, 5, (ALIGN,), 4, 0.9, 0.0),),
        )
        successors = (
            PredictedSuccessor(0, (HEIGHT,), 1.0),
            PredictedSuccessor(1, (HEIGHT, ALIGN), 0.2),
        )
        memory = build_memory(
            (episode("cross", noisy_label=False),),
            {"drift": 1.0, "cross": 1.0},
            INSTANTS,
        )
        opened = expand_for_demand(
            memory, 0, wire_factor_demand(book, 5, 3.0, (), successors),
        )
        self.assertEqual(opened.expanded, ((ALIGN, 1.0),))
        closed = expand_for_demand(
            memory, 0,
            wire_factor_demand(book.without_factor(ALIGN), 5, 3.0, (), successors),
        )
        self.assertEqual(closed.expanded, ())

    def test_mixed_stage_is_not_a_transition_source(self):
        steps = [step(0.5, 0.5, 0.5, ())]
        steps.extend((
            step(0.5, 0.0, 0.0, ("drift",)),
            step(0.5, 1.0, 0.0, ("drift",)),
            step(0.5, 0.0, 0.0, ("drift",)),
            step(0.5, 1.0, 0.0, ("drift",)),
        ))
        steps.extend(step(0.5, 1.0, 1.0, ("cross",)) for _ in range(2))
        rows = transition_examples(
            (Trajectory(tuple(steps)),),
            {"drift": 1.0, "cross": 1.0},
            INSTANTS,
        )
        self.assertEqual(rows, ())
        memory = build_memory(
            (Trajectory(tuple(steps)),),
            {"drift": 1.0, "cross": 1.0},
            INSTANTS,
        )
        self.assertFalse(memory.segments[0].homogeneous)

    def test_imagined_and_censored_steps_do_not_enter_the_summary(self):
        clean = episode("fail", noisy_label=False)
        steps = list(clean.steps)
        steps.insert(2, step(9.0, 9.0, 9.0, ("cross", "tag"), role="imagined"))
        steps.insert(3, step(8.0, 8.0, 8.0, ("fail",), role="censored"))
        memory = build_memory(
            (Trajectory(tuple(steps)),),
            {"drift": 1.0, "fail": 1.0, "cross": 1.0},
            INSTANTS,
        )
        clean_memory = build_memory(
            (clean,), {"drift": 1.0, "fail": 1.0}, INSTANTS,
        )
        self.assertEqual(
            [segment.key_signal for segment in memory.segments],
            ["drift", "fail"],
        )
        self.assertEqual(memory.segments[0].summary, clean_memory.segments[0].summary)
        self.assertEqual(memory.read(0, INSTANTS).expanded, (
            (HEIGHT, 0.2), (ALIGN, 0.0), (HAZARD, 0.0),
        ))

    def test_memory_does_not_write_the_edge_bank(self):
        bank = EdgeBank()
        bank.observe_transition(HEIGHT, ALIGN, action=1)
        before = [
            (edge.source, edge.target, edge.support)
            for edge in bank.edges.values()
        ]
        train, holdout = split(2)
        predict_transitions(train, holdout, INSTANTS)
        after = [
            (edge.source, edge.target, edge.support)
            for edge in bank.edges.values()
        ]
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
