"""Context selection must earn its advantage on later, settled predictions."""
import unittest
from copy import deepcopy
from itertools import permutations, product
from random import Random

from core.arch import ResidualRuleSearch
from core.arch.rule_selection import modulated_residuals


WINDOW = 8
MIXED = (False, True) * (WINDOW // 2)


def search(**kwargs):
    return ResidualRuleSearch(window=WINDOW, interval=WINDOW, confirmations=3,
                              context_selection=True, **kwargs)


def train(learner, modes, *, layout="ABM", cues=(False, True), noise=None):
    for mode in modes:
        cue = cues[mode] if noise is None else bool(noise.getrandbits(1))
        values = dict(A=f"a{learner.clock}", B=f"b{learner.clock}", M=cue)
        learner.predict(tuple(values[k] for k in layout), "?", learn=True)
        learner.settle(values["B" if mode else "A"])


class ContextSelectionTests(unittest.TestCase):
    def test_weak_factors_survive_a_single_slot_frontier(self):
        # The only retained standalone operand is x. Its active copy and
        # both factors of its residual must still meet across later windows.
        for order in permutations(range(3)):
            with self.subTest(order=order):
                learner = search(width=1)
                for _ in range(15):
                    for x, u, v in product((3., 4.), (-1., 1.), (-1., 1.)):
                        inputs = tuple((x, u, v)[i] for i in order)
                        learner.predict(inputs, 0., learn=True)
                        learner.settle(x + u * (.03 - .04 * v))
                self.assertEqual(learner.width, 1)
                for u, v in product((.6, -.4), (-.25, .75)):
                    inputs = tuple((3.5, u, v)[i] for i in order)
                    self.assertAlmostEqual(learner.predict(inputs, 0.), 3.5 + u * (.03 - .04 * v))

    def test_pair_budget_rotates_even_with_a_partial_block(self):
        inputs = {f"x{i}": [1., 2., 3.] for i in range(5)}
        seen = []
        # Three blocks per axis, including both orientations and squares.
        for turn in range(9):
            fits = list(modulated_residuals("parent", inputs, [1., 1., 1.],
                                             width=2, turn=turn))
            self.assertLessEqual(len(fits), 4)
            for _, _, (_, source, (_, _, (_, _, factor))) in fits:
                seen.append((source, factor))
        self.assertCountEqual(seen, product(inputs, repeat=2))

    def test_continuous_modulation_under_permutation(self):
        for order in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            rng = Random(735)
            learner = ResidualRuleSearch(window=24, interval=24, context_selection=True)
            for step in range(240):
                x, u, v = rng.uniform(-3, 3), rng.uniform(-1, 1), rng.uniform(-1, 1)
                y = x + u * (.03 - .04 * v)
                inputs = tuple((x, u, v)[i] for i in order)
                if step < 192:
                    learner.predict(inputs, 0., learn=True)
                    learner.settle(y)
                else:
                    self.assertAlmostEqual(learner.predict(inputs, 0.), y)

    def test_type_mismatch_cannot_improve_numeric_loss(self):
        learner = search()
        for flag in MIXED * 4:
            learner.predict((flag,), 0., learn=True)
            learner.settle(10.)
        self.assertFalse(learner.active())

    def test_mixed_start_and_both_stage_orders_under_every_layout(self):
        for layout in permutations("ABM"):
            for first in (None, False, True):
                with self.subTest(layout=layout, first=first):
                    learner = search()
                    if first is not None:
                        for mode in (first, not first):
                            train(learner, [mode] * (3 * WINDOW), layout=layout)
                            values = dict(A="P", B="Q", M=mode)
                            inputs = tuple(values[k] for k in layout)
                            self.assertEqual(learner.predict(inputs, "?"), "Q" if mode else "P")
                    train(learner, MIXED * 3, layout=layout)
                    for mode in (False, True):
                        values = dict(A="U", B="V", M=mode)
                        inputs = tuple(values[k] for k in layout)
                        self.assertEqual(learner.predict(inputs, "?"), "V" if mode else "U")

    def test_selection_is_opt_in(self):
        learner = ResidualRuleSearch(window=WINDOW, interval=WINDOW, confirmations=3)
        train(learner, MIXED * 3)
        outcomes = [learner.predict(("U", "V", mode), "?") for mode in (False, True)]
        self.assertEqual(outcomes[0], outcomes[1])
        self.assertFalse(any(e["expression"].startswith("select(") for e in learner.events))

    def test_numeric_cut_and_string_literal_are_reused_on_new_operands(self):
        cases = [
            ((8., 12.), (10., 10.5)),  # midpoint belongs to the lower side
            (('a"b', "$x0"), ('a"b', "$x0")),
        ]
        for cues, test_cues in cases:
            with self.subTest(cues=cues):
                learner = search()
                train(learner, MIXED * 3, cues=cues)
                self.assertEqual([learner.predict(("U", "V", cue), "?")
                                  for cue in test_cues], ["U", "V"])

    def test_a_branch_can_keep_the_current_baseline(self):
        learner = search()
        for mode in MIXED * 3:
            learner.predict((0.7, mode), 0., learn=True)
            learner.settle(0.7 if mode else 0.)
        self.assertEqual(learner.predict((0.8, True), 0.2), 0.8)
        self.assertEqual(learner.predict((0.8, False), 0.2), 0.2)

    def test_each_confirmation_window_needs_evidence_for_both_branches(self):
        for missing in (False, True):
            pure = (not missing,) * WINDOW
            for first, second in ((MIXED, pure), (pure, MIXED)):
                with self.subTest(missing=missing, first=first):
                    learner = search(trials=1)
                    train(learner, MIXED)
                    self.assertTrue(learner.events[0]["expression"].startswith("select("))
                    train(learner, first + second)
                    self.assertFalse(learner.active())
                    self.assertIn("retired", [e["action"] for e in learner.events])

    def test_roundoff_cannot_supply_evidence_for_an_absent_branch(self):
        learner = search(trials=1)
        for mode in MIXED:
            learner.predict((1., 2., mode), 0., learn=True)
            learner.settle(2. if mode else 1.)
        self.assertTrue(learner.events[0]["expression"].startswith("select("))
        for _ in range(2 * WINDOW):
            learner.predict((1., 2., False), 0., learn=True)
            # Reconstructing loss from gain makes the chosen arm appear
            # very slightly better than itself on this input.
            learner.settle(1.1)
        self.assertFalse(learner.active())

    def test_frozen_queries_preserve_evidence_and_outstanding_forecast(self):
        learner = search()
        train(learner, MIXED * 3)
        learner.predict(("p", "q", True), "?", learn=True)
        pending = learner.pending

        def snapshot():
            return (learner.clock, learner.feedback_count, learner.active(),
                    learner.history, learner.events, learner.library.evidence,
                    learner.recent, learner.increment, learner.branch_gains,
                    len(learner.session.kernel.episodes))

        before = deepcopy(snapshot())
        for mode in MIXED:
            answer = learner.predict(("U", "V", mode), "?")
            self.assertEqual(answer, "V" if mode else "U")
        self.assertEqual(snapshot(), before)
        self.assertIs(learner.pending, pending)
        self.assertEqual(learner.settle("q"), 0.)

    def test_random_cue_does_not_validate_a_lucky_split(self):
        learner = search()
        train(learner, MIXED * 8, noise=Random(7))
        actions = [e["action"] for e in learner.events if e["expression"].startswith("select(")]
        self.assertIn("propose", actions)
        self.assertNotIn("active", actions)

    def test_invalidated_selection_yields_to_the_baseline(self):
        learner = search()
        train(learner, MIXED * 3)
        self.assertEqual(learner.predict(("U", "V", True), "?"), "V")
        for mode in MIXED:
            learner.predict(("U", "V", mode), "?", learn=True)
            learner.settle("?")
        self.assertFalse(learner.active())
        self.assertEqual(learner.predict(("U", "V", True), "?"), "?")
