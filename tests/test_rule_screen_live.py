import pickle
import unittest
from itertools import product

import numpy as np

from core.arch.residual_search import ResidualRuleSearch
from core.arch.rule_quick_screen import Ticket, band
from core.arch.rule_selection import propose_selection
from core.arch.world_rules import WorldRuleBank


GUARD = ("select", ("le", "x0", 0.), "x1", "baseline")


def step(learner, inputs, actual):
    learner.predict(inputs, 0., learn=True)
    return learner.settle(actual)


class LiveScreenTests(unittest.TestCase):
    def learner(self, **kwargs):
        return ResidualRuleSearch(quick_screen=True, context_selection=True,
                                  window=8, interval=1000, **kwargs)

    def test_rare_route_is_a_single_extra_proposal_not_the_ordinary_winner(self):
        columns = {"x0": [float(i) for i in range(8)]}
        gains = {("copy", "x0"): [8., -1., -1., -1., -1., -1., -1., -1.]}
        args = dict(width=2, minimum=3, incumbent=0.)
        old = propose_selection(columns, gains, **args)
        rare = []
        current = propose_selection(columns, gains, rare=rare, **args)
        self.assertEqual(old, current)
        self.assertEqual(current[1], ("le", "x0", 2.5))
        self.assertEqual(len(rare), 1)
        self.assertEqual(rare[0][1], ("le", "x0", .5))

    def test_history_is_disjoint_and_refit_expires_evidence(self):
        learner = self.learner()
        screen = learner.quick_screen
        for y in [1.]*8 + [0.]*8:
            step(learner, (1.,), y)
        ticket = screen.ticket(learner, ("copy", "x0"), 9.)
        self.assertEqual(ticket.past, "positive")
        screen.batch.append(ticket)
        self.assertEqual(learner.available_slots(), learner.capacity-1)
        screen.refit()
        self.assertEqual(learner.available_slots(), learner.capacity)
        self.assertFalse(screen.batch)
        self.assertEqual(screen.ticket(learner, ticket.term, 1.).past, "unavailable")
        self.assertEqual(band([(0., 0., True)]), "tie")
        self.assertEqual(band([(0., -1., False)]), "inactive")
        self.assertEqual(band([(1., -.1, True)]), "negative")

    def test_reordering_earns_no_validation_or_prediction_rights(self):
        learner = self.learner()
        screen = learner.quick_screen
        screen.batch.extend([Ticket(("copy", "x0"), 0, 2., "positive"),
                             Ticket(("copy", "x1"), 0, 1., "unavailable")])
        for _ in range(8):
            step(learner, (-1., 1.), 1.)
        winner, = learner.library.macro_rules()
        self.assertEqual(learner.expressions[winner.rule_id], ("copy", "x1"))
        self.assertEqual(screen.stats["reranked"], 1)
        self.assertEqual(learner.library.evidence_for(winner.rule_id).tries, 0)
        self.assertEqual(learner.feedback_count, 0)
        for _ in range(15):
            step(learner, (-1., 1.), 1.)
        self.assertEqual(winner.status, "candidate")
        self.assertEqual(learner.predict((-1., 1.), 0.), 0.)
        step(learner, (-1., 1.), 1.)
        self.assertEqual(winner.status, "active")
        self.assertEqual(learner.predict((-1., 1.), 0.), 1.)

    def test_sleep_wake_and_repark_do_not_double_count_or_refresh_age(self):
        learner = self.learner()
        screen = learner.quick_screen
        screen.batch.append(Ticket(GUARD, 0, 1., "inactive"))
        # Vary the quiet context so no arithmetic alias exactly matches
        # the guard on the discovery window.
        for i in range(15):
            step(learner, (1.+i*.137, 2.+(i%5)*.5), 0.)
        self.assertFalse(learner.expressions)
        self.assertFalse(screen.ready())
        before = pickle.dumps(screen)
        self.assertEqual(learner.predict((-1., 2.), 0.), 0.)
        self.assertEqual(before, pickle.dumps(screen))
        step(learner, (-1., 2.), 2.)
        self.assertEqual(len(screen.ready()), 1)
        self.assertEqual(learner.feedback_count, 0)
        learner._search()
        self.assertEqual(screen.stats["wake"], 1)
        trial, = [r for r in learner.library.macro_rules() if learner.expressions[r.rule_id] == GUARD]
        self.assertEqual(learner.library.evidence_for(trial.rule_id).tries, 0)
        for _ in range(16):
            step(learner, (1., 2.), 0.)
        self.assertEqual(trial.status, "retired")
        self.assertEqual(screen.waiting[GUARD].born, 0)
        self.assertFalse(screen.ready())
        step(learner, (-1., 2.), 2.)
        self.assertTrue(screen.ready())
        while learner.clock < screen.ttl:
            step(learner, (1., 2.), 0.)
        self.assertNotIn(GUARD, screen.waiting)

    def test_matching_incumbent_does_not_spend_another_slot(self):
        learner = self.learner()
        screen = learner.quick_screen
        screen.park(Ticket(GUARD, 0, 1., "unavailable"), 0)
        for _ in range(7):
            step(learner, (1., 2.), 0.)
        step(learner, (-1., 2.), 2.)
        learner._search()
        expressions = list(learner.expressions.values()) + [t.term for t in screen.batch]
        predictions = [tuple(learner._evaluate(t, f) for f in learner.history) for t in expressions]
        self.assertEqual(len(predictions), len(set(predictions)))
        self.assertEqual(predictions.count((0.,)*7+(2.,)), 1)

    def test_counterexamples_only_consume_matching_opportunities(self):
        learner = self.learner()
        screen = learner.quick_screen
        screen.park(Ticket(GUARD, 0, 1., "inactive"), 0)
        for _ in range(8):
            step(learner, (1., 2.), 0.)
            self.assertIn(GUARD, screen.waiting)
            step(learner, (-1., 2.), 0.)
        self.assertNotIn(GUARD, screen.waiting)
        self.assertEqual(screen.stats["guard_worsened"], 8)
        self.assertEqual(screen.stats["released"], 1)
        self.assertEqual(learner.feedback_count, 0)

    def test_atomic_validation_and_cancel(self):
        bank = WorldRuleBank(2, quick_screen=True)
        for learner in bank.learners:
            learner.quick_screen.batch.append(Ticket(("copy", "x0"), 0, 1., "inactive"))
        bank.apply(np.array([[2., 0.]]), (0,), np.zeros((1, 2)), learn=True)
        bank.learners[1].loss = lambda x, y: np.nan if x == 2. else 0.
        with self.assertRaisesRegex(ValueError, "non-finite"):
            bank.settle([1., 2.])
        for learner in bank.learners:
            self.assertEqual(learner.clock, 0)
            self.assertFalse(learner.quick_screen.pending)
            self.assertFalse(learner.quick_screen.batch[0].outcomes)
            self.assertFalse(learner.quick_screen.history)

    def test_no_cross_version_promotion(self):
        learner = self.learner()
        learner._issue_screened(Ticket(("copy", "x0"), 0, 1., "positive"), "issued")
        for _ in range(8):
            step(learner, (1.,), 1.)
        learner.quick_screen.refit()
        for _ in range(8):
            step(learner, (1.,), 1.)
        self.assertFalse(learner.active())

    def test_end_to_end_keeps_budget_and_can_still_learn(self):
        learner = ResidualRuleSearch(window=8, interval=8, width=3, trials=3, confirmations=2,
                                     context_selection=True, quick_screen=True)
        for _ in range(10):
            for x, y, z in product((4., 6.), (.85, 1.15), (1., -1.)):
                step(learner, (x, y, z), x*y)
                self.assertGreaterEqual(learner.available_slots(), 0)
                self.assertLessEqual(learner.serial+bool(learner.quick_screen.batch),
                                     learner.clock//learner.interval*learner.trials)
        self.assertTrue(learner.quick_screen.stats["batches"])
        self.assertAlmostEqual(learner.predict((7., .5, 1.), 0.), 3.5)
