import pickle
import unittest
from dataclasses import replace

from core.arch import PointerPath, PointerSearchConfig
from probes.relay_retention_probe import episodes, learner, observe
from probes.structural_memory_probe import mount


class RelayRetentionTests(unittest.TestCase):
    def ready(self, window=16):
        _, shared, transfer, _, _ = episodes(1001)
        host = learner(3, window)
        for case in shared + transfer[:3]:
            observe(host, case)
        rules = host.rules
        bank = rules.structure
        self.assertFalse(any(stat.reuse for stat in bank.candidates.values()))
        paths = [p for p in rules.evidence if rules.verified(p)]
        self.assertEqual(len(paths), 2)
        return host, paths, transfer[3:]

    def test_only_the_common_borrowed_operand_gets_one_update(self):
        host, paths, later = self.ready()
        rules = host.rules
        bank = rules.structure
        root, = rules.evidence[paths[0]].borrowed
        self.assertEqual(rules.evidence[paths[1]].borrowed, (root,))
        self.assertEqual(rules.concepts.nodes[root]["op"], "mul")
        for step, case in enumerate(later, 1):
            observe(host, case)
            self.assertEqual(bank.candidates[root].balance, step)
            self.assertEqual(sum(len(s.reuse) for s in bank.candidates.values()), step)
        self.assertFalse(set(bank.roots).intersection(rules.concepts.roots))
        self.assertFalse(set(rules.concepts.nodes[root]["children"]) &
                         {k for k, stat in bank.candidates.items() if stat.reuse})

    def test_independent_vote_or_baseline_or_indistinguishable_outcomes(self):
        host, paths, later = self.ready()
        rules = host.rules
        saved = rules.evidence[paths[0]].borrowed
        rules.evidence[paths[0]].borrowed = ()
        observe(host, later[0])
        rules.evidence[paths[0]].borrowed = saved
        c = later[1]
        mount(host, c.rows, c.order)
        prediction = host.forecast([c.query], baseline=c.answer, learn=True)
        self.assertIsNotNone(prediction.path)
        host.observe_result([c.query], c.answer)
        c = later[2]
        rows = (c.rows[0], *((point, c.answer) for point, _ in c.rows[1:]))
        self.assertTrue(observe(host, replace(c, rows=rows))["correct"])
        self.assertFalse(any(s.reuse for s in rules.structure.candidates.values()))

    def test_arbitration_credit_depends_on_result_without_borrowed_operand(self):
        # Two verified paths agree on the answer. The one-hop path instead
        # predicts the intermediate point. Vary the strength of an independent
        # answer vote while keeping the winner and the actual records fixed.
        for independent, opponent, credit in (
            (None, (3, 1), 1),   # only the two borrowed votes give the answer
            ((2, 0), (3, 1), 0),  # the independent answer still wins
            ((3, 1), (5, 1), 1),  # the independent answer would lose
            ((2, 0), (2, 0), 1),  # removing the second vote would force a tie
        ):
            with self.subTest(independent=independent, opponent=opponent):
                host, paths, later = self.ready()
                rules = host.rules
                rules.config = replace(rules.config, reliability_arbitration=True)
                stat = rules.evidence[paths[0]]
                root, = stat.borrowed
                if independent is not None:
                    rules.evidence[paths[1]] = replace(
                        stat, hits=independent[0], misses=independent[1], borrowed=())
                direct = PointerPath(-1, (1,))
                rules.evidence[direct] = replace(
                    stat, hits=opponent[0], misses=opponent[1], borrowed=())
                c = later[0]
                mount(host, c.rows, c.order)
                pred = host.forecast([c.query], learn=True)
                self.assertEqual(pred.value, c.answer)
                self.assertEqual(pred.reason, "arbitrated")
                self.assertNotEqual(rules.pending[3][direct], pred.value)
                self.assertEqual(rules.structure.candidates[root].balance, 0)
                host.observe_result([c.query], c.answer)
                self.assertEqual(rules.structure.candidates[root].balance, credit)
                self.assertEqual(rules.evidence[direct].misses, opponent[1] + 1)

    def test_arbitration_removes_opposing_vote_that_uses_same_operand(self):
        host, paths, later = self.ready()
        rules = host.rules
        rules.config = replace(rules.config, reliability_arbitration=True)
        stat = rules.evidence[paths[0]]
        root, = stat.borrowed
        # First and second ranked votes need the same operand but disagree.
        # Removing both leaves the independent third vote giving the same answer.
        direct = PointerPath(-1, (1,))
        rules.evidence[direct] = replace(stat, hits=5, misses=1)
        rules.evidence[paths[1]] = replace(stat, hits=3, misses=1, borrowed=())
        c = later[0]
        mount(host, c.rows, c.order)
        pred = host.forecast([c.query], learn=True)
        self.assertEqual(pred.reason, "arbitrated")
        self.assertEqual(pred.path, paths[0])
        host.observe_result([c.query], c.answer)
        self.assertFalse(rules.structure.candidates[root].reuse)

    def test_arbitration_miss_is_charged_to_the_pre_feedback_winner(self):
        host, paths, later = self.ready()
        rules = host.rules
        rules.config = replace(rules.config, reliability_arbitration=True)
        stat = rules.evidence[paths[0]]
        root, = stat.borrowed
        direct = PointerPath(-1, (1,))
        rules.evidence[direct] = replace(stat, hits=5, misses=1, borrowed=())
        c = later[0]
        mount(host, c.rows, c.order)
        pred = host.forecast([c.query], learn=True)
        self.assertEqual(pred.reason, "arbitrated")
        self.assertEqual(pred.value, c.answer)
        host.observe_result([c.query], rules.pending[3][direct])
        self.assertFalse(rules.verified(paths[0]))
        self.assertEqual(rules.structure.candidates[root].balance, -1)

    def test_miss_expiry_cancellation_and_frozen_reads(self):
        host, paths, later = self.ready(window=2)
        rules = host.rules
        root, = rules.evidence[paths[0]].borrowed
        stat = rules.structure.candidates[root]
        observe(host, later[0])
        c = later[1]
        mount(host, c.rows, c.order)
        before = pickle.dumps(rules)
        self.assertEqual(host.predict([c.query]), c.answer)
        host.forecast([c.query], learn=True)
        host.begin_episode()
        self.assertEqual(before, pickle.dumps(rules))
        observe(host, replace(c, answer=-10))
        self.assertEqual([v for _, v in stat.reuse], [1, -1])
        self.assertEqual(stat.balance, 0)
        for expected in (-1, 0):
            host.begin_episode()
            host.forecast([1], learn=True)
            host.observe_result([1], 2)
            self.assertEqual(stat.balance, expected)

    def test_coverage_and_rotation_stay_inside_both_budgets(self):
        host = learner(3, 16, "rotate")
        _, shared, transfer, _, _ = episodes(1201)
        for c in shared + transfer + episodes(10201)[1]:
            step = observe(host, c)
            self.assertLessEqual(step["terms"], 400)
            self.assertLessEqual(step["operands"], 3)
            self.assertLessEqual(len(host.rules.structure.candidates), 32)
        self.assertTrue(any(stat.balance for stat in host.rules.structure.candidates.values()))

    def test_invalid_configs(self):
        for fields in (dict(reuse_window=True), dict(reuse_window=-1),
                       dict(reuse_window=2), dict(structure_search="unknown"),
                       dict(structure_search="rotate")):
            with self.assertRaises(ValueError):
                PointerSearchConfig(**fields)
