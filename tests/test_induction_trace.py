"""Search receipts describe the work actually done on the discovery prefix."""
from itertools import product
import json
from random import Random
import unittest

from core.arch.runtime_induction import InductionTrace, evaluate, induce


class InductionTraceTests(unittest.TestCase):
    def setUp(self):
        self.trace = InductionTrace()

    def audit(self, rows, limit=256):
        expected = induce(rows, limit=limit)
        result = induce(iter(rows), limit=limit, trace=self.trace)
        self.assertEqual(result, expected)
        info = self.trace.summary()
        json.dumps(info, allow_nan=False)
        self.assertLessEqual(len(info["attempts"]), limit)
        self.assertEqual(info["admitted"], len(info["columns"]))
        self.assertEqual(result is not None, info["status"] == "accepted")
        return info

    def test_reads_follow_only_the_visited_branch_including_misses(self):
        term = ("select", ("node", "q"), ("add", ("node", "x"), ("const", 1)), ("node", "y"))
        for values, answer, names in (
            (dict(q=True, x=4, y=7), 5, {"q", "x"}),
            (dict(q=False, x=4), None, {"q", "y"}),
            (dict(x=4, y=7), None, {"q"}),
        ):
            reads = set()
            self.assertEqual(evaluate(term, values, reads=reads), answer)
            self.assertEqual(reads, names)

    def test_eligible_admitted_and_attempted_are_separate(self):
        rows = [({"a": a, "b": 20*b, "c": 5, "d": a if i else True}, a + 20*b)
                for i, (a, b) in enumerate(list(product((-1, 1), repeat=2)) * 4)]
        clipped = self.audit(rows, limit=2)
        self.assertEqual((clipped["visible"], clipped["eligible"], clipped["admitted"]), (4, 3, 2))
        self.assertEqual(clipped["columns"], ["b", "a"])
        self.assertEqual(clipped["attempts"], (("node", "b"), ("node", "a")))
        full = self.audit(rows)
        self.assertEqual(full["winner"], ("add", ("node", "b"), ("node", "a")))
        self.assertEqual(full["attempts"][-1], full["winner"])
        self.assertEqual(len(full["attempts"]), 10)
        self.assertEqual(full["invalid"], 0)
        full["columns"].clear()
        self.assertEqual(self.trace.summary()["columns"], ["b", "a", "c"])
        self.assertEqual(clipped["columns"], ["b", "a"])

    def test_validation_cannot_change_discovery_or_rescue_an_untried_term(self):
        block = [({"a": v, "b": v}, v) for v in (1, -1) * 2]
        good = self.audit(block * 4)
        bad = self.audit(block * 3 + [({"a": -v, "b": v}, v) for _, v in block])
        missing = self.audit(block * 3 + [({"b": v}, v) for _, v in block])
        for info in (good, bad, missing):
            self.assertEqual(info["columns"], ["a", "b"])
            self.assertEqual(info["attempts"], (("node", "a"),))
            self.assertEqual(info["winner"], ("node", "a"))
        self.assertEqual((good["status"], good["gain"]), ("accepted", 4.))
        self.assertEqual((bad["status"], bad["gain"]), ("rejected", -12.))
        self.assertEqual((missing["status"], missing["gain"]), ("rejected", None))

    def test_invalid_attempts_consume_budget(self):
        rows = [({"a": a, "b": b}, y) for a, b, y in product((0, 1), (0, 1), (-1, 1))] * 4
        info = self.audit(rows, limit=24)
        self.assertEqual(info["status"], "no_gain")
        self.assertEqual(info["attempts"][10:12], (("div", ("node", "a"), ("node", "b")),
                                                    ("div", ("node", "b"), ("node", "a"))))
        invalid = [term for term in info["attempts"] if any(evaluate(term, x) is None for x, _ in rows)]
        self.assertGreaterEqual(len(invalid), 2)
        self.assertEqual(info["invalid"], len(invalid))

    def test_wide_search_has_104_direct_cross_column_attempts(self):
        rng = Random(101)
        rows = [({k: rng.random() for k in "abcdefgh"}, rng.random()) for _ in range(32)]
        info = self.audit(rows)
        cross = [term for term in info["attempts"] if term[0] in ("add", "mul", "sub", "div")
                 and term[1][0] == term[2][0] == "node" and term[1] != term[2]]
        self.assertEqual(len(cross), 104)
        self.assertEqual(sum(term[0] == "add" for term in cross), 18)

    def test_conditional_and_composed_winners_are_recorded(self):
        cut = self.audit([({"x": v}, 1 if v else -1) for v in (True, False) * 8])
        self.assertEqual(cut["winner"][0], "select")
        self.assertIn(cut["winner"], cut["attempts"])
        rng = Random(812)
        rows = [dict(a=rng.randrange(-8, 8), b=rng.randrange(1, 12), c=rng.randrange(-8, 8))
                for _ in range(36)]
        info = self.audit([(x, (x["a"] + x["b"]) * x["c"]) for x in rows])
        self.assertEqual(info["winner"][0], "mul")
        self.assertIn("add", [t[0] for t in info["winner"][1:]])
        self.assertEqual(info["attempts"][-1], info["winner"])

    def test_arithmetic_failure_and_skips_reset_all_evidence(self):
        error = self.audit([({"x": v * 1e120}, v) for v in (1, -1) * 8])
        self.assertEqual(error["status"], "arithmetic_error")
        self.assertEqual(error["attempts"][-1][0], "mul")
        self.assertEqual(error["invalid"], 1)
        for rows, reason in (([], "insufficient_facts"), ([({}, 1)] * 4, "constant_target"),
                             ([({}, float("inf"))] * 4, "invalid_target")):
            info = self.audit(rows)
            self.assertEqual(info["status"], reason)
            self.assertEqual(info["invalid"], 0)
            self.assertEqual(info["attempts"], ())
            self.assertIsNone(info["winner"])
            self.assertIsNone(info["gain"])
