"""Rule syntax has the same cost before eviction and after a cold restore."""
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from core.arch import ExperienceTree
from core.arch.rule_budget import fits_rule_budget, rule_steps
from core.arch.rule_sharing import _decode, encode_term
from core.arch.world_rules import WorldRuleBank
from tests.test_world_rule_properties import stream, system
from tests.test_world_rule_sharing import factual


class RuleBudgetTests(unittest.TestCase):
    def test_equal_terms_share_steps_but_close_coefficients_do_not(self):
        def branch(offset):
            term = ("add", "x0", offset)
            for _ in range(3):
                term = ("sub", term, term)
            return term

        shared = branch(.1)
        # JSON erases object identities. The 15 expanded operations are
        # four exact definitions, so they can be recompiled from scratch.
        decoded = _decode(json.loads(json.dumps(shared)), 1)
        self.assertEqual(decoded, shared)
        self.assertEqual(rule_steps(decoded), 4)
        distinct = ("add", shared, branch(.10000000001))
        self.assertEqual(rule_steps(distinct), 9)
        self.assertFalse(fits_rule_budget(distinct, 4))
        with self.assertRaisesRegex(ValueError, "step budget"):
            _decode(encode_term(distinct), 1)

    def test_shared_reads_consume_one_hop(self):
        term = ("add", ("read", "x0"), ("read", "x0"))
        self.assertTrue(fits_rule_budget(term, 1))
        self.assertFalse(fits_rule_budget(("read", term), 1))

    def test_raw_tree_limits_and_invalid_predicate_apply_before_deduplication(self):
        wide, predicate = "x0", None
        for _ in range(8):
            wide, predicate = (["select", predicate, wide, wide] if predicate else ["copy", wide],
                               ["le", wide, wide])
        cyclic = ["copy"]
        cyclic.append(cyclic)
        for term in (wide, cyclic, ["select", ["copy", "x0"], "x0", "x0"]):
            with self.assertRaises(ValueError):
                _decode(term, 1)

    def test_shared_branch_recall_requires_two_new_windows(self):
        source, _ = system("gt")
        tree = ExperienceTree(frame_window=2)
        for x, action, y in stream("gt", 104):
            used = factual(source, x, action, [y, 0.], tree)
        term = _decode(used[0]["term"], 5)
        self.assertEqual(term[0], "select")
        self.assertEqual(rule_steps(term), 8)
        item = source.learners[0].archive.entries[term]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tree.json"
            tree.save(path)
            tree = ExperienceTree.load(path)
        for cold in (False, True):
            with self.subTest(cold=cold):
                bank = WorldRuleBank(2, share=True)
                learner = bank.learners[0]
                # The stored version predates the recipient's discovery.
                for _ in range(128):
                    factual(bank, x, action, [0., 0.])
                if not cold:
                    learner.archive.entries[term] = item
                for i, (x, action, y) in enumerate(islice(stream("gt", 201), 104, None), 1):
                    used = factual(bank, x, action, [y, 0.], tree if cold else None)
                    if i == 32:
                        trial, = (r for r in learner.library.macro_rules()
                                  if learner.expressions[r.rule_id] == term)
                        self.assertEqual(len(trial.steps), 8)
                        self.assertEqual(learner.library.evidence_for(trial.rule_id).tries, 0)
                    if 32 <= i < 96:
                        self.assertEqual(trial.status, "candidate")
                    if i == 96:
                        self.assertEqual(trial.status, "active")
                self.assertEqual(used[0]["recall"]["source"], list(item.source))
                self.assertEqual("source_frame" in used[0]["recall"], cold)
                self.assertEqual(used[0]["prediction"], y)
                self.assertFalse(used[0]["applied"])
