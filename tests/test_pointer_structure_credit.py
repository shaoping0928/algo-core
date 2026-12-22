import pickle
import unittest
from dataclasses import replace
from unittest.mock import patch

from core.arch import DiscoveryConfig, InternalControlConfig, ReferenceRuleController
from core.arch.internal_ledger import InternalLedger
from probes.structural_memory_probe import controller, episodes, mount, observe


class PointerStructureCreditTests(unittest.TestCase):
    def ready(self, *, delayed=True):
        cfg = replace(controller(True).rules.config, reuse_window=16, evaluation="incremental",
                      discovery=DiscoveryConfig(control=InternalControlConfig(
                          delayed=delayed, log_capacity=4)))
        model = ReferenceRuleController(max_rules=32, path_search=cfg)
        _, shared, transfer, _, _ = episodes(301)
        for example in shared + transfer[:3]:
            observe(model, example)
            self.assertFalse(model.rules.internal_control.credits)
        return model, transfer[3:]

    def test_structural_origin_survives_rotation_and_ledger_eviction(self):
        model, later = self.ready()
        rules = model.rules
        path = next(p for p, s in rules.evidence.items() if s.borrowed and rules.verified(p))
        (root, source), = rules.evidence[path].borrowed_origins
        self.assertEqual((source.step, source.action), (1, "search"))
        self.assertEqual(rules.structure.candidates[root].origin, source)
        # A later registration of the same expression must not acquire
        # credit for the fixed operand that the earlier path actually used.
        rules.structure.candidates[root].origin = None
        model = pickle.loads(pickle.dumps(model))
        for case in later:
            self.assertTrue(observe(model, case)["correct"])
            policy = model.rules.internal_control
            self.assertEqual([(c.step, c.index) for c in policy.credits if c.step <= 6],
                             [(source.step, source.index)])
            self.assertAlmostEqual(sum(e.gain for e in policy.last + policy.credits), 1)
            self.assertTrue(all(c.gain > 0 for c in policy.credits))
            self.assertLessEqual(len(policy.ledger.kernel.episodes), 4)

    def test_no_credit_for_shared_terminal_or_when_disabled(self):
        model, later = self.ready()
        case = later[0]
        rows = (case.rows[0], *((point, case.answer) for point, _ in case.rows[1:]))
        self.assertTrue(observe(model, replace(case, rows=rows))["correct"])
        self.assertFalse(any(c.step <= 6 for c in model.rules.internal_control.credits))
        model, later = self.ready(delayed=False)
        self.assertTrue(observe(model, later[0])["correct"])
        self.assertFalse(model.rules.internal_control.credits)
        self.assertFalse(any(s.origin for s in model.rules.structure.candidates.values()))

    def test_retry_does_not_pay_structure_twice(self):
        model, later = self.ready()
        case = later[0]
        mount(model, case.rows, case.order)
        model.forecast([case.query], learn=True)
        previous = pickle.dumps((model.rules.structure, model.rules.internal_control))
        with patch.object(InternalLedger, "append", side_effect=ValueError):
            with self.assertRaises(ValueError):
                model.observe_result([case.query], case.answer)
        self.assertEqual(previous, pickle.dumps((model.rules.structure, model.rules.internal_control)))
        model.observe_result([case.query], case.answer)
        self.assertEqual(sum(len(s.reuse) for s in model.rules.structure.candidates.values()), 1)
        self.assertEqual(sum(c.step <= 6 for c in model.rules.internal_control.credits), 1)
