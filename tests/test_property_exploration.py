"""Distinguish retrieving a hypothesis, lending a slot, and earning credit."""
import pickle
import unittest

import numpy as np

from core.arch.world_rules import WorldRuleBank
from tests.test_property_library import item
from tests.test_world_rule_properties import stream, system


def step(bank, x, a, y, baseline):
    issued = np.array([[baseline, 0.]])
    bank.apply(np.array([x]), [a], issued, learn=True)
    for learner in bank.learners:
        trials = learner.pending[-1]
        properties = sum("property" in r.metadata for r, *_ in trials)
        assert properties <= learner.property_slots
        assert len(trials) - properties <= learner.capacity - learner.property_slots
    assert issued[0, 0] == baseline
    return bank.settle([y, 0.])["selected"].get(0)


class PropertyExplorationTests(unittest.TestCase):
    def test_small_fluctuations_do_not_let_a_fitted_concept_overtake_a_peer(self):
        bank = WorldRuleBank(1, properties=True)
        learner = bank.learners[0]
        for name, slot in (("peer", "x0"), ("concept", "x1")):
            term = ("copy", slot)
            rule = learner._compile(term)
            learner.expressions[rule.rule_id] = term
            rule.status = "active"
            if name == "concept":
                rule.metadata.update(property={}, property_null=("copy", "x0"))
                concept = rule
            learner.recent[rule.rule_id].extend([1.] * learner.window)
        bank.control.trial_version = bank.control.version
        for recent, expected in (([.81, 1.20]*16, 1.), ([1.005]*32, 2.)):
            learner.recent[concept.rule_id].extend(recent)
            frozen = pickle.dumps(learner)
            self.assertEqual(learner.predict((1., 2., 0.), 0.), expected)
            out = np.zeros((1, 1))
            bank.apply(np.array([[1., 2.]]), [0], out)
            self.assertEqual(out[0, 0], expected)
            self.assertEqual(frozen, pickle.dumps(learner))

    def test_known_child_and_better_parent_do_not_hide_an_extension(self):
        for parent in (False, True):
            with self.subTest(parent=parent):
                bank, graph = system("mul")
                for t, (x, a, y) in enumerate(stream("mul", 104), 1):
                    base = 2*x[0]-x[2] + (0.1*(a-1) if parent else 0.)
                    selected = step(bank, x, a, y, base)
                    if t == 32:
                        event = bank.properties.events[0]
                        self.assertEqual(event["property"]["route"], "residual")
                        self.assertEqual(event["property"]["concept"], graph.roots[0])
                        trial = bank.learners[0].library.get_rule(event["rule_id"])
                        self.assertEqual(bank.learners[0].library.evidence_for(trial.rule_id).tries, 0)
                    if 32 <= t < 96:
                        self.assertEqual(trial.status, "candidate")
                    if t >= 97:
                        self.assertAlmostEqual(selected["prediction"], y)
                        self.assertFalse(selected["applied"])

    def test_single_formula_and_validated_root_can_meet_without_a_parent_link(self):
        for kind in ("mul", "gt"):
            with self.subTest(kind=kind):
                _, graph = system(kind)
                bank = WorldRuleBank(2, properties=True, fit_baseline=True)
                props = bank.properties
                child = ("add", ("sub", "x0", "x2"), "x0")
                props.library.remember(item(child), 0, 2, 5)
                self.assertFalse(props.library.extensions(2, 5, 0))
                props.bind_concepts(4, graph)
                for t, (x, a, _) in enumerate(stream(kind, 100), 1):
                    base = 2*x[0]-x[2]
                    feature = x[1]*x[3] if kind == "mul" else float(x[1] > x[3])
                    y = base + .4*feature - .17
                    selected = step(bank, x, a, y, base)
                    if t == 32:
                        trial = props.events[0]
                        self.assertEqual(trial["property"]["route"], "concept")
                        self.assertEqual(trial["property"]["concept"], graph.roots[0])
                        self.assertFalse(props.bindings)
                    if t > 96:
                        self.assertEqual(selected["rule_id"], trial["rule_id"])
                        self.assertAlmostEqual(selected["prediction"], y)
                promoted = next(e for e in props.events if e["action"] == "promote")
                self.assertEqual(promoted["step"], 96)
                self.assertGreater(min(promoted["concept_gains"]), 0.)
                key = trial["property"]["key"]
                for i in range(1, 9):
                    props.library.remember(item(("mul", "x0", float(i)), f"new{i}"), 0, 2, 5)
                preferred = props._associated(bank.learners[0], 5)
                self.assertIn(key, preferred)
                retrieved = props.library.concept_anchors(2, 5, 0, limit=2, turn=5,
                                                         preferred=preferred)
                self.assertEqual(retrieved[0].child, child)
                self.assertFalse(props._associated(bank.learners[1], 5))

    def test_constant_bias_alone_cannot_validate_a_feature(self):
        _, graph = system("mul")
        bank = WorldRuleBank(2, properties=True, fit_baseline=True)
        bank.properties.bind_concepts(4, graph)
        bank.properties.library.remember(item(("copy", "x0")), 0, 2, 5)
        for t, (x, a, _) in enumerate(stream("mul", 96), 1):
            # A small correlation exists only in the discovery prefix.
            offset = .5 + (.01*x[1]*x[3] if t <= 32 else 0.)
            step(bank, x, a, x[0]+offset, x[0])
            if t == 32:
                event = bank.properties.events[0]
                trial = bank.learners[0].library.get_rule(event["rule_id"])
                self.assertIn("property_null", trial.metadata)
        self.assertEqual(trial.status, "retired")
        self.assertGreater(min(trial.metadata["child_gains"]), 0.)
        self.assertLess(min(trial.metadata["concept_gains"]), 0.)

    def test_three_ties_lend_one_slot_and_restore_on_failed_challenge(self):
        for succeeds in (False, True):
            with self.subTest(succeeds=succeeds):
                bank, graph = system("sub")
                learner = bank.learners[0]
                for t, (x, a, y) in enumerate(stream("sub", 224), 1):
                    if t == 97:
                        graph.roots = [graph.add("mul", graph.add("input", value=1),
                                                 graph.add("input", value=3))]
                        bank.properties.bind_concepts(4, graph)
                    if t >= 97:
                        x[1] = -1 if t % 2 else 1
                        x[3] = -1 if t % 4 < 2 else 1
                        a = 2 if t % 8 < 4 else 0
                        scale = x[1]*x[3] if t <= 128 or succeeds else 1.
                        y = 2*x[0]-x[2] + .1*(a-1)*scale
                    selected = step(bank, x, a, y, 0.)
                    if t == 96:
                        self.assertEqual(len([r for r in learner.library.macro_rules()
                                              if "property" in r.metadata and r.status == "active"]), 3)
                    if t == 128:
                        bank = pickle.loads(pickle.dumps(bank))
                        learner = bank.learners[0]
                        challenger, = [r for r in learner.library.macro_rules() if "replaces" in r.metadata]
                        old = learner.library.get_rule(*challenger.metadata["replaces"])
                        self.assertEqual(old.metadata["paused_by"], challenger.rule_id)
                        evidence = learner.library.evidence_for(old.rule_id)
                        tries = evidence.tries
                        self.assertEqual(learner.library.evidence_for(challenger.rule_id).tries, 0)
                    if 128 < t <= 192:
                        self.assertEqual(evidence.tries, tries)
                    if t == 192:
                        self.assertNotIn("paused_by", old.metadata)
                        self.assertEqual(challenger.status, "active" if succeeds else "retired")
                        self.assertEqual(old.status, "retired" if succeeds else "active")
                    if t == 193:
                        self.assertAlmostEqual(selected["prediction"], y)
                        if not succeeds:
                            self.assertEqual(evidence.tries, tries+1)
                    if not succeeds and 192 <= t < 224:
                        self.assertEqual(learner._score(old), 0.)
                        self.assertTrue(old.metadata["resuming"])
                    if not succeeds and t == 224:
                        self.assertNotIn("resuming", old.metadata)
                        self.assertEqual(evidence.tries, tries + 32)
