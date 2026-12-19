"""Property memory in the factual path, including delayed disambiguation."""
from copy import deepcopy
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from core.arch import ExperienceTree, Signal, SystemConfig, Transition, build_search_system
from core.arch.concepts import ConceptGraph
from core.arch.property_library import PropertyLibrary
from core.arch.world_rules import WorldRuleBank
from tests.test_arch_concepts import NestedStream
from tests.test_property_library import item


def source():
    library = PropertyLibrary()
    p = ("add", ("sub", "x0", "x1"), "x0")
    extension = ("add", p, ("add", -.1, ("mul", .1, "x2")))
    library.remember(item(p, "r0", step=96), 0, 1, 3)
    library.remember(item(extension, "r1", step=160), 0, 1, 3)
    return library


def system(kind):
    bank = WorldRuleBank(2, properties=True, fit_baseline=True)
    bank.import_properties(source())
    graph = ConceptGraph()
    a, b = (graph.add("input", value=i) for i in (1, 3))
    graph.roots = [graph.add(kind, a, b)]
    if kind != "sub":
        bank.properties.bind_concepts(4, graph)
    return bank, graph


def stream(kind, count):
    rng = np.random.default_rng(101)
    for t in range(1, count+1):
        x = rng.uniform(.5, 1.5, 4)
        if kind == "sub":
            x[1] = x[3] = -1. if t in (97, 98, 137) else 1.
            factor, action = x[1], 0
        else:
            factor = x[1] > x[3] if kind == "gt" else x[1]*x[3]
            action = int(rng.choice([0, 2]))
        yield x, action, float(2*x[0] - x[2] + .1*(action-1)*factor)


def observe(bank, x, a, y):
    deployed = np.zeros((1, 2))
    bank.apply(np.array([x]), [a], deployed, learn=True)
    assert not deployed.any()
    return bank.settle([y, 0.])


class WorldPropertyTests(unittest.TestCase):
    def test_equal_predictions_from_distinct_extensions_are_not_merged(self):
        bank = WorldRuleBank(1, properties=True)
        lib = PropertyLibrary()
        child = ("copy", "x0")
        a = ("add", child, .25)
        b = ("add", child, ("add", .25, ("mul", "x1", ("sub", "x1", 1.))))
        for i, term in enumerate((child, a, b)):
            lib.remember(item(term, f"source{i}"), 0, 1, 2)
        bank.import_properties(lib)
        for t in range(32):
            bank.apply(np.array([[float(t+2)]]), [t % 2], np.zeros((1, 1)), learn=True)
            bank.settle([t+2.25])
        offered = {e["term"] for e in bank.properties.events if e["action"] == "propose"}
        self.assertTrue({a, b} <= offered)

    def test_action_only_input_cannot_be_interpreted_as_observation_history(self):
        bank = WorldRuleBank(1, properties=True)
        for t in range(96):
            bank.apply(np.empty((1, 0)), [t % 2], np.zeros((1, 1)), learn=True)
            bank.settle([1.])
        self.assertEqual(bank.learners[0].clock, 96)
        self.assertEqual(bank.properties.library.summary()["nodes"], 0)

    def test_preserve_independently_verified_ties_across_a_late_difference(self):
        bank, _ = system("sub")
        m = bank.learners[0]
        local = WorldRuleBank(2, review=True, fit_baseline=True)
        for tick, (x, a, y) in enumerate(stream("sub", 137), 1):
            report = observe(bank, x, a, y)
            if tick <= 96:
                self.assertEqual(report["selected"], observe(local, x, a, y)["selected"])
            if tick == 32:
                pending = [r for r in m.library.macro_rules() if "property" in r.metadata]
                self.assertEqual(len(pending), 3)
                self.assertTrue(all(m.library.evidence_for(r.rule_id).tries == 0 for r in pending))
                self.assertTrue(set(local.learners[0].expressions.values()) <= set(m.expressions.values()))
            if tick == 95:
                self.assertTrue(all(r.status == "candidate" for r in pending))
            if tick == 96:
                self.assertTrue(all(r.status == "active" for r in pending))
            if tick == 97:
                self.assertNotAlmostEqual(report["selected"][0]["prediction"], y)
                self.assertEqual(bank.properties.events[-1]["action"], "diverge")
            if tick in (98, 137):
                selected = report["selected"][0]
                self.assertAlmostEqual(selected["prediction"], y)
                self.assertTrue(selected["property"]["modified"])
                self.assertFalse(selected["applied"])
        # The authorized batch path and scalar path use the same tie break.
        self.assertFalse(bank.control.allowed())
        snapshot = pickle.dumps(bank.learners)
        out = np.zeros((1, 2))
        bank.apply(np.asarray([x]), [a], out)
        self.assertFalse(out.any())
        bank.control.trial_version = bank.control.version
        bank.apply(np.asarray([x]), [a], out)
        self.assertAlmostEqual(out[0, 0], m.predict((*x, float(a)), 0.))
        self.assertAlmostEqual(out[0, 0], y)
        self.assertEqual(snapshot, pickle.dumps(bank.learners))

    def test_pin_numeric_and_boolean_roots_and_rebuild_fact_links(self):
        for kind in ("mul", "gt"):
            with self.subTest(kind=kind):
                bank, graph = system(kind)
                root, = graph.roots
                tree = ExperienceTree(frame_window=2)
                for tick, (x, a, y) in enumerate(stream(kind, 104), 1):
                    report = observe(bank, x, a, y)
                    if tick == 32:
                        # Live feature turnover cannot change a trial's inputs.
                        bank.properties.bind_concepts(4)
                        graph.nodes.clear()
                    tree.append(Transition(x[:2], a, np.asarray([y, 0.]), Signal(done=True),
                                           episode=tick-1, step=0, info=dict(rule_feedback=report)))
                    if tick > 96:
                        usage = report["selected"][0]
                        self.assertAlmostEqual(usage["prediction"], y)
                        prop = usage["property"]
                        self.assertEqual(prop["concept"], root)
                        self.assertEqual(usage["term"][0], "select" if kind == "gt" else "add")
                self.assertEqual(len(bank.properties.bindings), 1)
                with TemporaryDirectory() as temp:
                    path = Path(temp) / "tree.json"
                    tree.save(path)
                    tree = ExperienceTree.load(path)
                self.assertEqual(tree.property_frames(root, concept=True), tuple(range(103, 95, -1)))
                self.assertEqual(tree.property_frames(prop["key"], before=98), (97, 96))
                self.assertEqual(tree.rule_frames(0, "r1", 1, as_source=True), ())
                self.assertEqual(tree.frames[96].rule_uses[0]["property"]["concept"], root)

    def test_cancellation_and_refit_cannot_grant_credit(self):
        bank, _ = system("mul")
        rows = iter(stream("mul", 96))
        for _ in range(32):
            observe(bank, *next(rows))
        before = deepcopy(bank.properties.events)
        m = bank.learners[0]
        trial = next(r for r in m.library.macro_rules() if "property" in r.metadata)
        bank.apply(np.ones((1, 4)), [0], np.zeros((1, 2)), learn=True)
        with self.assertRaises(RuntimeError):
            bank.import_properties(source())
        with self.assertRaises(ValueError):
            bank.settle([1., np.nan])
        self.assertEqual(m.clock, 32)
        self.assertEqual(trial.metadata["trial_predictions"], [])
        self.assertEqual(bank.properties.events, before)
        bank.refit()
        for row in rows:
            observe(bank, *row)
        self.assertEqual(trial.status, "retired")
        self.assertFalse(bank.properties.bindings)

    def test_factory_registers_validated_roots_without_resizing_inputs(self):
        with self.assertRaises(ValueError):
            build_search_system(NestedStream, world_rule_properties=True)
        cfg = SystemConfig(max_episode_steps=64, experience_frame_window=32)
        model = build_search_system(NestedStream, cfg, residual_rules=True,
                                    world_rule_properties=True, concept_growth=True,
                                    shared_concept_slots=6, node_circuit_gpu=False, beam_width=4)
        model.fit(model.collect_round(512))
        bank = model.world.rule_bank
        self.assertFalse(bank.control.allowed())
        self.assertIsNotNone(model.experience_tree)
        self.assertTrue(bank.properties.concepts)
        self.assertTrue({c.revision for c in bank.properties.concepts}
                        <= set(model.node_bank.derived_nodes))
        self.assertEqual(bank.properties.concept_width, model.encoder.dim + 1)
