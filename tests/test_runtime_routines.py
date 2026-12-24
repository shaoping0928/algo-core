"""A settled path must earn new evidence before it becomes a callable option."""
from dataclasses import replace
import unittest

from core.arch.runtime_routines import RoutineLibrary
from core.arch.transition_kernel import (
    FunctionTransition, SequenceTransition, TransitionResult, TransitionSpec, TransitionState,
    compose_transitions,
)
from core.arch.transition_operators import TransitionOperatorConfig
from probes.decision_runtime_routine import run


def increment(state):
    delta = {"mid": state.values["x"] + 1}
    return TransitionResult(True, state.with_values(delta), delta)


def scale(state):
    delta = {"y": state.values["mid"] * state.values["factor"]}
    return TransitionResult(True, state.with_values(delta), delta)


INC = FunctionTransition(TransitionSpec(
    "inc", inputs=("x",), outputs=("mid",),
    input_kinds=("number",), output_kinds=("number",)), increment)
SCALE = FunctionTransition(TransitionSpec(
    "scale", version=3, inputs=("mid", "factor"), outputs=("y",),
    input_kinds=("number", "number"), output_kinds=("number",)), scale)
PATH = (INC, SCALE)
KEY = (0, 1)


def library(**options):
    config = TransitionOperatorConfig(**{"window": 8, "min_uses": 2, **options})
    return RoutineLibrary(config, portable=("inc", "scale"))


class RoutineTests(unittest.TestCase):
    def test_frozen_reuse_keeps_primitive_cost_and_withdraws_after_reversal(self):
        arms = run(seed=101)
        reuse = arms["reuse"]
        proposed, confirmed = reuse["trained"]["events"]
        self.assertEqual((proposed["event"], confirmed["event"]), ("proposed", "promoted"))
        self.assertGreaterEqual(confirmed["step"] - proposed["step"], 3)
        separate, combined = arms["individual"]["frozen"], reuse["frozen"]
        self.assertEqual(separate["paths"], {"shift > scale > stop": 32})
        self.assertEqual(combined["paths"], {"routine > stop": 32})
        for report in (separate, combined):
            self.assertEqual(report["first"]["output"], 3021)
            self.assertEqual(report["accuracy"], 1.)
            self.assertEqual(report["mean_cost"], .25)
        self.assertGreater(combined["first"]["offers"]["routine"][1], 0)
        self.assertEqual(reuse["reversal"]["events"][0]["event"], "withdrawn")
        self.assertNotIn("routine", reuse["extended"]["first"]["offers"])
        self.assertEqual(reuse["extended"]["paths"], {"shift > stop": 32})
        self.assertEqual(reuse["extended"]["mean_cost"], .125)
        self.assertEqual(reuse["extended"]["accuracy"], 1.)

    def test_separate_confirmation_and_recompute_on_fresh_arguments(self):
        bank = library()
        for step in (1, 2, 3):
            bank.observe(step, KEY, PATH, .7)
            self.assertIsNone(bank.lookup(KEY))
        self.assertEqual(bank.stats["proposed"], 1)
        bank.observe(4, KEY, PATH, .7)
        sequence = bank.lookup(KEY)
        self.assertIsInstance(sequence, SequenceTransition)
        self.assertEqual(sequence.spec.inputs, ("x", "factor"))
        self.assertEqual(sequence.spec.input_kinds, ("number", "number"))
        self.assertEqual(sequence.spec.metadata["sources"], (("inc", 1), ("scale", 3)))
        self.assertEqual(sequence.spec.metadata["key"], KEY)
        self.assertEqual(sequence.spec.metadata["proposed_at"], 2)
        self.assertEqual(sequence.spec.metadata["confirmed_at"], 4)
        for x in (-8, 1, 47):
            result = bank.lookup(KEY).apply(TransitionState({"x": x, "factor": 3}))
            self.assertEqual(result.outputs["y"], (x + 1) * 3)
        self.assertEqual(bank.stats["uses"], 4)
        self.assertEqual(bank.stats["promoted"], 1)

    def test_neither_context_nor_child_version_can_supply_confirmation(self):
        bank = library()
        changed = (INC, replace(SCALE, spec=replace(SCALE.spec, version=4)))
        bank.observe(1, KEY, PATH, 1.)
        bank.observe(2, KEY, PATH, 1.)
        bank.observe(3, (1, 1), PATH, 1.)
        bank.observe(4, KEY, changed, 1.)
        bank.observe(5, KEY, PATH, 1.)
        self.assertIsNone(bank.lookup(KEY))
        bank.observe(6, KEY, PATH, 1.)
        self.assertIsNone(bank.lookup((1, 1)))
        self.assertIs(bank.lookup(KEY).steps[1], SCALE)

    def test_discovery_gains_cannot_mask_failed_validation(self):
        bank = library(window=3)
        for step, gain in enumerate((10., 10., -1., 0., 1.), 1):
            bank.observe(step, KEY, PATH, gain)
            self.assertIsNone(bank.lookup(KEY))
        self.assertEqual(bank.stats["rejected"], 1)
        self.assertEqual(bank.stats["promoted"], 0)
        for step in range(6, 10):
            bank.observe(step, KEY, PATH, 1.)
        self.assertEqual(bank.lookup(KEY).spec.version, 2)

    def test_withdraw_on_negative_outcomes_or_no_recent_uses(self):
        bank = library(window=2)
        for step in range(1, 5):
            bank.observe(step, KEY, PATH, .1)
        first = bank.lookup(KEY)
        bank.observe(5, KEY, PATH, -1.)
        self.assertIsNone(bank.lookup(KEY))
        for step in range(6, 10):
            bank.observe(step, KEY, PATH, .1)
        self.assertGreater(bank.lookup(KEY).spec.version, first.spec.version)
        bank.observe(10, KEY, (), 1.)
        self.assertIsNone(bank.lookup(KEY))
        self.assertEqual(bank.stats["withdrawn"], 2)

    def test_stale_or_replaced_operations_have_no_inherited_evidence(self):
        bank = library(window=2, min_uses=1)
        bank.observe(1, KEY, PATH, 1.)
        bank.observe(2, KEY, PATH, None)
        bank.observe(5, KEY, PATH, 1.)
        self.assertIsNone(bank.lookup(KEY))
        bank.observe(6, KEY, PATH, 1.)
        first = bank.lookup(KEY)
        new_path = (replace(INC), SCALE)
        bank.observe(7, KEY, new_path, 1.)
        self.assertIsNone(bank.lookup(KEY))
        bank.observe(8, KEY, new_path, 1.)
        self.assertIs(bank.lookup(KEY).steps[0], new_path[0])
        self.assertGreater(bank.lookup(KEY).spec.version, first.spec.version)

    def test_portability_and_typed_dependencies(self):
        default = RoutineLibrary(TransitionOperatorConfig(min_uses=1))
        default.observe(1, KEY, PATH, 1.)
        self.assertEqual(default.stats["uses"], 0)
        bank = library(min_uses=1)
        wrong_kind = replace(SCALE.spec, input_kinds=("flag", "number"))
        external = replace(SCALE.spec, inputs=("x", "factor"), input_kinds=("flag", "number"))
        invalid = [(), (INC,), (INC, INC), (INC, SCALE, INC),
                   (compose_transitions(PATH, transition_id="inc"), SCALE)]
        invalid.extend((INC, replace(SCALE, spec=spec)) for spec in (
            wrong_kind, external, replace(SCALE.spec, level=1),
            replace(SCALE.spec, transition_id="other")))
        invalid.extend((INC, replace(SCALE, spec=replace(SCALE.spec, metadata=meta)))
                       for meta in ({"pure": False}, {"side_effects": True},
                                    {"observed_gain": 0.}, {"feedback": True}))
        for step, path in enumerate(invalid, 1):
            bank.observe(step, KEY, path, 1.)
        self.assertEqual(bank.stats["uses"], 0)
        self.assertIsNone(bank.lookup(KEY))

    def test_rank_and_bound_simultaneous_proposals_and_confirmed_paths(self):
        bank = library(min_uses=1, capacity=1, proposals=1)
        other = (1, 1)
        bank.observe(1, KEY, PATH, .1)
        bank.observe(2, other, PATH, .5)
        self.assertEqual(bank.stats["proposed"], 1)
        bank.observe(3, KEY, PATH, .1)
        self.assertIsNotNone(bank.lookup(KEY))
        bank.observe(4, other, PATH, .5)
        self.assertIsNone(bank.lookup(other))
        bank.observe(5, other, PATH, .5)
        self.assertIsNone(bank.lookup(KEY))
        self.assertIsNotNone(bank.lookup(other))
        self.assertEqual(bank.stats["withdrawn"], 1)

    def test_invalid_samples_never_consume_or_double_count_a_commit(self):
        bank = library()
        bank.observe(1, KEY, PATH, .1)
        for step, gain in ((1, .2), (0, .2), (2, float("nan")), (2, True)):
            with self.assertRaises(ValueError):
                bank.observe(step, KEY, PATH, gain)
        bank.observe(2, KEY, PATH, .2)
        self.assertEqual(bank.stats["uses"], 2)
        self.assertEqual(bank.stats["proposed"], 1)
        self.assertIsNone(bank.lookup(KEY))
