"""Causal register semantics, proposal search and live V4 integration."""
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from core.self_growing.program import RuleProgram
from core.self_growing.v4 import GraphNode, UnifiedKernelConfig, UnifiedSelfGrowingAgent
from core.self_growing.v4.register_wiring import compile_registers, register_traces


class RegisterWiringTests(unittest.TestCase):
    def _step(self, program, image, obs, actual):
        preview = program.run(obs, image=image)
        self.assertEqual(preview.status, "end")
        update = program.run({**obs, "feedback.actual": actual}, image=image, feedback=True)
        self.assertEqual(update.status, "end")
        return preview.image.cells[program.output], update.image

    def test_simultaneous_writes_copy_the_old_predecessor(self):
        program = compile_registers("x", ("g", "g"))
        self.assertIsInstance(program, RuleProgram)
        image = program.tape
        outputs = []
        for x, gate in [(3, 1), (5, 1), (9, 0), (7, -1), (1, 1)]:
            value, image = self._step(program, image, {"x": x, "g": gate}, actual=17.)
            outputs.append(value)
        self.assertEqual(outputs, [0, 0, 3, 3, 5])

    def test_feedback_does_not_replace_or_gate_observed_source(self):
        program = compile_registers("x", ("keep",))
        self.assertNotIn("feedback.actual", dict(program.inputs))
        for label in (0., -30., 100.):
            image = program.tape
            outputs = []
            for x, gate in [(4., -2.), (8., 0.), (1., 1.), (-3., 0.)]:
                y, image = self._step(program, image, {"x": x, "keep": gate}, label)
                outputs.append(y)
            self.assertEqual(outputs, [0., 4., 4., 1.])

    def test_tape_matches_independent_synchronous_registers(self):
        rng = Random(7)
        for gates in [(None,), ("a", None), (None, "b"), ("a", "b"), ("x", "a", "b")]:
            with self.subTest(gates=gates):
                program = compile_registers("x", gates, scale=-1.75, bias=0.125)
                image = program.tape
                old = [0.] * len(gates)
                for _ in range(60):
                    obs = {k: rng.choice((0., 0., -0.5, 0.25, 3.)) for k in ("x", "a", "b")}
                    value, image = self._step(program, image, obs, rng.uniform(-10., 10.))
                    self.assertEqual(value, old[-1] * -1.75 + 0.125)
                    inputs = [obs["x"], *old[:-1]]
                    old = [new if gate is None or obs[gate] != 0 else previous
                           for gate, new, previous in zip(gates, inputs, old, strict=True)]

    def test_invalid_wiring_cannot_read_a_future_label(self):
        for source, gates in (("x", ()), ("feedback.actual", (None,)), ("x", ("feedback.actual",))):
            with self.subTest(source=source, gates=gates), self.assertRaises(ValueError):
                compile_registers(source, gates)

    def test_vector_screen_matches_tape_and_respects_trial_limit(self):
        columns = {
            "x": np.arange(1., 9.),
            "a": np.array([0., -1., 1., 0., 0., 1., 0., 0.]),
            "b": np.array([1., 0., 1., 0., 1., 0., 0., 1.]),
            "feedback.actual": np.arange(10., 18.),
        }
        self.assertEqual(list(register_traces(columns, 0)), [])
        trials = list(register_traces(columns, 48))
        self.assertEqual(len(trials), 48)
        self.assertTrue(any(len(gates) >= 3 for _, gates, _ in trials))
        for source, gates, trace in trials:
            with self.subTest(source=source, gates=gates):
                program = compile_registers(source, gates)
                image = program.tape
                actual = []
                for row in zip(*columns.values(), strict=True):
                    obs = dict(zip(columns, row, strict=True))
                    label = obs.pop("feedback.actual")
                    value, image = self._step(program, image, obs, label)
                    actual.append(value)
                np.testing.assert_array_equal(trace, actual)

    def test_register_search_is_opt_in_and_budgeted(self):
        self.assertEqual(UnifiedKernelConfig().register_trials, 0)
        for value in (-1, 0.5, True):
            with self.assertRaises(ValueError):
                UnifiedKernelConfig(register_trials=value)

    def test_equivalent_input_paths_only_spend_one_fit(self):
        values = np.arange(1., 16.)
        gate = np.array([0., 1., 1.] * 5)
        unique = list(register_traces(dict(x=values, gate=gate), 15))
        aliases = list(register_traces(dict(x=values, y=values, gate=gate, copy=gate), 15))
        self.assertEqual([(x, g) for x, g, _ in unique], [(x, g) for x, g, _ in aliases])
        self.assertEqual(len({v.tobytes() for _, _, v in aliases}), len(aliases))

    def test_learns_two_writes_from_one_output_and_uses_them_when_frozen(self):
        agent = UnifiedSelfGrowingAgent(
            ["a", "b", "c", "d", "e"], kernel_config=UnifiedKernelConfig(register_trials=256))
        rng = np.random.default_rng(123)
        perm = rng.permutation(5)
        held = result = 0.
        shadows = set()
        for i in range(200):
            x, distractor = rng.normal(size=2)
            gates = rng.random(3) < (.5 if i < 120 else .13)
            frozen = agent.predict(np.asarray([x, distractor, *gates])[perm])
            actual = 1.6 * result - .24
            if i < 120:
                shadows.update(frozen.shadow_preds["y"])
                agent.settle(frozen, actual)
            else:
                self.assertIn(frozen.chosen_nodes["y"], shadows)
                self.assertAlmostEqual(frozen.formal_preds["y"], actual)
                agent.advance(frozen, actual)
            if gates[1]:
                result = held
            if gates[0]:
                held = x
        node = agent.graph.nodes[frozen.chosen_nodes["y"]]
        self.assertTrue(node.is_active)
        self.assertEqual(node.program.tape.size - node.program.split, 2)
        self.assertEqual(node.edit_kind, "wire_prev")
        charges = [r for r in agent.kernel.ledger.records.values() if r.kind == "register_trials"]
        self.assertTrue(charges)
        for charge in charges:
            self.assertLessEqual(charge.details["trials"], 256)
            self.assertEqual(charge.cost, charge.details["trials"] * agent.kernel.config.trial_cost)

    def test_delayed_feedback_ports_and_forbidden_inputs_stay_excluded(self):
        agent = UnifiedSelfGrowingAgent(
            ["x", "g"], kernel_config=UnifiedKernelConfig(register_trials=64))
        agent.editor.forbidden_inputs_by_port["y"] = ("x",)
        for i in range(40):
            agent.settle(agent.predict([i, i % 2]), float(i), allow_edits=False)
        self.assertNotIn("x", agent.editor._allowed_sources("y", exclude_same_port=False))
        agent.editor.non_temporal_ports.add("y")
        self.assertNotIn("wire_prev", agent.editor._feasible_edits("y"))

    def test_preview_and_checkpoint_preserve_private_state(self):
        agent = UnifiedSelfGrowingAgent(["x", "g"], ("y",), memory_max_slots=0,
                                       kernel_config=UnifiedKernelConfig(register_trials=3))
        program = compile_registers("x", (None, "g"))
        node = GraphNode(
            node_id=agent.graph.allocate_node_id(), target_port="y", program=program, image=program.tape,
            deps=("x", "g"), edit_kind="wire_prev", canonical_key="test_registers",
            origin_ref=agent.kernel.charge_cost(0., phase="edit", kind="test", target="y"),
            stateful=True, status="consolidated",
        )
        self.assertTrue(agent.graph.register_node(node))
        agent.settle(agent.predict([4., 1.]), 0., allow_edits=False)
        agent.advance(agent.predict([9., 1.]), -1.)
        saved = node.image
        for x in (13., -7., 8.):
            frame = agent.preview([x, 1.])
            self.assertEqual(frame.chosen_nodes["y"], node.node_id)
            self.assertEqual(frame.formal_preds["y"], 4.)
            self.assertEqual(node.image, saved)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "memory.json"
            agent.save(path)
            restored = UnifiedSelfGrowingAgent.load(path)
        self.assertEqual(restored.kernel.config.register_trials, 3)
        self.assertEqual(restored.graph.nodes[node.node_id].image, saved)
        for model in (agent, restored):
            self.assertEqual(model.preview([0., 0.]).formal_preds["y"], 4.)
            model.advance(model.predict([2., 1.]), 33.)
            self.assertEqual(model.preview([5., 0.]).formal_preds["y"], 9.)
