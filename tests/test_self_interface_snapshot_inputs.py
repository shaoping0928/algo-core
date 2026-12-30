"""Each V2 observation supplies the same values to the program and model."""
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import SystemConfig, build_search_system
from core.self_interface.interface import SelfInterfaceConfig
from core.self_interface.isa import MISSING
from core.self_interface.programs import passive_prediction_program
from core.self_interface.protocol import (
    ChannelSpec, ComponentAdapter, ComponentRegistry, ComponentSpec,
)
from core.self_interface.session import ProgramTrigger
from core.self_interface.unified import UnifiedSelfConfig
from tests.test_stage_recall import Stream


class SnapshotInputTests(unittest.TestCase):
    def setUp(self):
        self.reads = []

        def read(context):
            self.reads.append(context.get("step"))
            n = float(len(self.reads))
            return {"count": n, "pair": np.array([n, -n])}

        def registry(**kwargs):
            result = ComponentRegistry(**kwargs)
            result.register(ComponentAdapter(
                ComponentSpec("probe", channels=(
                    ChannelSpec("count"), ChannelSpec("pair", dim=2),
                )), read=read,
            ))
            return result

        # Register the test channels before the factory fixes the graph layout.
        with patch("core.self_interface.ComponentRegistry", registry):
            self.system = build_search_system(
                Stream, SystemConfig(max_episode_steps=2, horizon=1, epsilon=0.),
                node_circuit_gpu=False, n_trees=2, ensemble_rounds=1,
                self_interface=SelfInterfaceConfig(
                    unified=UnifiedSelfConfig(epochs=1), components=True, replay_capacity=4,
                ),
            )
        self.interface = self.system.self_interface
        self.ids = self.system.node_bank.input_ids
        for name in ("probe.pair", "world.state_dim"):
            self.interface.capabilities.register_program(
                passive_prediction_program("self:" + name), capability_id=name,
            )
        self.interface.register_trigger(ProgramTrigger("probe.pair", inputs={"action": MISSING}))

    def test_direct_forecast_uses_current_bound_values_without_overwriting_the_caller(self):
        system = self.system
        state = system.state(Stream(0).reset(), np.zeros(0))
        raw = dict(state.node_values)
        result = system.execute_self_capability(
            state, "probe.pair", {"action": MISSING}, component_context={"step": 7},
        )
        np.testing.assert_array_equal(result.outputs["prediction"], [1., -1.])
        self.assertEqual(self.reads, [7])
        self.assertEqual(state.node_values, raw)

        system.collect_round(2)
        model = system.unified_self.fit()
        state.node_values[self.ids["world.state_dim"]] = 99.
        # The additional probe reading must agree as well when computing the
        # independent reference for this fit, so use a constant reader.
        values = system.component_registry.read()
        with patch.object(system.component_registry, "read", return_value=values) as read:
            annotated = system.component_registry.annotate(state)
            read.reset_mock()
            result = system.execute_self_capability(state, "world.state_dim", {"action": 0})
            read.assert_called_once()
        expected = model.predict(annotated, 0, None)
        node = self.ids["world.state_dim"]
        self.assertAlmostEqual(result.outputs["prediction"], expected.node_values[node])
        self.assertEqual(state.node_values[node], 99.)

    def test_bound_predictor_keeps_the_observed_inputs_when_the_host_reuses_a_state(self):
        system = self.system
        state = system.state(Stream(0).reset(), np.zeros(0))
        state, channels = system.component_registry.read_state(state)
        snapshot = system.build_self_snapshot(state, component_values=channels)
        forecast = system._self_predictor(state)
        state.vector[:] = 99.
        state.node_values.clear()
        channels["probe.pair"][:] = 99.
        actual = forecast(snapshot, 0, targets=("core:0", "self:probe.pair"))
        self.assertEqual(actual["core:0"], snapshot.core["0"])
        np.testing.assert_array_equal(snapshot.channels["probe.pair"], [1., -1.])
        np.testing.assert_array_equal(actual["self:probe.pair"], [1., -1.])
        self.assertEqual(self.reads, [None])

    def test_training_uses_the_same_before_and_after_values_as_the_replay_log(self):
        rows = self.system.collect_round(2)
        self.assertEqual(self.reads, [0, 1, 1, 2])
        for row, saved, transition in zip(
            rows, self.interface.replay.entries, self.system.unified_self.replay, strict=True,
        ):
            for view, state in ((saved.before, transition.state), (saved.after, transition.next_state)):
                n = view.channels["probe.count"]
                self.assertEqual(state.node_values[self.ids["probe.count"]], n)
                for i, value in enumerate(view.channels["probe.pair"]):
                    node = self.ids[f"probe.pair.{i}"]
                    self.assertEqual(view.core[str(node)], value)
                    self.assertEqual(state.node_values[node], value)
            report, = row.info["self_interface_settled"]
            self.assertEqual((report["error"], report["baseline_error"]), (1., 1.))

    def test_frozen_evaluation_reads_once_per_observation_and_scores_the_same_baseline(self):
        result = self.system.evaluate(worlds=1, seed_base=7, details=True)["self_interface"]
        self.assertEqual(self.reads, [0, 1, 1, 2])
        self.assertEqual((result["failures"], result["valid_predictions"]), (0, 2))
        self.assertEqual((result["mean_error"], result["mean_baseline_error"]), (1., 1.))
        self.assertEqual(self.system.unified_self.count, 0)
        self.assertEqual(self.interface.clock, 0)
