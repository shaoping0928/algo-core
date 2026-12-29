import unittest

import numpy as np

from core.arch import (
    ActionSpec,
    ChannelSpec,
    ComponentAdapter,
    ComponentRegistry,
    ComponentSpec,
    EdgeBank,
    InternalTransitions,
    InternalTransitionsComponent,
    MemoryComponent,
    Node,
    NodeBank,
    PassiveAttributeComponent,
    PassiveAttributeConfig,
    PassiveAttributeField,
    RidgeWorldModel,
    State,
    SystemConfig,
    UnifiedComponent,
    UnifiedNodeGraph,
    UnifiedSelfConfig,
    UnifiedSelfModel,
    WindowMemory,
    WorldModelComponent,
    build_search_system,
)
from core.arch.node_features import NodeFeatureMap
from tests.test_stage_recall import Stream


def _bank(dim=1):
    return NodeBank([
        Node(index, f"x{index}", "observed", index, index + 1, True)
        for index in range(dim)
    ])


class _FakeComponent:
    def __init__(self, spec, value=1.0):
        self._spec = spec
        self.value = float(value)
        self.invoked = []
        self.feedback = []

    def spec(self):
        return self._spec

    def read(self, context=None):
        return {
            "count": self.value,
            "pair": np.asarray([self.value, 2.0 * self.value]),
        }

    def invoke(self, action, context=None):
        self.invoked.append((action, context))
        if action == "bump":
            self.value += 1.0
        return {"action": action, "value": self.value}

    def settle(self, feedback):
        self.feedback.append(dict(feedback))


class ComponentProtocolTests(unittest.TestCase):
    def test_spec_validation(self):
        for args in (
            ("",),
            ("a.b",),
        ):
            with self.assertRaises(ValueError):
                ChannelSpec(*args)
        with self.assertRaises(ValueError):
            ChannelSpec("x", dim=0)
        with self.assertRaises(ValueError):
            ChannelSpec("x", dim=True)
        with self.assertRaises(ValueError):
            ChannelSpec("x", layer="a.b")
        with self.assertRaises(ValueError):
            ActionSpec("x", cost=-1.0)
        with self.assertRaises(ValueError):
            ActionSpec("x", cost=float("nan"))
        with self.assertRaises(ValueError):
            ComponentSpec("comp", channels=(ChannelSpec("x"), ChannelSpec("x")))
        with self.assertRaises(ValueError):
            ComponentSpec("comp", actions=(ActionSpec("a"), ActionSpec("a")))
        with self.assertRaises(ValueError):
            ComponentSpec("comp.name", channels=())

    def test_registry_reads_validates_routes_actions_and_feedback(self):
        spec = ComponentSpec(
            "probe",
            channels=(
                ChannelSpec("count"),
                ChannelSpec("pair", dim=2, layer="probe"),
            ),
            actions=(ActionSpec("bump", cost=0.25),),
        )
        component = _FakeComponent(spec)
        self.assertIsInstance(component, UnifiedComponent)
        registry = ComponentRegistry()
        self.assertEqual(registry.register(component).name, "probe")
        self.assertEqual(registry.components, ("probe",))
        self.assertEqual(registry.channels, ("probe.count", "probe.pair"))
        self.assertEqual(registry.actions, ("probe.bump",))
        values = registry.read()
        self.assertEqual(values["probe.count"], 1.0)
        np.testing.assert_array_equal(values["probe.pair"], [1.0, 2.0])
        self.assertEqual(
            registry.read_by_layer()["component"]["probe.count"], 1.0,
        )
        self.assertEqual(
            registry.read_by_layer()["probe"]["probe.pair"].tolist(),
            [1.0, 2.0],
        )
        self.assertEqual(
            registry.invoke("probe.bump", {"step": 3}),
            {"action": "bump", "value": 2.0},
        )
        self.assertEqual(component.invoked[0][1], {"step": 3})
        registry.settle({"reward": 1.0})
        self.assertEqual(component.feedback[-1], {"reward": 1.0})
        registry.settle({"reward": 2.0}, component="probe")
        self.assertEqual(component.feedback[-1], {"reward": 2.0})

        with self.assertRaises(ValueError):
            registry.register(_FakeComponent(spec))
        with self.assertRaises(KeyError):
            registry.invoke("missing.bump")
        with self.assertRaises(KeyError):
            registry.settle({}, component="missing")
        registry.unregister("probe")
        self.assertEqual(registry.components, ())

    def test_bad_component_output_is_rejected(self):
        class Missing(_FakeComponent):
            def read(self, context=None):
                return {"count": self.value}

        spec = ComponentSpec(
            "bad",
            channels=(
                ChannelSpec("count"),
                ChannelSpec("pair", dim=2),
            ),
        )
        registry = ComponentRegistry()
        registry.register(Missing(spec))
        with self.assertRaises(ValueError):
            registry.read()

        class NonFinite(_FakeComponent):
            def read(self, context=None):
                return {"count": float("nan"), "pair": [1.0, 2.0]}

        registry = ComponentRegistry()
        registry.register(NonFinite(spec))
        with self.assertRaises(ValueError):
            registry.read()

        class WrongShape(_FakeComponent):
            def read(self, context=None):
                return {"count": 1.0, "pair": [1.0]}

        registry = ComponentRegistry()
        registry.register(WrongShape(spec))
        with self.assertRaises(ValueError):
            registry.read()

    def test_bind_node_bank_puts_channels_in_unified_io_not_core_phi(self):
        bank = _bank()
        spec = ComponentSpec(
            "probe",
            channels=(
                ChannelSpec("count"),
                ChannelSpec("pair", dim=2),
            ),
        )
        registry = ComponentRegistry()
        registry.register(_FakeComponent(spec))
        registry.bind_node_bank(bank, shared=True)
        state = bank.annotate(State([0.5]))
        annotated = registry.annotate(state, {"step": 1})
        self.assertEqual(annotated.dim, 1)
        values = bank.input_values(annotated)
        self.assertEqual(values["probe.count"], 1.0)
        self.assertEqual(values["probe.pair.0"], 1.0)
        self.assertEqual(values["probe.pair.1"], 2.0)
        self.assertFalse(bank.input_node_for("probe.count").internal_only)
        graph = UnifiedNodeGraph(bank)
        self.assertIn("probe.count", graph.input_names)
        self.assertIn("probe.pair.0", graph.input_names)
        encoded = graph.encode(annotated)
        self.assertEqual(encoded.size, graph.dim)
        self.assertIn(1.0, encoded)
        model = UnifiedSelfModel(
            bank, EdgeBank(), external_actions=(0,),
            internal_actions=("none",), config=UnifiedSelfConfig(epochs=1),
        )
        self.assertIn("probe.pair.1", model.graph.input_names)
        # Three built-in input nodes (pain/value/risk) plus registry channels.
        self.assertEqual(model.graph.input_dim, 6)

        isolated = _bank()
        registry2 = ComponentRegistry()
        registry2.register(_FakeComponent(spec))
        registry2.bind_node_bank(isolated, shared=False)
        self.assertTrue(isolated.input_node_for("probe.count").internal_only)
        features = NodeFeatureMap(
            isolated, EdgeBank(), include_input_edges=True, include_rbf=False,
        )
        self.assertNotIn("probe.count", [n.name for n in features.input_nodes])

    def test_builtin_component_adapters(self):
        bank = _bank(2)
        world = RidgeWorldModel(2, (0, 1), history_dim=0)
        memory = WindowMemory(2, 3)
        memory.update(np.asarray([1.0, 2.0]))
        internal = InternalTransitions(
            bank, SystemConfig(), prefix="work", fields=("load",),
            actions=("keep", "swap"), proposals=("swap",), context=("goal",),
        )
        passive = PassiveAttributeField(
            bank, PassiveAttributeConfig(memory_capacity=4),
            predictor=lambda state, action, history: state,
        )
        passive.issue(
            bank.annotate(State([1.0, 0.0])),
            prediction=bank.annotate(State([0.0, 1.0])),
        )
        passive.settle(bank.annotate(State([0.0, 1.0])))

        registry = ComponentRegistry()
        registry.register(WorldModelComponent(world))
        registry.register(MemoryComponent(memory))
        registry.register(InternalTransitionsComponent(
            internal, execute=lambda action, context: {"action": action},
        ))
        registry.register(PassiveAttributeComponent(passive))
        self.assertEqual(
            set(registry.components),
            {"world", "memory", "internal", "passive"},
        )
        values = registry.read({"step": 0})
        self.assertEqual(values["world.state_dim"], 2.0)
        self.assertEqual(values["memory.frames"], 1.0)
        self.assertIn("internal.before_load", values)
        self.assertIn("passive.prediction__node0", values)
        np.testing.assert_array_equal(
            values["passive.prediction__node0"], [0.0],
        )
        self.assertEqual(
            registry.invoke("memory.reset"), {"action": "reset", "done": True},
        )
        self.assertEqual(values["memory.norm"], np.sqrt(5.0))
        self.assertEqual(
            registry.invoke("internal.keep"), {"action": "keep"},
        )

    def test_factory_component_protocol_connects_components_to_state_and_model(self):
        system = build_search_system(
            Stream,
            SystemConfig(max_episode_steps=4, horizon=1, epsilon=0.0),
            node_circuit_gpu=False, n_trees=2, ensemble_rounds=1,
            unified_self=UnifiedSelfConfig(
                hidden_dims=(8,), epochs=2, control_mode="off",
            ),
            passive_attributes=PassiveAttributeConfig(
                memory_capacity=4, feedback_capacity=4,
            ),
            component_protocol=True,
        )
        self.assertIsInstance(system.component_registry, ComponentRegistry)
        self.assertEqual(
            set(system.component_registry.components),
            {"encoder", "memory", "world", "passive"},
        )
        for name in (
            "encoder.dim", "memory.dim", "memory.norm", "world.state_dim",
            "passive.prediction__node0",
        ):
            self.assertIn(name, system.component_registry.channels)
            self.assertIn(name, system.node_bank.input_ids)
            self.assertIn(name, system.unified_self.graph.input_names)

        rows = system.collect_round(12)
        self.assertTrue(all("input_values" in row.info for row in rows))
        input_names = {
            node.name for node in system.node_bank.input_nodes
            if node.id in rows[-1].info["input_values"]
        }
        self.assertIn("world.state_dim", input_names)
        self.assertIn("passive.prediction__node0", input_names)
        self.assertGreaterEqual(len(system.passive_attributes.feedback), 4)
        values = system.component_registry.read({"episode": 0})
        self.assertEqual(values["encoder.dim"], 1.0)
        self.assertEqual(values["world.state_dim"], 1.0)
        self.assertTrue(any(
            "prediction_error" in feedback
            or "signal" in feedback
            for adapter in system.component_registry._components.values()
            for feedback in getattr(adapter, "feedback", [])
        ))
        self.assertTrue(system.component_registry._components["world"].feedback)

        default = build_search_system(
            Stream,
            SystemConfig(max_episode_steps=4),
            node_circuit_gpu=False, n_trees=2, ensemble_rounds=1,
        )
        self.assertIsNone(default.component_registry)


if __name__ == "__main__":
    unittest.main()
