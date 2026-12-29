import unittest

import numpy as np

from core.arch import (
    EdgeBank,
    Node,
    NodeBank,
    SystemConfig,
    build_search_system,
)
from core.self_interface.adapters import build_snapshot_view
from core.self_interface.audit import ProgramAuditEntry, ProgramAuditLog
from core.self_interface.capabilities import CapabilityLibrary, CapabilitySpec
from core.self_interface.intrinsics import EdgeView, SnapshotView
from core.self_interface.interface import SelfInterface, SelfInterfaceConfig
from core.self_interface.machine import ProgramError
from core.self_interface.passive import (
    PassiveAttributeConfig,
    PassiveAttributeField,
)
from core.self_interface.programs import (
    residual_gate_program,
    self_monitor_program,
    threshold_gate_program,
)
from core.self_interface.protocol import (
    ActionSpec,
    ChannelSpec,
    ComponentRegistry,
    ComponentSpec,
)
from core.arch.types import State
from tests.test_stage_recall import Stream


def _bank(dim=2):
    return NodeBank([
        Node(index, f"x{index}", "observed", index, index + 1, True)
        for index in range(dim)
    ])


class _FakeComponent:
    def __init__(self, spec, value=1.25, pair=(2.0, 3.0)):
        self._spec = spec
        self.value = float(value)
        self.pair = np.asarray(pair, dtype=float)
        self.invoked = []
        self.feedback = []

    def spec(self):
        return self._spec

    def read(self, context=None):
        return {"count": self.value, "pair": self.pair.copy()}

    def invoke(self, action, context=None):
        self.invoked.append((action, dict(context or {})))
        return {"action": action}

    def settle(self, feedback):
        self.feedback.append(dict(feedback))


class SnapshotAdapterTests(unittest.TestCase):
    def test_build_snapshot_view_collects_layers_without_mutating_host(self):
        bank = _bank()
        state = State(
            np.asarray([1.5, -2.0]), node_values={-1: 0.25, -2: -0.5},
        )
        passive = PassiveAttributeField(
            bank,
            PassiveAttributeConfig(memory_capacity=2),
            predictor=lambda current, action, history: current,
        )
        passive.issue(
            state, episode=1, step=2, action=0,
            prediction=State(np.asarray([2.5, -1.0])),
        )
        component_spec = ComponentSpec(
            "probe",
            channels=(
                ChannelSpec("count"),
                ChannelSpec("pair", dim=2, layer="probe"),
            ),
        )
        registry = ComponentRegistry()
        registry.register(_FakeComponent(component_spec))
        edge_bank = EdgeBank()
        edge_bank.observe(0, 1, "association", amount=2)
        edge_bank.observe_derivation(1, 0, amount=1, sign=-1)
        residuals = {"core:0": 0.5}

        snapshot = build_snapshot_view(
            state,
            clock=5,
            version=7,
            node_bank=bank,
            components=registry,
            component_context={"step": 4},
            passive=passive,
            edge_bank=edge_bank,
            residuals=residuals,
            max_edges=4,
        )
        self.assertEqual(snapshot.clock, 5)
        self.assertEqual(snapshot.version, 7)
        self.assertEqual(snapshot.core["0"], 1.5)
        self.assertEqual(snapshot.core["1"], -2.0)
        self.assertEqual(snapshot.core["-1"], 0.25)
        self.assertEqual(snapshot.core["-2"], -0.5)
        self.assertEqual(snapshot.channels["probe.count"], 1.25)
        np.testing.assert_array_equal(snapshot.channels["probe.pair"], [2.0, 3.0])
        self.assertEqual(
            snapshot.attributes["passive:core:0.prediction"], 2.5,
        )
        self.assertEqual(
            snapshot.attributes["passive:core:1.prediction"], -1.0,
        )
        self.assertEqual(snapshot.residuals, {"core:0": 0.5})
        self.assertEqual(len(snapshot.edges), 2)
        self.assertIsInstance(snapshot.edges[0], EdgeView)
        self.assertEqual(
            (snapshot.edges[0].src, snapshot.edges[0].dst,
             snapshot.edges[0].kind),
            ("0", "1", "association"),
        )
        self.assertAlmostEqual(snapshot.edges[0].weight, 2.0 / 3.0)
        self.assertAlmostEqual(snapshot.edges[1].weight, -0.5)

        # Read-only copies: mutating inputs after building cannot alter snapshot.
        residuals["core:0"] = 99.0
        component_values = registry.read()
        component_values["probe.count"] = 100.0
        self.assertEqual(snapshot.residuals["core:0"], 0.5)
        self.assertEqual(snapshot.channels["probe.count"], 1.25)
        np.testing.assert_array_equal(state.as_array(), [1.5, -2.0])
        self.assertEqual(passive.graph.value(0, "prediction"), 2.5)

        capped = build_snapshot_view(
            state, node_bank=bank, edge_bank=edge_bank, max_edges=1,
        )
        self.assertEqual(len(capped.edges), 1)
        self.assertAlmostEqual(capped.edges[0].weight, 2.0 / 3.0)

        explicit = build_snapshot_view(
            state, edges=(EdgeView("0", "1", "custom", 0.25),),
        )
        self.assertEqual(explicit.edges, (EdgeView("0", "1", "custom", 0.25),))
        with self.assertRaises(ValueError):
            build_snapshot_view(
                state,
                edges=(EdgeView("0", "1", "a", 1.0), EdgeView("0", "1", "b", 1.0)),
                max_edges=1,
            )
        with self.assertRaises(TypeError):
            build_snapshot_view(state, edges=("not-an-edge",))
        with self.assertRaises(ValueError):
            build_snapshot_view(state, clock=-1)
        with self.assertRaises(ValueError):
            build_snapshot_view(State(np.asarray([float("nan"), 0.0])))

        no_bank = build_snapshot_view(
            State(np.asarray([4.0, 5.0])), clock=1, version=2,
        )
        self.assertEqual(no_bank.core, {"0": 4.0, "1": 5.0})


class SelfInterfaceExecutionTests(unittest.TestCase):
    def test_execute_capability_records_bounded_audit_and_errors(self):
        interface = SelfInterface(audit=ProgramAuditLog(capacity=2))
        interface.capabilities.register_program(threshold_gate_program())
        interface.capabilities.register_program(
            residual_gate_program("core:0"), capability_id="gate_error",
        )
        snapshot = SnapshotView(clock=4, version=2)

        result = interface.execute_capability(
            "threshold_gate",
            {"value": 2.0, "threshold": 1.5},
            snapshot=snapshot,
        )
        self.assertEqual(result.outputs, {"active": True})
        self.assertEqual(len(interface.audit), 1)
        entry = interface.audit.latest
        self.assertEqual(entry.clock, 4)
        self.assertEqual(entry.state_version, 2)
        self.assertEqual(entry.capability_id, "threshold_gate")
        self.assertEqual(entry.capability_version, "1")
        self.assertEqual(entry.authority, "none")
        self.assertEqual(entry.status, "ok")
        self.assertEqual(entry.cost, 1.0)
        self.assertEqual(entry.fuel_used, 1)
        self.assertEqual(entry.outputs, {"active": True})
        self.assertIsNone(entry.error)
        result.outputs["active"] = False
        self.assertTrue(interface.audit.latest.outputs["active"])

        with self.assertRaises(ProgramError):
            interface.execute_capability(
                "gate_error", {}, snapshot=SnapshotView(clock=5, version=3),
            )
        error_entry = interface.audit.latest
        self.assertEqual(error_entry.status, "error")
        self.assertEqual(error_entry.clock, 5)
        self.assertEqual(error_entry.state_version, 3)
        self.assertIn("ProgramError", error_entry.error)
        self.assertEqual(error_entry.cost, 0.0)

        with self.assertRaises(KeyError):
            interface.execute_capability("missing", {})
        self.assertEqual(len(interface.audit), 2)

        interface.execute_capability(
            "threshold_gate",
            {"value": 2.0, "threshold": 1.0},
            snapshot=SnapshotView(clock=6, version=4),
        )
        self.assertEqual(len(interface.audit), 2)
        self.assertEqual(
            [item.clock for item in interface.audit.entries], [5, 6],
        )
        interface.reset_audit()
        self.assertEqual(len(interface.audit), 0)
        self.assertIsNone(interface.audit.latest)

        with self.assertRaises(ValueError):
            ProgramAuditLog(capacity=0)
        with self.assertRaises(ValueError):
            SelfInterfaceConfig(audit_capacity=0)
        with self.assertRaises(TypeError):
            SelfInterface(audit=object())
        with self.assertRaises(TypeError):
            interface.audit.append(object())
        with self.assertRaises(ValueError):
            ProgramAuditEntry(
                0, 0, "cap", "1", "none", "unknown",
            )
        with self.assertRaises(ValueError):
            ProgramAuditEntry(
                0, 0, "cap", "1", "none", "error",
            )
        with self.assertRaises(ValueError):
            ProgramAuditEntry(
                0, 0, "cap", "1", "none", "ok", error="bad",
            )

    def test_system_snapshot_and_capability_facade_and_reset(self):
        system = build_search_system(
            Stream,
            SystemConfig(max_episode_steps=4, horizon=1, epsilon=0.0),
            node_circuit_gpu=False, n_trees=2, ensemble_rounds=1,
            self_interface=SelfInterfaceConfig(
                components=True, audit_capacity=2,
            ),
        )
        self.assertIsNotNone(system.self_interface)
        self.assertEqual(system.self_interface.audit.capacity, 2)
        env = Stream(system.config.seed)
        obs = env.reset()
        state = system.state(obs, np.zeros(0, dtype=float))

        snapshot = system.build_self_snapshot(
            state, clock=3, version=4,
            component_context={"step": 0},
        )
        self.assertEqual(snapshot.clock, 3)
        self.assertEqual(snapshot.version, 4)
        self.assertIn("world.state_dim", snapshot.channels)
        self.assertEqual(snapshot.core["0"], float(state.vector[0]))

        system.self_interface.capabilities.register_program(
            self_monitor_program(
                "self:world.state_dim",
                name="monitor_world",
                attribute_key="world_dim",
                confidence=0.5,
            ),
        )
        result = system.execute_self_capability(
            state,
            "monitor_world",
            clock=3,
            state_version=4,
            component_context={"step": 0},
        )
        self.assertEqual(
            result.outputs["value"],
            float(snapshot.channels["world.state_dim"]),
        )
        self.assertEqual(len(result.staged_attributes), 1)
        staged = result.staged_attributes[0]
        self.assertEqual(staged["clock"], 3)
        self.assertEqual(staged["state_version"], 4)
        self.assertEqual(staged["layer"], "passive")
        self.assertEqual(staged["key"], "world_dim")
        self.assertEqual(staged["confidence"], 0.5)
        self.assertEqual(len(system.self_interface.audit), 1)

        for clock in (4, 5):
            system.execute_self_capability(
                state, "monitor_world", clock=clock, state_version=clock,
            )
        self.assertEqual(
            [entry.clock for entry in system.self_interface.audit.entries],
            [4, 5],
        )
        system.reset_run_state()
        self.assertEqual(len(system.self_interface.audit), 0)

        system.self_interface = None
        with self.assertRaises(ValueError):
            system.execute_self_capability(state, "monitor_world")


class ComponentActionBindingTests(unittest.TestCase):
    def test_action_program_binding_is_version_pinned_and_routed(self):
        library = CapabilityLibrary()
        library.register_program(
            threshold_gate_program(version="1"), capability_id="shared.gate",
        )
        spec = ComponentSpec(
            "probe",
            channels=(ChannelSpec("count"), ChannelSpec("pair", dim=2)),
            actions=(
                ActionSpec("local", program="gate"),
                ActionSpec("pinned", program="gate", program_version="1"),
                ActionSpec("shared", program="shared.gate"),
                ActionSpec("effect"),
            ),
            programs=(
                CapabilitySpec(
                    "gate", threshold_gate_program(version="1"), version="1",
                ),
                CapabilitySpec(
                    "gate", threshold_gate_program(version="2"), version="2",
                ),
            ),
        )
        component = _FakeComponent(spec)
        registry = ComponentRegistry(capabilities=library)
        registry.register(component)
        self.assertEqual(
            registry.action_program("probe.local"), ("probe.gate", "2"),
        )
        self.assertEqual(
            registry.action_program("probe.pinned"), ("probe.gate", "1"),
        )
        self.assertEqual(
            registry.action_program("probe.shared"), ("shared.gate", "1"),
        )
        self.assertIsNone(registry.action_program("probe.effect"))
        with self.assertRaises(KeyError):
            registry.action_program("probe.missing")

        result = registry.execute_action_program(
            "probe.pinned", {"value": 2.0, "threshold": 1.5},
        )
        self.assertEqual(result.outputs, {"active": True})
        # The component action method remains the explicit legacy boundary.
        self.assertEqual(registry.invoke("probe.effect"), {"action": "effect"})
        with self.assertRaises(ValueError):
            registry.execute_action_program("probe.effect", {})
        with self.assertRaises(KeyError):
            registry.execute_action_program("probe.missing", {})

        # New library versions do not silently change a pinned action binding.
        library.register_program(
            threshold_gate_program(version="3"),
            capability_id="probe.gate",
            version="3",
        )
        library.register_program(
            threshold_gate_program(version="2"),
            capability_id="shared.gate",
            version="2",
        )
        self.assertEqual(
            registry.action_program("probe.local"), ("probe.gate", "2"),
        )
        self.assertEqual(
            registry.action_program("probe.shared"), ("shared.gate", "1"),
        )

    def test_action_program_binding_validation_is_atomic(self):
        for kwargs in (
            {"program": ""},
            {"program": "bad name"},
            {"program_version": "1"},
            {"program": "gate", "program_version": ""},
        ):
            with self.assertRaises(ValueError):
                ActionSpec("action", **kwargs)

        bad_spec = ComponentSpec(
            "probe",
            channels=(ChannelSpec("count"),),
            actions=(ActionSpec("use", program="missing"),),
        )
        registry = ComponentRegistry()
        with self.assertRaises(ValueError):
            registry.register(_FakeComponent(bad_spec))
        self.assertEqual(registry.components, ())
        self.assertEqual(registry.channels, ())
        self.assertEqual(registry.actions, ())
        self.assertEqual(registry.programs, ())

        wrong_version = ComponentSpec(
            "probe",
            channels=(ChannelSpec("count"),),
            actions=(ActionSpec("use", program="gate", program_version="9"),),
            programs=(
                CapabilitySpec("gate", threshold_gate_program(), version="1"),
            ),
        )
        with self.assertRaises(ValueError):
            registry.register(_FakeComponent(wrong_version))
        self.assertEqual(registry.components, ())
        self.assertEqual(registry.programs, ())

        good = ComponentSpec(
            "probe",
            channels=(ChannelSpec("count"),),
            actions=(ActionSpec("use", program="shared.gate"),),
        )
        with self.assertRaises(ValueError):
            registry.register(_FakeComponent(good))
        library = CapabilityLibrary()
        library.register_program(
            threshold_gate_program(), capability_id="shared.gate",
        )
        registry2 = ComponentRegistry(capabilities=library)
        registry2.register(_FakeComponent(good))
        self.assertEqual(
            registry2.action_program("probe.use"), ("shared.gate", "1"),
        )
        registry2.unregister("probe")
        with self.assertRaises(KeyError):
            registry2.action_program("probe.use")
        self.assertIn("shared.gate", library)


if __name__ == "__main__":
    unittest.main()
