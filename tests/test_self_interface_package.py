import unittest

from core import self_interface as si
from core.arch import (
    ComponentRegistry,
    PassiveAttributeConfig,
    PassiveAttributeField,
    SelfInterface,
    SelfInterfaceConfig,
    SystemConfig,
    UnifiedSelfConfig,
    UnifiedSelfModel,
    build_search_system,
)
from tests.test_stage_recall import Stream


class SelfInterfacePackageTests(unittest.TestCase):
    def test_canonical_package_and_legacy_wrappers_are_same_objects(self):
        import core.arch.component_protocol as old_protocol
        import core.arch.passive_attributes as old_passive
        import core.arch.unified_self as old_unified

        self.assertIs(si.ComponentRegistry, ComponentRegistry)
        self.assertIs(si.UnifiedSelfModel, UnifiedSelfModel)
        self.assertIs(si.PassiveAttributeField, PassiveAttributeField)
        self.assertIs(old_protocol.ComponentRegistry, ComponentRegistry)
        self.assertIs(old_protocol.EncoderComponent, si.EncoderComponent)
        self.assertIs(old_passive.PassiveAttributeField, PassiveAttributeField)
        self.assertIs(old_unified.UnifiedSelfModel, UnifiedSelfModel)
        self.assertEqual(
            set(si.__all__) & {"SelfInterface", "SelfInterfaceConfig"},
            {"SelfInterface", "SelfInterfaceConfig"},
        )

    def test_self_interface_config_normalizes_and_validates(self):
        config = SelfInterfaceConfig(unified=True, passive=True, components=True)
        self.assertIsInstance(config.unified, UnifiedSelfConfig)
        self.assertIsInstance(config.passive, PassiveAttributeConfig)
        self.assertTrue(config.components)
        off = SelfInterfaceConfig(unified=False, passive=False, components=False)
        self.assertIsNone(off.unified)
        self.assertIsNone(off.passive)
        with self.assertRaises(TypeError):
            SelfInterfaceConfig(unified=object())
        with self.assertRaises(TypeError):
            SelfInterfaceConfig(passive=object())
        with self.assertRaises(TypeError):
            SelfInterfaceConfig(components=1)

    def test_factory_single_entry(self):
        system = build_search_system(
            Stream,
            SystemConfig(max_episode_steps=4, horizon=1, epsilon=0.0),
            node_circuit_gpu=False, n_trees=2, ensemble_rounds=1,
            self_interface=SelfInterfaceConfig(
                unified=UnifiedSelfConfig(hidden_dims=(8,), epochs=2),
                passive=PassiveAttributeConfig(memory_capacity=4),
                components=True,
            ),
        )
        self.assertIsInstance(system.self_interface, SelfInterface)
        self.assertIsInstance(system.self_interface.unified, UnifiedSelfModel)
        self.assertIsInstance(system.self_interface.passive, PassiveAttributeField)
        self.assertIsInstance(system.self_interface.components, ComponentRegistry)
        self.assertIs(system.unified_self, system.self_interface.unified)
        self.assertIs(system.passive_attributes, system.self_interface.passive)
        self.assertIs(system.component_registry, system.self_interface.components)
        self.assertIsInstance(system.self_interface.runtime, si.ProgramRuntime)
        self.assertIsInstance(system.self_interface.capabilities, si.CapabilityLibrary)
        self.assertIs(
            system.self_interface.capabilities.runtime,
            system.self_interface.runtime,
        )
        self.assertIs(
            system.component_registry.capabilities,
            system.self_interface.capabilities,
        )
        rows = system.collect_round(4)
        self.assertTrue(all("passive_attributes" in row.info for row in rows))

        default = build_search_system(
            Stream,
            SystemConfig(max_episode_steps=4),
            node_circuit_gpu=False, n_trees=2, ensemble_rounds=1,
        )
        self.assertIsNone(default.self_interface)
        self.assertIsNone(default.unified_self)
        self.assertIsNone(default.passive_attributes)
        self.assertIsNone(default.component_registry)

        with self.assertRaises(ValueError):
            build_search_system(
                Stream, self_interface=SelfInterfaceConfig(components=True),
                component_protocol=True,
            )
        with self.assertRaises(TypeError):
            build_search_system(Stream, self_interface=object())


if __name__ == "__main__":
    unittest.main()
