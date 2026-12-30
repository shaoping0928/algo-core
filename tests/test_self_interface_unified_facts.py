"""V2 must be able to encode each live invocation and own its training data."""
import pickle
import unittest
from unittest.mock import Mock

import numpy as np

from core.arch import Node, NodeBank, State, SystemConfig, build_search_system
from core.self_interface.interface import SelfInterfaceConfig
from core.self_interface.protocol import ActionSpec, ComponentAdapter, ComponentSpec
from core.self_interface.session import ProgramTrigger
from core.self_interface.unified import UnifiedSelfConfig, UnifiedSelfModel
from tests.test_self_interface_control import _proposal_program
from tests.test_self_interface_graph_control import _bind_program
from tests.test_stage_recall import Stream


def _system(*, components=False, edge_refresh=False):
    return build_search_system(
        Stream, SystemConfig(
            max_episode_steps=2, horizon=1, epsilon=0., edge_refresh=edge_refresh,
        ),
        node_circuit_gpu=False, n_trees=2, ensemble_rounds=1,
        self_interface=SelfInterfaceConfig(
            unified=UnifiedSelfConfig(epochs=1), components=components,
        ),
    )


def _register_binder(interface):
    interface.capabilities.register_program(
        _bind_program(), capability_id="binder", authority="propose_only",
    )
    interface.register_trigger(ProgramTrigger("binder"))
    interface.control.set_mode("live")


class DynamicOperationTests(unittest.TestCase):
    def test_dynamic_graph_action_uses_fixed_encoding_even_after_fit(self):
        system = _system()
        model, interface = system.unified_self, system.self_interface
        system.collect_round(2)
        model.fit()
        original_actions = model.internal_actions
        _register_binder(interface)
        rows = system.collect_round(2)
        self.assertEqual([r.info["self_interface"]["graph_applied"] for r in rows], [1, 1])
        self.assertEqual((len(interface.edges), interface.clock, model.count), (1, 2, 4))
        self.assertEqual(model.internal_actions, original_actions)
        self.assertTrue({"graph.bind", "graph.unbind", "graph.update"} <= set(original_actions))
        self.assertEqual([r.action_set for r in model.replay], [
            ("none",), ("none",), ("graph.bind",), ("graph.bind",),
        ])
        self.assertEqual(model.evaluate()["count"], 4)
        model.fit()
        column = model.graph.dim + len(model.external_actions) + original_actions.index("graph.bind")
        self.assertEqual(model.linear_mean_x[column], .5)

    def test_missing_operation_prevents_live_effects_but_allows_shadow(self):
        system = _system(components=True)
        model, interface = system.unified_self, system.self_interface
        invoke = Mock(return_value={"changed": True})
        interface.components.register(ComponentAdapter(
            ComponentSpec("probe", actions=(ActionSpec("act"),)), invoke=invoke,
        ))
        _register_binder(interface)
        interface.capabilities.register_program(
            _proposal_program(), capability_id="probe_action", authority="propose_only",
        )
        interface.register_trigger(ProgramTrigger("probe_action", inputs={"score": 1.}))
        env = Stream(0)
        env.step = Mock(wraps=env.step)
        system.env_factory = lambda seed: env
        with self.assertRaisesRegex(ValueError, r"unknown internal action.*probe\.act"):
            system.collect_round(1)
        env.step.assert_not_called()
        invoke.assert_not_called()
        self.assertEqual((len(interface.edges), interface.clock, model.count), (0, 0, 0))
        self.assertEqual(interface.edges.receipts, ())
        interface.control.set_mode("shadow")
        system.collect_round(1)
        invoke.assert_not_called()
        self.assertEqual(model.replay[-1].action_set, ("none",))
        self.assertEqual([op.status for op in model.replay[-1].operations], ["shadow", "shadow"])

    def test_legacy_action_space_rejects_graph_edit_before_writeback(self):
        system = _system()
        model, interface = system.unified_self, system.self_interface
        model.internal_actions = ("none",)  # Width of a legacy unified-only model.
        _register_binder(interface)
        with self.assertRaisesRegex(ValueError, r"unknown internal action.*graph\.bind"):
            system.collect_round(1)
        self.assertEqual((len(interface.edges), interface.clock, model.count), (0, 0, 0))
        self.assertFalse(system.edge_bank.edges_of("association", source=0, target=1))
        self.assertEqual(interface.edges.receipts, ())

    def test_training_graph_refresh_reapplies_only_bound_overlays(self):
        system = _system(edge_refresh=True)
        interface = system.self_interface
        _register_binder(interface)
        rows = system.collect_round(4)
        receipts = interface.edges.receipts
        system.fit(rows)
        edge, = system.edge_bank.edges_of("association", source=0, target=1)
        self.assertEqual(edge.fixed_weight, .75)
        self.assertEqual(interface.edges.receipts, receipts)
        interface.edges.unbind_edge_bank(cleanup=True)
        system.fit(rows)
        self.assertFalse(system.edge_bank.edges_of("association", source=0, target=1))
        self.assertEqual(len(interface.edges), 1)


class UnifiedHistoryTests(unittest.TestCase):
    def test_return_and_public_replay_cannot_rewrite_training_or_scoring(self):
        model = UnifiedSelfModel(
            NodeBank([Node(0, "x", "observed", 0, 1, True)]),
            external_actions=(0,), config=UnifiedSelfConfig(epochs=1),
        )
        returned = model.observe(
            State([0.], info={"trace": [np.array([2.])]}), 0, None, State([1.]),
        )
        for row in (returned, model.replay[0]):
            row.state.info["trace"][0][:] = 99.
            row.state.vector[:] = -1.
            row.next_state.vector[:] = 99.
            row.next_state.node_values[model.graph.input_nodes[0].id] = 7.
        model.fit()
        self.assertEqual(model.linear_mean_y[0], 1.)
        self.assertEqual(model.evaluate()["state_baseline_mae"], 1.)
        saved, = model.replay
        self.assertEqual(saved.state.info["trace"][0][0], 2.)
        self.assertEqual(saved.next_state.node_values, {})

    def test_legacy_checkpoint_keeps_bounded_private_history(self):
        model = UnifiedSelfModel(
            NodeBank([Node(0, "x", "observed", 0, 1, True)]),
            external_actions=(0,), config=UnifiedSelfConfig(capacity=1, epochs=1),
        )
        model.observe(State([0.]), 0, None, State([1.]))
        legacy = vars(model).copy()
        legacy["replay"] = legacy.pop("_replay")
        restored = UnifiedSelfModel.__new__(UnifiedSelfModel)
        restored.__setstate__(pickle.loads(pickle.dumps(legacy)))
        self.assertEqual(restored.fit().linear_mean_y[0], 1.)
        restored.observe(State([1.]), 0, None, State([4.]))
        self.assertEqual((restored.count, len(restored.replay)), (2, 1))
        self.assertEqual(restored.fit().linear_mean_y[0], 3.)
        restored.reset()
        self.assertEqual((restored.count, len(restored.replay)), (0, 0))
