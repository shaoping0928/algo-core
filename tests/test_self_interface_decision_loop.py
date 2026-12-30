"""Causal checks for both hosts. No task-specific state or reward is needed."""
from __future__ import annotations

import unittest

import numpy as np

from core.arch import InputNode, Node, NodeBank, State
from core.self_interface.adapters import unified_forecast
from core.self_interface.intrinsics import SnapshotView
from core.self_interface.programs import passive_prediction_program
from core.self_interface.residual import ResidualTracker
from core.self_interface.session import InternalOperation
from core.self_interface.standalone import OnlineSelfController, SelfInterfaceRuntime
from core.self_interface.unified import UnifiedSelfConfig, UnifiedSelfModel


class UnifiedDecisionTests(unittest.TestCase):
    def setUp(self):
        bank = NodeBank(
            [Node(0, "sensor", "observed", 0, 1, True)],
            input_nodes=[InputNode(-1, "monitor.x", source="internal")],
        )
        self.model = UnifiedSelfModel(
            bank, external_actions=(0, 1), internal_actions=("memory.reset", "graph.bind"),
            config=UnifiedSelfConfig(epochs=1),
        )

    def test_learn_invocations_without_feeding_results_into_the_model(self):
        state = State([0.], node_values={-1: 0.})
        for status in ("changed", "unchanged", "unverified", "shadow", "failed", "unselected"):
            operations = (
                InternalOperation("memory.reset", status, "p", "2"),
                InternalOperation("graph.bind", "changed"),
            )
            row = self.model.observe(state, 1, "none", State([1.]), operations=operations)
            called = status in ("changed", "unchanged", "unverified")
            self.assertEqual(row.internal_action, "memory.reset" if called else "graph.bind")
            self.assertEqual(row.operations, operations)
            np.testing.assert_array_equal(
                self.model.action_onehot(1, row.action_set), [0, 1, int(called), 1, 0],
            )
        self.model.fit()
        # Both components are present at fit time, including the invocation
        # that returned unchanged. No reward or effect bit enters the input.
        np.testing.assert_allclose(self.model.linear_mean_x[-3:], [.5, 1., 0.])
        self.assertEqual(self.model.evaluate()["count"], 6)

    def test_read_only_host_forecast_exposes_joint_nodes_and_no_future_action(self):
        state = State([0.], node_values={-1: 1.})
        for a in (0, 1):
            self.model.observe(state, a, None, State([a], node_values={-1: 2. + a}))
        self.model.fit()
        read = unified_forecast(self.model, state)
        snapshot = SnapshotView(channels={"monitor.x": 1.})
        expected = [self.model.predict_values(state, a, None) for a in (0, 1)]
        for a, values in ((None, np.mean(expected, axis=0)), (1, expected[1])):
            pred = read(snapshot, a, targets=("core:0", "self:monitor.x"))
            np.testing.assert_allclose([pred["core:0"], pred["self:monitor.x"]], values)
        with self.assertRaises(ValueError):
            read(snapshot, 1, horizon=2)
        with self.assertRaises(ValueError):
            read(snapshot, 2)
        self.assertEqual(self.model.count, 2)
        self.assertEqual(state.node_values, {-1: 1.})


class StandaloneDecisionTests(unittest.TestCase):
    @staticmethod
    def forecast(snapshot, action, *, targets, horizon, head):
        return {"core:observation": [1. if head == "linear" else 0.]}

    def test_only_the_executed_action_updates_the_following_choice(self):
        for mode in ("live", "shadow", "off"):
            with self.subTest(mode=mode):
                runtime = SelfInterfaceRuntime(control_mode=mode, forecast_choice=True)
                def begin():
                    runtime.begin(np.zeros(1), planned_action=1, predictor=self.forecast)
                    self.assertFalse(runtime.failures)
                begin()
                runtime.finish(np.ones(1), executed_action=0)
                self.assertEqual(runtime.paired_forecasts, 0)
                begin()
                self.assertFalse(runtime.linear_dynamics)
                runtime.finish(np.ones(1), executed_action=1)
                self.assertEqual(runtime.paired_forecasts, 1)
                self.assertEqual(runtime.policy_component.linear_gain, 1.0)
                self.assertFalse(runtime.linear_dynamics)
                begin()
                self.assertEqual(runtime.linear_dynamics, mode == "live")
                full, linear = runtime.operations
                self.assertFalse(full.executed)
                self.assertEqual((linear.capability_id, linear.capability_version),
                                 ("use_linear", "1"))
                self.assertEqual(linear.status, {"live": "changed", "shadow": "shadow",
                                  "off": "unselected"}[mode])
                runtime.finish(np.ones(1), executed_action=1)
                begin()
                if mode == "live":
                    self.assertEqual(runtime.operations[1].status, "unchanged")
                    runtime.interface.control.set_mode("off")
                    self.assertFalse(runtime.linear_dynamics)

    def test_action_of_next_plan_changes_with_the_same_hazard_model(self):
        class Pair:
            ready = True
            updates = 0

            @staticmethod
            def predict(x):
                return np.column_stack((x[:, 1], x[:, 0]))

            @staticmethod
            def _linear(x):
                return np.column_stack((x[:, 2], np.zeros(len(x))))

        controller = OnlineSelfController(obs_dim=1)
        controller.model = Pair()
        obs = np.zeros(1)
        snapshot = SnapshotView(core={"0": 0.})
        self.assertEqual(controller.forecast(snapshot, 0)["core:0"], 1.)
        self.assertEqual(controller.forecast(snapshot, 0, head="linear")["core:0"], 0.)
        self.assertEqual(controller.forecast(snapshot, None)["core:0"], .5)
        self.assertEqual(controller.choose_action(obs, explore=False, horizon=2), 1)
        controller.linear_dynamics = True
        self.assertEqual(controller.choose_action(obs, explore=False, horizon=2), 0)

    def test_capacity_pressure_and_named_heads_do_not_depend_on_trigger_order(self):
        heads = ("slow-v1", "slow_v1")
        programs = [passive_prediction_program("core:0", head=h) for h in heads]
        self.assertNotEqual(programs[0].name, programs[1].name)
        def settle(order):
            tracker = ResidualTracker(max_pending=1)
            tracker.issue([
                dict(capability_id=heads[i], capability_version="1", clock=0, state_version=0,
                     target="core:0", horizon=1, source="formal", value=float(i), action_id=1)
                for i in order
            ], SnapshotView(core={"0": 0.}))
            row, = tracker.settle(SnapshotView(clock=1, core={"0": 1.}), executed_action=1)
            return row.capability_id, row.error
        self.assertEqual(settle([0, 1]), settle([1, 0]))
