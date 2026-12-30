"""Integration checks at observation, staging and learning boundaries."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from core.arch import InputNode, Node, NodeBank, State
from core.self_interface.interface import SelfInterface
from core.self_interface.intrinsics import SnapshotView
from core.self_interface.machine import ProgramResult
from core.self_interface.session import ProgramTrigger
from core.self_interface.standalone import OnlineSelfController, SelfInterfaceRuntime
from core.self_interface.unified import UnifiedSelfModel


class ObservationOwnershipTests(unittest.TestCase):
    def test_unified_observe_keeps_both_state_snapshots(self):
        bank = NodeBank(
            [Node(0, "x", "observed", 0, 1, True)],
            input_nodes=(InputNode(-1, "monitor", source="internal"),),
        )
        model = UnifiedSelfModel(bank, external_actions=(0,))
        before, after = [
            State(
                [x], info={"nested": {"buffer": np.array([x])}},
                node_ids=[0], observed_mask=[True], node_values={-1: x + .5},
            )
            for x in (0., 1.)
        ]
        model.observe(before, 0, None, after)
        for state in (before, after):
            state.vector[:] = 99.
            state.node_values.clear()
            state.node_ids[:] = 9
            state.observed_mask[:] = False
            state.info["nested"]["buffer"][:] = 99.
        row, = model.replay
        for x, state in enumerate((row.state, row.next_state)):
            np.testing.assert_array_equal(model.graph.encode(state), [x, x + .5])
            np.testing.assert_array_equal(state.node_ids, [0])
            np.testing.assert_array_equal(state.observed_mask, [True])
            np.testing.assert_array_equal(state.info["nested"]["buffer"], [x])

    def test_reused_observation_buffer_keeps_real_deltas_in_training_and_replay(self):
        class ReusingEnv:
            def __init__(self):
                self.buffer = np.zeros(1, dtype=float)

            def reset(self):
                self.buffer.fill(0.)
                return self.buffer

            def step(self, action):
                self.buffer += 1.
                return self.buffer, 0., self.buffer[0] == 2.

        runtime = SelfInterfaceRuntime(replay_capacity=4)
        controller = OnlineSelfController(obs_dim=1, update_mode="online")
        controller.train(ReusingEnv(), runtime=runtime, total_frames=4)
        expected = [(0., 1.), (1., 2.)] * 2
        self.assertEqual(
            [(f.obs[0], f.next_obs[0]) for f in controller.replay], expected,
        )
        recorded = runtime.interface.replay.entries
        self.assertEqual(
            [(r.observation[0], r.next_observation[0]) for r in recorded], expected,
        )
        self.assertEqual(
            [(r.before.core["0"], r.after.core["0"]) for r in recorded], expected,
        )
        np.testing.assert_array_equal(controller.model.buffer_x[:4, 0], [0., 1.] * 2)
        np.testing.assert_array_equal(controller.model.buffer_y[:4, 0], np.ones(4))


def _result(key, target="core:0", *, propose=False):
    stamp = {"clock": 0, "state_version": 0}
    proposal = dict(stamp, component="test", operation="invoke", score=1.)
    return ProgramResult(
        outputs={}, cost=1., fuel_used=1,
        staged_attributes=(dict(stamp, layer="passive", key=key, value=1.),),
        staged_predictions=(dict(
            stamp, source="passive", horizon=1, target=target, value=1.,
        ),),
        staged_proposals=(proposal,) if propose else (),
    )


class CommitBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = SnapshotView(clock=0, version=0, core={"0": 0.})
        self.interface = SelfInterface(
            triggers=(ProgramTrigger("first"), ProgramTrigger("second")),
        )

    def test_invalid_trigger_batch_leaves_no_prediction_or_attribute(self):
        for mode in ("off", "live"):
            with self.subTest(mode=mode):
                self.interface.control.set_mode(mode)
                self.interface.components = Mock(actions=("test.invoke",))
                results = [_result("a", propose=True), _result("b", target="bad")]
                before = self.interface.checkpoint()
                with patch.object(self.interface, "execute_capability", side_effect=results):
                    with self.assertRaisesRegex(ValueError, "snapshot reference"):
                        self.interface.begin_step(self.snapshot)
                self.assertEqual(self.interface.checkpoint(), before)
                self.interface.components.invoke.assert_not_called()

    def test_invalid_action_output_prevents_partial_trigger_commit(self):
        self.interface.control.set_mode("live")
        registry = self.interface.components = Mock(actions=("test.invoke",))
        registry.action_spec.return_value.cost = 0.
        registry.action_program.return_value = ("action", "v1")
        results = [
            _result("a", propose=True), _result("b"), _result("c", target="bad"),
        ]
        with patch.object(self.interface, "execute_capability", side_effect=results):
            with self.assertRaisesRegex(ValueError, "snapshot reference"):
                self.interface.begin_step(self.snapshot)
        self.assertEqual(self.interface.attributes.entries, ())
        self.assertEqual(self.interface.residuals.pending, ())

    def test_one_failed_trigger_does_not_discard_independent_valid_outputs(self):
        results = [_result("a"), RuntimeError("unavailable")]
        with patch.object(self.interface, "execute_capability", side_effect=results):
            report = self.interface.begin_step(self.snapshot)
        self.assertEqual(report.failures, (("second", "RuntimeError: unavailable"),))
        self.assertEqual(report.committed_attributes, 1)
        self.assertEqual(self.interface.attributes.value("passive", "a"), 1.)
        pending, = self.interface.residuals.pending
        self.assertEqual(pending.prediction_id, 1)
