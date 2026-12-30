import unittest

import numpy as np

from core.self_interface.intrinsics import EdgeView, SnapshotView
from core.self_interface.programs import passive_prediction_program
from core.self_interface.replay import ReplayLog, ReplaySignal
from core.self_interface.session import ProgramTrigger
from core.self_interface.standalone import OnlineSelfController, SelfInterfaceRuntime


class _Stream:
    """Each reset consumes fresh state from the same seeded environment."""

    def __init__(self, seed=0):
        self.rng = np.random.RandomState(seed)

    def reset(self):
        self.x = self.rng.normal()

    def obs(self):
        return np.array([self.x])

    def step(self, action):
        self.x += action + 1
        return self.obs(), 0., False

    def feedback(self):
        return {"pain": abs(self.x), "dopamine": 1.}


def train(**kwargs):
    runtime = SelfInterfaceRuntime()
    controller = OnlineSelfController(
        obs_dim=1, action_space=(0, 1), online_min_updates=1, **kwargs,
    )
    controller.train(_Stream(), runtime=runtime, total_frames=4, max_episode_steps=2)
    return controller, runtime


class HostClockTests(unittest.TestCase):
    def test_planner_checks_execution_permission_again_before_use(self):
        runtime = SelfInterfaceRuntime(control_mode="live", forecast_choice=True)
        runtime.policy_component.linear_gain = 1.
        controller = OnlineSelfController(obs_dim=1)
        env = _Stream()
        plans = []

        def choose(obs, **kwargs):
            plans.append(controller.linear_dynamics)
            return 0

        def step(action):
            if len(plans) == 1:
                self.assertTrue(runtime.linear_dynamics)
                runtime.interface.control.set_mode("off")
            return _Stream.step(env, action)

        controller.choose_action = choose
        env.step = step
        controller.train(env, runtime=runtime, total_frames=2)
        self.assertEqual(plans, [False, False])

    def test_reject_premature_action_confirmation_in_checkpoint(self):
        runtime = SelfInterfaceRuntime()
        runtime.interface.residuals.issue([dict(
            clock=0, state_version=0, target="core:0", horizon=2,
            source="formal", value=1., action_id=1,
        )], SnapshotView(core={"0": 0.}))
        bad = runtime.interface.checkpoint()
        bad["residuals"]["pending"][0]["action_verified"] = True
        with self.assertRaises(ValueError):
            SelfInterfaceRuntime().interface.load_checkpoint(bad)

    def test_frozen_before_and_current_post_update_facts(self):
        controller, runtime = train(update_mode="online")
        steps = runtime.interface.replay.entries
        self.assertEqual(controller.model.updates, 4)
        self.assertEqual([s.before.channels["policy.model_updates"] for s in steps], [0, 0, 0, 2])
        self.assertEqual([s.after.channels["policy.model_updates"] for s in steps], [0, 0, 2, 4])
        self.assertEqual([s.after.channels["policy.prediction_ready"] for s in steps], [0, 0, 1, 1])

    def test_batch_fit_in_last_frame_is_visible_once(self):
        runtime = SelfInterfaceRuntime()
        controller = OnlineSelfController(obs_dim=1, action_space=(0, 1), epochs=1)
        controller.train(_Stream(), runtime=runtime, total_frames=32, max_episode_steps=32, fit_every=32)
        self.assertEqual(controller.learn_updates, 1)
        self.assertEqual(runtime.interface.replay.latest.after.channels["policy.model_updates"], 1)

    def test_invalid_action_retry_and_checkpoint_clock(self):
        runtime = SelfInterfaceRuntime()
        runtime.begin([1.])
        with self.assertRaises(ValueError):
            runtime.finish([2.], executed_action=False)
        self.assertEqual((runtime.clock, runtime.interface.clock), (0, 0))
        self.assertEqual(runtime.finish([2.], executed_action=0).clock, 1)
        restored = SelfInterfaceRuntime()
        restored.interface.load_checkpoint(runtime.interface.checkpoint())
        self.assertEqual(restored.begin([2.]).clock, 1)
        self.assertEqual(restored.finish([3.], executed_action=0).clock, 2)

    def test_numpy_forecast_is_a_valid_fact(self):
        runtime = SelfInterfaceRuntime()
        spec = passive_prediction_program("core:0", name="scalar")
        runtime.interface.capabilities.register_program(spec)
        runtime.interface.register_trigger(ProgramTrigger("scalar", inputs={"action": 0}))
        runtime.begin([1.], planned_action=0, predictor=lambda *a, **kw: {"core:0": np.float32(2)})
        runtime.finish([2.], executed_action=0)
        self.assertTrue(any(r.target == "core:0" and r.error == 0 for r in runtime.interface.residuals.reports))

    def test_numeric_side_channels_accept_the_same_scalars_as_forecasts(self):
        edge = EdgeView("a", "b", "association", np.float32(.25), np.int32(3))
        self.assertEqual((edge.weight, edge.value), (.25, 3.))
        self.assertEqual(ReplaySignal(pain=np.float32(.25)).pain, .25)
        for bad in (np.bool_(True), np.float32(np.inf), np.nan):
            with self.assertRaises(ValueError):
                EdgeView("a", "b", "association", bad)
            with self.assertRaises(ValueError):
                ReplaySignal(pain=bad)

    def test_replay_owns_arrays_and_reuses_continuous_environment(self):
        _, runtime = train()
        log = runtime.interface.replay
        other = ReplayLog(capacity=1)
        returned = other.append(log.latest)
        returned.after.core["observation"][0] = 77.
        self.assertNotEqual(other.latest.after.core["observation"][0], 77.)
        log.entries[0].before.core["observation"][0] = 55.
        log.latest.next_observation[0] = 99.
        self.assertNotEqual(log.entries[0].before.core["observation"][0], 55.)
        self.assertEqual(log.replay_environment(_Stream).matched_steps, 4)
        restored = SelfInterfaceRuntime()
        restored.interface.load_checkpoint(runtime.interface.checkpoint())
        self.assertEqual(restored.interface.replay.replay_environment(_Stream).matched_steps, 4)

    def test_truncated_log_cannot_reconstruct_missing_rng_or_actions(self):
        _, runtime = train()
        for capacity in (1, 2, 3):
            log = ReplayLog(capacity=capacity)
            for step in runtime.interface.replay.entries:
                log.append(step)
            with self.assertRaisesRegex(ValueError, "prefix|preceding"):
                log.replay_environment(_Stream)

    def test_frozen_cold_start_evaluation_does_not_advance_training_rng(self):
        controller, _ = train()
        state = controller.rng.get_state()
        first = controller.evaluate(_Stream, seeds=[12], max_steps=17)
        self.assertEqual(first, controller.evaluate(_Stream, seeds=[12], max_steps=17))
        self.assertEqual(controller.rng.get_state()[2:], state[2:])
        np.testing.assert_array_equal(controller.rng.get_state()[1], state[1])


class StateContractTests(unittest.TestCase):
    def test_forecast_is_the_exact_next_planning_state_for_either_readout(self):
        class Heads:
            ready = True

            def predict(self, x):
                self.seen.append(x.copy())
                return np.column_stack((x[:, 2], -x[:, 3], np.zeros(len(x))))

            def _linear(self, x):
                return np.column_stack((x[:, 3], -x[:, 2], np.zeros(len(x))))

        c = OnlineSelfController(obs_dim=2)
        c.model = Heads()
        obs = np.array([20., -130.])
        snapshot = SnapshotView(core={"0": obs[0], "1": obs[1]})
        for head in ("full", "linear"):
            c.model.seen = []
            c.linear_dynamics = head == "linear"
            forecasts = [c.forecast(snapshot, a, head=head)["core:observation"] for a in (0, 1)]
            np.testing.assert_equal(forecasts[0 if head == "full" else 1], [21., -130.])
            c.model.seen.clear()
            c.choose_action(obs, explore=False, horizon=2)
            np.testing.assert_equal(c.model.seen[1][:, :2], np.repeat(forecasts, 2, axis=0))
        np.testing.assert_equal(obs, [20., -130.])

    def test_bound_only_learns_real_increments_and_respects_units(self):
        for scale in (np.array([1., 1.]), np.array([100., .125])):
            c = OnlineSelfController(obs_dim=2)
            start = np.array([70., -40.]) * scale
            c.observe_step(start, 0, start + np.array([1., 2.]) * scale,
                           pain=0, dopamine=0, step=0)
            snapshot = SnapshotView(core={"0": start[0], "1": start[1]})
            # The marginal is an average over possible *projected* outcomes.
            c.model.predict = lambda x: np.column_stack((
                (1000 * x[:, 2] - x[:, 3]) * scale[0],
                -1000 * np.ones(len(x)) * scale[1], np.zeros(len(x))))
            for _ in range(2):
                np.testing.assert_allclose(c.forecast(snapshot, 0)["core:observation"],
                                           start + np.array([1., -2.]) * scale)
                np.testing.assert_allclose(c.forecast(snapshot, None)["core:observation"],
                                           start + np.array([0., -2.]) * scale)
            c.observe_step(start, 0, start + 7 * scale, pain=0, dopamine=0, step=1)
            np.testing.assert_allclose(c.forecast(snapshot, 0)["core:observation"],
                                       start + np.array([7., -7.]) * scale)


if __name__ == "__main__":
    unittest.main()
