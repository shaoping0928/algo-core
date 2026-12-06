import unittest

import numpy as np

from core.arch import (
    QPlanner,
    RidgeWorldModel,
    SystemConfig,
    StateTransition,
    build_reference_q_system,
)
from core.arch.stage_horizon import OpenDemand
from core.arch.stage_wire import (
    StageVisit,
    WiredPlanner,
    continuation_value,
    factor_lift,
    wire_from_transitions,
)
from core.arch.toy import LineWalk
from core.arch.types import Plan, Signal, State, Transition


STAGE = 5
FACTOR = 7


class Value:
    def q_values(self, _state):
        return np.asarray([1.0, 0.2])


class World:
    def __init__(self):
        self.calls = []

    def predict(self, state, action, _history):
        self.calls.append(int(action))
        mark = 1.0 if int(action) == 1 else 0.0
        return State(np.asarray([mark]))


class Inner:
    def plan(self, state, world, value, objective, action_space, history):
        return Plan([0], [state], cost=-1.0)


def read_factors(state):
    if float(state.as_array()[0]) > 0.5:
        return (FACTOR,)
    return ()


def visits():
    rows = []
    for episode, factor, reached, native in (
        (0, True, True, 3.0),
        (1, True, True, 3.0),
        (2, False, False, 0.0),
        (3, False, False, 0.0),
    ):
        rows.append(StageVisit(
            episode, STAGE, (FACTOR,) if factor else (),
            reached, 4, native, terminal=not reached, next_stage=None,
        ))
    return tuple(rows)


def planner():
    return WiredPlanner(
        Inner(),
        OpenDemand(STAGE, (FACTOR,), 1.0, 4),
        visits(),
        read_factors,
        min_episodes=2,
        prior=1.0,
        shrinkage=1.0,
    )


class StageWireTests(unittest.TestCase):
    def test_supported_factor_moves_the_action_the_inner_planner_kept(self):
        world = World()
        state = State(np.zeros(1))
        plan = planner().plan(
            state, world, Value(), None, (0, 1), np.zeros(0),
        )
        self.assertEqual(plan.first_action, 1)
        self.assertEqual(plan.components["local_action"], 0.0)
        self.assertEqual(plan.components["changed"], 1.0)
        self.assertGreater(plan.components["bonus"], 0.8)
        self.assertEqual(world.calls, [0, 1])
        self.assertEqual(float(plan.states[0].as_array()[0]), 1.0)

    def test_unknown_lift_keeps_the_inner_action(self):
        thin = visits()[:3]
        chosen = WiredPlanner(
            Inner(), OpenDemand(STAGE, (FACTOR,), 1.0, 4), thin, read_factors,
            min_episodes=2,
        )
        plan = chosen.plan(
            State(np.zeros(1)), World(), Value(), None, (0, 1), np.zeros(0),
        )
        self.assertEqual(plan.first_action, 0)
        self.assertEqual(plan.components["bonus"], 0.0)
        known, _lift = factor_lift(thin, STAGE, FACTOR, min_episodes=2)
        self.assertFalse(known)

    def test_censored_commit_does_not_change_the_record(self):
        original = planner()
        kept = original.commit(StageVisit(
            9, STAGE, (FACTOR,), False, 1, -1.0, False, censored=True,
        ))
        self.assertIs(kept, original)
        self.assertEqual(len(original.visits), 4)

    def test_commit_advances_the_demand_and_stores_only_that_visit(self):
        updated = planner().commit(StageVisit(
            4, STAGE, (FACTOR,), True, 3, 3.0, False, next_stage=STAGE,
        ))
        self.assertIsNone(updated.demand)
        self.assertEqual(len(updated.visits), 5)
        self.assertGreater(
            continuation_value(updated.visits, STAGE, shrinkage=1.0), 0.0,
        )

    def test_training_rows_select_the_channel_that_lifts_survival(self):
        rows = []
        for episode, level, dopamine in (
            (0, 1.0, 3.0),
            (1, 1.0, 3.0),
            (2, 0.0, 0.0),
            (3, 0.0, 0.0),
        ):
            for step, clock in enumerate((0.0, 1.0, 2.0)):
                obs = np.asarray([level, clock], dtype=float)
                rows.append(Transition(
                    obs, 1 if level > 0.5 else 0, obs,
                    Signal(dopamine=dopamine if step == 2 else 0.0, done=step == 2),
                    episode=episode, step=step,
                ))
        wired = wire_from_transitions(Inner(), rows, budget=4, shrinkage=1.0)
        self.assertIsNotNone(wired.demand)
        self.assertEqual(wired.demand.factor_ids, (0,))
        self.assertEqual(wired.factors_in(np.asarray([1.0, 9.0])), ())
        self.assertEqual(wired.factors_in(np.asarray([2.0, 9.0])), (0,))
        self.assertEqual(wired.action_effects[1] - wired.action_effects[0], 1.0)
        wired.begin_episode()
        self.assertEqual(wired.demand.remaining, 4)
        wired.advance(())
        self.assertEqual(wired.demand.remaining, 3)
        wired.advance((0,))
        self.assertIsNone(wired.demand)

    def test_stage_wiring_installs_without_replacing_the_default(self):
        plain = build_reference_q_system(
            lambda seed: LineWalk(seed=seed),
            SystemConfig(rounds=1, steps_per_round=20, max_episode_steps=5, seed=0),
        )
        plain.fit(plain.collect_round())
        self.assertIsInstance(plain.planner, QPlanner)
        wired = build_reference_q_system(
            lambda seed: LineWalk(seed=seed),
            SystemConfig(
                rounds=1, steps_per_round=40, max_episode_steps=5,
                seed=0, stage_wiring=True,
            ),
        )
        wired.fit(wired.collect_round())
        self.assertIsInstance(wired.planner, WiredPlanner)
        self.assertIsInstance(wired.planner.inner, QPlanner)
        self.assertIs(wired.policy.planner, wired.planner)

    def test_world_model_reads_the_action_that_actually_lands(self):
        rows = []
        for index in range(20):
            history = np.zeros(4)
            flap = float(index % 2)
            history[2] = flap
            rows.append(StateTransition(
                state=State(np.zeros(1)),
                action=0,
                next_state=State(np.asarray([0.2 if flap else 0.0])),
                signal=Signal(),
                history=history,
            ))
        world = RidgeWorldModel(1, (0, 1), history_dim=4, ridge=1e-8)
        world.fit(rows)
        idle = world.predict(State(np.zeros(1)), 0, np.zeros(4)).as_array()[0]
        lagged = np.zeros(4)
        lagged[2] = 1.0
        flap = world.predict(State(np.zeros(1)), 0, lagged).as_array()[0]
        self.assertGreater(flap, idle + 0.1)

    def test_default_system_still_uses_the_q_planner(self):
        system = build_reference_q_system(
            lambda seed: LineWalk(seed=seed),
            SystemConfig(seed=0, horizon=1),
        )
        self.assertIsInstance(system.planner, QPlanner)


if __name__ == "__main__":
    unittest.main()
