import copy
import json
import unittest

import numpy as np

from core.arch import SystemConfig, build_search_system
from core.arch.types import Signal
from core.self_interface.attributes import ProgramAttributeStore
from core.self_interface.audit import ProgramAuditLog
from core.self_interface.capabilities import CapabilityLibrary
from core.self_interface.checkpoint import CHECKPOINT_VERSION
from core.self_interface.control import (
    InternalControlConfig,
    InternalController,
)
from core.self_interface.graph import ProgramGraphStore
from core.self_interface.intrinsics import EdgeView, SnapshotView
from core.self_interface.interface import SelfInterface, SelfInterfaceConfig
from core.self_interface.isa import (
    MISSING,
    Effect,
    Instruction,
    OperandRef,
    ProgramSpec,
    ValueType,
)
from core.self_interface.programs import self_monitor_program
from core.self_interface.protocol import ComponentRegistry
from core.self_interface.replay import (
    EnvironmentReplayMismatch,
    EnvironmentReplayResult,
    ReplayLog,
    ReplaySignal,
    ReplayStep,
    decode_replay_step,
    decode_snapshot,
    encode_replay_step,
    encode_snapshot,
)
from core.self_interface.residual import ResidualTracker
from core.self_interface.session import InternalOperation, ProgramTrigger
from tests.test_stage_recall import Stream


class _SeedEnv:
    action_space = (0, 1)
    obs_dim = 1

    def __init__(self, seed):
        self.seed = int(seed)
        self.reset()

    def reset(self):
        self.step_id = 0
        self.value = float(self.seed % 7) + 1.0
        return np.asarray([self.value], dtype=float)

    def step(self, action):
        self.step_id += 1
        self.value = self.value + 0.5 + 0.25 * float(action)
        done = self.step_id >= 3
        signal = Signal(
            dopamine=float(self.value),
            pain=1.0 if done else 0.0,
            done=done,
        )
        return np.asarray([self.value], dtype=float), signal, done


def _snapshot(clock=0, value=1.0):
    return SnapshotView(
        clock=clock,
        version=clock,
        core={"0": value},
        channels={"chan": np.asarray([value, value + 1.0])},
        attributes={"passive:x": value * 2.0},
        residuals={"core:0": 0.5},
        edges=(EdgeView("0", "1", "association", 0.25),),
    )


def _guess_program(horizon=2):
    return ProgramSpec(
        "emit_guess",
        inputs=(("value", ValueType("scalar")),),
        outputs=(("out", ValueType("scalar")),),
        instructions=(
            Instruction(
                "add",
                (OperandRef.input("value"), OperandRef.const(1.0)),
                ("guess",),
            ),
            Instruction(
                "emit_prediction",
                (OperandRef.temp("guess"),),
                ("emitted",),
                {
                    "target": "core:0",
                    "source": "passive",
                    "horizon": horizon,
                },
            ),
            Instruction(
                "copy", (OperandRef.temp("guess"),), ("out",),
            ),
        ),
        output_map={"out": OperandRef.temp("out")},
        max_effect=Effect.EMIT,
        max_fuel=8,
    )


def _propose_program():
    return ProgramSpec(
        "propose_reset_bias",
        inputs=(("score", ValueType("scalar")),),
        outputs=(("ok", ValueType("scalar")),),
        instructions=(
            Instruction(
                "propose_operation",
                (OperandRef.input("score"),),
                ("ok",),
                {
                    "component": "world",
                    "operation": "reset_bias",
                    "params": {},
                },
            ),
        ),
        output_map={"ok": OperandRef.temp("ok")},
        max_effect=Effect.PROPOSE,
        max_fuel=4,
    )


class ReplayValueTests(unittest.TestCase):
    def test_internal_operations_are_preserved_in_order_across_checkpoint(self):
        source = SelfInterface(replay=ReplayLog(capacity=2))
        operations = [
            InternalOperation("world.reset_bias", "unselected", "a", "1", score=.2),
            InternalOperation("world.reset_bias", "unchanged", "b", "2", score=.8),
            InternalOperation(
                "graph.bind", "changed", src="bad", dst="1", kind="association",
                weight=.75, host_status="skipped", host_reason="unsupported_node",
            ),
        ]
        recorded = source.replay.record(
            episode=0, step=0, action=1, signal=ReplaySignal(),
            before=_snapshot(0), after=_snapshot(1), operations=operations,
        )
        expected = tuple(operations)
        operations.clear()
        self.assertEqual(recorded.operations, expected)
        data = json.loads(json.dumps(source.checkpoint(), allow_nan=False))
        restored = SelfInterface(replay=ReplayLog(capacity=2))
        restored.load_checkpoint(data)
        self.assertEqual(restored.replay.latest.operations, expected)
        self.assertEqual(restored.replay.latest.action, 1)

        raw = data["replay"]["entries"][0]
        for invalid in (None, {}, [None], [{}]):
            raw["operations"] = invalid
            with self.assertRaises((ValueError, TypeError)):
                restored.load_checkpoint(data)
            self.assertEqual(restored.replay.latest.operations, expected)
        del raw["operations"]
        restored.load_checkpoint(data)
        self.assertEqual(restored.replay.latest.operations, ())

    def test_environment_replay_keeps_before_when_buffer_is_reused(self):
        class ReusingEnv:
            def __init__(self, seed):
                self.obs = np.zeros(1)

            def reset(self):
                return self.obs

            def step(self, action):
                self.obs += 1.
                return self.obs, ReplaySignal(), False

        log = ReplayLog(capacity=2)
        for index in range(2):
            log.record(
                episode=0, step=index, seed=1, action=0, signal=ReplaySignal(),
                before=_snapshot(index), after=_snapshot(index + 1),
                observation=[index], next_observation=[index + 1],
            )
        self.assertTrue(log.replay_environment(ReusingEnv).ok)

    def test_signal_step_and_codec_roundtrip(self):
        signal = ReplaySignal(1.5, -0.25, True)
        for kwargs in (
            {"dopamine": "bad"},
            {"pain": float("nan")},
            {"dopamine": True},
            {"done": 1},
        ):
            with self.assertRaises(ValueError):
                ReplaySignal(**kwargs)

        before = _snapshot(clock=0, value=1.0)
        before.attributes["passive:missing"] = MISSING
        after = _snapshot(clock=1, value=2.5)
        step = ReplayStep(
            episode=3, step=4, action=1, signal=signal,
            before=before, after=after,
            seed=7,
            observation=np.asarray([1.0, 2.0]),
            next_observation=np.asarray([2.0, 3.0]),
        )
        encoded = encode_replay_step(step)
        self.assertEqual(encoded["episode"], 3)
        self.assertEqual(encoded["action"], 1)
        self.assertEqual(encoded["seed"], 7)
        decoded = decode_replay_step(json.loads(json.dumps(encoded)))
        self.assertEqual(decoded.episode, 3)
        self.assertEqual(decoded.step, 4)
        self.assertEqual(decoded.action, 1)
        self.assertEqual(decoded.signal, signal)
        self.assertEqual(decoded.seed, 7)
        np.testing.assert_array_equal(decoded.observation, [1.0, 2.0])
        np.testing.assert_array_equal(decoded.next_observation, [2.0, 3.0])
        self.assertEqual(decoded.before.clock, 0)
        self.assertEqual(decoded.after.clock, 1)
        self.assertEqual(decoded.before.core["0"], 1.0)
        self.assertIs(decoded.before.attributes["passive:missing"], MISSING)
        np.testing.assert_array_equal(
            decoded.before.channels["chan"], [1.0, 2.0],
        )
        self.assertEqual(
            decoded.before.edges,
            (EdgeView("0", "1", "association", 0.25),),
        )
        self.assertEqual(decoded.before.residuals, {"core:0": 0.5})
        self.assertEqual(encode_snapshot(decoded.after)["clock"], 1)
        self.assertEqual(
            decode_snapshot(encode_snapshot(decoded.after)).core["0"], 2.5,
        )

        for bad in (
            {"episode": -1, "step": 0, "action": 0, "signal": signal,
             "before": before, "after": after},
            {"episode": 0, "step": 0, "action": 1.5, "signal": signal,
             "before": before, "after": after},
            {"episode": 0, "step": 0, "action": 0, "signal": object(),
             "before": before, "after": after},
            {"episode": 0, "step": 0, "action": 0, "signal": signal,
             "before": before, "after": before},
            {"episode": 0, "step": 0, "action": 0, "signal": signal,
             "before": before, "after": after, "seed": -1},
            {"episode": 0, "step": 0, "action": 0, "signal": signal,
             "before": before, "after": after,
             "observation": [float("nan")]},
        ):
            with self.assertRaises((ValueError, TypeError)):
                ReplayStep(**bad)
        with self.assertRaises((ValueError, TypeError)):
            decode_replay_step({"signal": {}})
        with self.assertRaises((ValueError, TypeError)):
            decode_snapshot({"clock": 0, "version": 0, "core": "bad"})

    def test_replay_log_capacity_copy_and_disabled(self):
        disabled = ReplayLog(capacity=0)
        self.assertFalse(disabled.enabled)
        step = ReplayStep(
            0, 0, 0, ReplaySignal(), _snapshot(0, 1.0), _snapshot(1, 2.0),
        )
        self.assertIsNone(disabled.append(step))
        self.assertEqual(disabled.entries, ())
        self.assertEqual(len(disabled), 0)

        log = ReplayLog(capacity=2)
        self.assertTrue(log.enabled)
        for index in range(3):
            before = _snapshot(index, float(index + 1))
            after = _snapshot(index + 1, float(index + 2))
            log.append(ReplayStep(
                index, index, index, ReplaySignal(index, 0.0, False),
                before, after,
            ))
        self.assertEqual(len(log), 2)
        self.assertEqual(log.entries[0].episode, 1)
        self.assertEqual(log.latest.episode, 2)
        # Appending clones snapshots; caller mutation cannot change history.
        original = _snapshot(0, 1.0)
        log.append(ReplayStep(
            9, 0, 0, ReplaySignal(), original, _snapshot(1, 2.0),
        ))
        original.core["0"] = 999.0
        self.assertEqual(log.latest.before.core["0"], 1.0)
        recorded = log.record(
            episode=10, step=1, action=2,
            signal=type("S", (), {"dopamine": 1.0, "pain": 0.0,
                                  "done": False})(),
            before=_snapshot(0), after=_snapshot(1),
        )
        self.assertEqual(recorded.episode, 10)
        self.assertEqual(log.latest.signal.dopamine, 1.0)
        for bad_kwargs in (
            {"episode": True},
            {"step": 1.5},
            {"action": False},
            {"signal": type("S", (), {"dopamine": True})()},
        ):
            kwargs = dict(
                episode=10, step=1, action=2,
                signal=ReplaySignal(), before=_snapshot(0), after=_snapshot(1),
            )
            kwargs.update(bad_kwargs)
            with self.subTest(bad_kwargs=bad_kwargs), self.assertRaises(ValueError):
                log.record(**kwargs)
        with self.assertRaises(TypeError):
            log.append(object())
        log.clear()
        self.assertEqual(len(log), 0)
        with self.assertRaises(ValueError):
            ReplayLog(capacity=-1)


class ReplayLifecycleTests(unittest.TestCase):
    def _system(self):
        system = build_search_system(
            Stream,
            SystemConfig(max_episode_steps=4, steps_per_round=2,
                         horizon=1, epsilon=0.0),
            node_circuit_gpu=False, n_trees=2, ensemble_rounds=1,
            self_interface=SelfInterfaceConfig(
                components=True,
                replay_capacity=8,
                audit_capacity=32,
                attribute_capacity=32,
                residual_capacity=32,
                max_pending_predictions=16,
                internal_control=InternalControlConfig(
                    mode="shadow",
                    max_executions_per_step=1,
                    max_step_cost=1.0,
                ),
                program_triggers=(
                    ProgramTrigger("monitor"),
                    ProgramTrigger(
                        "guess", input_refs={"value": "core:0"},
                    ),
                    ProgramTrigger("propose", inputs={"score": 1.0}),
                ),
            ),
        )
        capabilities = system.self_interface.capabilities
        capabilities.register_program(
            self_monitor_program(
                "self:world.state_dim", name="monitor",
                attribute_key="world_dim", confidence=0.5,
            ),
            capability_id="monitor",
            authority="none",
        )
        capabilities.register_program(
            _guess_program(horizon=2), capability_id="guess",
            authority="none",
        )
        capabilities.register_program(
            _propose_program(), capability_id="propose",
            authority="propose_only",
        )
        return system

    def test_collect_round_replay_reproduces_lifecycle_without_touching_source(self):
        system = self._system()
        rows = system.collect_round(2)
        self.assertEqual(len(rows), 2)
        source = system.self_interface
        self.assertTrue(source.replay.enabled)
        self.assertEqual(len(source.replay), 2)
        self.assertEqual(
            [step.before.clock for step in source.replay.entries],
            [0, 1],
        )
        self.assertEqual(
            [step.after.clock for step in source.replay.entries],
            [1, 2],
        )
        self.assertEqual(
            [step.action for step in source.replay.entries],
            [int(row.action) for row in rows],
        )
        source_before = source.checkpoint()

        shadow = source.evaluation_shadow()
        replay_result = source.replay.replay(shadow)
        self.assertEqual(replay_result.steps, 2)
        self.assertEqual(len(replay_result.begin_reports), 2)
        self.assertEqual(len(replay_result.settle_reports), 2)
        self.assertEqual(
            shadow.clock, source.clock,
        )
        self.assertEqual(
            [entry.capability_id for entry in shadow.audit.entries],
            [entry.capability_id for entry in source.audit.entries],
        )
        self.assertEqual(
            [entry.status for entry in shadow.audit.entries],
            [entry.status for entry in source.audit.entries],
        )
        self.assertEqual(
            [(e.layer, e.key, e.value, e.status, e.count)
             for e in shadow.attributes.entries],
            [(e.layer, e.key, e.value, e.status, e.count)
             for e in source.attributes.entries],
        )
        self.assertEqual(
            shadow.residuals.snapshot(),
            source.residuals.snapshot(),
        )
        self.assertEqual(
            [(r.target, r.status) for r in shadow.residuals.reports],
            [(r.target, r.status) for r in source.residuals.reports],
        )
        self.assertEqual(
            [r.qualified_action for r in shadow.control.receipts],
            [r.qualified_action for r in source.control.receipts],
        )
        self.assertEqual(shadow.control.mode, "shadow")
        # Replaying into the isolated shadow never changes the source state.
        self.assertEqual(source.checkpoint(), source_before)

        system.reset_run_state()
        self.assertEqual(len(source.replay), 0)

    def test_collect_round_records_env_context_and_replays_environment(self):
        system = build_search_system(
            _SeedEnv,
            SystemConfig(max_episode_steps=3, steps_per_round=3,
                         horizon=1, epsilon=0.0, seed=4),
            node_circuit_gpu=False, n_trees=2, ensemble_rounds=1,
            self_interface=SelfInterfaceConfig(
                components=True,
                replay_capacity=8,
            ),
        )
        rows = system.collect_round(3)
        self.assertEqual(len(rows), 3)
        replay = system.self_interface.replay
        self.assertEqual(len(replay), 3)
        for index, (row, step) in enumerate(zip(rows, replay.entries)):
            self.assertEqual(step.episode, row.episode)
            self.assertEqual(step.step, row.step)
            self.assertEqual(step.action, int(row.action))
            self.assertEqual(step.seed, system.config.seed + row.episode)
            np.testing.assert_allclose(step.observation, row.obs)
            np.testing.assert_allclose(step.next_observation, row.next_obs)
            self.assertIsNotNone(step.before)
            self.assertIsNotNone(step.after)
        result = replay.replay_environment(_SeedEnv)
        self.assertIsInstance(result, EnvironmentReplayResult)
        self.assertEqual(result.episodes, 1)
        self.assertEqual(result.steps, 3)
        self.assertEqual(result.matched_steps, 3)
        self.assertEqual(result.mismatches, ())
        self.assertTrue(result.verified)
        self.assertTrue(result.ok)

        unverified = replay.replay_environment(_SeedEnv, verify=False)
        self.assertEqual(unverified.steps, 3)
        self.assertEqual(unverified.matched_steps, 0)
        self.assertFalse(unverified.verified)
        self.assertFalse(unverified.ok)
        self.assertEqual(unverified.mismatches, ())
        with self.assertRaises(TypeError):
            replay.replay_environment(object())
        with self.assertRaises(TypeError):
            replay.replay_environment(_SeedEnv, verify=1)
        with self.assertRaises(ValueError):
            replay.replay_environment(_SeedEnv, max_episodes=0)
        system.reset_run_state()
        self.assertEqual(len(replay), 0)

    def test_environment_replay_mismatch_and_validation(self):
        env = _SeedEnv(5)
        obs0 = env.reset()
        obs1, signal, done = env.step(0)
        signal = ReplaySignal(
            dopamine=float(signal.dopamine),
            pain=float(signal.pain),
            done=bool(done),
        )
        step = ReplayStep(
            episode=0, step=0, action=0, signal=signal,
            before=_snapshot(0, 1.0), after=_snapshot(1, 2.0),
            seed=5, observation=obs0, next_observation=obs1,
        )
        log = ReplayLog(capacity=2)
        log.append(step)
        result = log.replay_environment(_SeedEnv)
        self.assertTrue(result.ok)
        self.assertEqual(result.matched_steps, 1)

        tampered = ReplayStep(
            episode=0, step=0, action=1, signal=signal,
            before=step.before, after=step.after,
            seed=5, observation=obs0, next_observation=obs1,
        )
        bad_log = ReplayLog(capacity=2)
        bad_log.append(tampered)
        mismatch = bad_log.replay_environment(_SeedEnv)
        self.assertFalse(mismatch.ok)
        self.assertEqual(mismatch.matched_steps, 0)
        fields = {item.field for item in mismatch.mismatches}
        self.assertIn("next_observation", fields)
        self.assertIn("dopamine", fields)
        self.assertTrue(all(
            isinstance(item, EnvironmentReplayMismatch)
            for item in mismatch.mismatches
        ))
        stopped = bad_log.replay_environment(_SeedEnv, stop_on_mismatch=True)
        self.assertEqual(stopped.steps, 1)

        no_seed = ReplayStep(
            episode=0, step=0, action=0, signal=signal,
            before=step.before, after=step.after,
            seed=None, observation=obs0, next_observation=obs1,
        )
        missing_log = ReplayLog(capacity=2)
        missing_log.append(no_seed)
        with self.assertRaises(ValueError):
            missing_log.replay_environment(_SeedEnv)

        closed = []

        class _BrokenResetEnv:
            def __init__(self, seed):
                self.seed = seed

            def reset(self):
                raise RuntimeError("reset failed")

            def close(self):
                closed.append(self.seed)

        with self.assertRaisesRegex(RuntimeError, "reset failed"):
            log.replay_environment(_BrokenResetEnv)
        self.assertEqual(closed, [5])

        inconsistent = ReplayLog(capacity=2)
        inconsistent.append(step)
        inconsistent.append(ReplayStep(
            episode=0, step=1, action=0, signal=ReplaySignal(),
            before=_snapshot(1, 2.0), after=_snapshot(2, 3.0),
            seed=6, observation=obs1, next_observation=obs1,
        ))
        with self.assertRaises(ValueError):
            inconsistent.replay_environment(_SeedEnv)

    def test_replay_checkpoint_roundtrip_and_restore_validation(self):
        interface = SelfInterface(
            replay=ReplayLog(capacity=2),
            audit=ProgramAuditLog(capacity=4),
            attributes=ProgramAttributeStore(capacity=4),
            residuals=ResidualTracker(capacity=4, max_pending=4),
            edges=ProgramGraphStore(capacity=4, history_capacity=4),
            control=InternalController(InternalControlConfig(
                mode="shadow", history_capacity=4,
            )),
        )
        for index in range(3):
            interface.replay.append(ReplayStep(
                index, 0, 1, ReplaySignal(index, 0.5, False),
                _snapshot(index, float(index + 1)),
                _snapshot(index + 1, float(index + 2)),
            ))
        data = json.loads(json.dumps(interface.checkpoint()))
        self.assertEqual(data["schema_version"], CHECKPOINT_VERSION)
        self.assertEqual(data["replay"]["capacity"], 2)
        self.assertEqual(len(data["replay"]["entries"]), 2)

        restored = SelfInterface(
            replay=ReplayLog(capacity=2),
            audit=ProgramAuditLog(capacity=4),
            attributes=ProgramAttributeStore(capacity=4),
            residuals=ResidualTracker(capacity=4, max_pending=4),
            edges=ProgramGraphStore(capacity=4, history_capacity=4),
            control=InternalController(InternalControlConfig(
                mode="off", history_capacity=4,
            )),
        )
        restored.load_checkpoint(data)
        self.assertEqual(len(restored.replay), 2)
        self.assertEqual(
            [step.episode for step in restored.replay.entries], [1, 2],
        )
        self.assertEqual(
            [
                (step.before.clock, step.after.clock, step.action)
                for step in restored.replay.entries
            ],
            [(1, 2, 1), (2, 3, 1)],
        )
        self.assertEqual(restored.control.mode, "off")

        wrong_capacity = SelfInterface(
            replay=ReplayLog(capacity=3),
            audit=ProgramAuditLog(capacity=4),
            attributes=ProgramAttributeStore(capacity=4),
            residuals=ResidualTracker(capacity=4, max_pending=4),
            edges=ProgramGraphStore(capacity=4, history_capacity=4),
            control=InternalController(InternalControlConfig(
                mode="shadow", history_capacity=4,
            )),
        )
        before = wrong_capacity.checkpoint()
        with self.assertRaises(ValueError):
            wrong_capacity.load_checkpoint(data)
        self.assertEqual(wrong_capacity.checkpoint(), before)

        for mutate in (
            lambda d: d["replay"].__setitem__("capacity", 3),
            lambda d: d["replay"]["entries"].append("bad"),
            lambda d: d["replay"]["entries"].append(
                copy.deepcopy(d["replay"]["entries"][0])
            ),
        ):
            broken = copy.deepcopy(data)
            mutate(broken)
            target = SelfInterface(
                replay=ReplayLog(capacity=2),
                audit=ProgramAuditLog(capacity=4),
                attributes=ProgramAttributeStore(capacity=4),
                residuals=ResidualTracker(capacity=4, max_pending=4),
                edges=ProgramGraphStore(capacity=4, history_capacity=4),
                control=InternalController(InternalControlConfig(
                    mode="shadow", history_capacity=4,
                )),
            )
            before_target = target.checkpoint()
            with self.assertRaises((ValueError, TypeError)):
                target.load_checkpoint(broken)
            self.assertEqual(target.checkpoint(), before_target)

        with self.assertRaises(ValueError):
            SelfInterfaceConfig(replay_capacity=-1)
        with self.assertRaises(TypeError):
            SelfInterface(replay=object())


if __name__ == "__main__":
    unittest.main()
