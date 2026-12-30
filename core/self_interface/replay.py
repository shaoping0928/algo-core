"""Bounded transition replay log for real V2 steps.

Each recorded step stores cloned before/after snapshots, the external action,
the signal and internal operation receipts. Replaying in isolation reproduces the
trigger lifecycle without touching the original interface or environment.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, replace
from math import isfinite
from typing import Any, Mapping

import numpy as np

from .intrinsics import EdgeView, SnapshotView
from .isa import _copy_value
from .residual import ResidualReport
from .session import InternalOperation, StepReport


def _copy_observation(value, name: str):
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be numeric, not bool")
    try:
        array = np.asarray(value, dtype=float).reshape(-1)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array.copy()


def _copy_snapshot(snapshot: SnapshotView) -> SnapshotView:
    if not isinstance(snapshot, SnapshotView):
        raise TypeError("snapshot must be a SnapshotView")
    return SnapshotView(
        clock=snapshot.clock,
        version=snapshot.version,
        core={key: _copy_value(value) for key, value in snapshot.core.items()},
        channels={
            key: _copy_value(value) for key, value in snapshot.channels.items()
        },
        attributes={
            key: _copy_value(value) for key, value in snapshot.attributes.items()
        },
        residuals={
            key: _copy_value(value) for key, value in snapshot.residuals.items()
        },
        edges=tuple(snapshot.edges),
    )


@dataclass(frozen=True)
class ReplaySignal:
    dopamine: float = 0.0
    pain: float = 0.0
    done: bool = False

    def __post_init__(self) -> None:
        for name in ("dopamine", "pain"):
            value = getattr(self, name)
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise ValueError(f"{name} must be numeric")
            number = float(value)
            if not isfinite(number):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, number)
        if not isinstance(self.done, bool):
            raise ValueError("done must be a boolean")


@dataclass(frozen=True)
class ReplayStep:
    episode: int
    step: int
    action: int
    signal: ReplaySignal
    before: SnapshotView
    after: SnapshotView
    seed: int | None = None
    observation: Any = None
    next_observation: Any = None
    operations: tuple[InternalOperation, ...] = ()
    # False for hosts that create a newly seeded environment per episode.
    continued_env: bool = False

    def __post_init__(self) -> None:
        for name in ("episode", "step"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if type(self.action) is not int:
            raise ValueError("action must be an integer")
        if type(self.continued_env) is not bool:
            raise ValueError("continued_env must be boolean")
        if not isinstance(self.operations, (tuple, list)) or any(
            not isinstance(item, InternalOperation) for item in self.operations
        ):
            raise TypeError("operations must be a sequence of InternalOperation entries")
        object.__setattr__(self, "operations", tuple(self.operations))
        if not isinstance(self.signal, ReplaySignal):
            raise TypeError("signal must be a ReplaySignal")
        if not isinstance(self.before, SnapshotView):
            raise TypeError("before must be a SnapshotView")
        if not isinstance(self.after, SnapshotView):
            raise TypeError("after must be a SnapshotView")
        if self.after.clock != self.before.clock + 1:
            raise ValueError("after snapshot clock must equal before clock + 1")
        if self.seed is not None and (
            type(self.seed) is not int or self.seed < 0
        ):
            raise ValueError("seed must be a nonnegative integer or None")
        object.__setattr__(
            self, "observation",
            _copy_observation(self.observation, "observation"),
        )
        object.__setattr__(
            self, "next_observation",
            _copy_observation(self.next_observation, "next_observation"),
        )


@dataclass(frozen=True)
class ReplayResult:
    steps: int
    begin_reports: tuple[StepReport, ...] = ()
    settle_reports: tuple[tuple[ResidualReport, ...], ...] = ()
    end_reports: tuple[ResidualReport, ...] = ()


@dataclass(frozen=True)
class EnvironmentReplayMismatch:
    episode: int
    step: int
    field: str
    expected: Any = None
    actual: Any = None

    def __post_init__(self) -> None:
        for name in ("episode", "step"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not isinstance(self.field, str) or not self.field:
            raise ValueError("mismatch field must be a nonempty string")


@dataclass(frozen=True)
class EnvironmentReplayResult:
    episodes: int
    steps: int
    matched_steps: int
    mismatches: tuple[EnvironmentReplayMismatch, ...] = ()
    verified: bool = True

    def __post_init__(self) -> None:
        for name in ("episodes", "steps", "matched_steps"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.matched_steps > self.steps:
            raise ValueError("matched_steps cannot exceed steps")
        if any(
            not isinstance(item, EnvironmentReplayMismatch)
            for item in self.mismatches
        ):
            raise TypeError("mismatches must contain EnvironmentReplayMismatch")
        if not isinstance(self.verified, bool):
            raise TypeError("verified must be a boolean")

    @property
    def ok(self) -> bool:
        return self.verified and not self.mismatches


def encode_snapshot(snapshot: SnapshotView) -> dict:
    from .checkpoint import encode_checkpoint_value

    if not isinstance(snapshot, SnapshotView):
        raise TypeError("snapshot must be a SnapshotView")
    for name in ("clock", "version"):
        value = getattr(snapshot, name)
        if type(value) is not int or value < 0:
            raise ValueError(f"snapshot {name} must be a nonnegative integer")
    for name in ("core", "channels", "attributes", "residuals"):
        if not isinstance(getattr(snapshot, name), Mapping):
            raise ValueError(f"snapshot {name} must be a mapping")
    return {
        "clock": snapshot.clock,
        "version": snapshot.version,
        "core": encode_checkpoint_value(dict(snapshot.core)),
        "channels": encode_checkpoint_value(dict(snapshot.channels)),
        "attributes": encode_checkpoint_value(dict(snapshot.attributes)),
        "residuals": encode_checkpoint_value(dict(snapshot.residuals)),
        "edges": [
            {
                "src": edge.src,
                "dst": edge.dst,
                "kind": edge.kind,
                "weight": edge.weight,
                "value": encode_checkpoint_value(edge.value),
            }
            for edge in snapshot.edges
        ],
    }


def decode_snapshot(obj) -> SnapshotView:
    from .checkpoint import decode_checkpoint_value

    if not isinstance(obj, Mapping):
        raise ValueError("replay snapshot must be a mapping")
    clock = obj.get("clock")
    version = obj.get("version")
    for name, value in (("clock", clock), ("version", version)):
        if type(value) is not int or value < 0:
            raise ValueError(f"replay snapshot {name} must be nonnegative int")
    def mapping_value(name):
        decoded = decode_checkpoint_value(obj.get(name))
        if not isinstance(decoded, Mapping):
            raise ValueError(f"replay snapshot {name} must be a mapping")
        return dict(decoded)

    edges = []
    raw_edges = obj.get("edges")
    if not isinstance(raw_edges, list):
        raise ValueError("replay snapshot edges must be a list")
    for raw in raw_edges:
        if not isinstance(raw, Mapping):
            raise ValueError("replay snapshot edge must be a mapping")
        value = decode_checkpoint_value(raw.get("value"))
        if value is not None and not isinstance(value, (int, float)):
            raise ValueError("replay edge value must be scalar or None")
        edges.append(EdgeView(
            raw.get("src"), raw.get("dst"), raw.get("kind"),
            raw.get("weight", 0.0), value,
        ))
    return SnapshotView(
        clock=clock,
        version=version,
        core=mapping_value("core"),
        channels=mapping_value("channels"),
        attributes=mapping_value("attributes"),
        residuals=mapping_value("residuals"),
        edges=tuple(edges),
    )


def encode_replay_step(step: ReplayStep) -> dict:
    if not isinstance(step, ReplayStep):
        raise TypeError("step must be a ReplayStep")
    def _encode_optional(value):
        from .checkpoint import encode_checkpoint_value
        return None if value is None else encode_checkpoint_value(value)

    return {
        "episode": step.episode,
        "step": step.step,
        "action": step.action,
        "operations": [asdict(item) for item in step.operations],
        "signal": {
            "dopamine": step.signal.dopamine,
            "pain": step.signal.pain,
            "done": step.signal.done,
        },
        "before": encode_snapshot(step.before),
        "after": encode_snapshot(step.after),
        "seed": step.seed,
        "continued_env": step.continued_env,
        "observation": _encode_optional(step.observation),
        "next_observation": _encode_optional(step.next_observation),
    }


def decode_replay_step(obj) -> ReplayStep:
    if not isinstance(obj, Mapping):
        raise ValueError("replay step must be a mapping")
    raw_signal = obj.get("signal")
    if not isinstance(raw_signal, Mapping):
        raise ValueError("replay step signal must be a mapping")
    signal = ReplaySignal(
        dopamine=raw_signal.get("dopamine", 0.0),
        pain=raw_signal.get("pain", 0.0),
        done=raw_signal.get("done", False),
    )
    episode = obj.get("episode")
    step = obj.get("step")
    action = obj.get("action")
    for name, value in (("episode", episode), ("step", step)):
        if type(value) is not int or value < 0:
            raise ValueError(f"replay step {name} must be nonnegative int")
    if type(action) is not int:
        raise ValueError("replay step action must be an integer")
    raw_operations = obj.get("operations", [])
    if not isinstance(raw_operations, list) or any(
        not isinstance(item, Mapping) for item in raw_operations
    ):
        raise ValueError("replay step operations must be a list of mappings")
    from .checkpoint import decode_checkpoint_value
    raw_observation = obj.get("observation")
    raw_next_observation = obj.get("next_observation")
    return ReplayStep(
        episode=episode,
        step=step,
        action=action,
        operations=tuple(InternalOperation(**item) for item in raw_operations),
        signal=signal,
        before=decode_snapshot(obj.get("before")),
        after=decode_snapshot(obj.get("after")),
        seed=obj.get("seed"),
        continued_env=obj.get("continued_env", False),
        observation=(
            None if raw_observation is None
            else decode_checkpoint_value(raw_observation)
        ),
        next_observation=(
            None if raw_next_observation is None
            else decode_checkpoint_value(raw_next_observation)
        ),
    )


def _copy_step(step: ReplayStep) -> ReplayStep:
    # ReplayStep also clones both observation buffers on construction.
    return replace(step, before=_copy_snapshot(step.before), after=_copy_snapshot(step.after))


class ReplayLog:
    """Fixed-capacity log of real transition snapshots for replay."""

    def __init__(self, capacity: int = 0) -> None:
        if type(capacity) is not int or capacity < 0:
            raise ValueError("replay capacity must be a nonnegative integer")
        self.capacity = capacity
        self._entries: deque[ReplayStep] = deque(maxlen=capacity)

    @property
    def enabled(self) -> bool:
        return self.capacity > 0

    @property
    def entries(self) -> tuple[ReplayStep, ...]:
        return tuple(_copy_step(step) for step in self._entries)

    @property
    def latest(self) -> ReplayStep | None:
        return _copy_step(self._entries[-1]) if self._entries else None

    def append(self, step: ReplayStep) -> ReplayStep | None:
        if not isinstance(step, ReplayStep):
            raise TypeError("step must be a ReplayStep")
        if not self.enabled:
            return None
        self._entries.append(_copy_step(step))
        return _copy_step(step)

    def record(
        self,
        *,
        episode: int,
        step: int,
        action: int,
        signal,
        before: SnapshotView,
        after: SnapshotView,
        seed: int | None = None,
        observation=None,
        next_observation=None,
        operations: tuple[InternalOperation, ...] = (),
        continued_env: bool = False,
    ) -> ReplayStep | None:
        if not self.enabled:
            return None

        def integer(value, name):
            if isinstance(value, (bool, np.bool_)) or not isinstance(
                value, (int, np.integer),
            ):
                raise ValueError(f"{name} must be an integer")
            return int(value)

        if isinstance(signal, ReplaySignal):
            replay_signal = signal
        else:
            def number(value, name):
                if isinstance(value, (bool, np.bool_)):
                    raise ValueError(f"{name} must be numeric")
                try:
                    return float(value)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"{name} must be numeric") from exc

            replay_signal = ReplaySignal(
                dopamine=number(getattr(signal, "dopamine", 0.0), "dopamine"),
                pain=number(getattr(signal, "pain", 0.0), "pain"),
                done=bool(getattr(signal, "done", False)),
            )
        return self.append(ReplayStep(
            episode=integer(episode, "episode"),
            step=integer(step, "step"),
            action=integer(action, "action"),
            operations=operations,
            signal=replay_signal,
            before=before,
            after=after,
            seed=seed,
            continued_env=continued_env,
            observation=observation,
            next_observation=next_observation,
        ))

    def replay(
        self,
        target_interface,
        *,
        predictor: Any = None,
        reset: bool = True,
    ) -> ReplayResult:
        if not callable(getattr(target_interface, "begin_step", None)):
            raise TypeError("target interface must support begin_step/finish_step")
        if not callable(getattr(target_interface, "finish_step", None)):
            raise TypeError("target interface must support begin_step/finish_step")
        if reset:
            reset_runtime = getattr(target_interface, "reset_runtime_state", None)
            if callable(reset_runtime):
                reset_runtime()
            elif callable(getattr(target_interface, "reset", None)):
                target_interface.reset()
        begin_reports = []
        settle_reports = []
        end_reports = []
        previous_episode = None
        for step in self._entries:
            if (
                previous_episode is not None
                and (step.episode != previous_episode or step.step == 0)
            ):
                end_episode = getattr(target_interface, "end_episode", None)
                if callable(end_episode):
                    end_reports.extend(end_episode(reason="episode_change"))
            before = _copy_snapshot(step.before)
            after = _copy_snapshot(step.after)
            begin_report = target_interface.begin_step(
                before, predictor=predictor,
            )
            settled = target_interface.finish_step(after, executed_action=step.action)
            begin_reports.append(begin_report)
            settle_reports.append(tuple(settled))
            previous_episode = step.episode
        end_episode = getattr(target_interface, "end_episode", None)
        if callable(end_episode):
            end_reports.extend(end_episode(reason="replay_end"))
        return ReplayResult(
            steps=len(self._entries),
            begin_reports=tuple(begin_reports),
            settle_reports=tuple(settle_reports),
            end_reports=tuple(end_reports),
        )

    def replay_environment(
        self,
        env_factory,
        *,
        verify: bool = True,
        stop_on_mismatch: bool = False,
        max_episodes: int | None = None,
    ) -> EnvironmentReplayResult:
        """Re-drive the recorded actions through ``env_factory(seed)``.

        The environment is only replayed from recorded actions and episode
        seeds; recorded observations/signals are compared when ``verify``.
        """
        if not callable(env_factory):
            raise TypeError("env_factory must be callable")
        if type(verify) is not bool:
            raise TypeError("verify must be a boolean")
        if type(stop_on_mismatch) is not bool:
            raise TypeError("stop_on_mismatch must be a boolean")
        if max_episodes is not None and (
            type(max_episodes) is not int or max_episodes < 1
        ):
            raise ValueError("max_episodes must be a positive integer or None")
        groups: list[list[ReplayStep]] = []
        for step in self._entries:
            if not groups or groups[-1][0].episode != step.episode or step.step == 0:
                groups.append([step])
            else:
                groups[-1].append(step)
        if max_episodes is not None:
            groups = groups[:max_episodes]
        mismatches: list[EnvironmentReplayMismatch] = []
        episodes = 0
        total_steps = 0
        matched_steps = 0

        def normalize(value):
            if isinstance(value, np.ndarray):
                return value.tolist()
            if isinstance(value, np.generic):
                return value.item()
            return value

        def add_mismatch(episode, step_id, field, expected, actual):
            mismatches.append(EnvironmentReplayMismatch(
                episode=int(episode),
                step=int(step_id),
                field=field,
                expected=normalize(expected),
                actual=normalize(actual),
            ))

        def arrays_differ(left, right) -> bool:
            a = np.asarray(left, dtype=float).reshape(-1)
            b = np.asarray(right, dtype=float).reshape(-1)
            return a.shape != b.shape or not np.allclose(
                a, b, rtol=0.0, atol=1e-12,
            )

        stop = False
        env = None
        prior_seed = None
        try:
            for group in groups:
                seed = group[0].seed
                if seed is None:
                    raise ValueError("environment replay requires a recorded episode seed")
                if any(item.seed != seed for item in group):
                    raise ValueError("environment replay episode has inconsistent seeds")
                if any(item.step != i or item.continued_env != group[0].continued_env
                       for i, item in enumerate(group)):
                    raise ValueError("environment replay requires a contiguous episode prefix")
                if group[0].continued_env:
                    if env is None or prior_seed != seed:
                        raise ValueError("continuous environment replay requires the preceding episodes")
                else:
                    close = getattr(env, "close", None)
                    env = None
                    if callable(close):
                        close()
                    env = env_factory(seed)
                prior_seed = seed
                episodes += 1
                # A host may reuse and overwrite one observation buffer on
                # every step. Keep the previous value until it is verified.
                initial = env.reset()
                if initial is None:
                    initial = env.obs()
                obs = np.array(initial, dtype=float, copy=True).reshape(-1)
                for step in group:
                    next_obs_raw, signal, done = env.step(step.action)
                    next_obs = np.array(
                        next_obs_raw, dtype=float, copy=True,
                    ).reshape(-1)
                    expected_done = bool(done or getattr(signal, "done", False))
                    if np.isscalar(signal) and hasattr(env, "feedback"):
                        feedback = env.feedback()
                        expected_dopamine = float(feedback.get("dopamine", 0.0))
                        expected_pain = float(feedback.get("pain", 0.0))
                    else:
                        expected_dopamine = float(getattr(signal, "dopamine", 0.0))
                        expected_pain = float(getattr(signal, "pain", 0.0))
                    step_mismatch = False
                    if verify:
                        if (
                            step.observation is not None
                            and arrays_differ(step.observation, obs)
                        ):
                            add_mismatch(
                                step.episode, step.step, "observation",
                                step.observation, obs,
                            )
                            step_mismatch = True
                        if (
                            step.next_observation is not None
                            and arrays_differ(step.next_observation, next_obs)
                        ):
                            add_mismatch(
                                step.episode, step.step, "next_observation",
                                step.next_observation, next_obs,
                            )
                            step_mismatch = True
                        if not isfinite(expected_dopamine) or abs(expected_dopamine - step.signal.dopamine) > 1e-12:
                            add_mismatch(
                                step.episode, step.step, "dopamine",
                                step.signal.dopamine, expected_dopamine,
                            )
                            step_mismatch = True
                        if not isfinite(expected_pain) or abs(expected_pain - step.signal.pain) > 1e-12:
                            add_mismatch(
                                step.episode, step.step, "pain",
                                step.signal.pain, expected_pain,
                            )
                            step_mismatch = True
                        if expected_done != bool(step.signal.done):
                            add_mismatch(
                                step.episode, step.step, "done",
                                step.signal.done, expected_done,
                            )
                            step_mismatch = True
                    total_steps += 1
                    if verify and not step_mismatch:
                        matched_steps += 1
                    obs = next_obs
                    if verify and step_mismatch and stop_on_mismatch:
                        stop = True
                        break
                if stop:
                    break
        finally:
            close = getattr(env, "close", None)
            if callable(close):
                close()
        return EnvironmentReplayResult(
            episodes=episodes,
            steps=total_steps,
            matched_steps=matched_steps,
            mismatches=tuple(mismatches),
            verified=bool(verify),
        )

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


__all__ = [
    "EnvironmentReplayMismatch",
    "EnvironmentReplayResult",
    "ReplayLog",
    "ReplayResult",
    "ReplaySignal",
    "ReplayStep",
    "decode_replay_step",
    "decode_snapshot",
    "encode_replay_step",
    "encode_snapshot",
]
