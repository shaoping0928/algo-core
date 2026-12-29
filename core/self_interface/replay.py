"""Bounded transition replay log for real V2 steps.

Each recorded step stores cloned before/after snapshots plus the real action
and signal.  Replaying into a fresh/isolated ``SelfInterface`` reproduces the
trigger lifecycle without touching the original interface or environment.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import isfinite
from typing import Any, Mapping

from .intrinsics import EdgeView, SnapshotView
from .isa import _copy_value
from .residual import ResidualReport
from .session import StepReport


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
            if isinstance(value, bool) or type(value) not in (int, float):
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

    def __post_init__(self) -> None:
        for name in ("episode", "step"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if type(self.action) is not int:
            raise ValueError("action must be an integer")
        if not isinstance(self.signal, ReplaySignal):
            raise TypeError("signal must be a ReplaySignal")
        if not isinstance(self.before, SnapshotView):
            raise TypeError("before must be a SnapshotView")
        if not isinstance(self.after, SnapshotView):
            raise TypeError("after must be a SnapshotView")
        if self.after.clock != self.before.clock + 1:
            raise ValueError("after snapshot clock must equal before clock + 1")


@dataclass(frozen=True)
class ReplayResult:
    steps: int
    begin_reports: tuple[StepReport, ...] = ()
    settle_reports: tuple[tuple[ResidualReport, ...], ...] = ()
    end_reports: tuple[ResidualReport, ...] = ()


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
    return {
        "episode": step.episode,
        "step": step.step,
        "action": step.action,
        "signal": {
            "dopamine": step.signal.dopamine,
            "pain": step.signal.pain,
            "done": step.signal.done,
        },
        "before": encode_snapshot(step.before),
        "after": encode_snapshot(step.after),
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
    return ReplayStep(
        episode=episode,
        step=step,
        action=action,
        signal=signal,
        before=decode_snapshot(obj.get("before")),
        after=decode_snapshot(obj.get("after")),
    )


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
        return tuple(self._entries)

    @property
    def latest(self) -> ReplayStep | None:
        return self._entries[-1] if self._entries else None

    def append(self, step: ReplayStep) -> ReplayStep | None:
        if not isinstance(step, ReplayStep):
            raise TypeError("step must be a ReplayStep")
        if not self.enabled:
            return None
        recorded = ReplayStep(
            episode=step.episode,
            step=step.step,
            action=step.action,
            signal=step.signal,
            before=_copy_snapshot(step.before),
            after=_copy_snapshot(step.after),
        )
        self._entries.append(recorded)
        return recorded

    def record(
        self,
        *,
        episode: int,
        step: int,
        action: int,
        signal,
        before: SnapshotView,
        after: SnapshotView,
    ) -> ReplayStep | None:
        if not self.enabled:
            return None
        if isinstance(signal, ReplaySignal):
            replay_signal = signal
        else:
            replay_signal = ReplaySignal(
                dopamine=float(getattr(signal, "dopamine", 0.0)),
                pain=float(getattr(signal, "pain", 0.0)),
                done=bool(getattr(signal, "done", False)),
            )
        return self.append(ReplayStep(
            episode=int(episode),
            step=int(step),
            action=int(action),
            signal=replay_signal,
            before=before,
            after=after,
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
                and step.episode != previous_episode
            ):
                end_episode = getattr(target_interface, "end_episode", None)
                if callable(end_episode):
                    end_reports.extend(end_episode(reason="episode_change"))
            before = _copy_snapshot(step.before)
            after = _copy_snapshot(step.after)
            begin_report = target_interface.begin_step(
                before, predictor=predictor,
            )
            settled = target_interface.finish_step(after)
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

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


__all__ = [
    "ReplayLog",
    "ReplayResult",
    "ReplaySignal",
    "ReplayStep",
    "decode_replay_step",
    "decode_snapshot",
    "encode_replay_step",
    "encode_snapshot",
]
