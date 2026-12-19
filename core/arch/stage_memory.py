"""Stage cuts, compressed stage summaries, and demand-only detail.

A key signal becomes a stage boundary only when the state actually changes
across that boundary on the fitting trajectories and again on held-out
trajectories. A label with no change is not a stage. Inside an admitted
stage, instant readings are stored as one summary. That summary is what a
later stage transition is predicted from.

The summary is the default memory. A refitted passage can also refer back
to pre-action observations in its original experience tree.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .stage_demand import SAMPLE_ROLES, WRITABLE_ROLES, DemandTrace


@dataclass(frozen=True)
class StageStep:
    """One adapter step: instant readings and the signals active then."""

    readings: tuple[tuple[int, float], ...]
    signals: tuple[str, ...]
    role: str = "commit"
    dopamine: float = 0.0
    pain: float = 0.0
    next_readings: tuple[tuple[int, float], ...] = ()

    def __post_init__(self) -> None:
        if self.role not in SAMPLE_ROLES:
            raise ValueError("unknown sample role: %s" % self.role)
        cleaned = []
        seen = set()
        for node_id, value in self.readings:
            if not np.isfinite(value):
                raise ValueError("a reading must be finite")
            node_id = int(node_id)
            if node_id in seen:
                raise ValueError("duplicate reading: %s" % node_id)
            seen.add(node_id)
            cleaned.append((node_id, float(value)))
        after = tuple((int(k), float(v)) for k, v in self.next_readings)
        if len(dict(after)) != len(after) or any(not np.isfinite(v) for _, v in after):
            raise ValueError("invalid post-transition readings")
        object.__setattr__(self, "next_readings", after)
        names = []
        for signal in self.signals:
            if not signal or signal in names:
                raise ValueError("signals must be unique and non-empty")
            names.append(str(signal))
        object.__setattr__(self, "readings", tuple(cleaned))
        object.__setattr__(self, "signals", tuple(names))


@dataclass(frozen=True)
class Trajectory:
    """One episode. Transitions do not cross into the next episode."""

    steps: tuple[StageStep, ...]
    # Only contiguous real transitions have a known (episode, first step).
    origin: tuple[int, int] | None = None


@dataclass(frozen=True)
class SignalCut:
    """How far the state moves when a signal turns on."""

    key_signal: str
    train_separation: float
    holdout_separation: float
    admitted: bool


@dataclass(frozen=True)
class StageSegment:
    """Compressed readings of a signal run (mean) or a completed passage (median)."""

    key_signal: str
    start: int
    stop: int
    summary: tuple[float, ...]
    homogeneous: bool
    support: int


@dataclass(frozen=True)
class StagePassage(StageSegment):
    """One real transition from the previous cut up to and including this cut."""

    trajectory_index: int
    source: str
    reached: bool
    native_return: float
    # Endpoints refer to the pre-action readings used for the median.
    # The observation beyond the cut belongs to the next passage.
    entry: tuple[float, ...]
    displacement: tuple[float, ...]
    # Side information only. Never feed the realized successor into the
    # pre-action summary, factor selection or stage cut admission.
    arrival: tuple[float, ...] = ()
    crossing_delta: tuple[float, ...] = ()


@dataclass(frozen=True)
class StageView:
    """The summary always, and only the children a demand named."""

    key_signal: str
    summary: tuple[float, ...]
    expanded: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class TransitionExample:
    source: str
    summary: tuple[float, ...]
    target: str


@dataclass(frozen=True)
class TransitionReport:
    """Held-out accuracy of the summary, the stage name, and a swapped map."""

    cuts: tuple[SignalCut, ...]
    summary_accuracy: float
    name_accuracy: float
    shuffled_accuracy: float
    train_count: int
    holdout_count: int


class StageMemory:
    """Compressed columns plus references into the originating real stream."""

    def __init__(
        self,
        instant_ids: tuple[int, ...],
        segments: tuple[StageSegment, ...],
        details: tuple[tuple[tuple[int, float], ...], ...],
        *,
        origins: tuple[tuple[int, int] | None, ...] = (),
    ):
        self.instant_ids = tuple(int(item) for item in instant_ids)
        self.segments = tuple(segments)
        self._details = tuple(details)
        self._origins = origins
        if len(self.segments) != len(self._details):
            raise ValueError("each segment needs its own stored details")
        if len(set(self.instant_ids)) != len(self.instant_ids):
            raise ValueError("instant ids must be unique")

    def read(self, index: int, demand: tuple[int, ...] = ()) -> StageView:
        """Select summary columns. Use recall for actual observations."""
        segment = self.segments[int(index)]
        wanted = {int(item) for item in demand}
        expanded = tuple(
            item for item in self._details[int(index)] if item[0] in wanted
        )
        return StageView(segment.key_signal, segment.summary, expanded)

    @property
    def episode_ids(self):
        """Map local trajectory positions to real episodes after filtering."""
        origins = getattr(self, "_origins", ())
        return tuple(o[0] if o is not None else None for o in origins) if origins else None

    def frame_indices(self, tree, index: int) -> range:
        """Resolve against the same stream, without reusing old stage credit."""
        segment = self.segments[index]
        origins = getattr(self, "_origins", ())
        if not isinstance(segment, StagePassage) or not origins:
            raise ValueError("no recorded trajectory for this summary")
        origin = origins[segment.trajectory_index]
        if origin is None or segment.support != segment.stop - segment.start:
            raise ValueError("passage lacks a contiguous real origin")
        episode, first = origin
        return tree.frame_range(episode, first + segment.start, first + segment.stop)

    def recall(self, tree, index: int, columns: tuple[int, ...]) -> np.ndarray:
        """Only requested raw pre-action channels, in original time order."""
        indices = self.frame_indices(tree, index)
        width = len(tree.frames[indices.start].before)
        if any(not 0 <= col < width for col in columns):
            raise ValueError("requested column is not a raw observation")
        return np.asarray([[tree.frames[i].before[col] for col in columns]
                           for i in indices], dtype=float)


def _vector(step: StageStep, instant_ids: tuple[int, ...]) -> np.ndarray:
    values = dict(step.readings)
    missing = [node_id for node_id in instant_ids if node_id not in values]
    if missing:
        raise ValueError("step is missing instant nodes: %s" % missing)
    return np.asarray([values[node_id] for node_id in instant_ids], dtype=float)


def _writable(step: StageStep) -> bool:
    return step.role in WRITABLE_ROLES


def boundary_separation(
    trajectories: tuple[Trajectory, ...],
    key_signal: str,
    instant_ids: tuple[int, ...],
) -> float:
    """Mean L1 change at rising edges. No edge means no evidence."""
    deltas = []
    for trajectory in trajectories:
        previous = None
        previous_on = False
        for step in trajectory.steps:
            if not _writable(step):
                continue
            on = key_signal in step.signals
            if on and not previous_on:
                if step.next_readings:
                    # Transition labels name the step that caused the change.
                    before = _vector(step, instant_ids)
                    post = dict(step.next_readings)
                    after = np.asarray([post[k] for k in instant_ids], dtype=float)
                    deltas.append(float(np.abs(after - before).sum()))
                elif previous is not None:
                    # Legacy samples label the newly observed state itself.
                    before = _vector(previous, instant_ids)
                    after = _vector(step, instant_ids)
                    deltas.append(float(np.abs(after - before).sum()))
            previous = step
            previous_on = on
    if not deltas:
        return 0.0
    return float(np.mean(deltas))


def _candidate_signals(trajectories: tuple[Trajectory, ...]) -> tuple[str, ...]:
    found = []
    for trajectory in trajectories:
        for step in trajectory.steps:
            for signal in step.signals:
                if signal not in found:
                    found.append(signal)
    return tuple(sorted(found))


def admit_signals(
    train: tuple[Trajectory, ...],
    holdout: tuple[Trajectory, ...],
    instant_ids: tuple[int, ...],
    *,
    min_separation: float = 0.5,
) -> tuple[SignalCut, ...]:
    """Admit a signal only when train and holdout both change at its edge."""
    if min_separation < 0.0 or not np.isfinite(min_separation):
        raise ValueError("min_separation must be finite and non-negative")
    if not instant_ids:
        raise ValueError("stage memory needs at least one instant node")
    cuts = []
    for signal in _candidate_signals(train + holdout):
        train_separation = boundary_separation(train, signal, instant_ids)
        holdout_separation = boundary_separation(holdout, signal, instant_ids)
        cuts.append(SignalCut(
            signal,
            train_separation,
            holdout_separation,
            train_separation >= min_separation
            and holdout_separation >= min_separation,
        ))
    return tuple(cuts)


def _admitted(cuts: tuple[SignalCut, ...]) -> dict[str, float]:
    return {
        cut.key_signal: cut.holdout_separation
        for cut in cuts
        if cut.admitted
    }


def _active(step: StageStep, admitted: dict[str, float]) -> str | None:
    present = [signal for signal in step.signals if signal in admitted]
    if not present:
        return None
    return max(present, key=lambda signal: (admitted[signal], signal))


def _close_segment(
    key_signal: str,
    start: int,
    stop: int,
    bucket: list[StageStep],
    instant_ids: tuple[int, ...],
    homogeneous_std: float,
) -> tuple[StageSegment, tuple[tuple[int, float], ...]]:
    matrix = np.vstack([_vector(step, instant_ids) for step in bucket])
    mean = matrix.mean(axis=0)
    spread = matrix.std(axis=0)
    homogeneous = bool(np.max(spread) <= homogeneous_std)
    summary = tuple(float(item) for item in mean)
    details = tuple(
        (instant_ids[index], float(mean[index]))
        for index in range(len(instant_ids))
    )
    segment = StageSegment(
        key_signal, start, stop, summary, homogeneous, int(matrix.shape[0]),
    )
    return segment, details


def _segment_one(
    trajectory: Trajectory,
    admitted: dict[str, float],
    instant_ids: tuple[int, ...],
    homogeneous_std: float,
) -> tuple[tuple[StageSegment, ...], tuple[tuple[tuple[int, float], ...], ...]]:
    segments = []
    details = []
    current = None
    bucket: list[StageStep] = []
    start = 0
    for index, step in enumerate(trajectory.steps):
        if not _writable(step):
            continue
        signal = _active(step, admitted)
        if signal != current:
            if bucket and current is not None:
                segment, stored = _close_segment(
                    current, start, index, bucket, instant_ids, homogeneous_std,
                )
                segments.append(segment)
                details.append(stored)
            current = signal
            bucket = []
            start = index
        if signal is None:
            continue
        bucket.append(step)
    if bucket and current is not None:
        segment, stored = _close_segment(
            current, start, len(trajectory.steps), bucket,
            instant_ids, homogeneous_std,
        )
        segments.append(segment)
        details.append(stored)
    return tuple(segments), tuple(details)


def build_passage_memory(
    trajectories: tuple[Trajectory, ...],
    admitted: dict[str, float],
    instant_ids: tuple[int, ...],
    *,
    homogeneous_std: float = 0.25,
) -> StageMemory:
    """Compress whole passages for planning, not just frames carrying a tag.

    Inputs have already passed the refractory gate. Use the first admitted
    signal as in online execution. An unfinished tail has no observed target.
    """
    segments = []
    details = []
    for trajectory_index, trajectory in enumerate(trajectories):
        source = "start"
        start = 0
        bucket = []
        for index, step in enumerate(trajectory.steps):
            if not _writable(step):
                continue
            bucket.append(step)
            target = next((tag for tag in step.signals if tag in admitted), None)
            if target is None and step.role != "terminal":
                continue
            target = target or "terminal"
            matrix = np.vstack([_vector(item, instant_ids) for item in bucket])
            summary = tuple(float(x) for x in np.median(matrix, axis=0))
            after = dict(step.next_readings)
            arrival = tuple(after[k] for k in instant_ids) if after else ()
            crossing = tuple(map(float, arrival - matrix[-1])) if arrival else ()
            segments.append(StagePassage(
                target, start, index + 1, summary,
                bool(np.max(matrix.std(axis=0)) <= homogeneous_std), len(bucket),
                trajectory_index, source, step.pain <= 0.5,
                sum(item.dopamine for item in bucket),
                tuple(map(float, matrix[0])),
                tuple(map(float, matrix[-1] - matrix[0])), arrival, crossing,
            ))
            details.append(tuple(zip(instant_ids, summary)))
            if step.role == "terminal":
                break
            source = target
            start = index + 1
            bucket = []
    return StageMemory(instant_ids, tuple(segments), tuple(details),
                       origins=tuple(t.origin for t in trajectories))


def build_memory(
    trajectories: tuple[Trajectory, ...],
    admitted: dict[str, float],
    instant_ids: tuple[int, ...],
    *,
    homogeneous_std: float = 0.25,
) -> StageMemory:
    """Store every admitted run. Child instants are not on the public segment."""
    if homogeneous_std < 0.0 or not np.isfinite(homogeneous_std):
        raise ValueError("homogeneous_std must be finite and non-negative")
    segments = []
    details = []
    for trajectory in trajectories:
        run_segments, run_details = _segment_one(
            trajectory, admitted, instant_ids, homogeneous_std,
        )
        segments.extend(run_segments)
        details.extend(run_details)
    return StageMemory(instant_ids, tuple(segments), tuple(details))


def transition_examples(
    trajectories: tuple[Trajectory, ...],
    admitted: dict[str, float],
    instant_ids: tuple[int, ...],
    *,
    homogeneous_std: float = 0.25,
) -> tuple[TransitionExample, ...]:
    """Predict from one stage summary to the next stage in the same episode.

    A run whose instants are not similar does not become a transition source.
    """
    rows = []
    for trajectory in trajectories:
        segments, _details = _segment_one(
            trajectory, admitted, instant_ids, homogeneous_std,
        )
        for left, right in zip(segments, segments[1:]):
            if not left.homogeneous:
                continue
            rows.append(TransitionExample(left.key_signal, left.summary, right.key_signal))
    return tuple(rows)


def _majority(labels: list[str]) -> str:
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    best = max(counts.values())
    tied = [label for label, count in counts.items() if count == best]
    return min(tied)


def _nearest(summary: tuple[float, ...], rows: tuple[TransitionExample, ...]) -> str:
    distances = [
        float(sum(abs(left - right) for left, right in zip(summary, row.summary)))
        for row in rows
    ]
    best = min(distances)
    tied = [
        row.target for row, distance in zip(rows, distances)
        if distance <= best + 1e-9
    ]
    return _majority(tied)


def _by_name(source: str, rows: tuple[TransitionExample, ...]) -> str:
    labels = [row.target for row in rows if row.source == source]
    if not labels:
        return ""
    return _majority(labels)


def _swap_targets(rows: tuple[TransitionExample, ...]) -> tuple[TransitionExample, ...]:
    labels = sorted({row.target for row in rows})
    if len(labels) < 2:
        return rows
    rotated = {
        label: labels[(index + 1) % len(labels)]
        for index, label in enumerate(labels)
    }
    return tuple(
        TransitionExample(row.source, row.summary, rotated[row.target])
        for row in rows
    )


def _accuracy(rows: tuple[TransitionExample, ...], predict) -> float:
    if not rows:
        return 0.0
    hits = 0
    for row in rows:
        if predict(row) == row.target:
            hits += 1
    return hits / len(rows)


def predict_transitions(
    train: tuple[Trajectory, ...],
    holdout: tuple[Trajectory, ...],
    instant_ids: tuple[int, ...],
    *,
    min_separation: float = 0.5,
    homogeneous_std: float = 0.25,
) -> TransitionReport:
    """Fit stage cuts on both splits, then predict holdout transitions.

    The name-only score uses the source stage label. The shuffled score uses
    the same summaries with the next-stage labels rotated. Holdout targets
    are not used to fit either map.
    """
    cuts = admit_signals(
        train, holdout, instant_ids, min_separation=min_separation,
    )
    admitted = _admitted(cuts)
    train_rows = transition_examples(
        train, admitted, instant_ids, homogeneous_std=homogeneous_std,
    )
    holdout_rows = transition_examples(
        holdout, admitted, instant_ids, homogeneous_std=homogeneous_std,
    )
    if train_rows:
        summary = lambda row: _nearest(row.summary, train_rows)
        named = lambda row: _by_name(row.source, train_rows)
        swapped = _swap_targets(train_rows)
        shuffled = lambda row: _nearest(row.summary, swapped)
        summary_accuracy = _accuracy(holdout_rows, summary)
        name_accuracy = _accuracy(holdout_rows, named)
        shuffled_accuracy = _accuracy(holdout_rows, shuffled)
    else:
        summary_accuracy = 0.0
        name_accuracy = 0.0
        shuffled_accuracy = 0.0
    return TransitionReport(
        cuts,
        summary_accuracy,
        name_accuracy,
        shuffled_accuracy,
        len(train_rows),
        len(holdout_rows),
    )


def expand_for_demand(
    memory: StageMemory, index: int, trace: DemandTrace,
) -> StageView:
    """Open only the instant factors this demand still requires."""
    demand = tuple(item.factor_id for item in trace.required_factors)
    return memory.read(index, demand)
