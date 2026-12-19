"""Shadow forecasts of the next exit at passage entry, independent of value."""
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from .concepts import ConceptGraph
from .stage_memory import build_passage_memory
from .types import Signal, Transition


@dataclass(frozen=True)
class EntryBatch:
    indices: tuple
    sources: tuple
    exits: tuple
    columns: np.ndarray


def entries(memory, tree, graph, lag, *, stop=None):
    """Only use the entry observation and the previous closed passage.

    The observation and lag slots have the same semantics as in the frame
    learner. A clipped episode head cannot establish its source or last cut.
    Open tails have no labels and do not enter this supervised comparison.
    """
    starts, histories, sources, exits = [], [], [], []
    previous = None
    for i, passage in enumerate(memory.segments):
        span = memory.frame_indices(tree, i)
        if stop is not None and span.stop > stop:
            raise ValueError("passage crosses training cutoff")
        frame = tree.frames[span.start]
        if frame.step != passage.start:
            continue
        if passage.start:
            if previous is None or previous.stop != span.start:
                raise ValueError("missing previous closed passage")
            histories.append(previous)
        else:
            histories.append(None)
        starts.append(span.start)
        sources.append(passage.source)
        exits.append(passage.key_signal)
        previous = span

    width = len(tree.frames[0].before)
    n = len(starts)
    k = len(graph.roots)
    x = np.zeros((n, 4*width + 2*k))
    if n:
        inputs = np.asarray([tree.concept_input(i, lag) for i in starts])
        x[:, :width] = inputs[:, :width]
        x[:, 4*width:4*width+k] = graph.columns(inputs)
    # Evaluate only earlier closed segments, never summarize the target.
    old = [i for span in histories if span for i in span]
    if old:
        inputs = np.asarray([tree.concept_input(i, lag) for i in old])
        values = graph.columns(inputs)
        offset = 0
        for j, span in enumerate(histories):
            if span is None:
                continue
            stop = offset + len(span)
            segment = inputs[offset:stop, :width]
            x[j, width:2*width] = segment[-1]
            x[j, 2*width:3*width] = np.median(segment, axis=0)
            x[j, 3*width:4*width] = segment[-1] - segment[0]
            x[j, 4*width+k:] = np.median(values[offset:stop], axis=0)
            offset = stop
    return EntryBatch(tuple(starts), tuple(sources), tuple(exits), x)


@dataclass(frozen=True)
class ExitSplit:
    column: int
    threshold: float
    rates: np.ndarray

    def branch(self, x):
        if self.column < 0:
            return np.zeros(len(x), dtype=int)
        return (x[:, self.column] >= self.threshold).astype(int)

    def loss(self, x, y):
        p = self.rates[self.branch(x)]
        # An exit not seen in training has predicted mass zero.
        return 1. + np.sum(p*p - 2*p*y, axis=1)


def _splits(x, y, widths, minimum):
    """Best squared-error split at each nested feature budget.

    For one-hot exits this is the multiclass Brier objective.
    Earlier columns win exact ties. The validation batch never chooses a
    threshold, an expression, or a direction.
    """
    n = len(x)
    prior = ExitSplit(-1, 0., y.mean(axis=0, keepdims=True))
    if n < 2*minimum or not np.any(np.ptp(y, axis=0)):
        return [prior] * len(widths)
    variable = np.flatnonzero(np.ptp(x, axis=0) > 0)
    if not len(variable):
        return [prior] * len(widths)
    a = x[:, variable]
    order = np.argsort(a, axis=0, kind="stable")
    sorted_x = np.take_along_axis(a, order, axis=0)
    counts = np.arange(1, n)[:, None]
    valid = ((sorted_x[:-1] < sorted_x[1:]) & (counts >= minimum)
             & (n-counts >= minimum))
    gain = np.zeros(valid.shape)
    for target in y.T:
        left = np.cumsum(target[order], axis=0)[:-1]
        gain += (left*n - target.sum()*counts)**2
    gain /= counts * (n-counts)
    gain[~valid] = 0.
    scores = gain.max(axis=0)
    result = []
    for width in widths:
        size = np.searchsorted(variable, width)
        if not size or scores[:size].max() <= 0:
            result.append(prior)
            continue
        j = int(scores[:size].argmax())
        i = int(gain[:, j].argmax())
        col = int(variable[j])
        lo, hi = sorted_x[i:i+2, j]
        threshold = float(lo*.5 + hi*.5)
        if threshold <= lo:
            threshold = float(hi)
        above = x[:, col] >= threshold
        rates = np.stack([y[~above].mean(axis=0), y[above].mean(axis=0)])
        result.append(ExitSplit(col, threshold, rates))
    return result


@dataclass(frozen=True)
class EntryForecast:
    labels: tuple
    training: int
    current: ExitSplit
    history: ExitSplit
    expanded: ExitSplit

    def compare(self, batch, source):
        ix = [i for i, s in enumerate(batch.sources) if s == source]
        x = batch.columns[ix]
        y = np.equal.outer([batch.exits[i] for i in ix], self.labels) if ix else np.empty((0, len(self.labels)))
        losses = np.column_stack([rule.loss(x, y) for rule in
                                  (self.current, self.history, self.expanded)])
        return ix, losses

    def validate(self, batch, source, minimum):
        """A separate stage qualification, never a reward or a frame update."""
        ix, losses = self.compare(batch, source)
        if self.expanded.column == self.history.column or len(ix) < 2*minimum:
            return False
        branch = self.expanded.branch(batch.columns[ix])
        if min(branch.sum(), len(ix)-branch.sum()) < minimum:
            return False
        if len({batch.exits[i] for i in ix}) < 2:
            return False
        return bool(losses[:, 2].sum() < losses[:, :2].sum(axis=0).min())


def fit_entries(batch, obs_dim, minimum):
    """Fit one independent exit forecast for each observed source."""
    forecasts = {}
    for source in sorted(set(batch.sources)):
        ix = [i for i, s in enumerate(batch.sources) if s == source]
        labels = tuple(sorted({batch.exits[i] for i in ix}))
        y = np.equal.outer([batch.exits[i] for i in ix], labels).astype(float)
        x = batch.columns[ix]
        splits = _splits(x, y, (obs_dim, 4*obs_dim, x.shape[1]), minimum)
        forecasts[source] = EntryForecast(labels, len(ix), *splits)
    return forecasts


@dataclass
class EntryTrial:
    """Keep only selected expressions and the cut definition that gave them meaning."""
    stop: int
    detector: object
    graph: ConceptGraph
    lag: int  # previous observations in each concept input
    forecasts: dict

    @classmethod
    def fit(cls, bridge, tree, stop, pool, lag):
        from .stage_bridge import StageBridge
        from .stage_partition import Partition

        dim = bridge._obs_dim
        batch = entries(bridge.memory, tree, pool, lag, stop=stop)
        forecasts = fit_entries(batch, dim, bridge.min_support)
        # The baseline occupies four raw blocks. Remap both expression blocks
        # after discarding all unselected roots and their unneeded children.
        selected = {}
        for source, model in forecasts.items():
            offset = model.expanded.column - 4*dim
            if offset >= 0:
                block, index = divmod(offset, len(pool.roots))
                selected[source] = (block, pool.roots[index])
        roots = list(dict.fromkeys(root for _, root in selected.values()))
        graph = ConceptGraph.restore(pool.snapshot(roots))
        for source, (block, root) in selected.items():
            model = forecasts[source]
            column = 4*dim + block*len(roots) + roots.index(root)
            forecasts[source] = replace(model, expanded=replace(model.expanded, column=column))

        detector = StageBridge(min_cut_gap=bridge.min_cut_gap, min_support=bridge.min_support)
        detector._obs_dim, detector._ext_dim = dim, bridge._ext_dim
        detector._lead_proj = None if bridge._lead_proj is None else bridge._lead_proj.copy()
        detector._jump_thresholds = bridge._jump_thresholds.copy()
        Partition.capture(bridge).install(detector)
        return cls(stop, detector, graph, lag, forecasts)

    def subsequent(self, tree, start, stop):
        if not self.stop <= start < stop <= len(tree.frames):
            raise ValueError("expected new real observations")
        grouped = defaultdict(list)
        for f in tree.frames[start:stop]:
            grouped[f.episode].append(Transition(np.asarray(f.before), f.action, np.asarray(f.after),
                                                 Signal(done=f.done), f.episode, f.step))
        b = self.detector
        ids = tuple(range(b._ext_dim))
        trajectories = b._gated_trajectories(b._build_trajectories(grouped, ids))
        memory = build_passage_memory(trajectories, b.admitted, ids)
        return entries(memory, tree, self.graph, self.lag)

    def qualify(self, batch):
        return {s for s, model in self.forecasts.items()
                if model.validate(batch, s, self.detector.min_support)}


class StageEntryShadow:
    """One batch to qualify, one to check replication. No policy or credit writes."""

    def __init__(self):
        self.pending = self.checking = None
        self.qualified = set()
        self.report = {}

    def qualified_observations(self):
        """Return qualified entry expressions, excluding passage summaries."""
        trial = self.checking
        if trial is None or not self.qualified:
            return None
        roots = []
        for source in sorted(self.qualified):
            index = trial.forecasts[source].expanded.column - 4 * trial.detector._obs_dim
            # The second block is a previous-passage statistic, not a frame.
            if 0 <= index < len(trial.graph.roots):
                roots.append(trial.graph.roots[index])
        return ConceptGraph.restore(trial.graph.snapshot(list(dict.fromkeys(roots)))) if roots else None

    def qualified_rule_inputs(self, obs_dim, lag):
        """Bind entry roots to the exact observation window used by world rules."""
        from .conditional_transition import observable_concepts

        trial = self.checking
        if trial is None or trial.detector._obs_dim != obs_dim or trial.lag != lag:
            return None
        # Entry expressions may refer to prior observations. The fixed node
        # registry only has current-frame columns and cannot host these roots.
        return observable_concepts(self.qualified_observations(), obs_dim * (1 + lag))

    def advance(self, bridge, tree, pool, lag):
        stop = len(tree.frames)
        if self.pending is not None and stop <= self.pending.stop:
            return
        report = dict(stop=stop, proposed=len(pool.roots), validation={}, test={})
        qualified = set()
        for name, trial in (("validation", self.pending), ("test", self.checking)):
            if trial is None:
                continue
            batch = trial.subsequent(tree, self.pending.stop, stop)
            if name == "validation":
                qualified = trial.qualify(batch)
            for source, model in trial.forecasts.items():
                if model.expanded.column < 4*trial.detector._obs_dim:
                    continue
                ix, losses = model.compare(batch, source)
                report[name][source] = dict(fitted=trial.stop, count=len(ix),
                                            losses=losses.sum(axis=0).tolist(),
                                            qualified=source in (qualified if name == "validation"
                                                                  else self.qualified))
        new = EntryTrial.fit(bridge, tree, stop, pool, lag)
        self.checking, self.pending = self.pending, new
        self.qualified, self.report = qualified, report
