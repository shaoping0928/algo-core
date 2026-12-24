"""Optional shadow prediction with a separate, bounded internal clock.

An old mistake can nominate an observation coordinate and a memory expression.
Only later, pre-issued forecasts can validate it. A separate sequential policy
then learns whether paying for the reads and calculation beats stopping.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import fsum, isfinite
from numbers import Integral

import numpy as np

from .internal_sensing import InternalSensing, select_sensing
from .node_provenance import NodeProvenance
from .node_recall import Prefix, Proposal, propose
from .passive_inputs import EntryCue, PassiveFrame, PassiveLayout, select_entry_cue
from .provenance import OperationRef
from .residual_search import _supported_gain
from .sequential_decision import DecisionTrace, SequentialDecisionPolicy


@dataclass(frozen=True)
class NodeReasoningConfig:
    window: int = 16
    capacity: int = 256
    lookback: int = 64
    width: int = 8
    max_rules: int = 4
    budget: int = 3  # per rule, including calculation, excluding stop
    cost: float = .01
    exploration: float = .1
    seed: int = 0
    internal_sensing: str = "off"  # off, full, adaptive
    sequence_exploration: bool = False
    passive_inputs: bool = False
    association_spread: bool = False
    spread_limit: int = 32

    def __post_init__(self):
        limits = (self.window, self.capacity, self.lookback, self.width,
                  self.max_rules, self.budget, self.spread_limit)
        if (any(type(n) is not int or n < 1 for n in limits)
                or self.window < 2 or self.capacity < self.window
                or self.internal_sensing not in ("off", "full", "adaptive")
                or type(self.sequence_exploration) is not bool
                or type(self.passive_inputs) is not bool or type(self.association_spread) is not bool
                or type(self.seed) is not int or not 0 <= self.seed < 2**32
                or type(self.cost) not in (int, float) or not 0 <= self.cost <= 1
                or type(self.exploration) not in (int, float) or not 0 <= self.exploration <= 1):
            raise ValueError("invalid node reasoning configuration")


@dataclass(frozen=True)
class NodeForecast:
    prediction: tuple[float, ...]
    target: int | None
    expression: str | None
    operations: tuple[str, ...]
    decisions: tuple[tuple[int, DecisionTrace], ...] = ()
    passive_frame: bool = False
    passive_links: int = 0
    passive_excitations: int = 0
    passive_inhibitions: int = 0

    def workload(self):
        """Paid decisions, not calibration or diagnostic counterfactuals."""
        operations = reads = first = empty = 0
        for _, trace in self.decisions:
            operations += len(trace.steps) - 1
            first += trace.steps[0].action.kind != "stop"
            for step in trace.steps:
                if step.action.kind not in ("compute", "stop"):
                    reads += 1
                    empty += step.result[0] is None
        return dict(operations=operations, reads=reads, first_reads=first, empty_reads=empty,
                    passive_frames=int(self.passive_frame), passive_links=self.passive_links,
                    passive_excitations=self.passive_excitations,
                    passive_inhibitions=self.passive_inhibitions)


@dataclass
class _Study:
    proposal: Proposal
    born: int
    policy: SequentialDecisionPolicy | None = None
    gains: list = field(default_factory=list)
    changes: int = 0
    split: int = 0
    sensing_samples: list = field(default_factory=list)
    selected: tuple = ()
    entry_samples: list = field(default_factory=list)
    cue: EntryCue | None = None
    # Optional address of the proposal or activation, never a policy input.
    origin: OperationRef | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class _Trial:
    coord: int
    estimate: float
    local: float
    sources: tuple
    trace: DecisionTrace | None
    sensed: tuple = ()
    entry: dict | None = None
    # Validation has no DecisionTrace. Keep its existing read cache only until
    # settlement so auditing never needs to retrieve an operand again.
    validation_reads: dict | None = None
    validation_result: float | None = None


@dataclass(frozen=True)
class _Issue:
    tree: object
    index: int
    episode: int
    current: tuple
    action: int
    baseline: tuple
    forecast: NodeForecast
    trials: tuple


def _run(prefix, study, coord, baseline, config, learn, frame=None):
    expr = study.proposal.expression
    reads = expr.reads
    sensing = (InternalSensing(len(reads), config.cost)
               if config.internal_sensing != "off" or frame is not None else None)
    entry = frame.inputs(coord, reads) if frame is not None else None
    if entry is not None:
        sensing.values.update(entry)
    no_history = entry is not None and entry.get("entry.history") == 0.
    cue = study.cue.bit(entry) if study.cue is not None else None
    sensed = ()
    cache, sources = {}, []
    result = None
    computed = False
    active_inputs = sum(prefix.read(k)[0] != 0 for k in expr.args if not k.historical)

    def observe():
        remaining = [k for k in reads if k not in cache]
        legal = {}
        if not no_history and not computed and None not in cache.values():
            for k in remaining:
                legal.setdefault(k.kind, (k,))
            if not remaining:
                legal["compute"] = (expr,)
        readings = (len(cache), len(remaining), int(computed), active_inputs)
        if cue is not None:
            # Latch the context through the entire internal trajectory. If
            # successor keys collapse, the backup gives both first choices
            # the same continuation value even when their outcomes differ.
            readings += (cue,)
        if sensing:
            readings = sensing.observe(readings, study.policy.bank, study.selected)
        return readings, legal

    def execute(action):
        nonlocal result, computed
        if action.kind == "compute":
            computed = True
            result = expr.evaluate(prefix, cache, baseline)
            if sensing:
                sensing.complete(result)
            return (result,)
        key, = action.objects
        cache[key], address = prefix.read(key)
        if sensing:
            sensing.complete(cache[key], slot=reads.index(key))
        sources.append((str(key), address))
        return (cache[key], address)

    if study.policy is None:
        # A candidate has no authority. Compare it on every opportunity,
        # including missing operands, with its fixed local-only alternative.
        for slot, key in enumerate(reads):
            cache[key], address = (None, None) if no_history else prefix.read(key)
            sources.append((str(key), address))
            if sensing:
                sensing.complete(cache[key], slot=slot)
        if sensing and None not in cache.values():
            sensed = sensing.project(sensing.values)
        result = expr.evaluate(prefix, cache, baseline)
        trace = None
    else:
        trace = study.policy.run(observe, execute, budget=config.budget, learn=learn,
                                 sequence_exploration=config.sequence_exploration)
    local = study.proposal.local if learn else None
    reference = local.evaluate(prefix, {}, baseline) if local else None
    return _Trial(coord, baseline if result is None else result,
                  baseline if reference is None else reference, tuple(sources), trace, sensed, entry,
                  cache if trace is None else None, result)


def _square(value):
    loss = value * value
    if not isfinite(loss):
        raise ValueError("non-finite node forecast loss")
    return loss


class NodeReasoning:
    """One issue/commit pair per fact. No writes to world, tree or node circuit."""

    def __init__(self, node_ids, config):
        ids = tuple(node_ids)
        if (not isinstance(config, NodeReasoningConfig) or not ids or
                any(not isinstance(i, Integral) or isinstance(i, bool) or i < 0 for i in ids)):
            raise ValueError("expected stable observation node IDs and a reasoning config")
        self.node_ids = tuple(map(int, ids))
        self.config = config
        self.clock = 0
        self.pending = None
        self.events = deque(maxlen=config.capacity)
        self.studies = {}
        self._attempts = [0] * len(ids)
        self._last_review = [0] * len(ids)

    def passive_layout(self, bank=None, edges=None):
        if self.config.passive_inputs or self.config.association_spread:
            return PassiveLayout(self.node_ids, bank, edges if self.config.association_spread else None,
                                 limit=self.config.spread_limit)
        return None

    def issue(self, tree, episode, current, action, baseline, *, learn=False,
              layout=None, circuit=None):
        if self.pending is not None:
            raise RuntimeError("settle or cancel the last node forecast first")
        index = tree.node_history
        if ((learn and (index is None or index.capacity < self.config.window))
                or (index is not None and index.node_ids != self.node_ids)):
            raise ValueError("node history must match the observation layout and window")
        current, baseline = tuple(map(float, current)), tuple(map(float, baseline))
        if (len(current) != len(self.node_ids) or len(baseline) != len(current)
                or not all(map(isfinite, current + baseline))):
            raise ValueError("expected one finite value per node coordinate")
        prefix = Prefix(tree, len(tree.frames), episode, current, action, self.config.lookback)
        values = list(baseline)
        trials, operations = [], []
        target = expression = None
        frame = None
        if self.config.passive_inputs or self.config.association_spread:
            layout = layout if layout is not None else self.passive_layout()
            if layout.ids != self.node_ids:
                raise ValueError("passive input layout disagrees with observation node IDs")
            targets = set()
            for i, study in self.studies.items():
                if learn or study.policy is not None:
                    targets.add(i)
                    targets.update(k.coord for k in study.proposal.expression.reads)
            if targets:
                frame = PassiveFrame(prefix, layout, circuit, targets, self.config)
        try:
            for coord, study in self.studies.items():
                if not learn and study.policy is None:
                    continue
                trial = _run(prefix, study, coord, baseline[coord], self.config, learn, frame)
                trials.append(trial)
                if trial.trace is None:
                    operations.append("validate")
                    continue
                operations.extend(s.action.kind for s in trial.trace.steps)
                values[coord] = trial.estimate
                if target is None or values[coord] != baseline[coord]:
                    target, expression = coord, str(study.proposal.expression)
            decisions = tuple((t.coord, t.trace) for t in trials if t.trace is not None)
            forecast = NodeForecast(tuple(values), target, expression, tuple(operations), decisions,
                                    frame is not None, frame.links if frame else 0,
                                    frame.excitations if frame else 0, frame.inhibitions if frame else 0)
            if learn:
                self.pending = _Issue(tree, prefix.stop, episode, current, action,
                                      baseline, forecast, tuple(trials))
            return forecast
        except Exception:
            self.cancel()
            raise

    def cancel(self):
        for study in self.studies.values():
            if study.policy is not None and study.policy.pending is not None:
                study.policy.cancel(study.policy.pending)
        self.pending = None

    def _record(self, action, coord, study, *, audit=None, evidence=(), **details):
        self.events.append(dict(step=self.clock, action=action, coord=coord,
                                node_id=self.node_ids[coord], born=study.born,
                                expression=str(study.proposal.expression), **details))
        if audit is not None:
            audit.event(coord, study, action, details, evidence)

    def _discover(self, tree, *, audit=None):
        cfg = self.config
        if len(self.studies) >= cfg.max_rules or cfg.budget < 2:
            return
        # The signed postings supply candidate spans before we touch the
        # archive. Every span ends at the same last committed forecast.
        spans = {i: tree.node_history.research_window(i, cfg.window, cfg.capacity)
                 for i in range(len(self.node_ids)) if i not in self.studies}
        addresses = max(spans.values(), key=len, default=())
        if not addresses:
            return
        frames = [tree.frames[j] for j in addresses]
        actual = np.asarray([f.after for f in frames])
        expected = np.asarray([f.prediction for f in frames])
        options = []
        for i, span in spans.items():
            n = len(span)
            if not n:
                continue
            a, p = actual[:n, i], expected[:n, i]
            scale = max(np.abs(a).max(), np.abs(p).max())
            priority = np.abs(a - p).mean() / scale * (self.clock - self._last_review[i])
            options.append((priority, i, n))
        if not options:
            return
        _, i, n = max(options)
        self._last_review[i] = self.clock
        evidence = addresses[:n][::-1]
        candidate = propose(tree, evidence, frames[:n][::-1], i, cfg, self._attempts[i])
        self._attempts[i] += 1
        if candidate is not None:
            study = self.studies[i] = _Study(candidate, self.clock)
            self._record("propose", i, study, audit=audit, evidence=evidence,
                         examples=candidate.examples, discovery_gain=candidate.gain,
                         local=str(candidate.local) if candidate.local else None)

    def _update(self, coord, study, gain, extra, changed, *, audit=None):
        cfg = self.config
        # A window closes on issued differences, independently of correctness.
        # While validating, charge all intermediate facts, even abstentions
        # and false alarms. Once active, a stop updates the policy alone.
        # Keep adverse evidence across long periods with no interventions.
        if study.policy is not None and not changed:
            return
        study.gains.append((gain, extra))
        study.changes += int(changed)
        if changed and study.changes == cfg.window:
            study.split = len(study.gains)
        if study.changes < 2 * cfg.window:
            if len(study.gains) >= 2 * cfg.capacity:
                self._record("expired", coord, study, audit=audit, changes=study.changes)
                del self.studies[coord]
            return
        gains, increments = zip(*study.gains)
        split = study.split
        study.changes = study.split = 0
        study.gains.clear()

        def supported(series):
            return (fsum(series[:split]) > 0 and fsum(series[split:]) > 0
                    and _supported_gain(series))

        if study.policy is None:
            if supported(gains) and supported(increments):
                slots = len(study.proposal.expression.reads)
                names = ("reads", "missing", "computed", "active_inputs")
                if study.entry_samples:
                    study.cue = select_entry_cue(study.entry_samples, split)
                    study.entry_samples.clear()
                    if study.cue is not None:
                        names += ("entry.cue",)
                if cfg.internal_sensing != "off":
                    features = InternalSensing.features(slots)
                    study.selected = (features if cfg.internal_sensing == "full" else
                                      select_sensing(features, study.sensing_samples, split))
                    study.sensing_samples.clear()
                    names += study.selected
                study.policy = SequentialDecisionPolicy(
                    names,
                    ("stage", "lag", "change", "residual", "compute"),
                    cost=cfg.cost, exploration=cfg.exploration, seed=cfg.seed)
                if cfg.internal_sensing != "off" or cfg.passive_inputs or cfg.association_spread:
                    study.policy.bank.register_internal_inputs(InternalSensing.inputs(slots))
                if cfg.passive_inputs or cfg.association_spread:
                    study.policy.bank.register_internal_inputs(PassiveFrame.names(slots))
                action = "active"
            else:
                action = "rejected"
        elif supported(tuple(-g for g in gains)):
            action = "retired"
        else:
            return
        details = dict(opportunities=len(gains), gain=fsum(gains)/len(gains),
                       extra=fsum(increments)/len(increments))
        if action == "active" and cfg.internal_sensing != "off":
            details["selected"] = study.selected
        if study.cue is not None:
            details.update(entry_cue=study.cue.name, threshold=study.cue.threshold)
        self._record(action, coord, study, audit=audit, **details)
        if action != "active":
            del self.studies[coord]

    def settle(self, tree, *, provenance=None):
        issue = self.pending
        if issue is None:
            raise RuntimeError("no pending node forecast")
        try:
            if tree is not issue.tree or len(tree.frames) != issue.index + 1:
                raise ValueError("expected exactly the next committed experience")
            frame = tree.frames[issue.index]
            if (frame.episode != issue.episode or frame.action != issue.action
                    or tuple(frame.before) != issue.current or frame.prediction is None
                    or tuple(frame.prediction) != issue.baseline):
                raise ValueError("experience does not match the issued node forecast")
            audit = (NodeProvenance(provenance, issue.index, self.node_ids, self.clock + 1)
                     if provenance is not None else None)
            prepared = []
            for trial in issue.trials:
                i = trial.coord
                y = frame.after[i]
                loss = _square(y - trial.estimate)
                base = _square(y - issue.baseline[i])
                extra = _square(y - trial.local) - loss
                prepared.append((trial, base - loss, extra, max(base, loss)))
            self.clock += 1
            records = []
            for trial, gain, extra, scale in prepared:
                i = trial.coord
                study = self.studies[i]
                trace = trial.trace
                utility = gain / scale if scale else 0.
                if trace is not None:
                    # An internal stop leaves the deployed prediction untouched.
                    # Only actual reads pay a cost. No unexecuted operation learns.
                    study.policy.settle(trace, utility)
                elif self.config.internal_sensing == "adaptive":
                    study.sensing_samples.append((trial.sensed, utility - self.config.cost))
                if trace is None and trial.entry is not None:
                    cost = (len(trial.sources)+1)*self.config.cost
                    study.entry_samples.append((trial.entry, utility > cost))
                records.append(dict(coord=i, node_id=self.node_ids[i], sources=trial.sources,
                                    born=study.born, expression=str(study.proposal.expression),
                                    validating=trace is None, estimate=trial.estimate,
                                    operations=tuple(s.action.kind for s in trace.steps) if trace else (),
                                    reasons=tuple(s.reason for s in trace.steps) if trace else (),
                                    gain=gain, extra=extra, cost=trace.cost if trace else 0.))
                if trace and trace.steps[0].inputs:
                    names = {v: k for k, v in study.policy.bank.input_ids.items()}
                    records[-1]["internal"] = tuple(
                        {names[k]: v for k, v in s.inputs} for s in trace.steps)
                if audit is not None:
                    audit.trial(study, trial, issue.baseline[i], frame.after[i], gain, extra, utility)
                self._update(i, study, gain, extra, trial.estimate != issue.baseline[i], audit=audit)
            if self.clock % self.config.window == 0:
                self._discover(tree, audit=audit)
            report = dict(prediction=issue.forecast.prediction, operations=issue.forecast.operations,
                          trials=tuple(records))
            if self.config.passive_inputs or self.config.association_spread:
                report["workload"] = issue.forecast.workload()
            return report
        finally:
            self.cancel()
