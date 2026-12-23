"""Shadow study of when to trust a set of already issued literal reads.

A study owns its literal definitions. It cannot admit a parent, change an
answer or issue credit. The unit of future validation is one factual query.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .conditional_rules import ConditionalRuleSearch, _key
from .rule_demand import same_symbol, symbol_key


def _features(view, trial):
    record = view.records[trial.trace[-1].record]
    return tuple(map(symbol_key, (*view.context, *record)))


def _columns(rows, cut, limit):
    """Prefer keys usable on later facts when not all fields fit the beam."""
    width = len(rows[0][0])
    if width <= limit:
        return tuple(range(width))
    scores = []
    for i in range(width):
        seen = {x[i] for x, _ in rows[:cut]}
        if len(seen) > 1:
            coverage = sum(x[i] in seen for x, _ in rows[cut:])
            if coverage:
                scores.append((-coverage, i))
    return tuple(sorted(i for _, i in sorted(scores)[:limit]))


def _reads(view, paths):
    issued = {t.path: t for t in view.issued_trials}
    if not all(p in issued for p in paths):
        return ()
    return tuple(issued[p] for p in paths)


def _compatible(view, reads, layout):
    if not reads or len(view.context) != layout[0]:
        return False
    slots = set()
    for t in reads:
        if t is None:
            return False
        end = t.trace[-1]
        if len(view.records[end.record]) != layout[1]:
            return False
        slots.add((end.record, end.target))
    return len(slots) == len(reads)


@dataclass(frozen=True)
class _Block:
    """Paired counts against the official answer and every unguarded parent."""
    count: int
    compared: int
    hits: int
    gains: tuple
    changes: tuple

    @classmethod
    def empty(cls, paths):
        zeros = (0,) * (1 + len(paths))
        return cls(0, 0, 0, zeros, zeros)

    def add(self, forecast, official, actual):
        if forecast is None:
            return replace(self, count=self.count + 1)
        prediction, parents = forecast
        used = prediction is not None
        hit = int(same_symbol(prediction if used else official, actual))
        deltas = tuple(hit - int(same_symbol(p, actual)) for p in (official, *parents))
        return _Block(self.count+1, self.compared+int(used), self.hits+hit,
                      tuple(g+d for g, d in zip(self.gains, deltas, strict=True)),
                      tuple(c+abs(d) for c, d in zip(self.changes, deltas, strict=True)))


def _margin(gain, changes, count):
    # For paired -1,0,1 differences the sum of squares equals changes.
    # Use whole queries, including zero differences, as in the two-window review.
    return gain - 2 * ((count*changes - gain*gain) / (count-1))**.5


@dataclass(frozen=True)
class ConditionStudy:
    born: int
    window: int
    paths: tuple
    layout: tuple
    expression: str
    indices: tuple
    table: dict
    prior: float
    validation: tuple[_Block, _Block]
    monitoring: _Block
    status: str = "validating"
    last_step: int = 0

    @property
    def checked(self):
        return sum(b.count for b in self.validation)

    @property
    def compared(self):
        return sum(b.compared for b in self.validation)

    @property
    def blocks(self):
        return tuple(b.gains[0] for b in self.validation)

    @property
    def parent_hits(self):
        return tuple(tuple(b.hits - g for g in b.gains[1:]) for b in self.validation)

    @property
    def wins(self):
        return tuple(b.hits for b in self.validation)

    def predict(self, view, *, independent=False):
        """Use issued reads in training. Audit may execute the locked definitions."""
        reads = (tuple(view.resolve(p) for p in self.paths) if independent
                 else _reads(view, self.paths))
        if not _compatible(view, reads, self.layout):
            return None
        scores = []
        for trial in reads:
            row = view.records[trial.trace[-1].record]
            q = len(view.context)
            fields = {i: symbol_key(view.context[i] if i < q else row[i-q])
                      for i in self.indices}
            scores.append(self.table.get(_key(fields, self.indices), self.prior))
        best = max(scores)
        winner = (reads[scores.index(best)].value
                  if best > self.prior and scores.count(best) == 1 else None)
        return winner, tuple(t.value for t in reads)

    def observe(self, step, forecast, official, actual):
        """Settle even missed opportunities. A tie keeps the official output."""
        if self.status == "rejected" or step != self.last_step + 1:
            raise ValueError("expected the next independent condition check")
        if self.status == "supported":
            block = self.monitoring.add(forecast, official, actual)
            if block.count == 2*self.window:
                if any(_margin(-g, c, block.count) > 0
                       for g, c in zip(block.gains, block.changes)):
                    return replace(self, status="rejected", monitoring=block, last_step=step)
                block = _Block.empty(self.paths)
            return replace(self, monitoring=block, last_step=step)
        i = self.checked // self.window
        blocks = list(self.validation)
        blocks[i] = blocks[i].add(forecast, official, actual)
        status = self.status
        if self.checked + 1 == 2 * self.window:
            a, b = blocks
            passed = all(min(x, y) > 0 and _margin(x+y, c+d, a.count+b.count) > 0
                         for x, y, c, d in zip(a.gains, b.gains, a.changes, b.changes))
            status = "supported" if passed else "rejected"
        return replace(self, status=status, last_step=step, validation=tuple(blocks))


def _propose(history, window, step, paths, layout):
    """Discover columns from two earlier blocks. Neither counts for verification."""
    rows = []
    for example in history:
        view = example.view
        reads = _reads(view, paths)
        if not _compatible(view, reads, layout):
            return None
        rows.extend((_features(view, t), int(same_symbol(t.value, example.demand.actual)))
                    for t in reads)
    cut = window * len(paths)
    prior = (sum(y for _, y in rows[:cut]) + .5) / (cut + 1)
    learner = ConditionalRuleSearch(depth=2, trials=1, use_memory=False)
    columns = _columns(rows, cut, learner.search.width)
    if not columns:
        return None
    rows = [(tuple(x[i] for i in columns), y) for x, y in rows]
    learner.propose(rows[:cut], ((x, (1-prior, prior), y, None) for x, y in rows[cut:]))
    if not learner.candidates:
        return None
    trial, = learner.candidates
    indices = tuple(columns[i] for i in trial.indices)
    fields = ",".join(f"x{i}" for i in indices)
    expression = f"archive:{'copy' if len(indices) == 1 else 'pair'}({fields})"
    table = {k: (counts[1] + trial.strength * prior) / (counts.total() + trial.strength)
             for k, counts in trial.table.items()}
    empty = _Block.empty(paths)
    return ConditionStudy(step, window, paths, layout, expression, indices, table, prior,
                          (empty, empty), empty, last_step=step)


def review(state, plan, control, snapshot, official, actual, config):
    """Use remaining review budget only. No new reads and no production votes."""
    study = state.study
    if study is not None and study.status != "rejected":
        state.study = study.observe(plan.step, snapshot.condition_forecast, official, actual)
        if state.study.status == "rejected":
            state.last_study = plan.step
            state.stats["study_rejected"] += 1
        return
    w = config.condition_window
    if (plan.stopped or not plan.remaining or len(state.history) < 2*w
            or plan.step - state.last_study < 2*w):
        return
    reads = tuple(t for t in snapshot.issued_trials
                  if t.path.link is None and t.path.formula is None)
    if not 2 <= len(reads) <= config.screen:
        return
    layout = len(snapshot.context), len(snapshot.records[reads[0].trace[-1].record])
    if not _compatible(snapshot, reads, layout):
        return
    paths = tuple(t.path for t in reads)
    batch = state.history[-2*w:]
    if (batch[0].view.fact_step is None or batch[0].view.fact_step <= state.last_study
            or not _reads(batch[0].view, paths)):
        return
    context = (int(bool(snapshot.known)), int(len(set(symbol_key(t.value) for t in reads)) > 1))
    if not plan.choose(control, ("study",), context):
        return
    state.last_study = plan.step
    state.study = _propose(batch, w, plan.step, paths, layout)
    plan.finish(len(batch)*len(paths), 2*w*config.screen, paths)
