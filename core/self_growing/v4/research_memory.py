"""Predict consequences of real graph edits, never hypothetical alternatives.

The supervision is predictive usefulness over the first validation window.
No edit score, action selection, pruning or learning cost reads this observer.
"""
from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import asdict

from .origin_credit import _version
from .research_forecast import ForecastScore, ResearchForecast


def _gain(reference, loss):
    return (reference - loss) / (reference + loss) if reference + loss else 0.


def _local_evidence(tree, port):
    # Use one disjoint window for the exact path that contributed last.
    # Unknown paths and memory overrides do not identify a current rule.
    latest = tree.latest(port)
    path = next((r for r in latest[0].rules
                 if r.path is not None and not r.historical_only and (r.direct or r.assisted)), None) if latest else None
    if path is None:
        return (0.,) * 5
    seen = [r for r in tree.rule_window(port)
            if r.node == path.node and r.version == path.version and not r.shadow]
    match = next(r for r in seen if r.path == path.path)
    return (1., match.n / tree.capacity, match.n / sum(r.n for r in seen),
            _gain(match.baseline_sum, match.loss_sum), _gain(match.formal_sum, match.loss_sum))


class ResearchMemory:
    def __init__(self, capacity, trials):
        self.trials = max(1, trials)
        self.forecast = ResearchForecast(max(1, capacity))
        self.pending = {}
        self.censored = 0
        self.recent = deque(maxlen=self.forecast.capacity)
        self.scores = {key: ForecastScore() for key in ("observed", "empty")}

    def prepare(self, graph, port, actions, step, context=None):
        """Freeze before the scheduler draws or fits an expression."""
        kinds = [a for a in actions if a not in ("idle", "cultivate_memory")]
        if not kinds:
            return {}
        if context is None:
            from .learning_core import compute_edit_context
            context = compute_edit_context(graph, port)
        features = (*context, *_local_evidence(graph.experience, port))
        return {k: self.forecast.issue(port, k, features, step) for k in kinds}

    def bind(self, ticket, node, cost):
        """Only the operation actually attempted has an observable outcome."""
        row = dict(**ticket, cost=float(cost), n=0, formal=0., loss=0., node=None, version=None)
        if node is None:
            self._finish(row, "empty", ticket["step"])
            return
        row.update(node=node.node_id, version=_version(node), deps=list(node.deps))
        if node.node_id in self.pending:
            self.censored += 1
        self.pending[node.node_id] = row

    def _finish(self, row, outcome, step):
        actual = _gain(row["formal"], row["loss"])
        self.forecast.settle(row, actual)
        self.scores[outcome].add(row, actual)
        self.recent.append(dict(**row, outcome=outcome, actual=actual, settled=step))

    def observe(self, graph, facts, step):
        if not self.pending:
            return
        for fact in facts:
            run = fact.run
            row = self.pending.get(run.node)
            if (row is None or not run.shadow or fact.historical_only or row["version"] != list(run.version)
                    or run.step < row["step"]):
                continue
            row["n"] += 1
            row["formal"] += fact.formal_loss
            row["loss"] += fact.loss
            if row["n"] >= self.trials:
                self._finish(self.pending.pop(run.node), "observed", step)
        # A dropped or reissued version with insufficient observations is
        # censored. It cannot become a synthetic zero or inherit new evidence.
        for nid, row in list(self.pending.items()):
            node = graph.nodes.get(nid)
            if node is None or node.status != "shadow" or _version(node) != row["version"]:
                del self.pending[nid]
                self.censored += 1

    def summary(self):
        return dict(forecast=self.forecast.summary(), censored=self.censored, pending=len(self.pending),
                    outcomes={k: score.report() for k, score in self.scores.items()},
                    **{k: score.n for k, score in self.scores.items()})

    def export(self):
        return dict(forecast=self.forecast.export(), censored=self.censored,
                    pending=deepcopy(self.pending), recent=deepcopy(list(self.recent)),
                    scores={k: asdict(score) for k, score in self.scores.items()})

    def restore(self, data):
        self.forecast.restore(data["forecast"])
        self.pending = deepcopy(data["pending"])
        self.recent = deque(deepcopy(data["recent"]), maxlen=self.forecast.capacity)
        self.censored = data["censored"]
        self.scores = {k: ForecastScore(**score) for k, score in data["scores"].items()}
