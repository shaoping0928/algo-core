"""Conditional categorical readouts over the existing residual rule library.

Fit on past facts, allocate trials on a separate discovery stream, then
validate on future observations. Inputs are opaque hashable node values.
A focused memory can supply additional records of (inputs, outcome) pairs.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite, log

import numpy as np

from .residual_search import ResidualRuleSearch
from .transition_adapters import RuleTransition
from .transition_kernel import TransitionState


def _expression(indices):
    term = f"x{indices[0]}"
    for i in indices[1:]:
        term = ("pair", term, f"x{i}")
    return term if isinstance(term, tuple) else ("copy", term)


def _key(values, indices):
    key = values[indices[0]]
    for i in indices[1:]:
        key = (key, values[i])
    return key


def _memory(tree):
    if tree is None:
        return ()
    return tuple(item for row in tree.records() for item in row)


def _counts(pairs, indices):
    table = defaultdict(Counter)
    for inputs, outcome in pairs:
        table[_key(inputs, indices)][outcome] += 1
    return dict(table)


def _local(facts, indices, key):
    return Counter(y for x, y in facts if _key(x, indices) == key)


@dataclass
class _Trial:
    indices: tuple
    scope: str
    strength: float
    table: dict
    transition: RuleTransition

    @property
    def name(self):
        return self.scope + ":" + self.transition.rule.metadata["expression"]


class ConditionalRuleSearch:
    """Allocate a bounded set of joint conditions without requiring useful singletons.

    The supplied dense prior must have positive mass on every possible
    outcome. No matching evidence means exactly the supplied distribution.
    """

    def __init__(self, *, depth=3, width=16, trials=4, window=1024,
                 strengths=(1., 4., 16., 64.), use_memory=True):
        if type(depth) is not int or not 1 <= depth <= 8:
            raise ValueError("depth must be between 1 and 8")
        self.depth = depth
        self.strengths = tuple(float(s) for s in strengths)
        if not self.strengths or not all(isfinite(s) and s > 0 for s in self.strengths):
            raise ValueError("positive finite prior strengths required")
        self.search = ResidualRuleSearch(width=width, trials=trials, window=window,
                                         capacity=trials)
        self.use_memory = use_memory
        self.candidates = []
        self.events = []
        self.pending = None
        self.dim = self.size = None
        self.steps = 0
        self._validation = []

    def _prior(self, prior):
        probs = np.asarray(prior, dtype=float)
        if (probs.ndim != 1 or not len(probs) or np.any(probs <= 0)
                or abs(float(probs.sum()) - 1.) > 1e-6 or not np.isfinite(probs).all()
                or self.size is not None and self.size != len(probs)):
            raise ValueError("expected a positive normalized prior of fixed size")
        return probs

    def _label(self, y):
        if isinstance(y, bool) or not isinstance(y, (int, np.integer)) or not 0 <= y < self.size:
            raise ValueError("outcome outside the prior")
        return int(y)

    def _facts(self, memory):
        facts = _memory(memory) if self.use_memory else ()
        for inputs, y in facts:
            if len(inputs) != self.dim:
                raise ValueError("memory input width changed")
            self._label(y)
        return facts

    def propose(self, past, discovery):
        """Use disjoint streams of (x,y) and (x,prior,y,tree) in time order."""
        if self.dim is not None:
            raise RuntimeError("proposals already frozen")
        train = [(tuple(x), y) for x, y in past]
        if not train or not train[0][0]:
            raise ValueError("empty input history")
        self.dim = len(train[0][0])
        if self.search.binding and len(self.search.binding[1]) != self.dim:
            raise ValueError("graph binding does not match inputs")
        rows = []
        for x, prior, y, tree in discovery:
            p = self._prior(prior)
            self.size = len(p)
            y = self._label(y)
            rows.append((tuple(x), float(p[y]), y, self._facts(tree)))
        if not rows or any(len(r[0]) != self.dim for r in train + rows):
            raise ValueError("empty discovery or inconsistent input width")
        for _, y in train:
            self._label(y)

        # Backward evidence: how frequently did each matching partition
        # contain the observed successor? Rank by paired log probability.
        prior = np.array([p for _, p, _, _ in rows])
        pool = {}
        scopes = ["archive"]
        if any(row[3] for row in rows):
            scopes.append("focus")
        hints = self.search._related()
        indices = sorted(range(self.dim), key=lambda i: -hints.get(f"x{i}", 0))
        indices = indices[:self.search.width]
        frontier = [(i,) for i in indices]
        for depth in range(1, min(self.depth, len(indices)) + 1):
            merit = {}
            for mask in frontier:
                table = _counts(train, mask)
                for scope in scopes:
                    evidence = []
                    for x, _, y, facts in rows:
                        key = _key(x, mask)
                        counts = table.get(key) if scope == "archive" else _local(facts, mask, key)
                        evidence.append((counts[y], counts.total()) if counts else (0, 0))
                    hits, support = np.array(evidence, dtype=float).T
                    if not np.any(support):
                        continue
                    pool[mask, scope] = hits, support
                    score = max(np.log((hits / prior + a) / (support + a)).mean()
                                for a in self.strengths)
                    merit[mask] = max(score, merit.get(mask, -np.inf))
            # Expand a beam even when no parent has positive standalone gain.
            if depth < self.depth:
                beam = sorted(frontier, key=lambda m: -merit.get(m, -np.inf))[:self.search.width]
                frontier = sorted({tuple(sorted((*m, i))) for m in beam
                                   for i in indices if i not in m})

        # A mask has one set of expansions, but its archive and focus
        # readouts have different evidence and must earn credit separately.
        used = set()
        for _ in range(self.search.trials):
            best = None
            for (mask, scope), (hits, support) in pool.items():
                if (mask, scope) in used:
                    continue
                for a in self.strengths:
                    adjusted = (hits + a * prior) / (support + a)
                    gain = float(np.log(adjusted / prior).mean())
                    if gain > 1e-12 and (best is None or gain > best[0]):
                        best = gain, mask, scope, a, adjusted
            if best is None:
                break
            gain, mask, scope, a, prior = best
            used.add((mask, scope))
            expression = _expression(mask)
            # Scope must be in the signature *before* macro deduplication.
            rule = self.search._compile(expression, output_kind=f"{scope}_key")
            rule.metadata.update(strength=a, scope=scope)
            self.search.expressions[rule.rule_id] = expression
            trial = _Trial(mask, scope, a, _counts(train, mask) if scope == "archive" else {},
                           RuleTransition(self.search.library, rule))
            self.candidates.append(trial)
            self.events.append(dict(expression=trial.name, strength=a, discovery_gain=gain,
                                    coverage=float(np.mean(pool[mask, scope][1] > 0))))

    def predict(self, inputs, prior, *, memory=None, learn=False, trace=None,
                exclude_focus=False):
        if learn and exclude_focus:
            raise ValueError("ablation is allowed only for frozen calls")
        if learn and (self.pending is not None or self.steps >= 2*self.search.window):
            raise RuntimeError("validation pending or already complete")
        inputs = tuple(inputs)
        if len(inputs) != self.dim:
            raise ValueError("input width changed")
        probs = self._prior(prior).copy()
        state = TransitionState(values={f"x{i}": x for i, x in enumerate(inputs)})
        facts = None
        observations = []
        for trial in self.candidates:
            if exclude_focus and trial.scope == "focus":
                continue
            if not learn and trial.transition.rule.status != "active":
                continue
            if learn:
                result = self.search.session.run(trial.transition, state, advance=False)
                episode = self.search.session.last_episode_id
            else:
                result = trial.transition.apply(state)
            if not result.success:
                raise RuntimeError(result.reason)
            key = result.metadata["value"]
            if trial.scope == "archive":
                counts = trial.table.get(key, {})
            else:
                if facts is None:
                    facts = self._facts(memory)
                counts = _local(facts, trial.indices, key)
            n = sum(counts.values())
            if learn:
                observations.append((episode, counts, n))
                continue
            if n:
                probs *= trial.strength
                for symbol, count in counts.items():
                    probs[symbol] += count
                probs /= n + trial.strength
            if trace is not None:
                trace.append(dict(expression=trial.name, support=n, outcomes=len(counts),
                                  top=int(probs.argmax())))
        if learn:
            self.pending = probs.copy(), observations
        return probs

    def settle(self, actual):
        if self.pending is None:
            raise RuntimeError("a factual forecast is required")
        actual = self._label(actual)
        prior, observations = self.pending
        self.pending = None
        p = float(prior[actual])
        row = []
        for trial, (episode, counts, n) in zip(self.candidates, observations):
            hits = counts.get(actual, 0)
            gain = log((hits / p + trial.strength) / (n + trial.strength)) if n else 0.
            self.search.session.kernel.observe_feedback(episode, gain,
                                                        metadata={"support": n, "hits": hits})
            row.append((hits, n))
        self._validation.append((p, row))
        self.steps += 1
        if self.steps == 2*self.search.window:
            self._confirm()

    def _confirm(self):
        # Replay only recorded probabilities and counts. Compare each
        # challenger against the already confirmed prefix of the stack.
        prior = np.array([p for p, _ in self._validation])
        for j, trial in enumerate(self.candidates):
            hits, n = np.array([row[j] for _, row in self._validation]).T
            adjusted = (hits + trial.strength * prior) / (n + trial.strength)
            adjusted[n == 0] = prior[n == 0]
            gains = np.log(adjusted / prior)
            blocks = [float(block.mean()) for block in np.split(gains, 2)]
            mean = float(gains.mean())
            err = float(gains.std() / len(gains)**.5)
            rule = trial.transition.rule
            ev = self.search.library.evidence_for(rule.rule_id)
            for value in gains:
                ev.observe(float(value))
            if (min(blocks) > 0 and mean > 2 * err
                    and ev.hits >= self.search.library.min_confirmations):
                rule.status = "active"
                prior = adjusted
            else:
                self.search.library.retire(rule.rule_id)
                trial.table.clear()
            self.events[j].update(status=rule.status, blocks=blocks,
                                  paired_gain=mean, standard_error=err)
        self._validation.clear()

    def active(self):
        return [t.name for t in self.candidates if t.transition.rule.status == "active"]
