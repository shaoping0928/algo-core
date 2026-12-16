"""Bounded selection of retrieval keys from real, delayed prediction errors."""
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .concepts import ConceptGraph


@dataclass(frozen=True)
class RuleFeatureConfig:
    horizons: tuple[int, ...] = (4, 8, 12)
    candidates: int = 128
    children: int = 16
    scopes: int = 64

    def __post_init__(self):
        if not isinstance(self.horizons, tuple):
            raise ValueError("expected a tuple of feature horizons")
        if any(type(n) is not int or n < 1 for n in
               (*self.horizons, self.candidates, self.scopes)):
            raise ValueError("positive feature budgets required")
        if type(self.children) is not int or self.children < 0:
            raise ValueError("invalid recursive budget")


class _Keys:
    """A scalar expression or a pair of independently standardized operands."""
    def __init__(self, names, config):
        self.graph = ConceptGraph()
        self.inputs = [self.graph.add("input", value=i) for i in range(len(names))]
        self.labels = dict(zip(self.inputs, names))
        self.keys = [(k,) for k in self.inputs]
        if len(names) > config.candidates:
            raise ValueError("feature budget smaller than input width")
        self.names = list(names)
        self.promoted = set()
        # Interleave operators so a bounded search includes multiple families.
        for i, j in combinations(range(len(names)), 2):
            self.expand(self.inputs[i], self.inputs[j], config.candidates)
            if len(self.keys) >= config.candidates:
                break
        self.limit = len(self.keys) + config.children
        self.signature = tuple(self.keys)

    def expand(self, a, b, limit, operators=("sub", "mul", "add", "joint")):
        for op in operators:
            if len(self.keys) >= limit:
                break
            name = f"{op}({self.labels[a]},{self.labels[b]})"
            if op == "joint":
                key = (a, b)
            else:
                root = self.graph.add(op, a, b)
                self.labels[root] = name
                key = (root,)
            if key not in self.keys:
                self.keys.append(key)
                self.names.append(name)

    def promote(self, index):
        key = self.keys[index]
        if len(key) != 1 or key[0] in self.inputs or key in self.promoted:
            return
        self.promoted.add(key)
        self.graph.roots.append(key[0])
        # Give every operand a chance before spending the next operation
        # on the first coordinate again.
        for op in ("sub", "mul", "add", "joint"):
            for operand in self.inputs:
                if len(self.keys) >= self.limit:
                    break
                self.expand(key[0], operand, self.limit, (op,))
        self.signature = tuple(self.keys)

    def distance(self, rows):
        """Last row is the query. It never determines the scales."""
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            values = self.graph.evaluate(rows)
            x = np.column_stack(list(values.values()))
            past = x[:-1]
            scale = past.std(axis=0)
            varying = np.ptp(past, axis=0) > 0
            z = np.where(varying, np.abs(past - x[-1]) / scale,
                         np.where(past == x[-1], 0., np.inf))
            z[:, ~np.isfinite(x).all(axis=0)] = np.inf
            indices = {k: i for i, k in enumerate(values)}
            columns = []
            for key in self.keys:
                a = indices[key[0]]
                if len(key) == 1:
                    columns.append(z[:, a])
                else:
                    b = indices[key[1]]
                    width = max(1, int(varying[a]) + int(varying[b]))
                    columns.append(np.hypot(z[:, a], z[:, b]) / np.sqrt(width))
            return np.column_stack(columns)


class _Competition:
    """Freeze the two winners until the next episode, including during exploration."""
    def __init__(self, names, config):
        self.keys = _Keys(names, config)
        size = self.keys.limit
        self.score = np.zeros(size)
        self.support = np.zeros(size, dtype=int)
        self.wins = np.zeros(size, dtype=int)
        self.single = self.chosen = None
        self.confirmed = False
        self.reset()

    def reset(self):
        self.count = 0
        self.gain = np.zeros_like(self.score)
        self.used = np.zeros_like(self.support, dtype=bool)

    def close(self, minimum):
        if not self.count:
            return
        m = len(self.keys.inputs)
        if self.chosen is not None:
            i = self.chosen
            reference = self.gain[self.single] if self.single is not None else 0.
            delta = self.gain[i] - (max(0., reference) if i >= m else 0.)
            self.wins[i] += int(delta > 1e-12) - int(delta < -1e-12)
        # All issued positions count, including abstentions. Equal scores
        # prefer a single feature over a composite.
        self.score += self.gain / self.count
        self.support += self.used

        def best(end):
            ids = np.flatnonzero(self.support[:end])
            return int(ids[np.argmax(self.score[ids])]) if len(ids) else None

        self.single = best(m)
        self.chosen = best(len(self.keys.keys))
        self.confirmed = bool(self.chosen is not None and self.wins[self.chosen] >= minimum
                              and self.score[self.chosen] > 0)
        if self.confirmed:
            self.keys.promote(self.chosen)
        self.reset()


@dataclass
class _Trial:
    key: tuple
    anchor: tuple
    classes: tuple
    probabilities: np.ndarray
    sources: tuple
    covered: np.ndarray


class RuleFeatures:
    """Compare keys on the same prefix. Only completed episodes select keys."""
    def __init__(self, config, neighbors, radius, minimum):
        self.config, self.neighbors = config, neighbors
        self.radius, self.minimum = radius, minimum
        self.banks = OrderedDict()
        self.scores = defaultdict(Counter)
        self.selections = Counter()
        self.promotions = Counter()
        self.examples = {}

    def issue(self, key, anchor, names, rows, eligible, labels, addresses, base, full,
              margin=None, *, distance_cache=None):
        """rows includes all visible keys followed by the query. Labels and
        addresses correspond only to eligible, fully observed past transitions.
        A cache can only be shared between horizons for this exact prefix.
        """
        if key not in self.banks:
            self.banks[key] = _Competition(names, self.config)
        bank = self.banks[key]
        if list(names) != bank.keys.names[:len(bank.keys.inputs)]:
            raise ValueError("changed feature identity within one retrieval scope")
        if not len(eligible) == len(labels) == len(addresses):
            raise ValueError("each eligible record needs one label and address")
        self.banks.move_to_end(key)
        size = len(bank.keys.keys)
        classes = tuple(dict.fromkeys([*base, *labels]))
        # The last four rows hold recency, full vector, margin and base.
        p = np.empty((size + 4, len(classes)))
        p[:] = [base.get(c, 0.) for c in classes]
        sources = [()] * len(p)
        if full is not None:
            p[-3] = [full.get(c, 0.) for c in classes]
        if margin is not None:
            p[-2] = [margin.get(c, 0.) for c in classes]
        if len(eligible):
            p[-4] = [float(c == labels[-1]) for c in classes]
            if min(eligible) < 0 or max(eligible) >= len(rows)-1:
                raise ValueError("only past observations can serve as sources")
            sig = bank.keys.signature
            if distance_cache is None:
                dist = bank.keys.distance(rows)[eligible]
            else:
                if sig not in distance_cache:
                    distance_cache[sig] = bank.keys.distance(rows)
                dist = distance_cache[sig][eligible]
            k = min(self.neighbors, len(eligible))
            ranked = np.argsort(dist, axis=0, kind="stable")
            best = ranked[:k]
            d = np.take_along_axis(dist, best, axis=0)
            good = d <= self.radius
            if len(eligible) > k:
                tied = d[-1] == dist[ranked[k], np.arange(size)]
                good[:, tied & good[-1]] = False
            weight = good.sum(axis=0)
            valid = weight > 0
            valid_ids = np.flatnonzero(valid)
            for col, c in enumerate(classes):
                match = np.asarray([v == c for v in labels])[best]
                p[valid_ids, col] = (match & good).sum(axis=0)[valid] / weight[valid]
            for idx in {bank.single, bank.chosen} - {None}:
                sources[idx] = tuple(addresses[j] for j in best[:, idx][good[:, idx]])
        else:
            valid = np.zeros(size, dtype=bool)
        return _Trial(key, anchor, classes, p, tuple(sources), valid)

    def settle(self, trial, actual):
        bank = self.banks[trial.key]
        mode, h, _ = trial.key
        p = trial.probabilities
        loss = 1. + (p*p).sum(axis=1)
        if actual in trial.classes:
            loss -= 2 * p[:, trial.classes.index(actual)]
        if mode != "stage":
            loss *= .5  # Bernoulli Brier score.
        gains = loss[-1] - loss
        n = len(trial.covered)
        bank.count += 1
        bank.gain[:n] += gains[:n]
        bank.used[:n] |= trial.covered
        row = self.scores[mode, h]
        row["n"] += 1
        row["base_loss"] += float(loss[-1])
        single = bank.single if bank.single is not None else -1
        choice = bank.chosen if bank.chosen is not None else -1
        for name, idx in (("recent", -4), ("full", -3), ("margin", -2),
                          ("single", single), ("chosen", choice),
                          ("confirmed", choice if bank.confirmed else -1)):
            row[name] += float(gains[idx])
        if choice < 0:
            return
        expr = bank.keys.names[choice]
        row["selected"] += 1
        used_single = single >= 0 and trial.covered[single]
        delta = loss[single] - loss[choice]
        if trial.covered[choice]:
            group = "both" if used_single else "choice_only"
        else:
            group = "single_only" if used_single else "neither"
        row[group] += 1
        row[group + "_gain"] += float(delta)
        if not trial.covered[choice]:
            return
        self.selections[mode, h, expr] += 1
        row["read"] += 1
        row["confirmed_reads"] += int(bank.confirmed)
        row["composite"] += int(choice >= len(bank.keys.inputs))
        row["different_single"] += int(not np.array_equal(p[choice], p[single]))
        row["different_full"] += int(not np.array_equal(p[choice], p[-3]))
        row["beat_single"] += int(delta > 1e-12)
        row["lost_single"] += int(delta < -1e-12)
        if abs(delta) > 1e-12 or bank.confirmed:
            group = (mode, h, "confirmed" if bank.confirmed else ("better" if delta > 0 else "worse"))
            self.examples.setdefault(group, deque(maxlen=4)).append(dict(
                anchor=trial.anchor, expression=expr, sources=trial.sources[choice],
                single=bank.keys.names[single] if single >= 0 else None,
                classes=trial.classes, selected=p[choice].tolist(), base=p[-1].tolist(),
                full=p[-3].tolist(), single_pred=p[single].tolist(), truth=actual,
                confirmed=bank.confirmed))

    def close(self, commit=True):
        for key, bank in self.banks.items():
            if commit:
                old = len(bank.keys.promoted)
                bank.close(self.minimum)
                if len(bank.keys.promoted) > old:
                    self.promotions[key[:2] + (bank.keys.names[bank.chosen],)] += 1
            else:
                bank.reset()
        while len(self.banks) > self.config.scopes:
            self.banks.popitem(last=False)
