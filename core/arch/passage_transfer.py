"""Shadow forecasts from observed arrivals. No value or policy inputs."""
from collections import Counter, defaultdict, deque

import numpy as np


def _estimate(samples, ids, source):
    labels = Counter(samples[i][1] for i in ids)
    return dict(duration=float(np.median([samples[i][2] for i in ids])),
                exits={label: count / len(ids) for label, count in labels.items()},
                support=len(ids), other=sum(samples[i][0] != source for i in ids))


def losses(estimate, target, duration):
    """Absolute error in frames and multiclass Brier loss, including unseen exits."""
    probs = estimate["exits"]
    return (abs(estimate["duration"] - duration),
            1. - 2. * probs.get(target, 0.) + sum(p * p for p in probs.values()))


def _nearest(rows, distances, source, eligible):
    # Include all ties. A constant coordinate must not select arbitrary
    # episodes based on their insertion order.
    if len(eligible) > 5:
        d = distances[eligible]
        eligible = eligible[d <= np.partition(d, 4)[4]]
    return _estimate(rows, eligible, source)


class PassageTransfer:
    """Compare incoming routes at the same boundary, before seeing its successor.

    Use each completed successor once in the current fit window. Pooling
    and individual coordinate matches compete on subsequently observed
    passages. Separate ledgers for exit probabilities and remaining time.
    """

    def __init__(self, *, online=True):
        self.online = online
        self.schema = None
        self.pools = {}
        self.errors = {}
        self.pending = None
        self.route_control = None
        self._arrival = None

    def fit(self, schema, segments, width, incomplete=()):
        if self._arrival is not None:
            raise ValueError("close or censor the open passage before refitting")
        if schema != self.schema or width != getattr(self, "width", None):
            self.errors.clear()
        self.schema = schema
        self.width = width
        pools = defaultdict(list)
        for a, b in zip(segments, segments[1:]):
            if (a.trajectory_index != b.trajectory_index or a.trajectory_index in incomplete
                    or a.stop != b.start or a.key_signal != b.source):
                continue
            features = tuple(a.arrival[:width]) + tuple(a.crossing_delta[:width])
            if len(features) == 2 * width:
                pools[a.key_signal].append((a.source, b.key_signal, b.stop - b.start, features))
        # Replace the snapshot. Online settlements are already represented
        # by their original frames in this window, never concatenate them.
        self.pools = {}
        for label, rows in pools.items():
            self.pools[label] = deque(rows, maxlen=256)

    def predict(self, source, boundary, before, after):
        if self._arrival is not None:
            raise ValueError("previous prediction still open")
        query = np.concatenate([after, np.subtract(after, before)])
        if query.shape != (2 * self.width,):
            raise ValueError("arrival width changed")
        self._arrival = source, boundary, tuple(query)
        if boundary not in self.pools:
            return None
        rows = list(self.pools[boundary])
        x = np.asarray([r[3] for r in rows])
        scale = x.std(axis=0)
        same = [i for i, r in enumerate(rows) if r[0] == source]
        methods = {"pool": _estimate(rows, range(len(rows)), source)}
        if same:
            methods["route"] = _estimate(rows, same, source)
        base = "route" if same else "pool"
        varying = np.flatnonzero(scale > 1e-8)
        if len(rows) > 5 and len(varying):
            distances = np.abs(x[:, varying] - query[varying]) / scale[varying]

            ids = np.arange(len(rows))
            joint = distances.mean(axis=1)
            methods["joint"] = _nearest(rows, joint, source, ids)
            # Paired diagnostic only. Use identical scaling and distance,
            # but remove other incoming routes before choosing neighbors.
            if same:
                self.route_control = _nearest(rows, joint, source, np.asarray(same))
            for i, col in enumerate(varying):
                name = "arrival" if col < self.width else "change"
                methods[f"{name}_{col % self.width}"] = _nearest(rows, distances[:, i], source, ids)

        history = self.errors.setdefault(boundary, deque(maxlen=32))
        selected = [base, base]
        for metric in range(2):
            best = 0.
            for name in methods:
                if name == base:
                    continue
                paired = [e[base][metric] - e[name][metric] for e in history
                          if base in e and name in e]
                if len(paired) < 8:
                    continue
                margin = np.mean(paired) - np.std(paired, ddof=1) / np.sqrt(len(paired))
                if margin > best:
                    selected[metric], best = name, margin
        self.pending = dict(source=source, boundary=boundary, methods=methods,
                            base=base, selected=selected)
        return self.pending

    def settle(self, target, duration):
        if self._arrival is None:
            return
        if duration < 1:
            raise ValueError("expected a completed successor")
        source, boundary, query = self._arrival
        if self.pending is not None:
            errors = {k: losses(v, target, duration) for k, v in self.pending["methods"].items()}
            self.errors[boundary].append(errors)
        if self.online:
            self.pools.setdefault(boundary, deque(maxlen=256)).append((source, target, duration, query))
        self.censor()

    def censor(self):
        self.pending = None
        self.route_control = None
        self._arrival = None
