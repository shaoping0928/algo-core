"""Read-only signals available before paying for any episodic lookup."""
from collections import defaultdict
from dataclasses import dataclass
from heapq import nlargest
from math import isfinite, sqrt, tanh


@dataclass(frozen=True)
class EntryCue:
    name: str
    threshold: float

    def bit(self, values):
        value = values.get(self.name)
        return -1. if value is None else float(value > self.threshold)


def select_entry_cue(rows, split):
    """Fit one binary partition on window one, test it on window two.

    The label is whether a full trial helped after cost. Missing reads and
    unchanged forecasts count too. This grants no credit to an internal
    action. Its policy must learn both choices from scratch.
    """
    # Impossible reads have no decision to learn. Keep all other issued
    # opportunities, including failures, missing operands and abstentions.
    first, second = ([row for row in window if row[0].get("entry.history", 1.)]
                     for window in (rows[:split], rows[split:]))
    if min(len(first), len(second)) < 4:
        return None
    n = len(first)
    total = sum(y for _, y in first)
    best, score = None, 0.
    for name in sorted(first[0][0]):
        column = [(values[name], y) for values, y in first if name in values]
        if len(column) != n:
            continue
        column.sort()
        hits = 0
        for i, (value, y) in enumerate(column[:-1], 1):
            hits += y
            if min(i, n-i) < 2 or value == column[i][0]:
                continue
            # Between-group variance, omitting constants common to all splits.
            change = (hits*n - total*i)**2 / (i*(n-i))
            if change > score:
                score = change
                best = EntryCue(name, .5*value + .5*column[i][0])
    if best is None:
        return None

    def contrast(window):
        groups = [[], []]
        for values, y in window:
            if best.name not in values:
                return 0.
            groups[int(best.bit(values))].append(y)
        if min(map(len, groups)) < 2:
            return 0.
        rates = [sum(g) / len(g) for g in groups]
        gap = rates[1] - rates[0]
        se = sqrt(sum(p*(1-p)/len(g) for p, g in zip(rates, groups)))
        return gap if abs(gap) > 2*se else 0.

    return best if contrast(first) * contrast(second) > 0 else None


class PassiveLayout:
    """Compile a bounded incoming adjacency once per collection or evaluation.

    The bank may contain vector nodes, holes or latent slots. Circuit offsets
    are feature-node positions. Only observed-to-observed associations carry
    activity. Never traverse prediction, action, reward or value edges.
    """
    def __init__(self, node_ids, bank=None, edges=None, *, limit=32):
        if type(limit) is not int or limit < 1:
            raise ValueError("expected a positive association budget")
        self.ids = tuple(map(int, node_ids))
        self.limit = limit
        self.positions = {}
        if bank is not None:
            self.positions = {int(node.id): 4*i for i, node in enumerate(bank.feature_nodes)
                              if node.active and node.observed}
        self.coords = defaultdict(list)
        for i, node in enumerate(self.ids):
            if bank is None or node in self.positions:
                self.coords[node].append(i)
        self.incoming = {}
        if edges is None:
            return
        linked = defaultdict(list)
        for src, dst, edge in edges.directed_links():
            if (edge.kind == "association" and src != dst
                    and src in self.coords and dst in self.coords
                    and isfinite(edge.weight) and edge.weight > 0 and edge.sign in (-1, 1)):
                linked[dst].append((edge.weight, src, edge.sign))
        for dst, row in linked.items():
            self.incoming[dst] = tuple(nlargest(min(4, limit), row))


class PassiveFrame:
    """One frozen input per issue, shared across the competing studies."""
    def __init__(self, prefix, layout, circuit, targets, config):
        self.layout = layout
        self.current = prefix.current
        self.circuit = circuit
        self.direct = config.passive_inputs
        self.episode = None
        self.passage = None
        self.links = self.excitations = self.inhibitions = 0
        self.spread = {}
        tree = prefix.tree
        if (self.direct and tree.episodes and tree.episodes[-1].episode == prefix.episode
                and tree.passages[-1].stop == prefix.stop and not tree.episodes[-1].end):
            # Use the maintained aggregates only. No frame or archive access.
            self.episode = tree.episodes[-1].motion
            self.passage = tree.passages[-1].motion
        if config.association_spread:
            self._propagate(sorted({layout.ids[i] for i in targets}),
                            min(layout.limit, config.spread_limit))

    def _propagate(self, nodes, limit):
        # A single synchronous hop. All destinations see the same original
        # drive. Recurrent edges cannot feed back within this external step.
        drives = {}
        rows = [(node, self.layout.incoming[node]) for node in nodes
                if node in self.layout.incoming]
        for pos, (node, row) in enumerate(rows):
            budget = min(len(row), (limit-self.links+len(rows)-pos-1)//(len(rows)-pos))
            positive = negative = peak = norm = 0.
            for weight, src, sign in row[:budget]:
                self.links += 1
                if src not in drives:
                    drives[src] = tanh(max(abs(self.current[i]) for i in self.layout.coords[src]))
                signal = drives[src] * weight
                norm += weight
                if sign > 0:
                    positive += signal
                    peak = max(peak, signal)
                else:
                    negative += signal
            if not budget:
                continue
            # Explicit inhibition subtracts drive. Concurrent excitatory
            # neighbours beyond the strongest add divisive inhibition.
            norm = max(1., norm)
            competition = (positive-peak)/norm
            level = (positive-negative)/norm/(1.+competition)
            self.spread[node] = (positive/norm, negative/norm, competition, level)
            self.excitations += int(positive > 0.)
            self.inhibitions += int(negative > 0. or competition > 0.)

    def inputs(self, coord, reads):
        values = {}
        if self.direct:
            values["entry.history"] = float(self.episode is not None)
        for slot, i in enumerate((coord, *(read.coord for read in reads))):
            name = f"entry.{slot}."
            node = self.layout.ids[i]
            if self.direct:
                values[name+"activity"] = tanh(abs(self.current[i]))
                if self.episode is not None:
                    values[name+"episode"] = tanh(self.episode[i])
                    values[name+"passage"] = tanh(self.passage[i])
                offset = self.layout.positions.get(node)
                if self.circuit is not None and offset is not None:
                    for j, key in enumerate(("cap", "slow", "fast", "output")):
                        values[name+key] = tanh(abs(float(self.circuit[offset+j])))
            if node in self.spread:
                for key, value in zip(("excite", "inhibit", "competition", "net"), self.spread[node]):
                    values[name+key] = value
        return values

    @staticmethod
    def names(slots):
        fields = ("activity", "episode", "passage", "cap", "slow", "fast", "output",
                  "excite", "inhibit", "competition", "net")
        return ("entry.history",) + tuple(f"entry.{i}.{k}" for i in range(slots+1)
                                          for k in fields)
