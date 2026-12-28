"""A bounded, addressable hierarchy over the *same* settled history.

A block points to two adjacent child blocks. Leaves refer to frame steps, never
a second copy of raw observations. Summaries remain readable when details leave
the window. A missing pointer is not an all-zero observation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING
from .rule_experience import PathStats

if TYPE_CHECKING:
    from .graph import HistoryFrame


@dataclass(frozen=True)
class Block:
    first: int
    last: int
    count: int
    mean: dict[str, float]
    left: int | None = None
    right: int | None = None
    rules: tuple[PathStats, ...] = ()


class ExperienceTree:
    """Independent clocks for each port. Interleaved targets do not dilute a mean."""

    def __init__(self, capacity: int):
        self.capacity = max(1, capacity)
        self.levels: dict[str, list[dict[int, Block]]] = {}
        self.counts: dict[str, int] = {}

    def append(self, frame: HistoryFrame) -> None:
        for port, target in frame.targets.items():
            values = {"target": target, "error": frame.residuals.get(port, 0.)}
            values["abs_error"] = abs(values["error"])
            for name, value in frame.signals.items():
                values["signal." + name] = value
            rules = tuple(PathStats.of(fact) for fact in frame.rules if fact.run.port == port)
            node = Block(frame.step, frame.step, 1, values, rules=rules)
            levels = self.levels.setdefault(port, [])
            self.counts[port] = self.counts.get(port, 0) + 1
            index = self.counts[port]
            depth = 0
            while True:
                if len(levels) == depth:
                    levels.append({})
                row = levels[depth]
                previous = row[next(reversed(row))] if row else None
                row[node.last] = node
                if len(row) > max(2, self.capacity >> depth):
                    del row[next(iter(row))]
                if index & 1 or previous is None:
                    break
                # Equal-sized child blocks. A missing signal on either side is
                # unavailable at this scale, rather than a negative observation.
                summary = {k: previous.mean[k] * .5 + v * .5
                           for k, v in node.mean.items() if k in previous.mean}
                # A permanent all-time map of every retired version would grow
                # without bound. Keep sparse identities only up to the raw horizon.
                rules = (PathStats.combine((*previous.rules, *node.rules))
                         if node.count * 2 <= self.capacity and (previous.rules or node.rules) else ())
                node = Block(previous.first, node.last, node.count * 2, summary,
                             previous.last, node.last, rules)
                index >>= 1
                depth += 1

    def latest(self, port: str) -> tuple[Block, ...]:
        return tuple(row[next(reversed(row))] for row in self.levels.get(port, ()) if row)

    def rule_window(self, port: str, count: int | None = None) -> tuple[PathStats, ...]:
        """Exact disjoint cover of recent port facts. Adjacent steps need not be consecutive."""
        levels = self.levels.get(port)
        if not levels:
            return ()
        end = min(len(levels[0]), self.capacity, self.capacity if count is None else max(0, count))
        if not end:
            return ()
        keys = tuple(levels[0])[-end:]
        pieces = []
        while end:
            last = keys[end - 1]
            block = next(row[last] for row in reversed(levels[:end.bit_length()]) if last in row)
            pieces.extend(block.rules)
            end -= block.count
        return PathStats.combine(pieces)

    def children(self, port: str, node: Block) -> tuple[Block | None, Block | None]:
        depth = node.count.bit_length() - 1
        levels = self.levels.get(port, ())
        if depth < 1 or depth >= len(levels) or levels[depth].get(node.last) != node:
            return None, None
        row = levels[depth - 1]
        return row.get(node.left), row.get(node.right)

    def export(self) -> dict:
        def encode(block):
            fields = asdict(block)
            if not block.rules:
                fields.pop("rules")
            return fields

        return {"counts": dict(self.counts), "levels": {
            port: [[encode(block) for block in row.values()] for row in levels]
            for port, levels in self.levels.items()
        }}

    def restore(self, data: dict) -> None:
        self.counts = dict(data["counts"])
        def decode(b):
            return Block(**{**b, "rules": tuple(PathStats.decode(x) for x in b.get("rules", ()))})
        self.levels = {port: [{b["last"]: decode(b) for b in row} for row in levels]
                       for port, levels in data["levels"].items()}
