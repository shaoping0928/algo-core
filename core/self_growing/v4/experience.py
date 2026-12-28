"""A bounded, addressable hierarchy over the *same* settled history.

A block points to two adjacent child blocks. Leaves refer to frame steps, never
a second copy of raw observations. Summaries remain readable when details leave
the window. A missing pointer is not an all-zero observation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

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
            node = Block(frame.step, frame.step, 1, values)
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
                node = Block(previous.first, node.last, node.count * 2, summary,
                             previous.last, node.last)
                index >>= 1
                depth += 1

    def latest(self, port: str) -> tuple[Block, ...]:
        return tuple(row[next(reversed(row))] for row in self.levels.get(port, ()) if row)

    def children(self, port: str, node: Block) -> tuple[Block | None, Block | None]:
        depth = node.count.bit_length() - 1
        levels = self.levels.get(port, ())
        if depth < 1 or depth >= len(levels) or levels[depth].get(node.last) != node:
            return None, None
        row = levels[depth - 1]
        return row.get(node.left), row.get(node.right)

    def export(self) -> dict:
        return {"counts": dict(self.counts), "levels": {
            port: [[asdict(block) for block in row.values()] for row in levels]
            for port, levels in self.levels.items()
        }}

    def restore(self, data: dict) -> None:
        self.counts = dict(data["counts"])
        self.levels = {port: [{b["last"]: Block(**b) for b in row} for row in levels]
                       for port, levels in data["levels"].items()}
