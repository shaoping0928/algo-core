"""Factual-prefix lookup for a single plan, including discarded continuations."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True, slots=True)
class BeamPrediction:
    state: tuple[float, ...]
    value: float  # raw arrival value, before discount, survival and risk
    status: str
    rank: float | None  # primary pruning score, not position in the beam
    ties: int


@dataclass(frozen=True, slots=True)
class BeamTrace:
    gamma: float
    selected: tuple[int, ...]
    forecasts: dict[tuple[int, ...], BeamPrediction]
    max_depth: int = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "max_depth", max(map(len, self.forecasts), default=0))


@dataclass(slots=True)
class _Layer:
    frames: list[tuple[np.ndarray, np.ndarray]]
    survivors: np.ndarray
    rank: np.ndarray | None
    end: np.ndarray | None


class BeamTraceBuilder:
    """Keep numeric snapshots until the winning first action is known.

    Each layer expands the previous survivors in action order. Its keep array
    maps a survivor position back to that layer's pre-pruning candidate index.
    No predictor or planning callback is called while reconstructing the path.
    """

    def __init__(self, actions, observed_mask, gamma):
        self.actions = actions
        self.mask = observed_mask
        self.gamma = gamma
        self.frames = []
        self.layers = []

    def frame(self, states, values):
        observed = states[:, self.mask] if self.mask.size else states.copy()
        self.frames.append((observed, values.copy()))

    def layer(self, rank, keep, end):
        # A stride has just one opportunity to prune, on its final frame.
        survivors = np.arange(len(rank))[keep] if isinstance(keep, slice) else keep
        scores = rank.copy() if len(survivors) < len(rank) else None
        self.layers.append(_Layer(self.frames, survivors, scores, end))
        self.frames = []

    def finish(self, best, first_action):
        forecasts = {}
        parents = {0: ()}
        depth = 0
        width = len(self.actions)
        for layer in self.layers:
            stride = len(layer.frames)
            # Only the selected root action could match the factual history.
            candidates = ([self.actions.index(first_action)] if not depth else
                          [i * width + j for i in parents for j in range(width)])
            kept = {int(i): j for j, i in enumerate(layer.survivors)}
            if layer.rank is not None:
                # Already-absorbed rows only pad the rectangular beam.
                ranked = [i for i in candidates if layer.end is None or not layer.end[i]
                          or layer.end[i] >= depth + stride]
                counts = Counter(layer.rank[i] for i in ranked)
                retained = {layer.rank[i] for i in ranked if i in kept}
            following = {}
            for i in candidates:
                parent, choice = divmod(i, width)
                prefix = parents[parent]
                control = self.actions[choice]
                for step, (states, values) in enumerate(layer.frames, 1):
                    if layer.end is not None and 0 < layer.end[i] < depth + step:
                        break
                    prefix += (control,)
                    status, rank, ties = "unpruned", None, 0
                    if step == stride and layer.rank is not None:
                        rank = float(layer.rank[i])
                        ties = counts[rank] - 1
                        status = ("kept" if i in kept else
                                  "cut_tie" if rank in retained else "cut_other")
                    forecasts[prefix] = BeamPrediction(
                        tuple(states[i].tolist()), float(values[i]), status, rank, ties)
                if i in kept:
                    following[kept[i]] = prefix
            parents = following
            depth += stride
        return BeamTrace(self.gamma, parents[int(best)], forecasts)
