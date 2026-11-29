"""Long-range sibling outcomes rewritten onto short-range feature values.

A parent may change the values used by a shorter search only when at least two
of its children have separated outcome distributions on held-out transitions.
The write is the arrival-feature direction from the worse children toward the
better ones. It is kept only when that direction changes a later ranking and
the newly chosen candidate has a better held-out outcome. An unchanged ranking
is not a write.
"""

from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np


def _rows(records: Sequence[Mapping]):
    grouped: dict = {}
    for record in records:
        parent = int(record["parent"])
        child = int(record["child"])
        slot = grouped.setdefault(parent, {}).setdefault(child, [])
        slot.append(record)
    return grouped


def _outcomes(records: Sequence[Mapping]) -> np.ndarray:
    return np.concatenate([np.asarray(record["outcomes"], dtype=float).reshape(-1) for record in records])


def _features(records: Sequence[Mapping]) -> np.ndarray:
    parts = [np.asarray(record["features"], dtype=float) for record in records if "features" in record]
    if not parts:
        return np.empty((0, 0))
    return np.vstack(parts)


def _separated(low: np.ndarray, high: np.ndarray) -> bool:
    difference = float(high.mean() - low.mean())
    if difference <= 0.0 or len(low) < 2 or len(high) < 2:
        return False
    variance = (
        low.var(ddof=1) * (len(low) - 1) + high.var(ddof=1) * (len(high) - 1)
    ) / (len(low) + len(high) - 2)
    error = float(np.sqrt(max(variance, 0.0) * (1.0 / len(low) + 1.0 / len(high))))
    return difference > error


class SiblingValueField:
    """Feature-value offsets learned from sibling outcome differences."""

    def __init__(self, min_count: int = 8):
        if int(min_count) < 2:
            raise ValueError("min_count must be at least 2")
        self.min_count = int(min_count)
        self._parents: dict = {}

    def fit(self, train: Sequence[Mapping], held_out: Sequence[Mapping], decisions: Sequence[Mapping]):
        """Keep a parent only when held-out siblings separate and decisions improve."""
        trained = _rows(train)
        checked = _rows(held_out)
        by_parent: dict = {}
        for decision in decisions:
            by_parent.setdefault(int(decision["parent"]), []).append(decision)
        self._parents = {}
        for parent, children in checked.items():
            usable = {
                child: records for child, records in children.items()
                if _outcomes(records).size >= self.min_count and child in trained.get(parent, {})
            }
            if len(usable) < 2:
                continue
            means = {child: float(_outcomes(records).mean()) for child, records in usable.items()}
            midpoint = float(np.median(list(means.values())))
            low = [child for child, mean in means.items() if mean <= midpoint]
            high = [child for child, mean in means.items() if mean > midpoint]
            if not low or not high:
                continue
            low_outcomes = np.concatenate([_outcomes(usable[child]) for child in low])
            high_outcomes = np.concatenate([_outcomes(usable[child]) for child in high])
            if not _separated(low_outcomes, high_outcomes):
                continue
            low_features = np.vstack([_features(trained[parent][child]) for child in low])
            high_features = np.vstack([_features(trained[parent][child]) for child in high])
            if min(len(low_features), len(high_features)) < 1 or low_features.shape[1] != high_features.shape[1]:
                continue
            scale = np.maximum(np.vstack([low_features, high_features]).std(axis=0), 1e-6)
            high_mean = high_features.mean(axis=0)
            low_mean = low_features.mean(axis=0)
            direction = (high_mean - low_mean) / scale
            norm = float(np.linalg.norm(direction))
            if norm <= 1e-8:
                continue
            train_gap = float(np.mean([
                float(_outcomes(trained[parent][child]).mean()) for child in high
            ]) - np.mean([
                float(_outcomes(trained[parent][child]).mean()) for child in low
            ]))
            if train_gap <= 0.0:
                continue
            self._parents[parent] = {
                "direction": direction / norm,
                "scale": scale,
                "center": 0.5 * (high_mean + low_mean),
                "magnitude": train_gap,
            }
            if not self.retain(parent, by_parent.get(parent, [])):
                self._parents.pop(parent, None)
        return self

    def allows(self, parent: Optional[int]) -> bool:
        return parent is not None and int(parent) in self._parents

    def values(self, parent: Optional[int], features: np.ndarray) -> np.ndarray:
        """Return one value offset per feature row. Silent parents return zeros."""
        rows = np.asarray(features, dtype=float)
        if rows.ndim != 2:
            raise ValueError("features must have shape [candidates, dimensions]")
        if not self.allows(parent):
            return np.zeros(len(rows), dtype=float)
        spec = self._parents[int(parent)]
        if rows.shape[1] != len(spec["direction"]):
            raise ValueError("feature dimension does not match the learned direction")
        standardized = (rows - spec["center"]) / spec["scale"]
        return spec["magnitude"] * standardized @ spec["direction"]

    def apply(self, parent: Optional[int], local, features, keys: Optional[Sequence[int]] = None):
        """Add the offset. Return the original values when the chosen row does not change."""
        local = np.asarray(local, dtype=float).reshape(-1)
        offsets = self.values(parent, features)
        if len(offsets) != len(local):
            raise ValueError("each candidate needs one local value and one feature row")
        updated = local + offsets

        def choose(values: np.ndarray) -> int:
            if keys is None:
                return int(np.argmax(values))
            return max(range(len(values)), key=lambda index: (float(values[index]), -int(keys[index])))

        info = {"active": False, "goal": None if parent is None else int(parent)}
        if not len(local):
            return local.copy(), info
        previous = choose(local)
        chosen = choose(updated)
        if chosen == previous or not self.allows(parent):
            return local.copy(), info
        info.update(active=True, local_choice=previous, rewritten_choice=chosen)
        return updated, info

    def retain(self, parent: int, decisions: Sequence[Mapping]) -> bool:
        """Keep the direction only when changed choices improve held-out outcomes."""
        if not self.allows(parent):
            return False
        changes = []
        for decision in decisions:
            _, info = self.apply(parent, decision["local"], decision["features"])
            if not info["active"]:
                continue
            outcomes = np.asarray(decision["outcomes"], dtype=float).reshape(-1)
            changes.append(float(outcomes[info["rewritten_choice"]] - outcomes[info["local_choice"]]))
        if not changes or float(np.mean(changes)) <= 0.0:
            self._parents.pop(int(parent), None)
            return False
        return True


class FeatureValueRewriter:
    """Apply a sibling value field to an existing candidate score map."""

    def __init__(self, field: SiblingValueField, features_for, goal_for):
        self.field = field
        self.features_for = features_for
        self.goal_for = goal_for

    def rewrite_scores(self, history, score_map):
        symbols = [int(symbol) for symbol in score_map]
        local = np.asarray([float(score_map[symbol]) for symbol in symbols], dtype=float)
        if not symbols:
            return dict(score_map), {"active": False, "goal": None}
        features = np.asarray(self.features_for(history, symbols), dtype=float)
        goal = self.goal_for(history)
        updated, info = self.field.apply(goal, local, features, keys=symbols)
        if not info["active"]:
            return dict(score_map), info
        info["local_symbol"] = symbols[info["local_choice"]]
        info["rewritten_symbol"] = symbols[info["rewritten_choice"]]
        return {symbol: float(value) for symbol, value in zip(symbols, updated)}, info
