"""Opt-in world-model adapter for :class:`StateTaxonomy`.

The adapter keeps the shared ``System``/planner contract while delegating
one-step prediction to a fitted state taxonomy.  It is deliberately separate
from ``RidgeWorldModel`` so the default stack keeps its existing behaviour.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .state_taxonomy import StateTaxonomy
from .types import Signal, State, StateTransition


class TaxonomyWorldModel:
    """World-model facade over a ``StateTaxonomy``.

    The taxonomy predicts raw state coordinates (and optional node features)
    from ``[source features, action]``.  This adapter maps those predictions
    back onto the flat state vector expected by the planner and keeps the
    history arguments for API compatibility.
    """

    def __init__(
        self,
        state_dim: int,
        action_space: Sequence[int],
        taxonomy: StateTaxonomy | None = None,
        drop_terminal: bool = True,
        robust_mad: float = 0.0,
        robust_iters: int = 2,
        **taxonomy_kwargs,
    ):
        self._state_dim = int(state_dim)
        self.action_space = tuple(int(action) for action in action_space)
        self.taxonomy = (
            taxonomy
            if taxonomy is not None
            else StateTaxonomy(**taxonomy_kwargs)
        )
        self.drop_terminal = bool(drop_terminal)
        self.robust_mad = float(robust_mad)
        self.robust_iters = max(int(robust_iters), 0)
        self.history_dim = 0
        self.active_history_dim = 0
        self._fitted = False
        self.last_fit_rows = 0

    @property
    def state_dim(self) -> int:
        return self._state_dim

    def _fit_rows(self, rows: Sequence[StateTransition]) -> tuple:
        states = np.asarray(
            [row.state.as_array() for row in rows], dtype=float,
        )
        next_states = np.asarray(
            [row.next_state.as_array() for row in rows], dtype=float,
        )
        if states.ndim != 2 or next_states.shape != states.shape:
            raise ValueError("taxonomy world transitions need matching state shapes")
        actions = np.asarray([int(row.action) for row in rows], dtype=int)
        episodes = np.asarray([int(row.episode) for row in rows], dtype=int)
        self.taxonomy.fit(
            states, actions, episodes, next_states=next_states,
            action_space=self.action_space,
        )
        return states, actions, next_states

    def fit(self, transitions: Sequence[StateTransition]) -> None:
        rows = list(transitions)
        if self.drop_terminal:
            kept = [row for row in rows if not bool(row.signal.done)]
            if kept:
                rows = kept
        if not rows:
            return
        states, actions, next_states = self._fit_rows(rows)
        self._fitted = True
        if self.robust_mad > 0.0 and len(rows) >= 20:
            for _ in range(self.robust_iters):
                pred = self.taxonomy.predict_batch(states, actions)
                err = np.abs(pred - next_states)
                median = np.median(err, axis=0)
                mad = np.median(np.abs(err - median), axis=0)
                threshold = np.maximum(
                    median + self.robust_mad * mad, 1e-3,
                )
                keep = np.all(err <= threshold, axis=1)
                kept_count = int(keep.sum())
                if (
                    kept_count >= len(rows)
                    or kept_count < max(16, int(0.5 * len(rows)))
                ):
                    break
                rows = [
                    row for row, flag in zip(rows, keep) if bool(flag)
                ]
                states, actions, next_states = self._fit_rows(rows)
        self.last_fit_rows = len(rows)

    def predict_signal(
        self, state: State, action: int, history: np.ndarray,
    ) -> Signal:
        _ = (state, action, history)
        raise NotImplementedError(
            "TaxonomyWorldModel does not model terminal signals; "
            "use a world model that predicts pain/done"
        )

    def predict(
        self, state: State, action: int, history: np.ndarray,
    ) -> State:
        if not self._fitted:
            raise RuntimeError("TaxonomyWorldModel.fit must be called first")
        vector = state.as_array()
        vector = self.taxonomy.predict_state(vector, int(action))[0]
        return State(
            vector,
            info=dict(state.info),
            node_ids=state.node_ids.copy(),
            observed_mask=state.observed_mask.copy(),
        )

    def predict_batch(
        self,
        states: np.ndarray,
        actions: np.ndarray,
        histories: np.ndarray | None = None,
    ) -> np.ndarray:
        arr = np.asarray(states, dtype=float)
        if arr.ndim != 2:
            raise ValueError("states must be a 2D array")
        if not self._fitted:
            raise RuntimeError("TaxonomyWorldModel.fit must be called first")
        return self.taxonomy.predict_batch(arr, actions)
