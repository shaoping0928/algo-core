"""Opt-in world-model adapter for :class:`StateTaxonomy`.

The adapter keeps the shared ``System``/planner contract while delegating
one-step prediction to a fitted state taxonomy.  It is deliberately separate
from ``RidgeWorldModel`` so the default stack keeps its existing behaviour.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .state_taxonomy import StateTaxonomy
from .types import Signal, State, StateTransition, advance_action_history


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
        history_dim: int = 0,
        select_history: bool = True,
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
        self.history_dim = max(int(history_dim), 0)
        self.active_history_dim = self.history_dim
        self.select_history = bool(select_history)
        self._fitted = False
        self.last_fit_rows = 0

    @property
    def state_dim(self) -> int:
        return self._state_dim

    def _history_block(self, histories, count: int) -> np.ndarray:
        block = np.zeros((count, self.history_dim), dtype=float)
        if self.history_dim == 0 or histories is None:
            return block
        for index, history in enumerate(histories):
            if history is None:
                continue
            values = np.asarray(history, dtype=float).reshape(-1)
            take = min(int(values.size), self.history_dim)
            if take:
                block[index, :take] = values[:take]
        return block

    def _aug(
        self,
        states: np.ndarray,
        histories=None,
        include_history: bool = True,
    ) -> np.ndarray:
        arr = np.asarray(states, dtype=float).reshape(len(states), -1)
        if not include_history or self.active_history_dim == 0:
            return arr[:, :self._state_dim]
        return np.hstack([
            arr[:, :self._state_dim],
            self._history_block(histories, len(arr)),
        ])

    def _fit_rows(
        self,
        rows: Sequence[StateTransition],
        include_history: bool | None = None,
    ) -> tuple:
        use_hist = (
            self.active_history_dim > 0
            if include_history is None
            else bool(include_history and self.history_dim > 0)
        )
        raw_states = np.asarray(
            [row.state.as_array() for row in rows], dtype=float,
        )
        raw_next = np.asarray(
            [row.next_state.as_array() for row in rows], dtype=float,
        )
        if raw_states.ndim != 2 or raw_next.shape != raw_states.shape:
            raise ValueError("taxonomy world transitions need matching state shapes")
        actions = np.asarray([int(row.action) for row in rows], dtype=int)
        episodes = np.asarray([int(row.episode) for row in rows], dtype=int)
        if use_hist:
            histories = [getattr(row, "history", None) for row in rows]
            next_histories = [
                advance_action_history(
                    np.zeros(0, dtype=float) if h is None else h,
                    int(a),
                    self.history_dim,
                )
                for h, a in zip(histories, actions)
            ]
            states = np.hstack([raw_states, self._history_block(histories, len(rows))])
            next_states = np.hstack([raw_next, self._history_block(next_histories, len(rows))])
        else:
            states = raw_states
            next_states = raw_next
        self.taxonomy.fit(
            states, actions, episodes, next_states=next_states,
            action_space=self.action_space,
        )
        return states, actions, next_states, raw_next

    def fit(self, transitions: Sequence[StateTransition]) -> None:
        rows = list(transitions)
        if self.drop_terminal:
            kept = [row for row in rows if not bool(row.signal.done)]
            if kept:
                rows = kept
        if not rows:
            return
        use_hist = self.history_dim > 0
        if use_hist and self.select_history and len(rows) >= 16:
            cut = max(4, int(0.8 * len(rows)))
            if cut < len(rows):
                val_rows = rows[cut:]
                tr_actions = {int(r.action) for r in rows[:cut]}
                val_actions = {int(r.action) for r in val_rows}
                if val_actions.issubset(tr_actions):
                    self._fit_rows(rows[:cut], include_history=True)
                    val_raw = np.asarray([r.state.as_array() for r in val_rows], dtype=float)
                    val_act = np.asarray([int(r.action) for r in val_rows], dtype=int)
                    val_tgt = np.asarray([r.next_state.as_array() for r in val_rows], dtype=float)
                    val_hist = self._history_block([getattr(r, "history", None) for r in val_rows], len(val_rows))
                    pred_h = self.taxonomy.predict_batch(np.hstack([val_raw, val_hist]), val_act)[:, :self._state_dim]
                    mse_h_col = np.mean((pred_h - val_tgt) ** 2, axis=0)

                    self._fit_rows(rows[:cut], include_history=False)
                    pred_no = self.taxonomy.predict_batch(val_raw, val_act)[:, :self._state_dim]
                    mse_no_col = np.mean((pred_no - val_tgt) ** 2, axis=0)
                    var_col = np.maximum(np.var(val_tgt, axis=0), 1e-12)
                    max_var_gain = float(np.max((mse_no_col - mse_h_col) / var_col))
                    use_hist = (float(np.mean(mse_h_col)) < 0.99 * float(np.mean(mse_no_col))) and (max_var_gain > 0.01)
        self.active_history_dim = self.history_dim if use_hist else 0
        states, actions, _next_states, raw_next = self._fit_rows(rows, include_history=use_hist)
        self._fitted = True
        if self.robust_mad > 0.0 and len(rows) >= 20:
            for _ in range(self.robust_iters):
                pred = self.taxonomy.predict_batch(states, actions)[:, :self._state_dim]
                err = np.abs(pred - raw_next)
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
                    or set(int(actions[idx]) for idx in np.flatnonzero(keep)) != set(int(a) for a in actions)
                ):
                    break
                rows = [
                    row for row, flag in zip(rows, keep) if bool(flag)
                ]
                states, actions, _next_states, raw_next = self._fit_rows(rows, include_history=use_hist)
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
        aug = self._aug(state.as_array()[None], [history])
        vector = self.taxonomy.predict_state(aug[0], int(action))[0][:self._state_dim]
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
        aug = self._aug(arr, histories)
        return self.taxonomy.predict_batch(aug, actions)[:, :self._state_dim]
