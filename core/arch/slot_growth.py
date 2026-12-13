"""Held-out utility gate for fixed-slot activation.

The growth policy can see that an inactive slot varies and is not a copy of an
active slot.  That is not enough: the slot may be noise.  This gate builds a
small action-conditioned ridge probe on the current active state and asks
whether adding the candidate slot reduces held-out prediction error.  It never
changes the node bank; the caller activates only when the gain clears the
threshold.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np

from .types import StateTransition


class SlotUtilityGate:
    """Compare active-state and candidate-slot predictors on held-out rows."""

    def __init__(
        self,
        ridge: float = 1e-3,
        min_gain: float = 0.02,
        min_rows: int = 20,
        validation_fraction: float = 0.25,
        seed: int = 0,
        risk_weight: float = 1.0,
        goal_bonus: float = 0.0,
    ):
        self.ridge = max(float(ridge), 1e-12)
        self.min_gain = float(min_gain)
        self.min_rows = max(int(min_rows), 1)
        self.validation_fraction = float(
            np.clip(validation_fraction, 0.0, 0.9)
        )
        self.seed = int(seed)
        self.risk_weight = float(risk_weight)
        self.goal_bonus = float(goal_bonus)

    def _split_episodes(self, rows: Sequence[StateTransition]):
        episodes = sorted({int(row.episode) for row in rows})
        if len(episodes) < 4:
            return None, None
        count = max(
            1,
            int(round(
                len(episodes) * self.validation_fraction
            )),
        )
        validation = set(episodes[-count:])
        train = [
            row for row in rows if int(row.episode) not in validation
        ]
        valid = [
            row for row in rows if int(row.episode) in validation
        ]
        return train, valid

    def _reward(self, row: StateTransition) -> float:
        return (
            float(row.signal.dopamine)
            - self.risk_weight * float(row.signal.pain)
            + self.goal_bonus * float(
                row.signal.done and row.signal.dopamine > 0.5
            )
        )

    def _matrix(
        self, bank, candidates, rows: Sequence[StateTransition],
        target: str = "next_state", action_space=None,
    ):
        candidates = [int(item) for item in candidates]
        actions = (
            sorted({int(row.action) for row in rows})
            if action_space is None
            else tuple(int(action) for action in action_space)
        )
        action_index = {
            action: index for index, action in enumerate(actions)
        }
        slots = [bank.slots[item] for item in candidates]
        base_rows = []
        candidate_rows = []
        targets = []
        if target == "history":
            mask = bank.observed_mask
            past = {(r.episode, r.step): r.state.as_array()[mask] for r in rows}
            blank = np.zeros(int(mask.sum()))
            lags = range(min(bank.max_nodes - 1, 1 + max(r.step for r in rows)))
        for row in rows:
            # A value head also reads the arrival representation. A slot
            # silent before the action can carry information at arrival.
            view = row.next_state if target in ("arrival_reward", "history") else row.state
            state = view.as_array()
            raw = bank.raw_vector(view)
            onehot = np.zeros(len(actions), dtype=float)
            if int(row.action) in action_index:
                onehot[action_index[int(row.action)]] = 1.0
            base = np.concatenate([state, onehot, np.ones(1)])
            parts = [base]
            for slot in slots:
                values = raw[slot.slice]
                interaction = (
                    values[:, None] * onehot[None, :]
                ).reshape(-1)
                parts.extend([values, interaction])
            base_rows.append(base)
            candidate_rows.append(np.concatenate(parts))
            if target == "history":
                # Decode pre-action observations at arrival. Use only
                # earlier positions in this episode, never the candidate itself.
                targets.append(np.concatenate([
                    past.get((row.episode, row.step - lag), blank)
                    for lag in lags
                ]))
            elif target == "next_state":
                targets.append(row.next_state.as_array())
            else:
                targets.append(self._reward(row))
        return (
            np.asarray(base_rows, dtype=float),
            np.asarray(candidate_rows, dtype=float),
            np.asarray(targets, dtype=float),
        )

    def _ridge_fit(self, features: np.ndarray, target: np.ndarray) -> np.ndarray:
        if features.size == 0:
            raise ValueError("cannot fit ridge regression without features")
        gram = features.T @ features
        gram += self.ridge * np.eye(gram.shape[0])
        return np.linalg.solve(gram, features.T @ target)

    @staticmethod
    def _mse(features: np.ndarray, target: np.ndarray,
             weights: np.ndarray) -> float:
        if features.size == 0:
            return np.inf
        residual = features @ weights - target
        return float(np.mean(residual * residual))

    def evaluate(
        self, bank, candidate: int,
        transitions: Sequence[StateTransition], *, target="next_state",
    ) -> Dict[str, object]:
        return self.evaluate_group(bank, [candidate], transitions, target=target)

    def evaluate_group(
        self, bank, candidates,
        transitions: Sequence[StateTransition],
        target: str = "next_state",
    ) -> Dict[str, object]:
        candidates = [int(item) for item in candidates]
        if target not in ("next_state", "history", "reward", "arrival_reward"):
            raise ValueError(f"unknown slot probe target: {target}")
        if target == "history" and (bank.max_nodes <= 1 or not bank.observed_mask.any()):
            return dict(accepted=False, reason="no observed history", gain=0.)
        train, valid = self._split_episodes(transitions)
        if (
            train is None
            or len(train) < self.min_rows
            or len(valid) < self.min_rows
        ):
            return dict(
                accepted=False, reason="not enough held-out rows",
                gain=0.0, base_mse=np.inf, candidate_mse=np.inf,
                train_rows=0, validation_rows=0,
            )
        action_space = tuple(sorted({
            int(row.action) for row in transitions
        }))
        base_train, cand_train, target_train = self._matrix(
            bank, candidates, train, target=target,
            action_space=action_space,
        )
        base_valid, cand_valid, target_valid = self._matrix(
            bank, candidates, valid, target=target,
            action_space=action_space,
        )
        base_weights = self._ridge_fit(base_train, target_train)
        candidate_weights = self._ridge_fit(cand_train, target_train)
        base_mse = self._mse(base_valid, target_valid, base_weights)
        candidate_mse = self._mse(
            cand_valid, target_valid, candidate_weights,
        )
        gain = (
            1.0 - candidate_mse / base_mse
            if base_mse > 1e-12 else 0.0
        )
        accepted = bool(
            gain >= self.min_gain
            and candidate_mse <= base_mse
        )
        return dict(
            slots=candidates,
            target=str(target),
            accepted=accepted,
            reason="accepted" if accepted else "gain below threshold",
            gain=float(gain),
            base_mse=float(base_mse),
            candidate_mse=float(candidate_mse),
            train_rows=len(train),
            validation_rows=len(valid),
        )

    def select(
        self, bank, candidates: Iterable[int],
        transitions: Sequence[StateTransition], *, target="next_state",
    ):
        results = []
        for candidate in candidates:
            result = self.evaluate_group(bank, [int(candidate)], transitions, target=target)
            result["slot"] = int(candidate)
            results.append(result)
        results.sort(key=lambda item: item["gain"], reverse=True)
        accepted = [item for item in results if item["accepted"]]
        return (accepted[0] if accepted else None), results
