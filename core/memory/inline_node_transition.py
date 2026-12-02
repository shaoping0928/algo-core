"""Inline value and pain node transition model for predicted-state evaluation.

Instead of looking up discrete feature cells on imagined future states (where
off-distribution states frequently hit zero support), this module models inline
value and pain nodes as continuous state components that evolve under learned
state-action transition dynamics.  All features and targets are strictly
task-agnostic: standardized observation basis ``[z, |z|, z^2]`` and native
``future_pain_labels`` / ``future_return_labels``.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from node_runtime import future_pain_labels, future_return_labels


class InlineNodeTransitionModel:
    """Task-agnostic inline value/pain node field with step-wise transition."""

    def __init__(self, obs_dim: int, n_actions: int, scales: np.ndarray, reg: float = 1e-2):
        self.obs_dim = int(obs_dim)
        self.n_actions = max(int(n_actions), 1)
        raw_scales = np.asarray(scales[: self.obs_dim], dtype=float)
        self.scales = np.where(raw_scales > 1e-8, raw_scales, 1.0)
        self.reg = float(reg)
        self.pain_std: float = 1.0
        self.val_std: float = 1.0
        self.w_state_pain: Optional[np.ndarray] = None
        self.w_state_val: Optional[np.ndarray] = None
        self.w_step_dpain: Optional[np.ndarray] = None
        self.w_step_dval: Optional[np.ndarray] = None

    def _phi_state(self, obs: np.ndarray) -> np.ndarray:
        z = np.clip(np.asarray(obs, dtype=float)[:, : self.obs_dim] / self.scales, -10.0, 10.0)
        return np.concatenate([z, np.abs(z), z * z, np.ones((len(z), 1), dtype=float)], axis=1)

    def _phi_sa(self, obs: np.ndarray, actions: np.ndarray) -> np.ndarray:
        s_feat = self._phi_state(obs)
        act_oh = np.zeros((len(obs), self.n_actions), dtype=float)
        a_idx = np.clip(np.asarray(actions, dtype=int).ravel(), 0, self.n_actions - 1)
        act_oh[np.arange(len(obs)), a_idx] = 1.0
        z = s_feat[:, : self.obs_dim]
        inter = (z[:, :, None] * act_oh[:, None, :]).reshape(len(obs), -1)
        return np.concatenate([s_feat, act_oh, inter], axis=1)

    def _ridge(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        gram = x.T @ x
        gram.flat[:: len(gram) + 1] += self.reg * max(len(x), 1)
        return np.linalg.solve(gram, x.T @ y)

    def fit(self, transitions, *, pain_window: int = 10, gamma: float = 0.95) -> "InlineNodeTransitionModel":
        obs = np.asarray([r["obs"] for r in transitions], dtype=float)
        next_obs = np.asarray([r["next_obs"] for r in transitions], dtype=float)
        actions = np.asarray([int(r["history"][0]) for r in transitions], dtype=int)
        dones = np.asarray([bool(r.get("done", False)) for r in transitions], dtype=bool)

        pains = np.asarray(future_pain_labels(transitions, window=pain_window), dtype=float)
        vals = np.asarray(future_return_labels(transitions, gamma=gamma), dtype=float)

        self.pain_std = float(max(np.std(pains), 1e-4))
        self.val_std = float(max(np.std(vals), 1e-4))
        p_norm = pains / self.pain_std
        v_norm = vals / self.val_std

        x_s = self._phi_state(obs)
        self.w_state_pain = self._ridge(x_s, p_norm)
        self.w_state_val = self._ridge(x_s, v_norm)

        valid = ~dones
        if int(np.sum(valid)) > 10:
            vp_cur = x_s[valid] @ self.w_state_pain
            vv_cur = x_s[valid] @ self.w_state_val
            x_next = self._phi_state(next_obs[valid])
            vp_nxt = x_next @ self.w_state_pain
            vv_nxt = x_next @ self.w_state_val
            x_sa = self._phi_sa(obs[valid], actions[valid])
            self.w_step_dpain = self._ridge(x_sa, vp_nxt - vp_cur)
            self.w_step_dval = self._ridge(x_sa, vv_nxt - vv_cur)
        else:
            x_sa = self._phi_sa(obs, actions)
            self.w_step_dpain = np.zeros(x_sa.shape[1], dtype=float)
            self.w_step_dval = np.zeros(x_sa.shape[1], dtype=float)
        return self

    def predict_state_nodes(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.w_state_pain is None or self.w_state_val is None:
            raise RuntimeError("InlineNodeTransitionModel is not fitted")
        x_s = self._phi_state(obs)
        return x_s @ self.w_state_pain, x_s @ self.w_state_val

    def predict_transition_step(self, obs: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.w_step_dpain is None or self.w_step_dval is None:
            raise RuntimeError("InlineNodeTransitionModel is not fitted")
        p0, v0 = self.predict_state_nodes(obs)
        x_sa = self._phi_sa(obs, actions)
        return p0 + x_sa @ self.w_step_dpain, v0 + x_sa @ self.w_step_dval


def make_inline_node_stage_value(
    model: InlineNodeTransitionModel,
    *,
    pain_weight: float = 0.0,
    value_weight: float = 0.5,
):
    """Build a ``stage_value(states, sequences)`` callback for planner endpoints."""
    pw = float(pain_weight)
    vw = float(value_weight)

    def _callback(states: np.ndarray, sequences: np.ndarray) -> np.ndarray:
        seqs = np.asarray(sequences)
        if seqs.ndim == 2 and seqs.shape[1] > 0:
            last_act = seqs[:, -1]
        else:
            last_act = np.zeros(len(states), dtype=int)
        p_pred, v_pred = model.predict_transition_step(states, last_act)
        return np.nan_to_num(pw * p_pred - vw * v_pred, nan=0.0, posinf=1e6, neginf=-1e6)

    return _callback
