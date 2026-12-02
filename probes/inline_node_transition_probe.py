"""Experiment: Inline Value & Pain Node Transition (eliminating support=0 lookup on predicted states).

Design (strictly task-agnostic, zero changes to core/):
  1. Collect transitions & fit standard (world, agent) on the exact same stream.
  2. Fit an inline node-transition model over generic standardized features
     phi(obs, act) = [obs_z, |obs_z|, obs_z^2, act_onehot, 1] using native
     signals: future_pain_labels(rows, window=10) and future_return_labels(rows, gamma=0.95).
     Wait: also learn step-wise delta transition (v_{t+1} - v_t) so inline nodes
     evolve along imagined rollouts rather than failing with support=0.
  3. Stage 1: Verify predicted-state correlation vs static cell lookup (cartpole_prediction_probe).
  4. Stage 2: Paired A/B closed-loop evaluation (same world, agent, eval_seeds=200..209)
     on CartPole(lag=0, lag=2) and Memory(lag=0).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402

from cartpole_env import make_cartpole_factory  # noqa: E402
from evaluator import evaluate  # noqa: E402
from memory_env import make_memory_factory  # noqa: E402
from node_runtime import future_pain_labels, future_return_labels  # noqa: E402
from substrate_generic import collect  # noqa: E402
from trainer import fit  # noqa: E402


class InlineNodeTransitionModel:
    """Task-agnostic inline value/pain node field with learned transition dynamics."""

    def __init__(self, obs_dim: int, n_actions: int, scales: np.ndarray, reg: float = 1e-2):
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.scales = np.asarray(scales[:obs_dim], dtype=float)
        self.scales = np.where(self.scales > 1e-8, self.scales, 1.0)
        self.reg = float(reg)
        self.w_state_pain: np.ndarray | None = None
        self.w_state_val: np.ndarray | None = None
        self.w_step_dpain: np.ndarray | None = None
        self.w_step_dval: np.ndarray | None = None

    def _phi_state(self, obs: np.ndarray) -> np.ndarray:
        z = np.clip(np.asarray(obs, dtype=float)[:, : self.obs_dim] / self.scales, -10.0, 10.0)
        return np.concatenate([z, np.abs(z), z * z, np.ones((len(z), 1), dtype=float)], axis=1)

    def _phi_sa(self, obs: np.ndarray, actions: np.ndarray) -> np.ndarray:
        s_feat = self._phi_state(obs)
        act_oh = np.zeros((len(obs), self.n_actions), dtype=float)
        a_idx = np.clip(np.asarray(actions, dtype=int).ravel(), 0, self.n_actions - 1)
        act_oh[np.arange(len(obs)), a_idx] = 1.0
        # Pairwise state-action interaction via z * act_oh
        z = s_feat[:, : self.obs_dim]
        inter = (z[:, :, None] * act_oh[:, None, :]).reshape(len(obs), -1)
        return np.concatenate([s_feat, act_oh, inter], axis=1)

    def _ridge(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        gram = X.T @ X
        gram.flat[:: len(gram) + 1] += self.reg * max(len(X), 1)
        return np.linalg.solve(gram, X.T @ y)

    def fit(self, transitions: list[dict], *, pain_window: int = 10, gamma: float = 0.95) -> "InlineNodeTransitionModel":
        obs = np.asarray([r["obs"] for r in transitions], dtype=float)
        next_obs = np.asarray([r["next_obs"] for r in transitions], dtype=float)
        actions = np.asarray([int(r["history"][0]) for r in transitions], dtype=int)
        dones = np.asarray([bool(r.get("done", False)) for r in transitions], dtype=bool)

        pains = np.asarray(future_pain_labels(transitions, window=pain_window), dtype=float)
        vals = np.asarray(future_return_labels(transitions, gamma=gamma), dtype=float)

        # Normalize targets to comparable unit scale for stable multi-task weighting
        self.pain_std = float(max(np.std(pains), 1e-4))
        self.val_std = float(max(np.std(vals), 1e-4))
        p_norm = pains / self.pain_std
        v_norm = vals / self.val_std

        X_s = self._phi_state(obs)
        self.w_state_pain = self._ridge(X_s, p_norm)
        self.w_state_val = self._ridge(X_s, v_norm)

        # Step-wise inline node transition: (obs_t, a_t) -> delta_v = v(next_obs) - v(obs)
        valid = ~dones
        if np.sum(valid) > 10:
            v_p_cur = X_s[valid] @ self.w_state_pain
            v_v_cur = X_s[valid] @ self.w_state_val
            X_next = self._phi_state(next_obs[valid])
            v_p_nxt = X_next @ self.w_state_pain
            v_v_nxt = X_next @ self.w_state_val
            X_sa = self._phi_sa(obs[valid], actions[valid])
            self.w_step_dpain = self._ridge(X_sa, v_p_nxt - v_p_cur)
            self.w_step_dval = self._ridge(X_sa, v_v_nxt - v_v_cur)
        else:
            X_sa = self._phi_sa(obs, actions)
            self.w_step_dpain = np.zeros(X_sa.shape[1], dtype=float)
            self.w_step_dval = np.zeros(X_sa.shape[1], dtype=float)
        return self

    def predict_state_nodes(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        X_s = self._phi_state(obs)
        return X_s @ self.w_state_pain, X_s @ self.w_state_val

    def predict_transition_step(self, obs: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predict inline pain/value node values after taking `actions` from `obs`."""
        p0, v0 = self.predict_state_nodes(obs)
        X_sa = self._phi_sa(obs, actions)
        return p0 + X_sa @ self.w_step_dpain, v0 + X_sa @ self.w_step_dval


def stage1_prediction_check(seed: int = 100):
    print("=== STAGE 1: PREDICTED-STATE INLINE NODE CHECK (CartPole lag=0) ===")
    base = make_cartpole_factory(lag=0, cap=500)
    trans = collect(seed, steps=5000, coverage=0.1, lag=0, env_factory=base)[0]
    world, agent = fit(
        seed, steps=5000, coverage=0.1, max_nodes=5000, epochs=5, lag=0,
        env_factory=base,
    )
    inline = InlineNodeTransitionModel(agent.obs_dim, len(agent.action_space), agent.scales).fit(trans)

    for start_theta in (0.02, -0.04):
        env = base(0)
        env.state = np.asarray([0.0, 0.0, start_theta, 0.0], dtype=float)
        pred = np.asarray(env.obs(), dtype=float)
        history = np.asarray([[0.0]], dtype=float)
        leans, hazards, supports, ipains, ivals = [], [], [], [], []
        for step in range(13):
            enc = (pred[: agent.obs_dim] / agent.scales[: agent.obs_dim])[None]
            mask = agent._feature_mask_table(enc)
            _, sup = agent.feature_value_batch(enc, mask, return_support=True)
            haz = float(agent.pain_signal_batch(enc, mask)[0])
            ip, iv = inline.predict_state_nodes(pred[None])
            leans.append(abs(float(pred[2])))
            hazards.append(haz)
            supports.append(float(sup[0]))
            ipains.append(float(ip[0]))
            ivals.append(float(iv[0]))
            if step == 12:
                break
            pred = world.predict(pred[None], history)[0]
        corr_haz = float(np.corrcoef(leans, hazards)[0, 1]) if np.std(hazards) > 1e-9 else float("nan")
        corr_ip = float(np.corrcoef(leans, ipains)[0, 1]) if np.std(ipains) > 1e-9 else float("nan")
        corr_iv = float(np.corrcoef(leans, ivals)[0, 1]) if np.std(ivals) > 1e-9 else float("nan")
        print(
            f"  start_theta={start_theta:+.2f}: old_support>0={int(np.sum(np.array(supports)>0))}/13 "
            f"corr(|theta|, old_hazard)={corr_haz:.3f} | "
            f"corr(|theta|, inline_pain)={corr_ip:.3f} corr(|theta|, inline_val)={corr_iv:.3f}"
        )


def run_ab(env_name: str, lag: int, seeds: list[int], steps: int = 5000, cap: int = 500,
           decision: str = "search", horizon: int = 10, pain_w: float = 0.5, val_w: float = 0.5):
    print(f"\n=== STAGE 2: CLOSED-LOOP A/B ({env_name}, lag={lag}, decision={decision}, h={horizon}) ===")
    eval_seeds = list(range(200, 210))
    base_scores, inline_scores = [], []
    base_x, inline_x = [], []

    for seed in seeds:
        factory = make_cartpole_factory(lag=lag, cap=cap) if env_name == "cartpole" else make_memory_factory(cap=cap)
        trans = collect(seed, steps=steps, coverage=0.1, lag=lag, env_factory=factory)[0]
        world, agent = fit(
            seed, steps=steps, coverage=0.1, max_nodes=5000, epochs=5, lag=lag,
            env_factory=factory,
        )
        inline = InlineNodeTransitionModel(agent.obs_dim, len(agent.action_space), agent.scales).fit(trans)

        def score_fn(states: np.ndarray, seqs: np.ndarray) -> np.ndarray:
            # Evaluate inline pain/value at predicted endpoint state + last action
            last_act = seqs[:, -1] if seqs.shape[1] > 0 else np.zeros(len(states), dtype=int)
            p_pred, v_pred = inline.predict_transition_step(states, last_act)
            return pain_w * p_pred - val_w * v_pred

        s_base, s_inl, x_base, x_inl = [], [], [], []
        for es in eval_seeds:
            t0, _a0, tr0 = evaluate(
                seed, world, agent, cap=cap, horizon=horizon, lag=lag,
                env_seed=es, decision=decision, env_factory=factory, record=True,
            )
            t1, _a1, tr1 = evaluate(
                seed, world, agent, cap=cap, horizon=horizon, lag=lag,
                env_seed=es, decision=decision, env_factory=factory, record=True,
                stage_value=score_fn, stage_value_weight=1.0,
            )
            if env_name == "cartpole":
                s_base.append(float(t0))
                s_inl.append(float(t1))
                x_base.append(float(np.mean([abs(tr["obs"][0]) for tr in tr0])))
                x_inl.append(float(np.mean([abs(tr["obs"][0]) for tr in tr1])))
            else:
                s_base.append(float(sum(1 for tr in tr0 if tr["signals"][0] > 0.5)))
                s_inl.append(float(sum(1 for tr in tr1 if tr["signals"][0] > 0.5)))

        base_scores.append(float(np.mean(s_base)))
        inline_scores.append(float(np.mean(s_inl)))
        extra = ""
        if env_name == "cartpole":
            base_x.append(float(np.mean(x_base)))
            inline_x.append(float(np.mean(x_inl)))
            extra = f" | mean|x|: {base_x[-1]:.3f} -> {inline_x[-1]:.3f}"
        print(f"  seed={seed}: baseline={base_scores[-1]:.1f} -> inline={inline_scores[-1]:.1f}{extra}", flush=True)

    print(f"  SUMMARY {env_name}(lag={lag}): baseline={np.mean(base_scores):.2f} -> inline={np.mean(inline_scores):.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pain-w", type=float, default=0.5)
    parser.add_argument("--val-w", type=float, default=0.5)
    args = parser.parse_args()

    stage1_prediction_check(100)
    run_ab("cartpole", lag=0, seeds=[100, 101, 103], steps=5000, cap=500, decision="search", horizon=10,
           pain_w=args.pain_w, val_w=args.val_w)
    run_ab("cartpole", lag=2, seeds=[100, 101, 103], steps=5000, cap=500, decision="search", horizon=10,
           pain_w=args.pain_w, val_w=args.val_w)
    run_ab("memory", lag=0, seeds=[100, 101, 103], steps=5000, cap=120, decision="chained", horizon=2,
           pain_w=args.pain_w, val_w=args.val_w)


if __name__ == "__main__":
    main()
