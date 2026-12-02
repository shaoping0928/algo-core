"""Experiment: Surprise-amplified (exponential) prediction correction +
trajectory/compression-tree back-credit assignment.

Compares three ways of updating an inline value/pain node transition model
from closed-loop planner rollouts (strictly task-agnostic):
  - uniform        : equal sample weight (w_t = 1) per isolated frame
  - surprise_frame : exponential error weight w_t = clip(exp(beta * |delta_t|), 1, w_max)
                     applied only to the isolated frame t
  - surprise_tree  : exponential error weight + trajectory/stage eligibility trace
                     back-propagating surprise credit along the coherent path &
                     compression-tree segments that caused the unexpected survival/failure.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402

from cartpole_env import make_cartpole_factory  # noqa: E402
from evaluator import evaluate  # noqa: E402
from inline_node_transition import (  # noqa: E402
    InlineNodeTransitionModel,
    make_inline_node_stage_value,
)
from node_runtime import future_return_labels  # noqa: E402
from substrate_generic import collect  # noqa: E402
from trainer import fit  # noqa: E402


def weighted_ridge(x: np.ndarray, y: np.ndarray, w: np.ndarray, reg: float = 1e-2) -> np.ndarray:
    w = np.asarray(w, dtype=float).reshape(-1)
    xw = x * w[:, None]
    gram = xw.T @ x
    gram.flat[:: len(gram) + 1] += reg * float(np.sum(w))
    return np.linalg.solve(gram, xw.T @ y)


def compute_trajectory_weights(
    rows: list[dict],
    base_model: InlineNodeTransitionModel,
    *,
    mode: str,
    beta: float = 1.5,
    w_max: float = 20.0,
    trace_decay: float = 0.85,
    stage_span: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-frame weights and back-credited return targets."""
    obs = np.asarray([r["obs"] for r in rows], dtype=float)
    actual_ret = np.asarray(future_return_labels(rows, gamma=0.95), dtype=float)
    actual_norm = actual_ret / base_model.val_std
    _, pred_norm = base_model.predict_state_nodes(obs)
    delta = actual_norm - pred_norm  # >0: expected fail/low-val, actually succeeded!

    n = len(rows)
    if mode == "uniform":
        return np.ones(n, dtype=float), actual_norm

    frame_w = np.clip(np.exp(beta * np.abs(delta)), 1.0, w_max)
    if mode == "surprise_frame":
        return frame_w, actual_norm

    # surprise_tree: propagate high-surprise credit backward along coherent
    # episode trajectory AND aggregate into compression-tree spans (stage_span).
    weights = np.ones(n, dtype=float)
    credited_target = actual_norm.copy()

    # Split into coherent episodes
    ep_start = 0
    for i in range(n):
        is_end = (i == n - 1) or bool(rows[i].get("done", False)) or (
            rows[i].get("episode") != rows[i + 1].get("episode")
        )
        if not is_end:
            continue
        sl = slice(ep_start, i + 1)
        ep_len = i - ep_start + 1
        ep_delta = delta[sl]
        ep_fw = frame_w[sl]

        # 1) Eligibility-trace backward propagation along trajectory
        trace_w = np.zeros(ep_len, dtype=float)
        trace_bonus = np.zeros(ep_len, dtype=float)
        acc_w = 0.0
        acc_d = 0.0
        for t in range(ep_len - 1, -1, -1):
            acc_w = max(ep_fw[t] - 1.0, trace_decay * acc_w)
            acc_d = (ep_delta[t] if abs(ep_delta[t]) > 0.5 else 0.0) + trace_decay * acc_d
            trace_w[t] = 1.0 + acc_w
            trace_bonus[t] = acc_d

        # 2) Compression-tree span credit: every stage_span segment inherits
        #    the peak surprise weight of its trajectory segment
        for seg_s in range(0, ep_len, stage_span):
            seg_e = min(seg_s + stage_span, ep_len)
            seg_peak = float(np.max(trace_w[seg_s:seg_e]))
            trace_w[seg_s:seg_e] = 0.5 * trace_w[seg_s:seg_e] + 0.5 * seg_peak

        weights[sl] = np.clip(trace_w, 1.0, w_max)
        # Mildly reinforce targets on paths where prediction expected failure
        # but actual trajectory succeeded (positive surprise back-credit).
        credited_target[sl] = actual_norm[sl] + 0.10 * np.clip(trace_bonus, -2.0, 2.0)
        ep_start = i + 1

    return weights, credited_target


def refit_inline_model(
    base_model: InlineNodeTransitionModel,
    all_rows: list[dict],
    mode: str,
) -> InlineNodeTransitionModel:
    w, target_v = compute_trajectory_weights(all_rows, base_model, mode=mode)
    obs = np.asarray([r["obs"] for r in all_rows], dtype=float)
    next_obs = np.asarray([r["next_obs"] for r in all_rows], dtype=float)
    actions = np.asarray([int(r["history"][0]) for r in all_rows], dtype=int)
    dones = np.asarray([bool(r.get("done", False)) for r in all_rows], dtype=bool)

    m = InlineNodeTransitionModel(base_model.obs_dim, base_model.n_actions, base_model.scales, reg=base_model.reg)
    m.pain_std = base_model.pain_std
    m.val_std = base_model.val_std
    m.w_state_pain = base_model.w_state_pain.copy()
    m.w_step_dpain = base_model.w_step_dpain.copy()

    x_s = m._phi_state(obs)
    m.w_state_val = weighted_ridge(x_s, target_v, w, reg=m.reg)

    valid = ~dones
    if int(np.sum(valid)) > 10:
        vv_cur = x_s[valid] @ m.w_state_val
        vv_nxt = m._phi_state(next_obs[valid]) @ m.w_state_val
        x_sa = m._phi_sa(obs[valid], actions[valid])
        m.w_step_dval = weighted_ridge(x_sa, vv_nxt - vv_cur, w[valid], reg=m.reg)
    else:
        m.w_step_dval = base_model.w_step_dval.copy()
    return m


def run_benchmark(env_name: str, lag: int, seeds: list[int], cap: int = 500):
    eval_seeds = list(range(200, 210))
    print(f"\n=== SURPRISE + TREE BACK-CREDIT A/B ({env_name}, lag={lag}, cap={cap}) ===", flush=True)
    modes = ("uniform", "surprise_frame", "surprise_tree")
    agg = {m: [] for m in modes}

    for s in seeds:
        factory = make_cartpole_factory(lag=lag, cap=cap) if env_name == "cartpole" else None
        trans = collect(s, steps=5000, coverage=0.1, lag=lag, env_factory=factory)[0]
        world, agent = fit(
            s, steps=5000, coverage=0.1, max_nodes=5000, epochs=5, lag=lag, env_factory=factory,
        )
        base_inline = InlineNodeTransitionModel(agent.obs_dim, len(agent.action_space), agent.scales).fit(trans)
        base_cb = make_inline_node_stage_value(base_inline, pain_weight=0.0, value_weight=0.5)

        # Collect 5 closed-loop episodes using base_inline to gather genuine
        # surprise trajectories (where prediction and realized survival diverge)
        closed_rows = []
        for ep in range(5):
            _t, _a, rows = evaluate(
                s, world, agent, cap=cap, horizon=10, lag=lag,
                env_seed=500 + ep, env_factory=factory, record=True, episode=1000 + ep,
                stage_value=base_cb, stage_value_weight=1.0,
            )
            closed_rows.extend(rows)

        combined = trans + closed_rows
        row_str = []
        for mode in modes:
            model_m = refit_inline_model(base_inline, combined, mode)
            cb_m = make_inline_node_stage_value(model_m, pain_weight=0.0, value_weight=0.5)
            scores = []
            for es in eval_seeds:
                t, _a, _r = evaluate(
                    s, world, agent, cap=cap, horizon=10, lag=lag,
                    env_seed=es, env_factory=factory,
                    stage_value=cb_m, stage_value_weight=1.0,
                )
                scores.append(float(t))
            mean_s = float(np.mean(scores))
            agg[mode].append(mean_s)
            row_str.append(f"{mode}={mean_s:.1f}")
        print(f"  seed={s}: " + " | ".join(row_str), flush=True)

    print("  SUMMARY: " + " | ".join(f"{m}={np.mean(agg[m]):.2f}" for m in modes), flush=True)


def main():
    run_benchmark("cartpole", lag=2, seeds=[100, 101, 103], cap=500)
    run_benchmark("flappy", lag=3, seeds=[100, 101, 103], cap=1000)


if __name__ == "__main__":
    main()
