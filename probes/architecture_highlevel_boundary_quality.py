"""Diagnose stage-boundary quality and the basic hierarchical transition.

The probe is read-only.  It asks three questions before any further mechanism
work:

1. Do the admitted cuts mark stable state changes, or threshold chatter?
2. Are the segment means reliable enough to act as high-level states?
3. What is the basic one-step transition accuracy, and is it above controls?

Boundaries are judged by change contrast at cuts versus non-cuts, adjacent
segment separation versus within-segment pseudo-boundaries, within-segment
drift, segment-mean reliability, and reproducibility across independent bridge
fits.  Transition accuracy is evaluated with simple mean-only state models on
raw low-level means, multiple episode splits, a window segmentation, and random
boundaries with the same per-episode cut counts.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.arch.stage_bridge import StageBridge
from probes.architecture_highlevel_feature_selection import _split
from probes.architecture_highlevel_transition import (
    _collect_bridge,
    _window_segments,
)

TERMINAL = ("done", "pain")
RIDGE = 1e-2
WINDOWS = (3, 5)
N_SPLITS = 10
N_REFITS = 5
N_RANDOM = 20
MIN_STABILITY_ROWS = 4


def _group(replay):
    grouped = defaultdict(list)
    for row in replay:
        grouped[int(row.episode)].append(row)
    for items in grouped.values():
        items.sort(key=lambda row: int(row.step))
    return dict(sorted(grouped.items()))


def _hits(bridge, row, step=None, last_cut_step=None):
    obs = np.asarray(row.obs, dtype=float).reshape(-1)
    nobs = np.asarray(row.next_obs, dtype=float).reshape(-1)
    sigs = bridge._detect_signals(obs, nobs, row.signal)
    if step is not None:
        sigs = bridge._gate_cut_signals(sigs, step, last_cut_step)
    return tuple(
        sig for sig in sigs
        if sig in bridge.admitted and sig not in TERMINAL
    )


def _detect_events(bridge, replay):
    events = []
    for ep, items in _group(replay).items():
        last_cut_step = None
        for idx, row in enumerate(items):
            hits = _hits(bridge, row, idx, last_cut_step)
            if hits:
                last_cut_step = idx
                events.append({
                    "episode": int(ep),
                    "idx": int(idx),
                    "step": int(row.step),
                    "signal": str(hits[0]),
                })
    return events


def _collect_structure(bridge, replay):
    grouped = _group(replay)
    segments = []
    cuts = []
    for ep, items in grouped.items():
        current = []
        current_stage = "start"
        start_idx = 0
        last_cut_step = None
        for idx, row in enumerate(items):
            current.append(row)
            hits = _hits(bridge, row, idx, last_cut_step)
            if hits:
                last_cut_step = idx
                signal = str(hits[0])
                segments.append({
                    "episode": int(ep),
                    "stage": str(current_stage),
                    "dst_stage": signal,
                    "rows": current,
                    "length": int(len(current)),
                    "accepted": bool(len(current) >= 2),
                    "start_idx": int(start_idx),
                    "end_idx": int(idx),
                    "trailing": False,
                })
                cuts.append({
                    "episode": int(ep),
                    "idx": int(idx),
                    "step": int(row.step),
                    "signal": signal,
                    "length": int(len(current)),
                    "accepted": bool(len(current) >= 2),
                })
                current = []
                current_stage = signal
                start_idx = idx + 1
        if current:
            segments.append({
                "episode": int(ep),
                "stage": str(current_stage),
                "dst_stage": None,
                "rows": current,
                "length": int(len(current)),
                "accepted": False,
                "start_idx": int(start_idx),
                "end_idx": int(len(items) - 1),
                "trailing": True,
            })

    by_ep_cuts = defaultdict(list)
    for cut in cuts:
        by_ep_cuts[cut["episode"]].append(cut)
    for ep, items in by_ep_cuts.items():
        items.sort(key=lambda item: item["idx"])
        for pos, cut in enumerate(items):
            prev_idx = items[pos - 1]["idx"] if pos > 0 else None
            next_idx = items[pos + 1]["idx"] if pos + 1 < len(items) else None
            next_signal = (
                items[pos + 1]["signal"] if pos + 1 < len(items) else None
            )
            cut["gap_before"] = (
                int(cut["idx"] - prev_idx) if prev_idx is not None
                else int(cut["idx"] + 1)
            )
            cut["gap_after"] = (
                int(next_idx - cut["idx"]) if next_idx is not None else None
            )
            cut["reversed_fast"] = bool(
                next_signal is not None
                and next_signal != cut["signal"]
                and cut["gap_after"] <= 2
            )
    for seg in segments:
        seg["obs"] = np.vstack(
            [np.asarray(row.obs, dtype=float) for row in seg["rows"]]
        )
    return grouped, segments, cuts


def _transition_rows(segments):
    by_ep = defaultdict(list)
    for seg in segments:
        by_ep[seg["episode"]].append(seg)
    rows = []
    for ep, segs in by_ep.items():
        segs.sort(key=lambda seg: seg["start_idx"])
        accepted = [seg for seg in segs if seg["accepted"]]
        for first, second in zip(accepted, accepted[1:]):
            between = [
                seg for seg in segs
                if first["end_idx"] < seg["end_idx"] < second["end_idx"]
            ]
            skipped = any(not seg["accepted"] for seg in between)
            obs = np.vstack(
                [np.asarray(row.obs, dtype=float) for row in first["rows"]]
            )
            nxt = np.vstack(
                [np.asarray(row.obs, dtype=float) for row in second["rows"]]
            )
            src_noise = (
                np.var(obs, axis=0, ddof=1) / len(obs)
                if len(obs) >= 2 else None
            )
            dst_noise = (
                np.var(nxt, axis=0, ddof=1) / len(nxt)
                if len(nxt) >= 2 else None
            )
            rows.append({
                "episode": int(ep),
                "start_step": int(first["rows"][0].step),
                "next_start_step": int(second["rows"][0].step),
                "src_stage": str(first["stage"]),
                "dst_stage": str(second["stage"]),
                "state": obs.mean(axis=0),
                "next": nxt.mean(axis=0),
                "std": obs.std(axis=0),
                "within_std": obs.std(axis=0),
                "next_within_std": nxt.std(axis=0),
                "src_noise_var": src_noise,
                "dst_noise_var": dst_noise,
                "action": float(np.mean([int(row.action) for row in first["rows"]])),
                "length": float(len(first["rows"])),
                "next_length": float(len(second["rows"])),
                "skipped": bool(skipped),
                "series": obs,
                "next_series": nxt,
            })
    return rows


def _safe_std(values):
    values = np.asarray(values, dtype=float)
    if values.size <= 1:
        return np.zeros(values.shape[1:] if values.ndim > 1 else (), dtype=float)
    return np.std(values, axis=0, ddof=1)


def _window_effect(items, idx, width):
    pre = items[max(0, idx - width + 1):idx + 1]
    post = items[idx + 1:idx + 1 + width]
    if not pre or not post:
        return None
    pre_obs = np.vstack([np.asarray(row.obs, dtype=float) for row in pre])
    post_obs = np.vstack([np.asarray(row.obs, dtype=float) for row in post])
    pre_mean = pre_obs.mean(axis=0)
    post_mean = post_obs.mean(axis=0)
    pre_var = (
        np.var(pre_obs, axis=0, ddof=1) if len(pre_obs) > 1
        else np.zeros(pre_mean.size)
    )
    post_var = (
        np.var(post_obs, axis=0, ddof=1) if len(post_obs) > 1
        else np.zeros(post_mean.size)
    )
    pooled = np.sqrt(
        ((len(pre_obs) - 1) * pre_var + (len(post_obs) - 1) * post_var)
        / max(len(pre_obs) + len(post_obs) - 2, 1)
    )
    diff = post_mean - pre_mean
    effect = np.abs(diff) / (pooled + 1e-8)
    se = np.sqrt(pre_var / len(pre_obs) + post_var / len(post_obs) + 1e-12)
    t_stat = np.abs(diff) / se
    return {
        "effect": effect,
        "t": np.minimum(t_stat, 20.0),
        "abs_delta": np.abs(diff),
        "pre_mean": pre_mean,
        "post_mean": post_mean,
    }


def _cut_positions(cuts):
    positions = defaultdict(set)
    for cut in cuts:
        positions[cut["episode"]].add(cut["idx"])
    return positions


def _near_cut(idx, positions, width):
    if not positions:
        return False
    return min(abs(idx - pos) for pos in positions) <= width


def _boundary_contrast(grouped, cuts):
    positions = _cut_positions(cuts)
    noncut_deltas = []
    for ep, items in grouped.items():
        for idx in range(len(items) - 1):
            if _near_cut(idx, positions.get(ep, set()), max(WINDOWS)):
                continue
            noncut_deltas.append(np.abs(
                np.asarray(items[idx].next_obs, dtype=float)
                - np.asarray(items[idx].obs, dtype=float)
            ))
    # A linear moving channel has near-zero step-delta variance.  Scale by the
    # mean absolute step instead so it still gets a meaningful weight.
    step_scale = np.mean(np.vstack(noncut_deltas), axis=0) + 1e-8
    usable = step_scale > 1e-6

    cut_deltas = []
    cut_step = []
    for cut in cuts:
        items = grouped[cut["episode"]]
        idx = cut["idx"]
        if idx + 1 >= len(items):
            continue
        delta = np.abs(
            np.asarray(items[idx].next_obs, dtype=float)
            - np.asarray(items[idx].obs, dtype=float)
        )
        cut_deltas.append(delta)
        cut_step.append(float(np.mean((delta / step_scale)[usable])))

    noncut_step = []
    for ep, items in grouped.items():
        for idx in range(len(items) - 1):
            if _near_cut(idx, positions.get(ep, set()), max(WINDOWS)):
                continue
            delta = np.abs(
                np.asarray(items[idx].next_obs, dtype=float)
                - np.asarray(items[idx].obs, dtype=float)
            )
            noncut_step.append(float(np.mean((delta / step_scale)[usable])))

    cut_step_dim = np.mean(np.vstack(cut_deltas), axis=0) / step_scale
    noncut_step_dim = np.mean(np.vstack(noncut_deltas), axis=0) / step_scale
    result = {
        "step_z": {
            "cut": float(np.mean(cut_step)) if cut_step else None,
            "noncut": float(np.mean(noncut_step)) if noncut_step else None,
            "ratio": (
                float(np.mean(cut_step) / (np.mean(noncut_step) + 1e-8))
                if cut_step and noncut_step else None
            ),
            "per_view_cut": [float(item) for item in cut_step_dim],
            "per_view_noncut": [float(item) for item in noncut_step_dim],
            "per_view_ratio": [
                float(item) for item in cut_step_dim / (noncut_step_dim + 1e-8)
            ],
        },
        "windows": {},
    }
    for width in WINDOWS:
        cut_effects = []
        noncut_effects = []
        cut_t = []
        noncut_t = []
        for cut in cuts:
            items = grouped[cut["episode"]]
            effect = _window_effect(items, cut["idx"], width)
            if effect is None:
                continue
            cut_effects.append(effect["effect"])
            cut_t.append(effect["t"])
        for ep, items in grouped.items():
            for idx in range(len(items)):
                if _near_cut(idx, positions.get(ep, set()), width):
                    continue
                effect = _window_effect(items, idx, width)
                if effect is None:
                    continue
                noncut_effects.append(effect["effect"])
                noncut_t.append(effect["t"])
        cut_effect = np.vstack(cut_effects) if cut_effects else np.zeros((0, 1))
        noncut_effect = (
            np.vstack(noncut_effects) if noncut_effects else np.zeros((0, 1))
        )
        cut_t_mat = np.vstack(cut_t) if cut_t else np.zeros((0, 1))
        noncut_t_mat = np.vstack(noncut_t) if noncut_t else np.zeros((0, 1))
        result["windows"]["w%d" % width] = {
            "cut_mean_abs_d": float(np.mean(cut_effect)),
            "noncut_mean_abs_d": float(np.mean(noncut_effect)),
            "ratio": float(
                np.mean(cut_effect) / (np.mean(noncut_effect) + 1e-8)
            ),
            "cut_mean_t": float(np.mean(cut_t_mat)),
            "noncut_mean_t": float(np.mean(noncut_t_mat)),
            "cut_sig_dim_fraction": float(np.mean(cut_t_mat > 2.0)),
            "noncut_sig_dim_fraction": float(np.mean(noncut_t_mat > 2.0)),
            "cut_weak_fraction": float(
                np.mean(np.max(cut_effect, axis=1) < 0.5)
            ),
            "cut_strong_fraction": float(
                np.mean(np.max(cut_effect, axis=1) > 1.0)
            ),
            "noncut_strong_fraction": float(
                np.mean(np.max(noncut_effect, axis=1) > 1.0)
            ),
            "per_view_cut": [float(item) for item in np.mean(cut_effect, axis=0)],
            "per_view_noncut": [float(item) for item in np.mean(noncut_effect, axis=0)],
        }
    return result


def _pair_effect(first_mean, second_mean, first_std, second_std):
    pooled = np.sqrt((first_std ** 2 + second_std ** 2) / 2.0)
    return np.abs(second_mean - first_mean) / (pooled + 1e-8)


def _pair_summary(effects):
    if not effects:
        return {"n": 0}
    matrix = np.vstack(effects)
    return {
        "n": int(matrix.shape[0]),
        "mean_abs_d": float(np.mean(matrix)),
        "median_abs_d": float(np.median(matrix)),
        "mean_max_d": float(np.mean(np.max(matrix, axis=1))),
        "dim_gt_0.5_fraction": float(np.mean(matrix > 0.5)),
        "dim_gt_1.0_fraction": float(np.mean(matrix > 1.0)),
        "weak_pair_fraction": float(np.mean(np.max(matrix, axis=1) < 0.5)),
        "strong_pair_fraction": float(np.mean(np.max(matrix, axis=1) > 1.0)),
    }


def _segment_pair_quality(segments, rows):
    boundary = []
    adjacent = []
    skipped = []
    for row in rows:
        effect = _pair_effect(
            row["state"], row["next"],
            row["within_std"], row["next_within_std"],
        )
        boundary.append(effect)
        if row["skipped"]:
            skipped.append(effect)
        else:
            adjacent.append(effect)

    within = []
    halves = []
    for seg in segments:
        if not seg["accepted"] or seg["length"] < MIN_STABILITY_ROWS:
            continue
        obs = seg["obs"]
        first = obs[0::2]
        second = obs[1::2]
        effect = _pair_effect(
            first.mean(axis=0), second.mean(axis=0),
            _safe_std(first), _safe_std(second),
        )
        within.append(effect)
        midpoint = len(obs) // 2
        first_half = obs[:midpoint]
        second_half = obs[midpoint:]
        halves.append(_pair_effect(
            first_half.mean(axis=0), second_half.mean(axis=0),
            _safe_std(first_half), _safe_std(second_half),
        ))

    random_pairs = []
    by_ep = defaultdict(list)
    for seg in segments:
        if seg["accepted"]:
            by_ep[seg["episode"]].append(seg)
    for segs in by_ep.values():
        segs.sort(key=lambda seg: seg["start_idx"])
        if len(segs) < 3:
            continue
        for i in range(len(segs)):
            for j in range(i + 2, len(segs)):
                effect = _pair_effect(
                    segs[i]["obs"].mean(axis=0),
                    segs[j]["obs"].mean(axis=0),
                    _safe_std(segs[i]["obs"]),
                    _safe_std(segs[j]["obs"]),
                )
                random_pairs.append(effect)
    return {
        "boundary_all": _pair_summary(boundary),
        "boundary_adjacent": _pair_summary(adjacent),
        "boundary_skipped": _pair_summary(skipped),
        "within_segment_pseudo": _pair_summary(within),
        "within_segment_halves": _pair_summary(halves),
        "nonadjacent_random": _pair_summary(random_pairs),
    }


def _within_segment_stability(segments):
    per_view = [[] for _ in range(6)]
    lengths = []
    for seg in segments:
        if not seg["accepted"] or seg["length"] < MIN_STABILITY_ROWS:
            continue
        obs = seg["obs"]
        n = len(obs)
        lengths.append(n)
        first = obs[0::2]
        second = obs[1::2]
        effect = _pair_effect(
            first.mean(axis=0), second.mean(axis=0),
            _safe_std(first), _safe_std(second),
        )
        time = np.arange(n, dtype=float)
        centered = time - time.mean()
        slope = (centered[:, None] * (obs - obs.mean(axis=0))).sum(axis=0)
        slope /= float(np.sum(centered ** 2)) + 1e-12
        fitted = obs.mean(axis=0) + slope[None, :] * centered[:, None]
        residual = obs - fitted
        dof = max(n - 2, 1)
        residual_var = np.sum(residual ** 2, axis=0) / dof
        se_slope = np.sqrt(
            residual_var / (float(np.sum(centered ** 2)) + 1e-12)
        )
        drift = np.abs(slope * (n - 1) / 2.0) / (se_slope + 1e-8)
        ss_total = np.sum((obs - obs.mean(axis=0)) ** 2, axis=0)
        r2 = 1.0 - np.sum(residual ** 2, axis=0) / (ss_total + 1e-8)
        midpoint = n // 2
        first_half = obs[:midpoint].mean(axis=0)
        second_half = obs[midpoint:].mean(axis=0)
        span = obs.max(axis=0) - obs.min(axis=0)
        drift_fraction = np.abs(second_half - first_half) / (span + 1e-8)
        auto = []
        for dim in range(obs.shape[1]):
            values = obs[:, dim]
            if np.std(values) < 1e-8:
                auto.append(0.0)
            else:
                auto.append(float(np.corrcoef(values[:-1], values[1:])[0, 1]))
        for dim in range(obs.shape[1]):
            per_view[dim].append({
                "effect": float(effect[dim]),
                "drift_z": float(min(drift[dim], 20.0)),
                "autocorr": float(auto[dim]),
                "within_std": float(np.std(obs[:, dim], ddof=1)),
                "linear_r2": float(np.clip(r2[dim], 0.0, 1.0)),
                "drift_fraction": float(drift_fraction[dim]),
            })
    views = []
    for dim, items in enumerate(per_view):
        views.append({
            "view": dim,
            "segments": len(items),
            "mean_within_std": float(np.mean([i["within_std"] for i in items])) if items else None,
            "mean_half_effect": float(np.mean([i["effect"] for i in items])) if items else None,
            "mean_drift_z": float(np.mean([i["drift_z"] for i in items])) if items else None,
            "drift_z_gt2_fraction": float(np.mean([i["drift_z"] > 2 for i in items])) if items else None,
            "mean_autocorr": float(np.mean([i["autocorr"] for i in items])) if items else None,
            "mean_linear_r2": float(np.mean([i["linear_r2"] for i in items])) if items else None,
            "mean_drift_fraction": float(np.mean([i["drift_fraction"] for i in items])) if items else None,
        })
    return {
        "segments": len(lengths),
        "mean_length": float(np.mean(lengths)) if lengths else None,
        "views": views,
    }


def _reliability(segments):
    means = []
    noise = []
    lengths = []
    for seg in segments:
        if not seg["accepted"]:
            continue
        obs = seg["obs"]
        n = len(obs)
        means.append(obs.mean(axis=0))
        lengths.append(n)
        if n >= 2:
            noise.append(np.var(obs, axis=0, ddof=1) / n)
        else:
            noise.append(None)
    if not means:
        return {}
    means = np.vstack(means)
    fallback = np.median(
        np.vstack([item for item in noise if item is not None]), axis=0,
    ) if any(item is not None for item in noise) else np.zeros(means.shape[1])
    noise_matrix = np.vstack([
        fallback if item is None else item for item in noise
    ])
    between = np.var(means, axis=0)
    noise_mean = np.mean(noise_matrix, axis=0)
    icc = np.clip((between - noise_mean) / (between + 1e-8), 0.0, 1.0)

    sigma2 = []
    for seg in segments:
        if not seg["accepted"] or seg["length"] < MIN_STABILITY_ROWS:
            continue
        obs = seg["obs"]
        first = obs[0::2]
        second = obs[1::2]
        diff = second.mean(axis=0) - first.mean(axis=0)
        denominator = 1.0 / len(first) + 1.0 / len(second)
        sigma2.append(diff ** 2 / denominator)
    if sigma2:
        sigma2 = np.mean(np.vstack(sigma2), axis=0)
        lengths_arr = np.asarray(lengths, dtype=float)
        noise_split = np.mean(
            sigma2[None, :] / np.maximum(lengths_arr[:, None], 1.0), axis=0,
        )
        icc_split = np.clip(
            (between - noise_split) / (between + 1e-8), 0.0, 1.0,
        )
    else:
        sigma2 = None
        noise_split = np.zeros_like(between)
        icc_split = np.zeros_like(between)
    return {
        "segments": int(means.shape[0]),
        "mean_length": float(np.mean(lengths)),
        "between_var": [float(item) for item in between],
        "noise_var": [float(item) for item in noise_mean],
        "noise_split_var": [float(item) for item in noise_split],
        "noise_ratio": [float(item) for item in noise_mean / (between + 1e-8)],
        "icc": [float(item) for item in icc],
        "icc_split": [float(item) for item in icc_split],
    }


def _between_segment_autocorr(rows):
    values = []
    for dim in range(6):
        first = np.asarray([row["state"][dim] for row in rows], dtype=float)
        second = np.asarray([row["next"][dim] for row in rows], dtype=float)
        if np.std(first) < 1e-8 or np.std(second) < 1e-8:
            values.append(0.0)
        else:
            values.append(float(np.corrcoef(first, second)[0, 1]))
    return [float(item) for item in values]


def _design(rows, spec, src_labels, dst_labels):
    columns = []
    if spec["state"]:
        columns.append(np.vstack([row["state"] for row in rows]))
    if spec["action"]:
        columns.append(np.asarray([[row["action"]] for row in rows], dtype=float))
    if spec["src_stage"]:
        onehot = np.zeros((len(rows), len(src_labels)), dtype=float)
        index = {label: pos for pos, label in enumerate(src_labels)}
        for row_pos, row in enumerate(rows):
            col = index.get(str(row["src_stage"]))
            if col is not None:
                onehot[row_pos, col] = 1.0
        columns.append(onehot)
    if spec["dst_stage"]:
        onehot = np.zeros((len(rows), len(dst_labels)), dtype=float)
        index = {label: pos for pos, label in enumerate(dst_labels)}
        for row_pos, row in enumerate(rows):
            col = index.get(str(row["dst_stage"]))
            if col is not None:
                onehot[row_pos, col] = 1.0
        columns.append(onehot)
    if not columns:
        return np.zeros((len(rows), 0), dtype=float)
    return np.column_stack(columns)


def _ridge_fit(X, Y, alpha=RIDGE):
    mean_x = X.mean(axis=0, keepdims=True) if X.size else np.zeros((1, 0))
    mean_y = Y.mean(axis=0, keepdims=True)
    if not X.size:
        return mean_x, mean_y, np.zeros((0, Y.shape[1]))
    Xc = X - mean_x
    Yc = Y - mean_y
    gram = Xc.T @ Xc + alpha * np.eye(X.shape[1])
    weights = np.linalg.solve(gram, Xc.T @ Yc)
    return mean_x, mean_y, weights


def _ridge_predict(model, X):
    mean_x, mean_y, weights = model
    if not X.size:
        return np.repeat(mean_y, len(X), axis=0)
    return (X - mean_x) @ weights + mean_y


MODEL_SPECS = {
    "mean": {"state": False, "action": False, "src_stage": False, "dst_stage": False, "persistence": False},
    "persistence": {"state": True, "action": False, "src_stage": False, "dst_stage": False, "persistence": True},
    "action_only": {"state": False, "action": True, "src_stage": False, "dst_stage": False, "persistence": False},
    "state": {"state": True, "action": False, "src_stage": False, "dst_stage": False, "persistence": False},
    "state_action": {"state": True, "action": True, "src_stage": False, "dst_stage": False, "persistence": False},
    "state_stage": {"state": True, "action": False, "src_stage": True, "dst_stage": False, "persistence": False},
    "state_action_stage": {"state": True, "action": True, "src_stage": True, "dst_stage": False, "persistence": False},
    "state_action_dst_oracle": {"state": True, "action": True, "src_stage": True, "dst_stage": True, "persistence": False},
}


def _evaluate_models(rows, seeds):
    src_labels = sorted({str(row["src_stage"]) for row in rows})
    dst_labels = sorted({str(row["dst_stage"]) for row in rows})
    per_seed = defaultdict(dict)
    per_dim = defaultdict(list)
    floors = []
    for seed in seeds:
        train, val, test = _split(rows, seed=seed)
        train_y = np.vstack([row["next"] for row in train])
        actual = np.vstack([row["next"] for row in test])
        train_var = np.var(train_y, axis=0) + 1e-8
        for name, spec in MODEL_SPECS.items():
            if spec.get("persistence"):
                pred = np.vstack([row["state"] for row in test])
            else:
                X_train = _design(train, spec, src_labels, dst_labels)
                X_test = _design(test, spec, src_labels, dst_labels)
                model = _ridge_fit(X_train, train_y)
                pred = _ridge_predict(model, X_test)
            error = (pred - actual) ** 2
            values = np.mean(error, axis=0) / train_var
            per_seed[name][seed] = float(np.mean(values))
            per_dim[name].append(values)
        fallback = [
            row.get("dst_noise_var") for row in train
            if row.get("dst_noise_var") is not None
        ]
        fallback = (
            np.median(np.vstack(fallback), axis=0)
            if fallback else np.zeros(actual.shape[1])
        )
        target_noise = np.vstack([
            fallback if row.get("dst_noise_var") is None
            else row["dst_noise_var"] for row in test
        ])
        floor = np.mean(target_noise, axis=0) / train_var
        floors.append(float(np.mean(floor)))
    summaries = {}
    for name in MODEL_SPECS:
        values = np.asarray(list(per_seed[name].values()), dtype=float)
        dims = np.mean(np.vstack(per_dim[name]), axis=0)
        summaries[name] = {
            "nmse": float(np.mean(values)),
            "std": float(np.std(values)),
            "per_view": [float(item) for item in dims],
        }
    gains = {}
    for first, second in (
        ("state_action", "state"),
        ("state_action_stage", "state_action"),
        ("state_action_dst_oracle", "state_action_stage"),
        ("state_action", "persistence"),
    ):
        diff = np.asarray([
            per_seed[first][seed] - per_seed[second][seed] for seed in seeds
        ])
        gains["%s_minus_%s" % (first, second)] = {
            "mean": float(np.mean(diff)),
            "std": float(np.std(diff)),
            "improved_seeds": int(np.sum(diff < 0)),
            "seeds": int(len(diff)),
        }
    return {
        "seeds": list(seeds),
        "models": summaries,
        "gains": gains,
        "noise_floor_nmse": float(np.mean(floors)),
        "noise_floor_std": float(np.std(floors)),
    }


def _match_events(reference, predicted, tolerance):
    by_ep = defaultdict(list)
    for event in reference:
        by_ep[event["episode"]].append(event)
    used = set()
    matched = []
    for event in sorted(predicted, key=lambda item: (item["episode"], item["step"])):
        candidates = [
            ref for ref in by_ep.get(event["episode"], [])
            if id(ref) not in used
            and abs(int(ref["step"]) - int(event["step"])) <= tolerance
        ]
        if not candidates:
            continue
        best = min(candidates, key=lambda ref: abs(int(ref["step"]) - int(event["step"])))
        used.add(id(best))
        matched.append((best, event))
    precision = len(matched) / max(len(predicted), 1)
    recall = len(matched) / max(len(reference), 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    signal = (
        float(np.mean([a["signal"] == b["signal"] for a, b in matched]))
        if matched else 0.0
    )
    jitter = (
        float(np.mean([abs(a["step"] - b["step"]) for a, b in matched]))
        if matched else None
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "signal_match": float(signal),
        "mean_jitter": jitter,
        "matched": len(matched),
    }


def _refit_reproducibility(replay, reference_events, reference_admitted):
    grouped = _group(replay)
    episodes = sorted(grouped)
    reports = []
    for seed in range(N_REFITS):
        rng = np.random.RandomState(seed)
        shuffled = list(episodes)
        rng.shuffle(shuffled)
        train_eps = set(shuffled[:max(1, int(0.7 * len(shuffled)))])
        subset = [
            row for row in replay if int(row.episode) in train_eps
        ]
        bridge = StageBridge(min_separation=0.1, min_support=2)
        bridge.fit(subset)
        events = _detect_events(bridge, replay)
        matches = {
            "tol%d" % tol: _match_events(reference_events, events, tol)
            for tol in (0, 1, 2, 3, 5)
        }
        admitted = set(bridge.admitted)
        union = admitted | set(reference_admitted)
        reports.append({
            "seed": seed,
            "admitted": sorted(admitted),
            "regime_pred": (
                None if bridge._regime_pred is None
                else [int(bridge._regime_pred[0]), bool(bridge._regime_pred[1]), float(bridge._regime_pred[2])]
            ),
            "cuts": len(events),
            "admitted_jaccard": float(len(admitted & set(reference_admitted)) / max(len(union), 1)),
            "matches": matches,
        })
        print(
            "refit seed=%d admitted=%s threshold=%s cuts=%d f1@2=%.3f"
            % (
                seed, sorted(admitted),
                None if bridge._regime_pred is None else round(bridge._regime_pred[2], 4),
                len(events), matches["tol2"]["f1"],
            ),
            flush=True,
        )
    summary = {}
    for tol in (0, 1, 2, 3, 5):
        key = "tol%d" % tol
        summary[key] = {
            "f1": float(np.mean([r["matches"][key]["f1"] for r in reports])),
            "f1_std": float(np.std([r["matches"][key]["f1"] for r in reports])),
            "precision": float(np.mean([r["matches"][key]["precision"] for r in reports])),
            "recall": float(np.mean([r["matches"][key]["recall"] for r in reports])),
            "signal_match": float(np.mean([r["matches"][key]["signal_match"] for r in reports])),
            "mean_jitter": float(np.mean([
                r["matches"][key]["mean_jitter"] for r in reports
                if r["matches"][key]["mean_jitter"] is not None
            ])),
        }
    summary["admitted_jaccard"] = float(np.mean([
        r["admitted_jaccard"] for r in reports
    ]))
    summary["fits"] = reports
    return summary


def _stage_matrix(rows, key="dst_stage"):
    pairs = Counter((row["src_stage"], row[key]) for row in rows)
    sources = sorted({row["src_stage"] for row in rows})
    targets = sorted({row[key] for row in rows})
    matrix = {
        src: {dst: int(pairs.get((src, dst), 0)) for dst in targets}
        for src in sources
    }
    totals = {src: sum(matrix[src].values()) for src in sources}
    probabilities = {
        src: {
            dst: float(matrix[src][dst] / max(totals[src], 1))
            for dst in targets
        }
        for src in sources
    }
    majority = sum(max(matrix[src].values()) for src in sources)
    alternate = 0
    for row in rows:
        src = row["src_stage"]
        expected = (
            "regime_enter" if src == "start"
            else "regime_exit" if src == "regime_enter"
            else "regime_enter" if src == "regime_exit"
            else None
        )
        alternate += int(row["dst_stage"] == expected)
    return {
        "pairs": [{"src": a, "dst": b, "count": int(c)} for (a, b), c in sorted(pairs.items())],
        "matrix": matrix,
        "probabilities": probabilities,
        "majority_by_source_accuracy": float(majority / max(len(rows), 1)),
        "alternate_rule_accuracy": float(alternate / max(len(rows), 1)),
        "rows": len(rows),
    }


def _stage_classifier(rows, seeds):
    src_labels = sorted({str(row["src_stage"]) for row in rows})
    dst_labels = sorted({str(row["dst_stage"]) for row in rows})
    dst_index = {label: pos for pos, label in enumerate(dst_labels)}
    reports = []
    for seed in seeds:
        train, val, test = _split(rows, seed=seed)
        X_train = np.column_stack([
            np.vstack([row["state"] for row in train]),
            np.asarray([[row["action"]] for row in train], dtype=float),
            _design(train, {"state": False, "action": False, "src_stage": True, "dst_stage": False, "persistence": False}, src_labels, dst_labels),
        ])
        Y_train = np.zeros((len(train), len(dst_labels)), dtype=float)
        for pos, row in enumerate(train):
            Y_train[pos, dst_index[row["dst_stage"]]] = 1.0
        X_test = np.column_stack([
            np.vstack([row["state"] for row in test]),
            np.asarray([[row["action"]] for row in test], dtype=float),
            _design(test, {"state": False, "action": False, "src_stage": True, "dst_stage": False, "persistence": False}, src_labels, dst_labels),
        ])
        model = _ridge_fit(X_train, Y_train)
        pred = np.argmax(_ridge_predict(model, X_test), axis=1)
        actual = np.asarray([dst_index[row["dst_stage"]] for row in test])
        classifier = float(np.mean(pred == actual))
        alternate = float(np.mean([
            row["dst_stage"] == (
                "regime_enter" if row["src_stage"] == "start"
                else "regime_exit" if row["src_stage"] == "regime_enter"
                else "regime_enter"
            ) for row in test
        ]))
        majority_map = {}
        for src in src_labels:
            subset = [row for row in train if row["src_stage"] == src]
            if subset:
                majority_map[src] = Counter(
                    row["dst_stage"] for row in subset
                ).most_common(1)[0][0]
        majority = float(np.mean([
            row["dst_stage"] == majority_map.get(row["src_stage"], dst_labels[0])
            for row in test
        ]))
        reports.append({
            "seed": seed,
            "classifier": classifier,
            "alternate": alternate,
            "majority_source": majority,
        })
    return {
        "classifier_mean": float(np.mean([r["classifier"] for r in reports])),
        "classifier_std": float(np.std([r["classifier"] for r in reports])),
        "alternate_mean": float(np.mean([r["alternate"] for r in reports])),
        "alternate_std": float(np.std([r["alternate"] for r in reports])),
        "majority_source_mean": float(np.mean([r["majority_source"] for r in reports])),
        "majority_source_std": float(np.std([r["majority_source"] for r in reports])),
        "fits": reports,
    }


def _random_rows(replay, counts, rng):
    grouped = _group(replay)
    rows = []
    for ep, items in grouped.items():
        requested = int(counts.get(ep, 0))
        requested = min(requested, max(0, len(items) - 2))
        if requested:
            positions = sorted(
                rng.choice(np.arange(1, len(items)), size=requested, replace=False)
            )
        else:
            positions = []
        pieces = []
        start = 0
        for pos in positions:
            pieces.append((start, int(pos)))
            start = int(pos) + 1
        if start < len(items):
            pieces.append((start, len(items) - 1))
        accepted = [
            (a, b) for a, b in pieces if b - a + 1 >= 2
        ]
        for index in range(len(accepted) - 1):
            first_a, first_b = accepted[index]
            second_a, second_b = accepted[index + 1]
            obs = np.vstack([
                np.asarray(row.obs, dtype=float)
                for row in items[first_a:first_b + 1]
            ])
            nxt = np.vstack([
                np.asarray(row.obs, dtype=float)
                for row in items[second_a:second_b + 1]
            ])
            rows.append({
                "episode": int(ep),
                "state": obs.mean(axis=0),
                "next": nxt.mean(axis=0),
                "action": float(np.mean([
                    int(row.action) for row in items[first_a:first_b + 1]
                ])),
                "src_stage": "random",
                "dst_stage": "random",
                "std": obs.std(axis=0),
                "within_std": obs.std(axis=0),
                "next_within_std": nxt.std(axis=0),
                "length": float(first_b - first_a + 1),
                "next_length": float(second_b - second_a + 1),
                "src_noise_var": None,
                "dst_noise_var": (
                    np.var(nxt, axis=0, ddof=1) / len(nxt)
                    if len(nxt) >= 2 else None
                ),
                "skipped": False,
            })
    return rows


def _eval_simple(rows, models=("state", "state_action"), seed=0):
    train, val, test = _split(rows, seed=seed)
    train_y = np.vstack([row["next"] for row in train])
    actual = np.vstack([row["next"] for row in test])
    train_var = np.var(train_y, axis=0) + 1e-8
    result = {}
    for name in models:
        spec = MODEL_SPECS[name]
        X_train = _design(train, spec, ["random"], ["random"])
        X_test = _design(test, spec, ["random"], ["random"])
        model = _ridge_fit(X_train, train_y)
        pred = _ridge_predict(model, X_test)
        per_dim = np.mean((pred - actual) ** 2, axis=0) / train_var
        result[name] = {
            "nmse": float(np.mean(per_dim)),
            "per_view": [float(item) for item in per_dim],
        }
    return result


def _binned_nmse(rows, key, bins, seed=0):
    train, val, test = _split(rows, seed=seed)
    train_y = np.vstack([row["next"] for row in train])
    actual = np.vstack([row["next"] for row in test])
    train_var = np.var(train_y, axis=0) + 1e-8
    spec = MODEL_SPECS["state_action"]
    src_labels = sorted({str(row["src_stage"]) for row in rows})
    dst_labels = sorted({str(row["dst_stage"]) for row in rows})
    model = _ridge_fit(_design(train, spec, src_labels, dst_labels), train_y)
    pred = _ridge_predict(model, _design(test, spec, src_labels, dst_labels))
    per_row = np.mean(((pred - actual) ** 2) / train_var[None, :], axis=1)
    values = np.asarray([float(row[key]) for row in test], dtype=float)
    reports = []
    for low, high in bins:
        mask = (values >= low) & (values < high)
        reports.append({
            "low": float(low),
            "high": None if high >= 1e8 else float(high),
            "rows": int(np.sum(mask)),
            "nmse": float(np.mean(per_row[mask])) if np.any(mask) else None,
        })
    return reports


def _stats(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "median": float(np.median(values)),
        "n": int(values.size),
    }


def main():
    bridge, replay = _collect_bridge()
    grouped, segments, cuts = _collect_structure(bridge, replay)
    rows = _transition_rows(segments)
    non_skipped = [row for row in rows if not row["skipped"]]
    width = int(bridge._obs_dim)
    accepted = [seg for seg in segments if seg["accepted"]]
    all_lengths = np.asarray([seg["length"] for seg in segments if not seg["trailing"]])
    accepted_lengths = np.asarray([seg["length"] for seg in accepted])
    cut_counts = Counter(cut["episode"] for cut in cuts)
    cut_gaps = np.asarray([cut["gap_before"] for cut in cuts])

    print(
        "frames=%d episodes=%d segments=%d cuts=%d transitions=%d non_skipped=%d"
        % (len(replay), len(grouped), len(segments), len(cuts), len(rows), len(non_skipped)),
        flush=True,
    )
    print(
        "admitted=%s regime_pred=%s"
        % (sorted(bridge.admitted), bridge._regime_pred),
        flush=True,
    )
    print(
        "segment_length mean=%.2f median=%.1f p90=%.1f max=%d; short<=2=%.3f <=5=%.3f"
        % (
            float(np.mean(all_lengths)), float(np.median(all_lengths)),
            float(np.percentile(all_lengths, 90)), int(np.max(all_lengths)),
            float(np.mean(all_lengths <= 2)), float(np.mean(all_lengths <= 5)),
        ),
        flush=True,
    )
    print(
        "cuts_per_episode=%s; gap<=2=%.3f <=5=%.3f; reversed_fast=%.3f"
        % (
            dict(Counter(cut_counts.values())),
            float(np.mean(cut_gaps <= 2)), float(np.mean(cut_gaps <= 5)),
            float(np.mean([cut["reversed_fast"] for cut in cuts])),
        ),
        flush=True,
    )
    print(
        "transitions src=%s dst=%s skipped=%d"
        % (
            dict(Counter(row["src_stage"] for row in rows)),
            dict(Counter(row["dst_stage"] for row in rows)),
            sum(row["skipped"] for row in rows),
        ),
        flush=True,
    )

    contrast = _boundary_contrast(grouped, cuts)
    pairs = _segment_pair_quality(segments, rows)
    stability = _within_segment_stability(segments)
    reliability = _reliability(segments)
    between_autocorr = _between_segment_autocorr(rows)

    windows = _window_segments(replay)
    for row in windows:
        nxt = np.asarray(row["next_series"], dtype=float)
        row["next_within_std"] = nxt.std(axis=0)
        row["dst_noise_var"] = (
            np.var(nxt, axis=0, ddof=1) / len(nxt)
            if len(nxt) >= 2 else None
        )
    window_reliability = _reliability([
        {
            "accepted": True,
            "length": len(row["series"]),
            "obs": np.asarray(row["series"], dtype=float),
        }
        for row in windows
    ])
    window_stability = _within_segment_stability([
        {
            "accepted": True,
            "length": len(row["series"]),
            "obs": np.asarray(row["series"], dtype=float),
        }
        for row in windows
    ])

    print("\nboundary_contrast", flush=True)
    print(json.dumps(contrast, indent=2), flush=True)
    print("\npair_quality", flush=True)
    print(json.dumps(pairs, indent=2), flush=True)
    print("\nwithin_segment_stability", flush=True)
    print(json.dumps(stability, indent=2), flush=True)
    print("\nreliability", flush=True)
    print(json.dumps(reliability, indent=2), flush=True)
    print("between_segment_autocorr", between_autocorr, flush=True)

    print("\nbasic_transition_cuts", flush=True)
    basic_cuts = _evaluate_models(rows, range(N_SPLITS))
    print(json.dumps(basic_cuts, indent=2), flush=True)
    print("\nbasic_transition_cuts_nonskipped", flush=True)
    basic_nonskipped = _evaluate_models(non_skipped, range(N_SPLITS))
    print(json.dumps(basic_nonskipped, indent=2), flush=True)
    print("\ncut_transition_by_segment_length", flush=True)
    length_bins = _binned_nmse(
        rows, "length", [(2, 4), (4, 7), (7, 13), (13, 1e9)],
    )
    target_length_bins = _binned_nmse(
        rows, "next_length", [(2, 4), (4, 7), (7, 13), (13, 1e9)],
    )
    print(json.dumps({
        "source_length": length_bins,
        "target_length": target_length_bins,
    }, indent=2), flush=True)
    print("\nbasic_transition_windows", flush=True)
    basic_windows = _evaluate_models(windows, range(N_SPLITS))
    print(json.dumps(basic_windows, indent=2), flush=True)

    random_reports = []
    random_row_sets = []
    for seed in range(N_RANDOM):
        rng = np.random.RandomState(1000 + seed)
        random_rows = _random_rows(replay, cut_counts, rng)
        random_row_sets.append(random_rows)
        random_reports.append(_eval_simple(random_rows))
    print("\nrandom_boundaries", flush=True)
    random_summary = {
        "trials": N_RANDOM,
        "transitions_mean": float(np.mean([len(rows) for rows in random_row_sets])),
        "state": {
            "nmse": float(np.mean([r["state"]["nmse"] for r in random_reports])),
            "std": float(np.std([r["state"]["nmse"] for r in random_reports])),
        },
        "state_action": {
            "nmse": float(np.mean([r["state_action"]["nmse"] for r in random_reports])),
            "std": float(np.std([r["state_action"]["nmse"] for r in random_reports])),
        },
    }
    print(json.dumps(random_summary, indent=2), flush=True)

    print("\nrefit_reproducibility", flush=True)
    reproducibility = _refit_reproducibility(
        replay, cuts, sorted(bridge.admitted),
    )
    print(json.dumps(reproducibility, indent=2), flush=True)

    print("\nstage_transition", flush=True)
    stage_all = _stage_matrix(rows)
    stage_nonskipped = _stage_matrix(non_skipped)
    stage_clf = _stage_classifier(rows, range(N_SPLITS))
    print(json.dumps({
        "all": stage_all,
        "nonskipped": stage_nonskipped,
        "classifier": stage_clf,
    }, indent=2), flush=True)

    report = {
        "data": {
            "frames": len(replay),
            "episodes": len(grouped),
            "segments": len(segments),
            "accepted_segments": len(accepted),
            "cuts": len(cuts),
            "transitions": len(rows),
            "non_skipped_transitions": len(non_skipped),
            "admitted": sorted(bridge.admitted),
            "regime_pred": (
                None if bridge._regime_pred is None
                else [int(bridge._regime_pred[0]), bool(bridge._regime_pred[1]), float(bridge._regime_pred[2])]
            ),
            "signal_counts": dict(Counter(cut["signal"] for cut in cuts)),
            "segment_length": {
                "all": _stats(all_lengths),
                "accepted": _stats(accepted_lengths),
                "short_le2_fraction": float(np.mean(all_lengths <= 2)),
                "short_le5_fraction": float(np.mean(all_lengths <= 5)),
            },
            "cut_gap": {
                "all": _stats(cut_gaps),
                "le1_fraction": float(np.mean(cut_gaps <= 1)),
                "le2_fraction": float(np.mean(cut_gaps <= 2)),
                "le3_fraction": float(np.mean(cut_gaps <= 3)),
                "le5_fraction": float(np.mean(cut_gaps <= 5)),
                "reversed_fast_fraction": float(np.mean([cut["reversed_fast"] for cut in cuts])),
            },
            "cuts_per_episode": {str(k): int(v) for k, v in sorted(Counter(cut_counts.values()).items())},
            "episodes_with_transitions": len({row["episode"] for row in rows}),
        },
        "boundary_contrast": contrast,
        "pair_quality": pairs,
        "within_segment_stability": {
            "cuts": stability,
            "windows": window_stability,
        },
        "reliability": {
            "cuts": reliability,
            "windows": window_reliability,
        },
        "between_segment_autocorr": between_autocorr,
        "transition": {
            "cuts": basic_cuts,
            "cuts_nonskipped": basic_nonskipped,
            "windows": basic_windows,
            "random_boundaries": random_summary,
            "by_segment_length": {
                "source": length_bins,
                "target": target_length_bins,
            },
        },
        "reproducibility": reproducibility,
        "stage_transition": {
            "all": stage_all,
            "nonskipped": stage_nonskipped,
            "classifier": stage_clf,
        },
    }
    out = ROOT / "results" / "highlevel_boundary_quality.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
