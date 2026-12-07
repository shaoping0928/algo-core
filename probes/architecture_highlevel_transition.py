"""Learn and audit a context-free high-level transition model.

High-level state is a condensation of low-level observation features over a
stage segment (currently the segment mean).  A transition predicts the next
segment's mean from the current segment's mean and a high-level action summary
(the segment's flap rate).  Candidate feature subsets are ranked by held-out
one-step transition error, feature stability and support, not by success/lift.

The probe is read-only: it never writes into the planner or the default stack.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.arch import SystemConfig, build_search_system
from core.arch.stage_bridge import StageBridge
from core.arch.types import Transition
from core.arch.world import connect_world
from core.legacy.env.flappy import Flappy
from probes.architecture_flappy_compare import train_factory

FRAMES = 12000
CAP = 500
MAX_SUBSET = 3
RIDGE = 1e-2
TERMINAL = ("done", "pain")
WINDOW = 20


def _collect_bridge(min_cut_gap=1):
    rng = np.random.RandomState(0)
    rows = []
    episode = 0
    while len(rows) < FRAMES:
        env = connect_world(Flappy(10000 + episode, max_t=1000))
        obs = env.reset()
        for step in range(CAP):
            if rng.rand() < 0.25:
                action = int(rng.randint(2))
            else:
                action = int(obs[3] > 0.02)
            next_obs, signal, done = env.step(action)
            rows.append(Transition(
                obs=np.asarray(obs, dtype=float),
                action=action,
                next_obs=np.asarray(next_obs, dtype=float),
                signal=signal,
                episode=episode,
                step=step,
            ))
            obs = next_obs
            if done or len(rows) >= FRAMES:
                break
        episode += 1
    bridge = StageBridge(
        min_separation=0.1, min_support=2, min_cut_gap=min_cut_gap,
    )
    bridge.fit(rows)
    return bridge, rows


def _window_segments(rows, window=WINDOW):
    grouped = {}
    for row in rows:
        grouped.setdefault(int(row.episode), []).append(row)
    transitions = []
    for episode, items in grouped.items():
        items = sorted(items, key=lambda row: int(row.step))
        chunks = [
            items[start:start + window]
            for start in range(0, len(items) - window + 1, window)
        ]
        for first, second in zip(chunks, chunks[1:]):
            obs = np.vstack([np.asarray(row.obs, dtype=float) for row in first])
            nxt = np.vstack([np.asarray(row.obs, dtype=float) for row in second])
            actions = np.asarray([int(row.action) for row in first], dtype=float)
            transitions.append({
                "episode": int(episode),
                "start_step": int(first[0].step),
                "next_start_step": int(second[0].step),
                "src_stage": "window",
                "dst_stage": "window",
                "state": obs.mean(axis=0),
                "next": nxt.mean(axis=0),
                "first": obs[0],
                "last": obs[-1],
                "min": obs.min(axis=0),
                "max": obs.max(axis=0),
                "std": obs.std(axis=0),
                "series": obs.copy(),
                "next_series": nxt.copy(),
                "action": float(actions.mean()),
                "length": float(len(first)),
                "within_std": obs.std(axis=0),
            })
    return transitions


def _segments(bridge, replay):
    grouped = {}
    for row in replay:
        grouped.setdefault(int(row.episode), []).append(row)
    segments = []
    for episode, items in grouped.items():
        items = sorted(items, key=lambda row: int(row.step))
        current = []
        current_stage = "start"
        last_cut_step = None
        for step_index, row in enumerate(items):
            current.append(row)
            obs = np.asarray(row.obs, dtype=float).reshape(-1)
            nobs = np.asarray(row.next_obs, dtype=float).reshape(-1)
            sigs = bridge._detect_signals(obs, nobs, row.signal)
            hit_signals = bridge._gate_cut_signals(
                sigs, step_index, last_cut_step,
            )
            hits = [
                sig for sig in hit_signals
                if sig in bridge.admitted and sig not in TERMINAL
            ]
            if hits:
                if len(current) >= 2:
                    segments.append((
                        episode, current, current_stage, hits[0],
                    ))
                current = []
                current_stage = hits[0]
                last_cut_step = step_index
        # Deliberately do not append a trailing partial segment: it has no cut
        # and would mix two different high-level states.
    transitions = []
    by_episode = {}
    for episode, rows, start_stage, end_stage in segments:
        by_episode.setdefault(episode, []).append(
            (rows, start_stage, end_stage),
        )
    for episode, rows_list in by_episode.items():
        rows_list.sort(key=lambda item: int(item[0][0].step))
        for first_meta, second_meta in zip(rows_list, rows_list[1:]):
            first, src_stage, _ = first_meta
            # ``second_meta`` is (rows, start_stage, end_stage); the
            # destination is the second segment's start stage.  Using its end
            # signal would shift every destination label by one boundary.
            second, dst_stage, _ = second_meta
            obs = np.vstack([np.asarray(row.obs, dtype=float) for row in first])
            nxt = np.vstack([np.asarray(row.obs, dtype=float) for row in second])
            actions = np.asarray([int(row.action) for row in first], dtype=float)
            transitions.append({
                "episode": int(episode),
                "start_step": int(first[0].step),
                "next_start_step": int(second[0].step),
                "src_stage": str(src_stage),
                "dst_stage": str(dst_stage),
                "state": obs.mean(axis=0),
                "next": nxt.mean(axis=0),
                "first": obs[0],
                "last": obs[-1],
                "min": obs.min(axis=0),
                "max": obs.max(axis=0),
                "std": obs.std(axis=0),
                "series": obs.copy(),
                "next_series": nxt.copy(),
                "action": float(actions.mean()),
                "length": float(len(first)),
                "within_std": obs.std(axis=0),
            })
    return transitions


def _split(transitions, seed=0):
    episodes = sorted({row["episode"] for row in transitions})
    rng = np.random.RandomState(seed)
    rng.shuffle(episodes)
    cut = max(1, int(0.7 * len(episodes)))
    train_eps = set(episodes[:cut])
    train = [row for row in transitions if row["episode"] in train_eps]
    test = [row for row in transitions if row["episode"] not in train_eps]
    return train, test


def _ridge_fit(X, Y, alpha=RIDGE):
    mean_x = X.mean(axis=0, keepdims=True)
    mean_y = Y.mean(axis=0, keepdims=True)
    Xc = X - mean_x
    Yc = Y - mean_y
    gram = Xc.T @ Xc + alpha * np.eye(X.shape[1])
    weights = np.linalg.solve(gram, Xc.T @ Yc)
    return mean_x, mean_y, weights


def _predict(model, X):
    mean_x, mean_y, weights = model
    return (X - mean_x) @ weights + mean_y


def _evaluate(train, test, dims, target_dims=None, use_action=True):
    target_dims = tuple(dims) if target_dims is None else tuple(target_dims)

    def matrix(rows, key, selected):
        cols = [np.asarray(row[key], dtype=float)[list(selected)] for row in rows]
        state = np.vstack(cols)
        if not use_action:
            return state
        action = np.asarray([[row["action"]] for row in rows], dtype=float)
        return np.hstack([state, action])

    X_train = matrix(train, "state", dims)
    Y_train = matrix(train, "next", target_dims)
    X_test = matrix(test, "state", dims)
    Y_test = matrix(test, "next", target_dims)
    model = _ridge_fit(X_train, Y_train)
    pred = _predict(model, X_test)
    residual = Y_test - pred
    var = np.var(Y_train, axis=0) + 1e-8
    nmse = float(np.mean(np.mean(residual ** 2, axis=0) / var))
    mae = float(np.mean(np.abs(residual)))
    return nmse, mae, residual, Y_test


def _stability(train, dims):
    values = []
    for row in train:
        within = float(np.mean(row["within_std"][list(dims)]))
        values.append(within)
    # Between-segment spread of the condensed feature.
    between = float(np.mean(np.std(
        np.vstack([row["state"][list(dims)] for row in train]), axis=0,
    )))
    return float(np.mean(values) / (between + 1e-8))


def _context_leakage(train, test, dims, residual):
    width = int(np.asarray(test[0]["state"], dtype=float).size)
    omitted = [col for col in range(width) if col not in dims]
    # The residual mean over predicted dims, against omitted low-level means.
    score = residual.mean(axis=1)
    leaks = []
    for col in omitted:
        context = np.asarray([row["state"][col] for row in test], dtype=float)
        if np.std(context) < 1e-8:
            continue
        corr = float(np.corrcoef(score, context)[0, 1])
        if np.isfinite(corr):
            leaks.append((abs(corr), col, corr))
    leaks.sort(reverse=True)
    return leaks[:3]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-subset", type=int, default=MAX_SUBSET)
    args = parser.parse_args()
    bridge, replay = _collect_bridge()
    transitions = _segments(bridge, replay)
    segmentation = "cuts"
    if len(transitions) < 20:
        transitions = _window_segments(replay)
        segmentation = "windows"
    print(
        "collected transitions=%d segmentation=%s admitted=%s episodes=%d"
        % (
            len(transitions), segmentation, sorted(bridge.admitted),
            len({row["episode"] for row in transitions}),
        ),
        flush=True,
    )
    if len(transitions) < 8:
        print("not enough transitions for a held-out audit", flush=True)
        return
    train, test = _split(transitions)
    print("train=%d test=%d" % (len(train), len(test)), flush=True)
    width = int(bridge._obs_dim)
    full_dims = tuple(range(width))
    full_nmse, full_mae, full_residual, _ = _evaluate(
        train, test, full_dims,
    )
    no_action_nmse, _, _, _ = _evaluate(train, test, full_dims, use_action=False)
    print(
        "segments=%d transitions=%d train=%d test=%d admitted=%s"
        % (
            len(transitions) + 1, len(transitions), len(train), len(test),
            sorted(bridge.admitted),
        ),
        flush=True,
    )
    print(
        "full dims=%d nmse=%.4f mae=%.4f no_action_nmse=%.4f"
        % (width, full_nmse, full_mae, no_action_nmse),
        flush=True,
    )

    results = []
    for size in range(1, min(int(args.max_subset), width) + 1):
        for dims in itertools.combinations(range(width), size):
            self_nmse, self_mae, _, _ = _evaluate(train, test, dims)
            full_nmse, full_mae, full_residual, _ = _evaluate(
                train, test, dims, target_dims=full_dims,
            )
            results.append({
                "dims": list(dims),
                "dim": int(size),
                "self_nmse": float(self_nmse),
                "self_mae": float(self_mae),
                "full_nmse": float(full_nmse),
                "full_mae": float(full_mae),
                "stability": _stability(train, dims),
                "leakage": _context_leakage(
                    train, test, dims, full_residual,
                ),
                "support": len(train),
            })
    results.sort(key=lambda item: (item["full_nmse"], item["dim"]))
    print("top_transition_subsets_by_full_nmse:", flush=True)
    for item in results[:12]:
        print("  " + json.dumps(item, sort_keys=True), flush=True)

    # Negative control: shuffle the target state across transitions.
    rng = np.random.RandomState(12345)
    shuffled = []
    for row in train:
        item = dict(row)
        item["next"] = row["next"].copy()
        shuffled.append(item)
    target = [row["next"] for row in train]
    rng.shuffle(target)
    for item, value in zip(shuffled, target):
        item["next"] = value
    control_train = shuffled
    control_nmse, _, _, _ = _evaluate(control_train, test, full_dims)
    print("shuffled_target_full_nmse=%.4f" % control_nmse, flush=True)

    report = {
        "admitted": sorted(bridge.admitted),
        "segments": len(transitions) + 1,
        "transitions": len(transitions),
        "train": len(train),
        "test": len(test),
        "full": {
            "dims": list(full_dims),
            "nmse": full_nmse,
            "mae": full_mae,
            "no_action_nmse": no_action_nmse,
        },
        "top_subsets": results[:50],
        "shuffled_target_full_nmse": control_nmse,
    }
    out = ROOT / "results" / "highlevel_transition.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("report=%s" % out, flush=True)


if __name__ == "__main__":
    main()
