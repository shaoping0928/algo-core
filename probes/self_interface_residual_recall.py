"""Offline audit of signed forecast errors using V3's nearest-earlier lookup.

Use non-overlapping windows inside episodes. No correction is fed back into
training, planning or future memory. Report loss on the later half only.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from core.self_growing.memory_observation import nearest_earlier
from core.self_interface.standalone import OnlineSelfController, SelfInterfaceRuntime
from probes.multitask_standalone_self_interface import TASKS, TRAIN_FRAMES


HEADS = ("full", "linear")
METHODS = ("original", "recalled", "last", "mean")
WINDOW = 32


class _Observer(SelfInterfaceRuntime):
    first_ready = None

    def begin(self, obs, **kwargs):
        if self.first_ready is None and self.policy_component.prediction_ready:
            self.first_ready = self.clock
        return super().begin(obs, **kwargs)


def _losses(inputs, errors, episodes):
    """errors has shape [frame, head, observation]. No lookups across resets."""
    losses = []
    for _, indices in groupby(range(len(inputs)), key=episodes.__getitem__):
        group = list(indices)
        for start in range(0, len(group) - WINDOW + 1, WINDOW):
            ids = group[start:start + WINDOW]
            early, late = np.split(errors[ids], 2)
            recalled = early[nearest_earlier(inputs[ids])]
            # All three corrections have exactly the same information cutoff.
            corrections = (0., recalled, early[-1], early.mean(axis=0))
            losses.append(np.stack([np.abs(late - r).mean(axis=0) for r in corrections]))
    if not losses:
        raise ValueError("no complete evaluation window")
    return np.stack(losses)  # window, method, head, observation


def _run(job):
    task, seed = job
    spec = TASKS[task]
    controller = OnlineSelfController(obs_dim=spec["obs_dim"], action_space=spec["actions"],
                                      seed=seed, update_mode="online")
    # Retain all issued reports for the audit, with no change to the planner.
    runtime = _Observer(forecast_choice=True, residual_capacity=2 * TRAIN_FRAMES)
    info = controller.train(spec["factory"](seed), seed=seed, total_frames=TRAIN_FRAMES,
                            max_episode_steps=spec["cap"], runtime=runtime)
    if info["runtime"]["failures"] or runtime.first_ready is None:
        raise RuntimeError("incomplete factual forecast stream")
    frames = list(controller.replay)
    if len(frames) != TRAIN_FRAMES:
        raise ValueError("training stream does not fit replay")
    signed = np.full((len(frames), len(HEADS), spec["obs_dim"]), np.nan)
    for r in runtime.interface.residuals.reports:
        f = frames[r.issued_clock]
        if (r.status != "settled" or r.target != "core:observation" or r.action_id != f.action
                or r.settled_clock != r.issued_clock + 1 or r.horizon != 1):
            raise ValueError("unverified outcome")
        np.testing.assert_array_equal(r.actual, f.next_obs)
        head = runtime._forecast_heads[(r.capability_id, r.capability_version)]
        signed[r.issued_clock, HEADS.index(head)] = r.actual - r.predicted
    if not np.isfinite(signed).all():
        raise ValueError("missing report")
    frames = frames[runtime.first_ready:]
    signed = signed[runtime.first_ready:]
    inputs = np.stack([controller.features(f.obs, f.action) for f in frames])
    losses = _losses(inputs, signed, [f.episode for f in frames])
    return dict(task=task, seed=seed, ready=len(frames), windows=len(losses),
                ready_mae=np.abs(signed).mean(axis=(0, 2)).tolist(),
                by_node=losses.mean(axis=0).tolist(),
                improved_windows=(losses[:, 1].mean(axis=2) < losses[:, 0].mean(axis=2)).sum(axis=0).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=Path("results/self_interface/residual_recall.json"))
    args = parser.parse_args()
    jobs = [(task, seed) for task in ("flappy", "cartpole", "mountaincar") for seed in range(3)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_run, jobs))
    summary = {}
    for task, group in groupby(rows, key=lambda r: r["task"]):
        group = list(group)
        counts = [r["windows"] for r in group]
        losses = np.average([r["by_node"] for r in group], axis=0, weights=counts)
        summary[task] = dict(ready=sum(r["ready"] for r in group), windows=sum(counts),
                             evaluated=sum(counts) * (WINDOW // 2),
                             mae={name: loss.mean(axis=1).tolist()
                                  for name, loss in zip(METHODS, losses, strict=True)},
                             improved_windows=np.sum([r["improved_windows"] for r in group], axis=0).tolist())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(heads=HEADS, methods=METHODS, window=WINDOW, summary=summary, rows=rows),
                                   indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
