"""Compare frozen stage partitions on shared, subsequently observed events.

Keep the same decaying exploration and cumulative training digest as
stage_target_trace. Frozen trajectories never enter the learner's replay.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from unittest.mock import patch

import numpy as np

from core.arch.stage_trends import _Stream, _inputs
from core.arch.types import Transition
from probes.stage_guidance_transfer import FACTORIES, ROOT, build_transfer_system


HORIZONS = (6, 16, 32, 64)


def persistence_check(model, horizon, training, grouped):
    """Keep the exact learned projection. Refit only the instantaneous side means."""
    fit = {}
    for row in training:
        if row.episode <= model.fitted:
            fit.setdefault(row.episode, []).append(row)
    past = _Stream.read(fit)
    i, delta = past.targets(horizon)
    split = model.split
    scores = _inputs(past.x, past.prior, model.graph) @ split.axis
    instant = scores[i] > split.threshold
    means = np.stack([delta[instant == k].mean(axis=0) for k in (0, 1)])
    np.testing.assert_allclose(means, model.instantaneous)
    new = _Stream.read(grouped)
    i, delta = new.targets(horizon)
    if not len(i):
        return None
    scores = _inputs(new.x, new.prior, model.graph) @ split.axis
    instant = (scores > split.threshold).astype(int)
    actual = model.path(new)
    raw = (means[instant[i]] - delta) / model.scale
    held = (model.changes[actual[i]] - delta) / model.scale
    gain = np.mean(raw**2 - held**2, axis=1)
    # Use the same live forecasts on both sides to separate waiting itself
    # from fitting different means. Report both contributions per episode.
    direct = (model.changes[instant[i]] - delta) / model.scale
    switching = np.mean(direct**2 - held**2, axis=1)
    episodes = np.searchsorted(new.offsets[1:], i, side="right")
    _, starts, sizes = np.unique(episodes, return_index=True, return_counts=True)
    paired = np.add.reduceat(gain, starts) / sizes
    timing = np.add.reduceat(switching, starts) / sizes
    trace = []
    # First switch with an observed future, irrespective of its error.
    changed = (np.diff(episodes) == 0) & (np.diff(actual[i]) != 0)
    if changed.any():
        k = np.flatnonzero(changed)[0]+1
        ep = episodes[k]
        start = new.offsets[ep]
        for j in range(max(i[k]-2, start), i[k]+1):
            trace.append(dict(world=list(grouped)[ep], step=j-start, obs=new.x[j].tolist(),
                              score=scores[j], side=actual[j], instant=instant[j],
                              predicted=model.changes[actual[j]].tolist(),
                              observed=(new.after[j+horizon-1]-new.x[j]).tolist()))
    return dict(episodes=len(paired), gain=float(paired.mean()), changed=int((instant[i]!=actual[i]).sum()),
                timing=float(timing.mean()), refit=float((paired-timing).mean()),
                stderr=float(paired.std(ddof=1)/np.sqrt(len(paired))) if len(paired)>1 else None,
                trace=trace)


def frozen_review(system, seed, worlds, world_base, training):
    bridge = system.stage_bridge
    trial = bridge.event_memory.trial
    trends = bridge.event_memory.trends
    if (trial is None and not trends.live) or not worlds:
        return None, {}, []
    act, observe = system.policy.act, bridge.observe_step
    grouped, outcomes = {}, []
    pending = None

    def choose(state, history):
        nonlocal pending
        assert pending is None
        action = act(state, history=history)
        pending = int(action), history.copy()
        return action

    def record(obs, next_obs, signal, done, **kwargs):
        nonlocal pending
        assert bridge.read_only and pending is not None and signal.done == done
        action, history = pending
        pending = None
        rows.append(Transition(obs.copy(), action, next_obs.copy(), signal,
                               world, len(rows), history=history))
        return observe(obs, next_obs, signal, done, **kwargs)

    with patch.object(system.policy, "act", choose), patch.object(bridge, "observe_step", record):
        for world in range(world_base + seed, world_base + seed + worlds):
            rows = grouped[world] = []
            result = system.evaluate(1, seed_base=world)
            assert pending is None and len(rows) == result["mean_steps"]
            path = sha256()
            for r in rows:
                path.update(repr((tuple(r.obs), r.action, tuple(r.next_obs), r.signal.done)).encode())
            outcomes.append(dict(seed=world, trajectory=path.hexdigest(), steps=len(rows), done=rows[-1].signal.done,
                                 net=result["mean_net_return"]))
    scores = trends.review(grouped)
    for h, model in trends.live.items():
        scores[h]["persistence"] = persistence_check(model, h, training, grouped)
    return trial.review(grouped) if trial else None, scores, outcomes


def collect(job):
    task, seed, rounds, worlds, world_base = job
    system = build_transfer_system(task, seed, "review", stage_value_mode="validated",
                                   stage_event_horizons=HORIZONS)
    cfg = system.config
    training, fits = [], []
    digest = sha256()
    for i in range(rounds):
        system.begin_training_round()
        if i:
            system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        rows = system.collect_round()
        for r in rows:
            digest.update(repr((r.episode, r.step, tuple(r.obs), r.action, tuple(r.next_obs), r.signal)).encode())
        training.extend(rows)
        system.fit(training)
        memory = system.stage_bridge.event_memory
        fits.append(dict(round=i+1, epsilon=system.behavior.epsilon, stop=len(training),
                         first_episode=rows[0].episode, last_episode=rows[-1].episode,
                         terminal_episodes=[r.episode for r in rows if r.signal.done],
                         digest=digest.hexdigest(), trial=memory.trial is not None,
                         report=deepcopy(memory.report)))
    frozen, trends, outcomes = frozen_review(system, seed, worlds, world_base, training)
    return dict(task=task, seed=seed, horizons=HORIZONS, digest=digest.hexdigest(),
                fits=fits, frozen=frozen, trends=trends, worlds=outcomes)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=tuple(FACTORIES), default=["Flappy", "DelayedCartPole"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7301, 18701, 22101])
    parser.add_argument("--jobs", type=int, default=10)
    parser.add_argument("--worlds", type=int, default=12)
    parser.add_argument("--world-base", type=int, default=7_000_000)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--out", default="stage_events_probe.json")
    args = parser.parse_args()
    if args.jobs < 1 or args.rounds < 1 or args.worlds < 0:
        parser.error("expected positive jobs and rounds and nonnegative worlds")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(collect, product(args.tasks, args.seeds, [args.rounds],
                                             [args.worlds], [args.world_base])))
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(runs, indent=2, allow_nan=False, default=lambda x: x.item()), encoding="utf8")
    for r in runs:
        print(r["task"], r["seed"], r["digest"][:12],
              sum(f["trial"] for f in r["fits"]), "event trials,", list(r["trends"]),
              "trend horizons,", len(r["worlds"]), "frozen worlds")
