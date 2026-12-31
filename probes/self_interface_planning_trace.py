"""First planning disagreement on a shared factual prefix.

Train an unmodified default (full-head) controller under each state contract.
In evaluation only, branch copies of the environment and hold the continuation
policy fixed across alternative first actions. No branch enters training.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from core.self_interface.standalone import SelfInterfaceRuntime, _reset_env
from probes.self_interface_state_contract import _ProbeController, TASKS, TRAIN_FRAMES


CONTRACTS = ("original", "shared")


def _scores(actions, paths, hazards):
    """Match the controller's minimum discounted cost per first action."""
    total = sum(.6 ** d * cost for d, cost in enumerate(hazards))
    branches = []
    for a in actions:
        ix = np.flatnonzero(paths[:, 0] == a)
        best = int(ix[np.argmin(total[ix])])
        branches.append(dict(action=a, risk=float(total[best]), path=paths[best].tolist(),
                             hazards=[float(v[best]) for v in hazards]))
    best = min(branches, key=lambda r: (r["risk"], r["action"]))
    return dict(action=best["action"], branches=branches)


def _rescore(c, features, paths):
    # Replay the same action sequences through the frozen risk function only.
    hazards = [np.clip(c.model.predict(x)[:, c.obs_dim], 0., 2.) for x in features]
    return _scores(c.action_space, paths, hazards)


def _plan(c, obs, contract):
    decision = c.explain(obs, contract)
    xs, _, hazards = zip(*c.trace)
    paths = np.asarray(c.action_space)[np.stack(
        [x[:, c.obs_dim:].argmax(axis=1) for x in xs], axis=1)]
    plan = _scores(c.action_space, paths, hazards)
    assert plan["action"] == decision["action"]
    for branch, old in zip(plan["branches"], decision["branches"], strict=True):
        assert branch["risk"] == old["best_risk"]
        branch["successor"] = old["next_state"]
    return plan, xs, paths


def _exact_states(c, env, obs, paths, remaining):
    """Replay every planned sequence in the simulator, preserving hidden state.

    Do not invent observations beyond the episode or score a shortened
    sequence against a full horizon.
    """
    if remaining < paths.shape[1]:
        return None
    copies = [deepcopy(env) for _ in paths]
    states = [obs] * len(paths)
    features, pain = [], []
    for depth, actions in enumerate(paths.T):
        features.append(np.stack([c.features(s, a) for s, a in zip(states, actions)]))
        steps = [world.step(int(a)) for world, a in zip(copies, actions)]
        pain.append(np.asarray([w.feedback()["pain"] for w in copies]))
        if depth + 1 < paths.shape[1] and any(done for _, _, done in steps):
            return None
        states = [s for s, _, _ in steps]
    return dict(frozen_hazard=_rescore(c, features, paths),
                observed_pain=_scores(c.action_space, paths, pain))


def _sensitivity(c, original, shared, paths):
    """Change one risk input column at all depths without rerolling dynamics."""
    result = []
    for j in range(c.obs_dim):
        if all(np.array_equal(a[:, j], b[:, j]) for a, b in zip(original, shared)):
            continue
        row = dict(column=j)
        for dest, source, key in ((original, shared, "into_original"),
                                  (shared, original, "into_shared")):
            mixed = []
            for x, y in zip(dest, source):
                z = x.copy()
                z[:, j] = y[:, j]
                mixed.append(z)
            score = _rescore(c, mixed, paths)
            row[key] = dict(action=score["action"], risks=[b["risk"] for b in score["branches"]])
        result.append(row)
    return result


def _follow(c, env, first, contract, remaining):
    """Force only the first action, then replan after each real observation."""
    branch = deepcopy(env)
    c.contract = contract
    action = first
    for i in range(remaining):
        obs, _, done = branch.step(action)
        if i == 0:
            successor = np.asarray(obs, dtype=float).copy()
        if done or i + 1 == remaining:
            break
        action = c.choose_action(obs, explore=False)
    return dict(steps=i + 1, passed=int(getattr(branch, "passed", 0)), done=bool(done),
                successor=successor.tolist())


def _world(c, spec, seed):
    env = spec["factory"](seed)
    obs = _reset_env(env)
    for t in range(spec["cap"]):
        choices = {}
        for contract in CONTRACTS:
            c.contract = contract
            choices[contract] = c.choose_action(obs, explore=False)
        if len(set(choices.values())) > 1:
            break
        obs, _, done = env.step(choices["shared"])
        if done or t + 1 == spec["cap"]:
            return dict(world=seed, frame=None, steps=t + 1, passed=int(getattr(env, "passed", 0)))
        obs = np.asarray(obs, dtype=float).copy()

    plans, inputs = {}, {}
    for contract in (*CONTRACTS, "raw"):
        plan, xs, paths = _plan(c, obs, contract)
        if inputs:
            np.testing.assert_array_equal(paths, reference)
        else:
            reference = paths
        plans[contract], inputs[contract] = plan, xs
    remaining = spec["cap"] - t
    continuations = {}
    for tail in CONTRACTS:
        continuations[tail] = {}
        for name, first in choices.items():
            result = _follow(c, env, first, tail, remaining)
            result["steps"] += t
            continuations[tail][name] = result
    # Score both state predictions against the same successor for each
    # alternative action. The original planning clip is not the original forecast.
    for i, a in enumerate(c.action_space):
        target = deepcopy(env).step(a)[0]
        for plan in plans.values():
            branch = plan["branches"][i]
            err = np.abs(np.asarray(branch["successor"]) - target)
            branch.update(mae=float(err.mean()), abs_error=err.tolist())
    return dict(world=seed, frame=t, obs=obs.tolist(), plans=plans,
                sensitivity=_sensitivity(c, inputs["original"], inputs["shared"], paths),
                exact=_exact_states(c, env, obs, paths, remaining),
                follow=continuations)


def _training_summary(c, spec, terminal):
    """Measure label diversity conditional on episode time, including all actions."""
    if len(c.replay) != TRAIN_FRAMES:
        raise ValueError("training trace does not fit in replay")
    groups = [list(g) for _, g in groupby(c.replay, key=lambda f: f.episode)]
    # The final budget-truncated episode has no observed outcome at its end.
    # Keep it in the training counts but not in comparisons of completed episodes.
    complete = groups if terminal or len(groups[-1]) == spec["cap"] else groups[:-1]
    same_step = {}
    for episode in complete:
        for frame in episode:
            same_step.setdefault(frame.step, []).append(frame.hazard)
    spread = [max(v) - min(v) for v in same_step.values() if len(v) > 1]
    x = c.model.buffer_x[:c.model.buffer_count, :c.obs_dim]
    return dict(episodes=c.episodes, frames=len(c.replay), completed=len(complete),
                truncated=len(groups) - len(complete), max_episode=max(map(len, groups)),
                reached_cap=sum(len(g) == spec["cap"] for g in complete),
                failures=sum(g[-1].pain == 1. for g in complete),
                repeated_steps=len(spread), varying_labels=sum(v > 0 for v in spread),
                seen_min=x.min(axis=0).tolist(), seen_max=x.max(axis=0).tolist(),
                step_bounds=c._step_extent.tolist())


def _run(job):
    task, seed, train_contract, worlds = job
    spec = TASKS[task]
    c = _ProbeController(obs_dim=spec["obs_dim"], action_space=spec["actions"],
                         seed=seed, update_mode="online")
    c.contract = train_contract
    env = spec["factory"](seed)
    info = c.train(env, seed=seed, total_frames=TRAIN_FRAMES,
                   max_episode_steps=spec["cap"], runtime=SelfInterfaceRuntime())
    assert info["runtime"]["failures"] == 0 and c.model.ready and not c.linear_dynamics
    frozen = (c.model.updates, c.model.linear_updates, c._step_extent.copy())
    training = _training_summary(c, spec, env.dead)
    rows = [_world(c, spec, world) for world in worlds]
    assert frozen[:2] == (c.model.updates, c.model.linear_updates)
    np.testing.assert_array_equal(frozen[2], c._step_extent)
    return dict(task=task, seed=seed, trained=train_contract, training=training, worlds=rows)


def summarize(results):
    summary = []
    for task, trained in sorted({(r["task"], r["trained"]) for r in results}):
        group = [r for r in results if (r["task"], r["trained"]) == (task, trained)]
        rows = [w for r in group for w in r["worlds"]]
        forks = [w for w in rows if w["frame"] is not None]
        effects = {}
        metric = "passed" if task == "mountaincar" else "steps"
        for tail in CONTRACTS:
            pairs = [[w["follow"][tail][arm][metric] for arm in CONTRACTS] for w in forks]
            changes = np.array([b - a for a, b in pairs], dtype=float)
            scores = [w["follow"][tail][tail][metric] if w["frame"] is not None else w[metric]
                      for w in rows]
            effects[tail] = dict(policy_score=sum(scores) if metric == "passed" else float(np.mean(scores)),
                                 first_change_sum=float(changes.sum()),
                                 better=int(sum(changes > 0)), worse=int(sum(changes < 0)),
                                 tied=int(sum(changes == 0)))
        exact = [w for w in forks if w["exact"]]
        def tied(plan):
            return len(set(b["risk"] for b in plan["branches"])) == 1

        summary.append(dict(task=task, trained=trained, metric=metric, worlds=len(rows),
                            forks=len(forks), follow=effects, exact_count=len(exact),
                            observed_pain_ties=sum(tied(w["exact"]["observed_pain"]) for w in exact),
                            raw_matches_shared=sum(w["plans"]["raw"]["action"]
                                                   == w["plans"]["shared"]["action"] for w in forks),
                            exact_matches_shared=sum(w["exact"]["frozen_hazard"]["action"]
                                                     == w["plans"]["shared"]["action"] for w in exact),
                            column_flips=[sum(any(s["column"] == i and s["into_original"]["action"]
                                                  == w["plans"]["shared"]["action"]
                                                  for s in w["sensitivity"]) for w in forks)
                                          for i in range(len(group[0]["training"]["step_bounds"]))]))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tasks", nargs="+", choices=("cartpole", "mountaincar"),
                        default=["cartpole", "mountaincar"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--world-start", type=int)
    parser.add_argument("--out", type=Path, default=Path("results/self_interface/planning_trace.json"))
    args = parser.parse_args()
    jobs = []
    for task in args.tasks:
        start = args.world_start
        if start is None:
            start = 9100 if task == "cartpole" else 9200
        jobs.extend((task, seed, train, tuple(range(start, start + 8)))
                    for seed in args.seeds for train in CONTRACTS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_run, jobs))
    summary = summarize(results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, results=results), indent=2,
                                   allow_nan=False), encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
