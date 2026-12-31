"""Replay the frozen 5k controllers and locate irreversible Flappy decisions.

Run python -B -m probes.flappy_gap_diagnosis after real_forecast_review.
Uses only local, trusted snapshots from real_forecast_experience. Physics and
future outcomes are used for offline diagnostics only, never to train a policy.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import json
import pickle
from statistics import mean, median

import numpy as np

from core.legacy.env import flappy as game
from core.self_interface.standalone import _reset_env
from probes.real_forecast_review import EVAL_SEEDS, ROOT, load, paths


def start(world):
    env = game.Flappy(world, max_t=2000)
    _reset_env(env)
    return env


def scores(ctrl, obs, horizon):
    """Share identical prefixes when enumerating the two first-action costs."""
    states = np.asarray(obs, dtype=float)[None, :]
    risk = np.zeros(1)
    for depth in range(horizon):
        features = np.column_stack((np.repeat(states, 2, axis=0), np.tile(np.eye(2), (len(states), 1))))
        states, hazard = ctrl._transition_batch(
            features, head="linear" if ctrl.linear_dynamics else "full", with_hazard=True)
        risk = np.repeat(risk, 2) + .6 ** depth * hazard
    return risk.reshape(2, -1).min(axis=1).tolist()


def escape(env, first):
    """Find a safe action suffix through the front pipe, or prove none exists.

    This search starts after the previous pipe has retired. The second pipe
    cannot reach the bird before the front one clears. Keep unrounded floats
    and update velocity, height and x in the simulator's order.
    """
    px, centre = env.pipes[0]
    bounds = []
    while px >= game.BIRD_X - .06:
        px -= env.speed
        if abs(px - game.BIRD_X) < .06:
            bounds.append((centre - game.GAP / 2, centre + game.GAP / 2))
        else:
            bounds.append((0., 1.))

    @lru_cache(None)
    def search(i, y, v):
        if i == len(bounds):
            return ()
        # Even the extremal all-flap / never-flap paths must intersect
        # every future allowed interval. Prune only outside a roundoff guard.
        for k, (lo, hi) in enumerate(bounds[i:], 1):
            area = k * (k + 1) / 2
            low = y + k*v - env.gravity*area
            if low > hi + 1e-10 or low + env.flap*area < lo - 1e-10:
                return None
        for action in ((first,) if i == 0 else (0, 1)):
            vy = v + (-env.gravity + (env.flap if action else 0.))
            ny = y + vy
            if not 0 <= ny <= 1 or (bounds[i] != (0., 1.) and abs(ny-centre) > game.GAP/2):
                continue
            suffix = search(i+1, ny, vy)
            if suffix is not None:
                return (action,) + suffix
        return None

    result = search(0, env.y, env.vy)
    search.cache_clear()
    return result


def diagnose(ctrl, world, actions, centre):
    """Walk backwards to the last decision admitting any successful branch."""
    env = start(world)
    history = []
    for action in actions:
        if env.pipes[0][1] == centre:
            history.append((deepcopy(env), action))
        env.step(action)
    for state, chosen in reversed(history):
        witness = escape(state, 1 - chosen)
        if witness is None:
            continue
        assert escape(state, chosen) is None
        check = deepcopy(state)
        for action in witness:
            check.step(action)
            assert not check.dead
        assert check.pipes[0][0] < game.BIRD_X - .06
        obs = state.obs()
        costs = {str(h): scores(ctrl, obs, h) for h in (1, 5, 8)}
        assert int(np.argmin(costs["5"])) == chosen
        assert int(np.argmin(costs["8"])) == ctrl.choose_action(obs, explore=False, horizon=8)
        branch = deepcopy(state)
        branch.step(1 - chosen)
        while not branch.dead and branch.t < check.t:
            branch.step(ctrl.choose_action(branch.obs(), explore=False))
        return dict(decision=state.t+1, steps_to_hit=len(actions)-state.t, chosen=chosen,
                    y=state.y, vy=state.vy, centre=centre, obs=obs.tolist(), scores=costs,
                    witness=list(witness), clear_frame=check.t, flip_only_clears=not branch.dead,
                    flip_only_stop=branch.t)
    return None


def evaluate(seed):
    key = ("flappy", seed, "learned")
    with paths(*key).with_suffix(".pkl").open("rb") as f:
        ctrl, gate = pickle.load(f)
    assert ctrl.plan_horizon == 5 and tuple(ctrl.action_space) == (0, 1) and gate is not None
    rows = []
    for world, old in zip(EVAL_SEEDS, load(*key)["evaluation"]["rows"], strict=True):
        env = start(world)
        gaps = [p[1] for p in env.pipes]
        actions = []
        while not env.dead:
            action = ctrl.choose_action(env.obs(), explore=False)
            actions.append(action)
            env.step(action)
            if env.t == 500:
                assert env.passed == old["passed"]
        assert (world, min(500, env.t)) == (old["seed"], old["steps"])
        if env.t < 500:
            assert env.passed == old["passed"]
        row = dict(seed=seed, world=world, gaps=gaps, steps=env.t, passed=env.passed,
                   y=env.y, vy=env.vy, flap_frames=[i+1 for i,a in enumerate(actions) if a])
        px, gc = env.pipes[0]
        if abs(px - game.BIRD_X) < .06 and abs(env.y - gc) > game.GAP / 2:
            row.update(end="pipe_high" if env.y > gc else "pipe_low",
                       margin=game.GAP/2 - abs(env.y-gc), trace=diagnose(ctrl, world, actions, gc))
        elif not 0 <= env.y <= 1:
            row.update(end="floor" if env.y < 0 else "ceiling")
        else:
            assert env.t == 2000
            row.update(end="cap")
        # A paired intervention on planning depth only. Compare at the
        # original cap, including worlds on which the 5-step policy failed.
        longer = start(world)
        while not longer.dead and longer.t < 500:
            longer.step(int(np.argmin(scores(ctrl, longer.obs(), 8))))
        row["h8_at_500"] = longer.t
        rows.append(row)
    return rows


def summarize(rows):
    traces = [r["trace"] for r in rows if r.get("trace")]
    leads = [t["steps_to_hit"] for t in traces]
    h5 = [min(500, r["steps"]) for r in rows]
    h8 = [r["h8_at_500"] for r in rows]
    return dict(n=len(rows), ends=Counter(r["end"] for r in rows),
                first_pipe=sum(72 <= r["steps"] <= 83 for r in rows),
                h5_at_500=mean(h5), reached_500=h5.count(500),
                h5_at_2000=mean(r["steps"] for r in rows), median=median(r["steps"] for r in rows),
                by_seed=[mean(r["steps"] for r in rows if r["seed"] == s) for s in range(10)],
                h8_at_500=mean(h8), h8_reached_500=h8.count(500),
                h8_change=Counter("better" if a>b else "worse" if a<b else "same"
                                  for a,b in zip(h8,h5,strict=True)),
                traced=len(leads), actions_to_hit=Counter(sorted(leads)),
                median_actions_to_hit=median(leads) if leads else None,
                outside_5=sum(d>5 for d in leads), outside_8=sum(d>8 for d in leads),
                flip_only_clears=sum(t["flip_only_clears"] for t in traces),
                chosen_flap=sum(t["chosen"] for t in traces),
                h5_equal=sum(t["scores"]["5"][0] == t["scores"]["5"][1] for t in traces),
                h8_corrected=sum(int(np.argmin(t["scores"]["8"])) != t["chosen"] for t in traces))


def main():
    assert (game.GRAVITY, game.FLAP, game.SPACING, game.SPEED, game.GAP,
            game.DRAG, game.KY, game.V0) == (.0016, .02, .8, .01, .34, 0., 0., 0.)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [r for group in pool.map(evaluate, range(10)) for r in group]
    summary = summarize(rows)
    print(summary)
    report = dict(training="standalone learned 5000", frame_indexing="one-based, inclusive",
                  summary=summary, rows=rows)
    (ROOT / "flappy_gap_diagnosis.json").write_text(
        json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
