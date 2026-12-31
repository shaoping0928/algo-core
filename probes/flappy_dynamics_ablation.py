"""Which rollout errors limit the frozen standalone Flappy controller?

Run `python -m probes.flappy_dynamics_ablation` after the two local 5k runs
used by probes.real_forecast_review. Only load trusted experiment snapshots.
No fitting, environment lookahead, or changes to the hazard model or planner.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy
import json
import pickle
from statistics import mean, median

from core.legacy.env import flappy
from core.self_interface.standalone import _reset_env
from probes.real_forecast_review import BATCHES, EVAL_SEEDS, ROOT, load, paths


SEEDS = tuple(range(10))
CAP = 2000
ORIGINAL_CAP = 500
ARMS = {
    "baseline": "Frozen learned successor",
    "flight": "Replace height and velocity only, leaving four pipe readouts learned",
    "pipes": "Advance visible pipes relative to learned next height",
    "visible": "Replace flight and advance visible pipes relative to that flight",
}


def intervene(controller, arm):
    """Change only the successor used by the controller's own choose_action."""
    if arm == "baseline":
        return controller
    planner = copy(controller)

    def transition(features, *, head, with_hazard=False):
        nxt, hazard = controller._transition_batch(features, head=head, with_hazard=with_hazard)
        # Observation [y-.5, 10*vy, dx1, dy1, dx2, dy2], then one-hot action.
        if arm in ("flight", "visible"):
            vy = features[:, 1] / 10 - flappy.GRAVITY + flappy.FLAP * features[:, 7]
            nxt[:, 0] = features[:, 0] + vy
            nxt[:, 1] = 10 * vy
        if arm in ("pipes", "visible"):
            dy = nxt[:, 0] - features[:, 0]
            nxt[:, 2] = features[:, 2] - flappy.SPEED
            nxt[:, 4] = features[:, 4] - flappy.SPEED
            nxt[:, 3] = features[:, 3] - dy
            # The observations are float32. At the default speed the pipe
            # retires at frame 120, then every 80 frames, up to roundoff.
            swap = nxt[:, 2] < -0.2 - flappy.BIRD_X + 1e-6
            nxt[~swap, 5] = features[~swap, 5] - dy[~swap]
            nxt[swap, 2] = nxt[swap, 4]
            nxt[swap, 3] = features[swap, 5] - dy[swap]
            nxt[swap, 4] += flappy.SPACING
            # The newly sampled gap is invisible. Keep nxt[swap, 5] learned.
        return nxt, hazard

    planner._transition_batch = transition
    return planner


def rollout(planner, world):
    env = flappy.Flappy(seed=world, max_t=CAP)
    obs = _reset_env(env)
    passed_500 = None
    while not env.dead:
        action = planner.choose_action(obs, explore=False)
        obs, _, _ = env.step(action)
        if env.t == ORIGINAL_CAP:
            passed_500 = env.passed
    if env.y < 0 or env.y > 1:
        end = "boundary"
    elif any(abs(px - flappy.BIRD_X) < .06 and abs(gc - env.y) > flappy.GAP / 2
             for px, gc in env.pipes):
        end = "pipe"
    elif env.t == CAP:
        end = "cap"
    else:
        raise RuntimeError("Unknown termination")
    return dict(world=world, steps=env.t, passed=env.passed, end=end,
                steps_500=min(env.t, ORIGINAL_CAP),
                passed_500=env.passed if passed_500 is None else passed_500)


def evaluate(seed):
    key = ("flappy", seed, "learned")
    original = load(*key)["evaluation"]["rows"]
    with paths(*key).with_suffix(".pkl").open("rb") as f:
        controller, gate = pickle.load(f)
    if not controller.model.ready or controller.replay or gate is None or (
            controller.plan_horizon != 5 or tuple(controller.action_space) != (0, 1)):
        raise ValueError(f"Unexpected snapshot for seed {seed}")
    rows = {}
    for arm in ARMS:
        planner = intervene(controller, arm)
        trials = [rollout(planner, world) for world in EVAL_SEEDS]
        if arm == "baseline":
            for trial, old in zip(trials, original, strict=True):
                if (trial["world"], trial["steps_500"], trial["passed_500"]) != (
                        old["seed"], old["steps"], old["passed"]):
                    raise RuntimeError(f"Frozen replay changed for seed {seed}: {trial} vs {old}")
        rows[arm] = trials
    return dict(seed=seed, head="linear" if controller.linear_dynamics else "full", rows=rows)


def summarize(runs, arm):
    rows = [r for run in runs for r in run["rows"][arm]]
    base = [r for run in runs for r in run["rows"]["baseline"]]
    summary = dict(termination=Counter(r["end"] for r in rows))
    for cap, field, pipes in ((ORIGINAL_CAP, "steps_500", "passed_500"), (CAP, "steps", "passed")):
        steps = [r[field] for r in rows]
        diff = [r[field] - b[field] for r, b in zip(rows, base, strict=True)]
        summary[str(cap)] = dict(
            mean_steps=mean(steps), median_steps=median(steps), max_steps=max(steps),
            reached_cap=steps.count(cap), mean_passed=mean(r[pipes] for r in rows),
            mean_steps_by_seed=[mean(r[field] for r in run["rows"][arm]) for run in runs],
            paired_delta=mean(diff), improved=sum(d > 0 for d in diff),
            tied=diff.count(0), worse=sum(d < 0 for d in diff))
    return summary


def main():
    if (flappy.GRAVITY, flappy.FLAP, flappy.SPEED, flappy.SPACING, flappy.GAP,
            flappy.DRAG, flappy.KY, flappy.V0) != (.0016, .020, .010, .80, .34, 0., 0., 0.):
        raise ValueError("Use the default benchmark physics without FL_* overrides")
    with ProcessPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(evaluate, SEEDS))
    summary = {arm: summarize(runs, arm) for arm in ARMS}
    report = dict(batches=BATCHES, training_frames=5000, training_seeds=SEEDS,
                  worlds=EVAL_SEEDS, evaluation_cap=CAP, verified_prefix=ORIGINAL_CAP,
                  planner="OnlineSelfController.choose_action, frozen learned, horizon 5",
                  arms=ARMS, unseen_gap="Keep learned prediction at pipe turnover",
                  summary=summary, runs=runs)
    target = ROOT / "flappy_dynamics_ablation.json"
    target.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    for arm, result in summary.items():
        print(arm, result)


if __name__ == "__main__":
    main()
