"""Use the learned selector during deployment, holding all fitted weights fixed."""
from concurrent.futures import ProcessPoolExecutor
import json
import pickle
from statistics import mean

from core.self_interface.standalone import SelfInterfaceRuntime, _reset_env
from probes.real_forecast_review import ROOT, TASKS, EVAL_SEEDS, paths

MODES = ("ema", "learned_ema", "learned_gate")


def evaluate(key):
    task, seed, mode = key
    arm = "ema" if mode == "ema" else "learned"
    with paths(task, seed, arm).with_suffix(".pkl").open("rb") as f:
        controller, gate = pickle.load(f)
    enabled = mode == "learned_gate"
    spec = TASKS[task]
    rows = []
    for world in EVAL_SEEDS:
        # Cold recent errors and moving average for all arms. The two learned
        # arms use exactly the same model and differ only in the proposal rule.
        runtime = SelfInterfaceRuntime(forecast_choice=True, forecast_experience=enabled)
        runtime.policy_component.sync(ready=controller.model.ready, updates=controller.model.updates)
        env = spec["factory"](world)
        obs = _reset_env(env)
        actions = []
        for i in range(spec["cap"]):
            controller.linear_dynamics = runtime.linear_dynamics
            action = controller.choose_action(obs, explore=False)
            actions.append(action)
            if enabled:
                # Each update returns a NEW checkpoint. Reinstall the training
                # version on every call, so no test-time refit can affect a vote.
                runtime.forecast_gate = gate
            runtime.begin(obs, planned_action=action, predictor=controller.forecast)
            obs, _, done = env.step(action)
            runtime.finish(obs, executed_action=action)
            if done:
                break
        assert runtime.paired_forecasts == len(actions) and not runtime.failures
        if enabled:
            assert gate.count == 5000
        rows.append(dict(seed=world, steps=len(actions), passed=int(env.passed), actions=actions,
                         overrides=runtime.summary().get("forecast_experience", {}).get("changed_suggestions", 0)))
    return dict(task=task, train_seed=seed, mode=mode, rows=rows)


def main():
    jobs = [(t, s, m) for t in TASKS for s in range(10) for m in MODES]
    with ProcessPoolExecutor(max_workers=9) as pool:
        runs = dict(zip(jobs, pool.map(evaluate, jobs), strict=True))
    stats = {}
    for task in TASKS:
        by_arm = {m: [r for s in range(10) for r in runs[task, s, m]["rows"]] for m in MODES}
        stats[task] = {m: dict(steps=mean(r["steps"] for r in rows), passed=mean(r["passed"] for r in rows),
                               overrides=sum(r["overrides"] for r in rows)) for m, rows in by_arm.items()}
        pairs = list(zip(by_arm["learned_ema"], by_arm["learned_gate"], strict=True))
        stats[task]["changed_episodes"] = sum(a["actions"] != b["actions"] for a, b in pairs)
        print(task, stats[task], flush=True)
    result = dict(summary=stats, runs=list(runs.values()))
    (ROOT / "forecast_real_live.json").write_text(json.dumps(result, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
