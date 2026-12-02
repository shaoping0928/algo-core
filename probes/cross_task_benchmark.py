"""One-command cross-task benchmark and regression gate.

Runs the same trainer / evaluator / planner on every validated task with the
configuration recorded in the docs, reports each task's own metric next to a
random-policy baseline, and can compare a fresh run against a stored baseline.

Tasks and metrics:
  - cartpole   survival frames (search, lag 2)
  - seq64      matched tokens (chained, lag 0)
  - text       matched characters (chained, lag 0)
  - pendulum   upright frames (search, lag 1)
  - memory     matched cues (chained + online stage memory + outcome term)
  - mountaincar goal reaches (chained + task-adapter demonstration potential)

Usage:
    python probes/cross_task_benchmark.py --quick
    python probes/cross_task_benchmark.py --json results/cross_task_benchmark.json
    python probes/cross_task_benchmark.py --check results/cross_task_benchmark.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402
from evaluator import run_seed  # noqa: E402

CHAIN = dict(
    decision="chained",
    chain_chunk_size=2,
    chain_hops=3,
    chain_beam_width=4,
    chain_max_hops=5,
    chain_wide_beam_width=6,
)
CHAIN_WIDE = dict(
    CHAIN,
    chain_chunk_size=2,
    chain_hops=5,
    chain_beam_width=6,
    chain_max_hops=5,
    chain_wide_beam_width=6,
)
MEMORY_CHAIN = dict(
    CHAIN,
    chain_beam_width=8,
    chain_wide_beam_width=8,
)

TASKS = {
    "cartpole": dict(
        env="cartpole", cap=500, lag=2, horizon=10, decision="search",
        metric="frames", steps=5000, worlds=10, random_actions=2,
    ),
    "seq64": dict(
        env="seq64", cap=120, lag=0, horizon=10, decision="chained",
        metric="passes", steps=5000, worlds=10, random_actions=64,
        chain=CHAIN,
    ),
    "text": dict(
        env="text:results/text_smoke.txt", cap=400, lag=0, horizon=10,
        decision="chained", metric="passes", steps=5000, worlds=10,
        random_actions=23, chain=CHAIN,
    ),
    "pendulum": dict(
        env="pendulum", cap=400, lag=1, horizon=8, decision="search",
        metric="frames", steps=5000, worlds=10, random_actions=3,
    ),
    "memory": dict(
        env="memory", cap=120, lag=0, horizon=10, decision="chained",
        metric="passes", steps=3000, worlds=5, random_actions=4,
        chain=MEMORY_CHAIN, live_memory_nodes=2,
        live_memory_threshold=2.0, outcome_weight=5.0,
    ),
    "mountaincar": dict(
        env="mountaincar", cap=400, lag=2, horizon=20, decision="chained",
        metric="passes", steps=5000, worlds=5, random_actions=3,
        chain=CHAIN_WIDE, demo=True,
    ),
}


def _task_row(spec, seed, worlds):
    task = dict(
        env=spec["env"], seed=int(seed), steps=int(spec["steps"]),
        epochs=5, max_nodes=5000, coverage=0.1, cap=int(spec["cap"]),
        lag=int(spec["lag"]), horizon=int(spec["horizon"]),
        decision=spec["decision"],
        eval_seeds=list(range(200, 200 + int(worlds))), eval_episodes=1,
    )
    task.update(spec.get("chain", {}))
    if spec.get("demo"):
        from mountaincar_stage1 import build_demo
        demo, _goals = build_demo(
            seed, steps=2000, lag=int(spec["lag"]), cap=int(spec["cap"]),
        )
        task["seed_transitions"] = demo
        task["demo_potential_weight"] = 0.2
    for key in (
        "live_memory_nodes", "live_memory_threshold", "outcome_weight",
        "action_edge_weight", "pairwise_features", "value_readout",
        "hazard_readout",
    ):
        if key in spec:
            task[key] = spec[key]
    row = run_seed(task)
    return float(np.mean([item[spec["metric"]] for item in row["evals"]]))


def _random_baseline(spec, worlds, seed=900):
    from cartpole_env import make_cartpole_factory
    from memory_env import make_memory_factory
    from pendulum_env import make_pendulum_factory
    from symbolic_seq_env import make_symbolic_seq_factory
    from text_corpus_env import make_text_corpus_factory

    env_name = spec["env"]
    cap = int(spec["cap"])
    lag = int(spec["lag"])
    if env_name == "cartpole":
        factory = make_cartpole_factory(lag=lag, cap=cap)
    elif env_name == "pendulum":
        factory = make_pendulum_factory(lag=lag, cap=cap)
    elif env_name == "memory":
        factory = make_memory_factory(cues=4, delay=3, lag=lag, cap=cap)
    elif env_name == "mountaincar":
        from mountaincar_env import make_mountaincar_factory
        factory = make_mountaincar_factory(lag=lag, cap=cap)
    elif env_name == "seq64":
        factory = make_symbolic_seq_factory(vocab_size=64, lag=lag, cap=cap)
    elif env_name.startswith("text:"):
        factory = make_text_corpus_factory(env_name[5:], lag=lag, cap=cap)
    else:
        return float("nan")
    rng = np.random.RandomState(seed)
    values = []
    for index in range(int(worlds)):
        env = factory(seed * 10000 + index)
        while not env.dead and env.t < cap:
            env.step(int(rng.randint(int(spec["random_actions"]))))
        if spec["metric"] == "frames":
            values.append(float(env.t))
        else:
            values.append(float(getattr(env, "passed", 0)))
    return float(np.mean(values))


def run(tasks, seeds, worlds_override=None):
    out = {}
    for name in tasks:
        spec = TASKS[name]
        worlds = int(worlds_override or spec["worlds"])
        started = time.time()
        seed_means = [_task_row(spec, seed, worlds) for seed in seeds]
        baseline = _random_baseline(spec, worlds)
        out[name] = dict(
            metric=spec["metric"],
            seeds=[int(seed) for seed in seeds],
            worlds=int(worlds),
            seed_means=[round(float(value), 3) for value in seed_means],
            mean=round(float(np.mean(seed_means)), 3),
            random=round(float(baseline), 3),
            elapsed_s=round(time.time() - started, 1),
        )
        print(
            "%-11s %-7s mean=%8.2f random=%7.2f seeds=%s (%.0fs)"
            % (
                name, spec["metric"], out[name]["mean"], baseline,
                out[name]["seed_means"], out[name]["elapsed_s"],
            ),
            flush=True,
        )
    return out


def check(baseline, fresh, tolerance):
    failures = []
    for name, expected in baseline.items():
        if name not in fresh:
            failures.append("%s missing from the fresh run" % name)
            continue
        got = fresh[name]
        delta = got["mean"] - expected["mean"]
        allowed = max(float(tolerance), 0.15 * abs(float(expected["mean"])))
        status = "ok" if abs(delta) <= allowed else "REGRESSED"
        if status != "ok":
            failures.append(
                "%s: %.2f -> %.2f (%+.2f, allowed %.2f)"
                % (name, expected["mean"], got["mean"], delta, allowed)
            )
        print("%-11s %-10s %.2f -> %.2f (%+.2f)"
              % (name, status, expected["mean"], got["mean"], delta))
    return failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=list(TASKS))
    parser.add_argument("--seeds", default="100,101,103")
    parser.add_argument("--worlds", type=int, default=0)
    parser.add_argument("--quick", action="store_true",
                        help="one seed and three worlds")
    parser.add_argument("--json", default="")
    parser.add_argument("--check", default="")
    parser.add_argument("--tolerance", type=float, default=0.0)
    args = parser.parse_args()

    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    worlds = args.worlds
    if args.quick:
        seeds = seeds[:1]
        worlds = 3
    fresh = run(args.tasks, seeds, worlds or None)

    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(fresh, indent=2), encoding="utf-8")
        print("report -> %s" % path)

    if args.check:
        expected = json.loads(Path(args.check).read_text(encoding="utf-8"))
        failures = check(expected, fresh, args.tolerance)
        if failures:
            print("")
            print("regressions:")
            for line in failures:
                print("  " + line)
            raise SystemExit(1)
        print("all tasks within tolerance")


if __name__ == "__main__":
    main()
