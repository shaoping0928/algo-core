"""Cross-task learning curves on the same stack.

Trains the identical trainer / evaluator with the same hyper-parameters on
structurally different tasks and reports each task's own score as the training
budget grows.  The point is evidence of *general* learning: no task branch in
the learner, one frame clock, and a monotone improvement over random.

Tasks:
  - cartpole  survival frames (control, nonlinear ODE, action delay)
  - seq64     matched tokens (discrete 64-way grammar prediction)
  - text      matched characters (streaming corpus prediction)

Usage:
    python probes/cross_task_learning_curve.py --seeds 100,101 \
        --budgets 500 2000 8000
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402
from evaluator import run_seed  # noqa: E402

TASKS = {
    # CartPole has two actions, so the full frame MPC search is affordable and
    # is the short-screen decision.  The 64-way sequence and the 256-way text
    # vocabulary make an unpruned search pathological at low budgets, so they
    # use the chained beam (the same configuration as their documented runs).
    "cartpole": dict(
        env="cartpole", cap=500, lag=2, metric="frames", kind="cartpole",
        decision="search",
    ),
    "seq64": dict(
        env="seq64", cap=120, lag=0, metric="passes", kind="seq",
        decision="chained",
    ),
    "text": dict(
        env="text:results/text_smoke.txt", cap=400, lag=0,
        metric="passes", kind="text", decision="chained",
    ),
    "pendulum": dict(
        env="pendulum", cap=400, lag=1, metric="frames", kind="pendulum",
        decision="search", horizon=8,
    ),
    "memory": dict(
        env="memory", cap=120, lag=0, metric="passes", kind="memory",
        decision="chained",
    ),
    "memory_visible": dict(
        env="memory_visible", cap=120, lag=0, metric="passes", kind="memory",
        decision="chained",
    ),
}

CHAIN = dict(
    chain_chunk_size=2,
    chain_hops=3,
    chain_beam_width=4,
    chain_max_hops=5,
    chain_wide_beam_width=6,
)


def _factory(kind, cap, lag):
    if kind == "cartpole":
        from cartpole_env import make_cartpole_factory
        return make_cartpole_factory(lag=lag, cap=cap)
    if kind == "pendulum":
        from pendulum_env import make_pendulum_factory
        return make_pendulum_factory(lag=lag, cap=cap)
    if kind == "seq":
        from symbolic_seq_env import make_symbolic_seq_factory
        return make_symbolic_seq_factory(vocab_size=64, lag=lag, cap=cap)
    from text_corpus_env import make_text_corpus_factory
    return make_text_corpus_factory(
        "results/text_smoke.txt", lag=lag, cap=cap,
    )


def _random_baseline(kind, cap, lag, worlds, seed=900):
    factory = _factory(kind, cap, lag)
    rng = np.random.RandomState(seed)
    values = []
    for index in range(int(worlds)):
        env = factory(seed * 10000 + index)
        actions = tuple(getattr(env, "action_space", (0, 1)))
        while not env.dead and env.t < cap:
            env.step(int(actions[rng.randint(len(actions))]))
        values.append(
            int(getattr(env, "passed", 0))
            if kind not in ("cartpole", "pendulum") else int(env.t)
        )
    return float(np.mean(values))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="100,101,103")
    parser.add_argument("--budgets", nargs="+", type=int,
                        default=[1500, 5000, 20000])
    parser.add_argument("--tasks", nargs="+", default=list(TASKS))
    parser.add_argument("--worlds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--nodes", type=int, default=5000)
    parser.add_argument("--coverage", type=float, default=0.1)
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    eval_seeds = list(range(200, 200 + int(args.worlds)))

    results = []
    for name in args.tasks:
        spec = TASKS[name]
        metric = spec["metric"]
        baseline = _random_baseline(
            spec["kind"], spec["cap"], spec["lag"], args.worlds,
        )
        print("")
        print("== %s (cap=%d lag=%d random=%.2f) ==" % (
            name, spec["cap"], spec["lag"], baseline,
        ))
        print("%-8s %10s %10s %10s" % ("budget", metric, "seeds", "vs random"))
        for budget in args.budgets:
            values = []
            for seed in seeds:
                task = dict(
                    env=spec["env"],
                    seed=seed,
                    steps=int(budget),
                    epochs=args.epochs,
                    max_nodes=args.nodes,
                    coverage=args.coverage,
                    cap=spec["cap"],
                    lag=spec["lag"],
                    horizon=int(spec.get("horizon", 10)),
                    eval_seeds=eval_seeds,
                    eval_episodes=1,
                    decision=spec.get("decision", "search"),
                )
                if task["decision"] == "chained":
                    task.update(CHAIN)
                row = run_seed(task)
                score = float(np.mean(
                    [item[metric] for item in row["evals"]]
                ))
                values.append(score)
                results.append(dict(
                    task=name, budget=int(budget), seed=int(seed),
                    metric=metric, score=score, baseline=baseline,
                ))
            print("%-8d %10.2f %10s %+10.2f" % (
                budget, np.mean(values),
                "/".join("%.1f" % value for value in values),
                np.mean(values) - baseline,
            ))

    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(
            config=dict(
                seeds=seeds, budgets=args.budgets, worlds=args.worlds,
                epochs=args.epochs, max_nodes=args.nodes,
                coverage=args.coverage,
            ),
            results=results,
        ), indent=2), encoding="utf-8")
        print("")
        print("report -> %s" % path)


if __name__ == "__main__":
    main()
