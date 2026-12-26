"""Paired V4 growth probe. Only the final scalar is supplied during training."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.self_growing.v4 import (  # noqa: E402
    ActivityConfig, ActivityField, UnifiedControlAgent, UnifiedControlConfig, UnifiedSelfGrowingAgent,
)

TASKS = ("hidden", "shifted", "paired", "product", "noise")
TRAIN, TEST = 170, 128


class _FreshSearch(ActivityField):
    """Ablate previous sites, keeping the search budget, receipt tracking and RNG."""

    def expand(self, port, *args, **kwargs):
        self.sites.pop(port, None)
        return super().expand(port, *args, **kwargs)


def _samples(task: str, seed: int, columns: list[int], count: int):
    rng = np.random.default_rng(seed)
    noise = np.random.default_rng(seed + 100_000)
    for _ in range(count):
        x = rng.uniform(-1.5, 1.5, 6)
        a, b, c, d = x[columns[:4]]
        if task == "hidden":
            y = (a * b) ** 2 + d
        elif task == "shifted":
            y = abs(a - b) + d + 0.4
        elif task == "paired":
            y = a * b + c * d
        elif task == "product":
            y = a * b
        elif task == "noise":
            y = noise.normal()
        else:
            raise ValueError(task)
        yield x, float(y)


def _run(job: tuple[str, int, str]) -> dict:
    task, seed, arm = job
    config = {"baseline": None, "random_parent": ActivityConfig(exploration=1.0),
              "fresh": ActivityConfig(), "activity": ActivityConfig()}[arm]
    columns = np.random.default_rng(11_000 + seed).permutation(6).tolist()
    agent = UnifiedSelfGrowingAgent(
        [f"x{i}" for i in range(6)], ("y",), seed=seed,
        activity_config=config,
    )
    if arm == "fresh":
        agent.activity = agent.editor.activity = _FreshSearch(config, seed)
    promotions = []
    for x, y in _samples(task, 21_000 + seed, columns, TRAIN):
        rep = agent.settle(agent.predict(x), {"y": y})
        for nid in rep["promoted"]:
            node = agent.graph.nodes.get(nid)
            promotions.append({
                "step": rep["step"], "id": nid,
                "expr": node.display() if node else agent.graph.memory.policies[nid].format(),
            })

    errors, chosen = [], Counter()
    for x, y in _samples(task, 31_000 + seed, columns, TEST):
        # Isolate the pending receipt, evaluation charge, topology cache and fault counters.
        k = copy.copy(agent.kernel)
        k.graph = copy.copy(agent.graph)
        k.graph.nodes = {nid: copy.copy(n) for nid, n in agent.graph.nodes.items()}
        f = k.freeze(agent._obs_to_map(x))
        errors.append(abs(f.formal_preds["y"] - y))
        hit = f.chosen_memory_hits["y"]
        source = f.chosen_nodes["y"] or "baseline"
        if hit:
            source = f"{source}+{hit.policy_id}" if hit.payload_kind == "residual" else hit.policy_id
        chosen[source] += 1

    summary = agent.summary()
    return {
        "task": task, "seed": seed, "arm": arm, "columns": columns,
        "mae": float(np.mean(errors)), "chosen_counts": dict(chosen),
        "active_expressions": {nid: n.display() for nid, n in agent.graph.active_nodes().items()},
        "memory_policies": {pid: p.format() for pid, p in agent.graph.memory.active_policies().items()},
        "training_cost": agent.kernel.total_cost_spent, "promotions": promotions,
        "activity": summary.get("activity"),
    }


def _control(job: tuple[int, bool]) -> dict:
    """Repeat the existing E6 protocol, including feedback within evaluation episodes."""
    from probes.self_growing.v4_0_unified_emergence import _PolarityFlipWorld

    seed, enabled = job
    env = _PolarityFlipWorld(seed=600 + seed)
    agent = UnifiedControlAgent(
        obs_dim=2, action_space=(0, 1),
        config=UnifiedControlConfig(horizon=2, cold_start_steps=40, seed=seed),
        activity_config=ActivityConfig() if enabled else None,
        stream=f"v4_e6_{seed}",
    )
    row = {"seed": seed, "enabled": enabled}
    for phase, sign, episodes in (("pre", 1., 35), ("post", -1., 20)):
        env.polarity = sign
        for _ in range(episodes):
            agent.run_episode(env, max_steps=120, train=True)
        graph = agent.agent.graph
        selected = {p: [nid, graph.nodes[nid].display()]
                    for p, nid in agent._select_rollout_nodes()[-1].items()}
        scores = [agent.run_episode(env, max_steps=120, train=False) for _ in range(8)]
        row[phase] = {
            "mean": float(np.mean([s["steps"] for s in scores])),
            "selected_before_eval": selected,
            "episodes": scores,
        }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="store_true", help="run E6 control instead of scalar prediction")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(51, 56)))
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.control:
        args.output = args.output or ROOT / "results/self_growing/v4_activity_control.json"
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_control, [(s, on) for s in args.seeds for on in (False, True)]))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
        for row in rows:
            print(row["seed"], row["enabled"], row["pre"]["mean"], row["post"]["mean"])
        return
    args.output = args.output or ROOT / "results/self_growing/v4_activity_probe.json"
    arms = ("baseline", "random_parent", "fresh", "activity")
    jobs = [(t, s, arm) for t in args.tasks for s in args.seeds for arm in arms]
    if args.workers == 1:
        rows = list(map(_run, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_run, jobs))

    summary = {}
    for task in args.tasks:
        summary[task] = {}
        for arm in arms:
            group = [r for r in rows if r["task"] == task and r["arm"] == arm]
            stats = {
                "mae": float(np.mean([r["mae"] for r in group])),
                "mean_training_cost": float(np.mean([r["training_cost"] for r in group])),
                "trials": sum((r["activity"] or {}).get("trials", 0) for r in group),
                "seeds_with_promotions": sum(bool(r["promotions"]) for r in group),
                "promotions": sum(len(r["promotions"]) for r in group),
            }
            if task != "noise":
                stats["solved_mae_lt_0.05"] = sum(r["mae"] < 0.05 for r in group)
            summary[task][arm] = stats
        print(task, summary[task], flush=True)

    report = {"seeds": args.seeds, "train": TRAIN, "test": TEST, "summary": summary, "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
