"""V4 latest-code Flappy test: 5000 frames of self-controlled real feedback.

Trains ``core.self_growing.v4.UnifiedControlAgent`` in a real Flappy world for
exactly ``--frames`` executed environment frames (actions are chosen by the
agent, transitions and pain/dopamine labels come from the environment), then
evaluates a frozen clone on held-out Flappy seeds.  No V2 ``System.fit`` path
is used.

Usage:
    python -B -m probes.self_growing.v4_flappy_5000 --arm self_meta
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import time

import numpy as np

from core.arch import connect_world
from core.legacy.env.flappy import Flappy
from core.self_growing.v4 import UnifiedControlAgent, UnifiedControlConfig

ROOT = Path(__file__).resolve().parents[2]
FLAPPY_CAP = 500
EVAL_BASE = 9100


def _evaluate(agent: UnifiedControlAgent, *, seed: int, worlds: int = 8):
    clone = copy.deepcopy(agent)
    rows = []
    for index in range(int(worlds)):
        env_seed = EVAL_BASE + int(seed) * 20 + index
        raw = Flappy(seed=env_seed, max_t=FLAPPY_CAP)
        out = clone.run_episode(
            connect_world(raw), max_steps=FLAPPY_CAP, train=False,
        )
        rows.append({
            "env_seed": int(env_seed),
            "steps": int(out["steps"]),
            "pipes": int(raw.passed),
            "pain": float(out["pain"]),
            "dopamine": float(out["dopamine"]),
            "system1_steps": int(out.get("system1_steps", 0)),
            "system2_steps": int(out.get("system2_steps", 0)),
        })
    steps = [row["steps"] for row in rows]
    pipes = [row["pipes"] for row in rows]
    s1 = sum(row["system1_steps"] for row in rows)
    s2 = sum(row["system2_steps"] for row in rows)
    return {
        "worlds": len(rows),
        "mean_steps": float(np.mean(steps)) if steps else 0.0,
        "median_steps": float(np.median(steps)) if steps else 0.0,
        "max_steps": int(max(steps)) if steps else 0,
        "mean_pipes": float(np.mean(pipes)) if pipes else 0.0,
        "max_pipes": int(max(pipes)) if pipes else 0,
        "s1_ratio": float(s1 / max(s1 + s2, 1)),
        "rows": rows,
    }


def _agent_status(agent: UnifiedControlAgent):
    graph = agent.agent.graph
    return {
        "total_training_steps": int(agent.total_steps),
        "graph_nodes": len(graph.nodes),
        "active_nodes": {
            port: len(graph.active_nodes(port))
            for port in ("dx0", "dx1", "dx2", "dx3", "dx4", "dx5",
                         "pain", "a_reflex", "value", "dopamine")
        },
        "active_rules": {
            port: [node.display() for node in graph.active_nodes(port).values()]
            for port in ("pain", "a_reflex", "value", "dopamine")
            if graph.active_nodes(port)
        },
        "memory_cases": len(graph.memory.cases),
        "memory_policies": len(graph.memory.policies),
        "kernel_cost": float(agent.agent.kernel.total_cost_spent),
        "ratchet_demotions": [
            list(item) for item in agent._ratchet_demotions
        ],
        "self_meta": (
            agent.agent.plasticity_ctrl.summary()
            if agent.agent.plasticity_ctrl is not None else None
        ),
    }


def train_arm(arm: str, seed: int, total_frames: int, worlds: int):
    started = time.perf_counter()
    enable_meta = arm == "self_meta"
    agent = UnifiedControlAgent(
        obs_dim=6,
        action_space=(0, 1),
        config=UnifiedControlConfig(
            horizon=5,
            lag=0,
            max_rollout_seqs=32,
            cold_start_steps=80,
            enable_self_meta=enable_meta,
            seed=seed,
        ),
        stream=f"v4_flappy_{arm}_{seed}",
    )
    env = connect_world(Flappy(seed=seed, max_t=FLAPPY_CAP))
    total = 0
    episodes = 0
    action_counts = Counter()
    mode_counts = Counter()
    pain_frames = 0
    dopamine_sum = 0.0
    training_rows = []
    checkpoints = {}
    checkpoint_marks = (1000, 2500, total_frames)
    next_mark = 0

    while total < int(total_frames):
        remaining = int(total_frames) - total
        budget = min(FLAPPY_CAP, remaining)
        out = agent.run_episode(env, max_steps=budget, train=True)
        steps = int(out["steps"])
        if steps <= 0:
            raise RuntimeError("environment episode produced zero steps")
        episodes += 1
        total += steps
        pain_frames += int(round(float(out["pain"])))
        dopamine_sum += float(out["dopamine"])
        for event in agent.last_episode_trace:
            action_counts[int(event["action"])] += 1
            mode_counts[str(event["mode"])] += 1
        training_rows.append({
            "episode": episodes,
            "steps": steps,
            "pain": float(out["pain"]),
            "dopamine": float(out["dopamine"]),
            "system1_steps": int(out["system1_steps"]),
            "system2_steps": int(out["system2_steps"]),
            "total_frames": total,
        })
        while next_mark < len(checkpoint_marks) and total >= checkpoint_marks[next_mark]:
            mark = int(checkpoint_marks[next_mark])
            checkpoints[str(mark)] = _evaluate(
                agent, seed=seed, worlds=worlds,
            )
            next_mark += 1

    final = checkpoints.get(str(total_frames)) or _evaluate(
        agent, seed=seed, worlds=worlds,
    )
    result = {
        "arm": arm,
        "seed": int(seed),
        "enable_self_meta": bool(enable_meta),
        "config": {
            "horizon": 5,
            "lag": 0,
            "max_rollout_seqs": 32,
            "cold_start_steps": 80,
            "enable_self_meta": bool(enable_meta),
            "enable_paired_study": True,
            "flappy_cap": FLAPPY_CAP,
        },
        "training": {
            "frames": int(total),
            "episodes": episodes,
            "actions": {str(k): int(v) for k, v in sorted(action_counts.items())},
            "modes": dict(mode_counts),
            "pain_frames": pain_frames,
            "dopamine_sum": float(dopamine_sum),
            "episodes_detail": training_rows,
        },
        "checkpoints": checkpoints,
        "final": final,
        "status": _agent_status(agent),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    print(
        "arm=%s frames=%d episodes=%d final_steps=%.1f pipes=%.2f "
        "s1=%.2f elapsed=%.1fs"
        % (
            arm, total, episodes, final["mean_steps"], final["mean_pipes"],
            final["s1_ratio"], result["elapsed_seconds"],
        ),
        flush=True,
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", default="self_meta")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frames", type=int, default=5000)
    parser.add_argument("--worlds", type=int, default=8)
    parser.add_argument(
        "--out", default="results/self_growing/v4_flappy_5000.json",
    )
    args = parser.parse_args(argv)
    arms = [item.strip() for item in args.arms.split(",") if item.strip()]
    results = [
        train_arm(arm, args.seed, args.frames, args.worlds)
        for arm in arms
    ]
    report = {
        "source": "core.self_growing.v4.UnifiedControlAgent",
        "protocol": {
            "framing": "self-controlled real Flappy interaction",
            "training_frames": int(args.frames),
            "seed": int(args.seed),
            "eval_worlds": int(args.worlds),
            "flappy_cap": FLAPPY_CAP,
            "eval_seeds": [
                EVAL_BASE + int(args.seed) * 20 + index
                for index in range(int(args.worlds))
            ],
        },
        "results": results,
    }
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "arms": [
            {
                "arm": item["arm"],
                "training_frames": item["training"]["frames"],
                "episodes": item["training"]["episodes"],
                "final": {
                    key: item["final"][key]
                    for key in (
                        "mean_steps", "median_steps", "max_steps",
                        "mean_pipes", "max_pipes", "s1_ratio",
                    )
                },
                "checkpoints": {
                    key: {
                        "mean_steps": value["mean_steps"],
                        "mean_pipes": value["mean_pipes"],
                    }
                    for key, value in item["checkpoints"].items()
                },
                "elapsed_seconds": item["elapsed_seconds"],
            }
            for item in results
        ],
        "report": str(path),
    }, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()
