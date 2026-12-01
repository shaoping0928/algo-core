"""Test whether a short common Flappy prefix supports a causal regime commit.

Each run first follows the conservative policy for ``cutoff`` episodes. The
complete online state is then forked, and conservative (meta LCB .65) and
adaptive (meta LCB .15) policies continue on the same sequence of evaluation
worlds. This measures a realistic commit-after-probe decision without using
seed identity or outcomes from the unchosen branch as early features.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import gzip
import json
from pathlib import Path
import pickle

import numpy as np

from stage_regime_ab_probe import _eval_clone, _warm_agent_readout_cache
from stage_regime import (
    AdaptiveSearchController,
    ControllableFeatureDemand,
    OnlineFeatureDemandUpdater,
    OnlineRegimeContinuationUpdater,
    StageRegimeSummarizer,
    TrunkPointFailureMemory,
)
from substrate_nodes import LAG, evaluate
from world_refit import OnlineWorldRefitGate


ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = ROOT / "results" / "models"


def _new_state(seed: int, refit_mode: str):
    path = BASE_MODEL / f"b0-{seed}.pkl"
    with path.open("rb") as stream:
        bundle = pickle.load(stream)
    world, agent = bundle["world"], _eval_clone(bundle["agent"])
    agent.prediction_branch = None
    agent.online_feature_learner = None
    _warm_agent_readout_cache(agent)
    rows = agent.milestone_training_rows
    summary = StageRegimeSummarizer(
        n_regimes=16, min_dwell=6, hysteresis=2,
        partition="survival_tree",
    ).fit_rows(rows, lag=LAG)
    failure = TrunkPointFailureMemory(summary, sigma_mult=0.25, prior=4.0)
    failure.ingest_rows(rows, include_failures=False)
    regime = OnlineRegimeContinuationUpdater(
        summary, summary.transform_rows(rows, lag=LAG), horizon_stages=8,
        update_every=2, failure_memory=failure,
        failure_memory_weight=0.25, stage_abstain_lcb=0.45,
    )
    demand_model = ControllableFeatureDemand(max_rel_pairs=2).fit_rows(
        world, agent, rows, lag=LAG,
    )
    demand = OnlineFeatureDemandUpdater(
        demand_model, update_every=4, ema_alpha=0.30,
        max_online_frames=12000, min_online_frames=600,
        min_terminal_episodes=12,
    )
    controller = AdaptiveSearchController(meta_lcb=0.65)
    min_clean_rows, z = ((500, 1.64) if refit_mode == "statistical" else (0, 0.0))
    gate = OnlineWorldRefitGate(
        world, rows, seed=seed, min_rel_gain=0.30,
        min_frames=1500, update_every=5,
        min_clean_rows=min_clean_rows, z=z,
    )
    return dict(world=world, agent=agent, regime=regime, demand=demand,
                controller=controller, gate=gate, demand_updates=0)


def _run_episode(seed: int, world_seed: int, state: dict, cap: int):
    controller = state["controller"]
    regime = state["regime"]
    demand = state["demand"]
    controller.begin_episode(regime.stage_abstain_gate)
    metrics = {}
    frames, _, transitions = evaluate(
        seed, state["world"], state["agent"], cap=cap,
        horizon=10, lag=LAG, step_stride=1,
        env_seed=world_seed * 10000, record=True, episode=world_seed,
        decision="chained",
        chain_chunk_size=2, chain_hops=3, chain_beam_width=4,
        chain_max_hops=5, chain_wide_beam_width=6,
        adaptive_controller=controller,
        stage_value=regime.as_stage_value_callback(),
        stage_value_weight=1.0,
        heuristic_demand=demand.distance_batch,
        heuristic_demand_weight=0.10,
        metrics_out=metrics,
    )
    used_adaptive = bool(controller.active)
    controller.record_episode(frames, used_adaptive=used_adaptive)
    regime.record_episode_rows(transitions, lag=LAG)
    state["demand_updates"] += int(demand.record_episode_rows(transitions))
    refit = bool(state["gate"].record_episode_rows(transitions))
    if refit:
        state["world"] = state["gate"].world
        rows = state["gate"].combined_rows()
        model = ControllableFeatureDemand(max_rel_pairs=2).fit_rows(
            state["world"], state["agent"], rows, lag=LAG,
        )
        state["demand"] = OnlineFeatureDemandUpdater(
            model, update_every=4, ema_alpha=0.30,
            max_online_frames=12000, min_online_frames=600,
            min_terminal_episodes=12,
        )
        state["demand_updates"] += int(
            state["demand"].record_episode_rows(transitions)
        )
    return {
        "world": int(world_seed), "frames": int(frames),
        "passes": int(metrics.get("passes", 0)),
        "adaptive": used_adaptive,
        "refit_accepted": refit,
        "refit_gain": state["gate"].snapshot().get("last_rel_gain"),
        "stage_lcb": controller.last_stage_lcb,
        "stage_trials": controller.last_stage_trials,
        "stage_ok": controller.last_stage_ok,
        "demand_updates": state["demand_updates"],
        "regime_updates": int(getattr(regime, "updates", 0)),
        "clean_rows": int(state["gate"].snapshot().get("last_clean_rows", 0)),
    }


def _branch(seed: int, cutoff: int, policy_lcb: float, common_state: dict,
            episode_count: int, cap: int):
    state = copy.deepcopy(common_state)
    state["controller"].meta_lcb = float(policy_lcb)
    results = []
    first_world = 210
    for offset in range(episode_count):
        results.append(_run_episode(seed, first_world + offset, state, cap))
    frames = np.asarray([row["frames"] for row in results], dtype=float)
    return {
        "meta_lcb": float(policy_lcb),
        "episodes": results,
        "mean_frames": float(frames.mean()) if len(frames) else 0.0,
        "median_frames": float(np.median(frames)) if len(frames) else 0.0,
        "capped": int(np.sum(frames >= cap)),
        "adaptive_episodes": int(sum(row["adaptive"] for row in results)),
    }


def _one(seed: int, cutoff: int, episode_count: int, cap: int,
         refit_mode: str):
    state = _new_state(seed, refit_mode)
    prefix = []
    for index in range(cutoff):
        prefix.append(_run_episode(seed, 200 + index, state, cap))
    prefix_frames = [row["frames"] for row in prefix]
    gate_snapshot = state["gate"].snapshot()
    stage_gate = state["regime"].stage_abstain_gate
    early = {
        "cutoff": cutoff,
        "prefix_frames": prefix_frames,
        "prefix_mean": float(np.mean(prefix_frames)),
        "prefix_slope": float(np.polyfit(np.arange(len(prefix_frames)),
                                           prefix_frames, 1)[0]) if cutoff > 1 else 0.0,
        "refit_accepted": bool(gate_snapshot.get("refitted", False)),
        "refit_gain": gate_snapshot.get("last_rel_gain"),
        "clean_rows": int(gate_snapshot.get("last_clean_rows", 0)),
        "stage_lcb": float(stage_gate.lcb()) if stage_gate is not None else None,
        "stage_trials": int(getattr(stage_gate, "raw_trials", 0)),
        "demand_updates": int(state["demand_updates"]),
        "regime_updates": int(getattr(state["regime"], "updates", 0)),
    }
    # Deep-copy once per arm so mutable online state cannot leak between them.
    branches = [
        _branch(seed, cutoff, lcb, state, episode_count, cap)
        for lcb in (0.65, 0.15)
    ]
    return {"seed": seed, "refit_mode": refit_mode, "early": early,
            "conservative": branches[0], "adaptive": branches[1],
            "adaptive_delta": branches[1]["mean_frames"] - branches[0]["mean_frames"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 103, 105])
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[5, 10])
    parser.add_argument("--episodes", type=int, default=40,
                        help="continuation episodes per branch; this is a screening run")
    parser.add_argument("--refit-modes", choices=("statistical", "legacy", "both"),
                        default="statistical")
    parser.add_argument("--cap", type=int, default=5000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    refit_modes = (("statistical", "legacy") if args.refit_modes == "both"
                   else (args.refit_modes,))
    report = {"protocol": "common conservative prefix, then paired policy fork",
              "seeds": args.seeds, "cutoffs": args.cutoffs,
              "continuation_episodes_per_branch": args.episodes,
              "refit_modes": list(refit_modes), "cap": args.cap, "runs": []}
    jobs = [(seed, cutoff, mode) for seed in args.seeds
            for cutoff in args.cutoffs for mode in refit_modes]
    with ThreadPoolExecutor(max_workers=min(4, len(jobs))) as pool:
        futures = {
            pool.submit(_one, seed, cutoff, args.episodes, args.cap, mode):
                (seed, cutoff, mode)
            for seed, cutoff, mode in jobs
        }
        for future in as_completed(futures):
            seed, cutoff, mode = futures[future]
            result = future.result()
            report["runs"].append(result)
            print(json.dumps({"seed": seed, "cutoff": cutoff, "refit_mode": mode,
                              "early": result["early"],
                              "conservative_mean": result["conservative"]["mean_frames"],
                              "adaptive_mean": result["adaptive"]["mean_frames"],
                              "adaptive_delta": result["adaptive_delta"],
                              "adaptive_episodes": result["adaptive"]["adaptive_episodes"]}),
                  flush=True)
    report["runs"].sort(key=lambda row: (
        row["seed"], row["early"]["cutoff"], row["refit_mode"],
    ))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"WROTE {args.output}", flush=True)


if __name__ == "__main__":
    main()
