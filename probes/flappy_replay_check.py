"""Replay real transitions on historical Flappy policies, then score frozen pairs."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import gzip
import json
from pathlib import Path
import pickle

import numpy as np

from stage_regime_ab_probe import _eval_clone, _warm_agent_readout_cache
from stage_regime import (
    AdaptiveSearchController, ControllableFeatureDemand, OnlineFeatureDemandUpdater,
    OnlineRegimeContinuationUpdater, StageRegimeSummarizer, TrunkPointFailureMemory,
)
from substrate_nodes import LAG, evaluate, fit
from world_refit import OnlineWorldRefitGate


ROOT = Path(__file__).resolve().parents[1]
TRAINED = tuple(range(100, 106))
REPLAY = tuple(range(200, 216))
HOLDOUT = tuple(range(260, 268))
BASE_FIT = dict(steps=1500, coverage=0.1, max_nodes=1000, epochs=1,
                dagger_rounds=1, dagger_frames=5000, dagger_cap=5000, dagger_horizon=8)


def demand_updater(world, agent, rows):
    demand = ControllableFeatureDemand(max_rel_pairs=2).fit_rows(world, agent, rows, lag=LAG)
    return OnlineFeatureDemandUpdater(
        demand, update_every=4, ema_alpha=0.30, max_online_frames=12000,
        min_online_frames=600, min_terminal_episodes=12,
    )


def episode(seed, world_seed, cap, world, agent, regime, demand, controller, *, replay_id=None):
    controller.begin_episode(regime.stage_abstain_gate)
    metrics = {}
    frames, _, transitions = evaluate(
        seed, world, agent, cap=cap, horizon=10, lag=LAG, step_stride=1,
        env_seed=world_seed * 10000, record=replay_id is not None, episode=replay_id or 0,
        decision="chained", chain_chunk_size=2, chain_hops=3, chain_beam_width=4,
        chain_max_hops=5, chain_wide_beam_width=6, adaptive_controller=controller,
        stage_value=regime.as_stage_value_callback(), stage_value_weight=1.0,
        heuristic_demand=demand.distance_batch, heuristic_demand_weight=0.10,
        metrics_out=metrics,
    )
    row = {"world": world_seed, "frames": int(frames), "passes": metrics["passes"],
           "adaptive": controller.active}
    return row, transitions


def frozen_scores(seed, cap, world, agent, regime, demand, controller):
    return [episode(seed, world_seed, cap, world, agent, regime, demand, deepcopy(controller))[0]
            for world_seed in HOLDOUT]


def replay_seed(seed, cap, output, *, capture=None, retrain=False):
    if retrain:
        base_path = (output / f"base-{seed}.pkl").resolve()
        print("TRAIN", seed, flush=True)
        world, agent = fit(seed, **BASE_FIT)
        bundle = {"world": world, "agent": agent}
        with base_path.open("wb") as stream:
            pickle.dump(bundle, stream, protocol=pickle.HIGHEST_PROTOCOL)
        print("TRAINED", seed, getattr(agent, "dagger_log", ()), flush=True)
    else:
        base_path = ROOT / "results/models" / f"b0-{seed}.pkl"
        with base_path.open("rb") as stream:
            bundle = pickle.load(stream)
    world, agent = bundle["world"], _eval_clone(bundle["agent"])
    # Prediction statistics and optional feature learning are separate from this replay.
    agent.prediction_branch = None
    agent.online_feature_learner = None
    _warm_agent_readout_cache(agent)
    base = agent.milestone_training_rows
    summary = StageRegimeSummarizer(n_regimes=16, min_dwell=6, hysteresis=2,
                                    partition="survival_tree").fit_rows(base, lag=LAG)
    failure = TrunkPointFailureMemory(summary, sigma_mult=0.25, prior=4.0)
    failure.ingest_rows(base, include_failures=False)
    regime = OnlineRegimeContinuationUpdater(
        summary, summary.transform_rows(base, lag=LAG), horizon_stages=8,
        update_every=2, failure_memory=failure, failure_memory_weight=0.25, stage_abstain_lcb=0.45,
    )
    demand = demand_updater(world, agent, base)
    controller = AdaptiveSearchController()
    gate = OnlineWorldRefitGate(world, base, seed=seed, min_rel_gain=0.30, min_frames=1500, update_every=5)
    before = frozen_scores(seed, cap, world, agent, regime, demand, controller) if output is not None else None
    replay = []
    demand_updates = 0
    first_id = max(int(row["episode"]) for row in base) + 1
    for i, world_seed in enumerate(REPLAY):
        row, transitions = episode(seed, world_seed, cap, world, agent, regime, demand,
                                   controller, replay_id=first_id + i)
        if not transitions:
            raise RuntimeError(f"no observed transitions for seed {seed}, world {world_seed}")
        if capture is not None:
            capture(world_seed, transitions)
        controller.record_episode(row["frames"])
        regime.record_episode_rows(transitions, lag=LAG)
        demand_updates += int(demand.record_episode_rows(transitions))
        if gate.record_episode_rows(transitions):
            world = gate.world
            demand = demand_updater(world, agent, gate.combined_rows())
            demand_updates += int(demand.record_episode_rows(transitions))
        replay.append(row)
    if output is None:
        return {"seed": seed, "replay": replay}
    after = frozen_scores(seed, cap, world, agent, regime, demand, controller)
    checkpoint = output / f"replay-{seed}.pkl.gz"
    with gzip.open(checkpoint, "wb", compresslevel=1) as stream:
        pickle.dump({"world": world, "regime": regime, "demand": demand, "controller": controller,
                     "base_model": str(base_path)}, stream, protocol=pickle.HIGHEST_PROTOCOL)
    return {"seed": seed, "checkpoint": checkpoint.name, "replay": replay,
            "base_model": str(base_path), "base_training_frames": len(base),
            "regime_updates": regime.updates, "demand_updates": demand_updates,
            "world_refit": gate.snapshot(), "before": before, "after": after}


def summarize(rows, cap):
    before = [episode for seed in rows for episode in seed["before"]]
    after = [episode for seed in rows for episode in seed["after"]]
    original = np.array([episode["frames"] for episode in before])
    learned = np.array([episode["frames"] for episode in after])
    return {"pairs": len(before), "frames_before": float(original.mean()), "frames_after": float(learned.mean()),
            "median_before": float(np.median(original)), "median_after": float(np.median(learned)),
            "p90_before": float(np.percentile(original, 90)), "p90_after": float(np.percentile(learned, 90)),
            "max_before": int(original.max()), "max_after": int(learned.max()),
            "passes_before": sum(episode["passes"] for episode in before),
            "passes_after": sum(episode["passes"] for episode in after),
            "at_cap_before": int(np.count_nonzero(original == cap)),
            "at_cap_after": int(np.count_nonzero(learned == cap)),
            "wins": int(np.count_nonzero(learned > original)), "ties": int(np.count_nonzero(learned == original)),
            "losses": int(np.count_nonzero(learned < original))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap", type=int, default=1200)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--retrain", action="store_true", help="fit new base models with the historical recipe")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"cap": args.cap, "lag": LAG, "replay_worlds": REPLAY, "holdout_worlds": HOLDOUT, "seeds": [],
              "base_fit": BASE_FIT if args.retrain else "historical saved models"}
    with ThreadPoolExecutor(max_workers=len(TRAINED)) as pool:
        futures = [pool.submit(replay_seed, seed, args.cap, args.output, retrain=args.retrain) for seed in TRAINED]
        for future in as_completed(futures):
            row = future.result()
            report["seeds"].append(row)
            replay_frames = sum(episode["frames"] for episode in row["replay"])
            print(json.dumps({"seed": row["seed"], "replay_frames": replay_frames,
                              "world_refit": row["world_refit"], **summarize([row], args.cap)}), flush=True)
    report["seeds"].sort(key=lambda row: row["seed"])
    report["holdout"] = summarize(report["seeds"], args.cap)
    path = args.output / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report["holdout"]), flush=True)
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
