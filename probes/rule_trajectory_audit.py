"""Ablate individual world rules on held-out, actually executed commands.

Run with python -m probes.rule_trajectory_audit. The control gate stays in
force for all real actions. Only the offline forecast sees the shadow pool.
"""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import pickle
from unittest.mock import patch

import numpy as np

from core.arch import (AdaptiveProposalConfig, SystemConfig, TransitionOperatorConfig, WindowMemory,
                       build_search_system, connect_world, make_flappy_env)
from core.arch.rule_trajectory import audit_rule_trajectories
from core.arch.types import Transition, advance_action_history
from core.legacy.env.mountaincar_env import DelayedMountainCar


def mountain_car(seed):
    return connect_world(DelayedMountainCar(seed=seed, lag=0, cap=200))


FACTORIES = {"Flappy": make_flappy_env(max_t=500, lag=3), "MountainCar": mountain_car}


def _evaluate(system, worlds, base):
    """Record each real interaction of the ordinary frozen evaluator."""
    rows = []
    factory = system.env_factory

    def recording_factory(seed):
        env = factory(seed)
        reset, step = env.reset, env.step
        history, obs, index = np.empty(0), None, 0

        def start():
            nonlocal obs
            obs = reset()
            return obs

        def advance(action):
            nonlocal obs, history, index
            after, signal, done = step(action)
            rows.append(Transition(obs.copy(), action, after.copy(), signal, seed, index,
                                   history=history))
            obs = after
            index += 1
            history = advance_action_history(history, action, system.config.max_history)
            return after, signal, done

        env.reset, env.step = start, advance
        return env

    with patch.object(system, "env_factory", recording_factory):
        metrics = system.evaluate(worlds, seed_base=base, details=True)
    return rows, metrics["world_net_returns"]


def _operator_totals(learners):
    totals = Counter()
    for learner in learners:
        totals.update(learner.operator_bank.stats)
    return totals


def _training_feedback(batch, weighted):
    """Count coordinate forecasts once, keeping joint gains separate."""
    selected = 0
    gains = []
    votes = 0
    for row in batch:
        feedback = row.info.get("rule_feedback", {})
        singles = feedback.get("selected", {})
        selected += len(singles)
        if weighted:
            for coord, group in feedback.get("ensembles", {}).items():
                if coord in singles or len(group["votes"]) < 2:
                    raise AssertionError("ambiguous ensemble attribution")
                gains.append(group["gain"])
                votes += len(group["votes"])
    result = dict(training_shadow_selections=selected)
    if weighted:
        result.update(training_shadow_ensembles=len(gains),
                      training_shadow_ensemble_votes=votes,
                      training_shadow_ensemble_gain_sum=fsum(gains))
    return result


def run(name, seed=22101, rounds=4, steps=384, worlds=3, *, transition_operators=False,
        shadow_audit=None, adaptive_proposals=False, regional_proposals=False,
        weighted_predictions=False):
    factory = FACTORIES[name]
    operator_config = TransitionOperatorConfig() if transition_operators else None
    if regional_proposals:
        if not adaptive_proposals:
            raise ValueError("regional_proposals requires adaptive_proposals=True")
        proposal_config = AdaptiveProposalConfig(regional=True)
    else:
        proposal_config = AdaptiveProposalConfig() if adaptive_proposals else None
    cfg = SystemConfig(steps_per_round=steps, rounds=rounds, max_episode_steps=200,
                       horizon=3, epsilon=.4, max_history=3, seed=seed, experience_tree=True)
    system = build_search_system(
        factory, cfg, memory=WindowMemory(factory(seed).obs_dim, 2), node_circuit_gpu=False,
        n_trees=4, min_leaf=2, step_stride=1, beam_width=6, ensemble_rounds=1,
        drop_terminal=True, residual_rules=True, world_rule_review=True, world_rule_affine=True,
        world_rule_operators=operator_config, world_rule_proposals=proposal_config,
        world_rule_weighted_predictions=weighted_predictions)
    training, checkpoints = [], []
    learners = system.world.rule_bank.learners
    for i in range(rounds):
        system.begin_training_round()
        clocks = [m.clock for m in learners]
        if transition_operators:
            initial = _operator_totals(learners)
        batch = (system.collect_round() if shadow_audit is None
                 else shadow_audit.collect_round(system, i + 1))
        training.extend(batch)
        if transition_operators:
            # Counters may span fits. Qualification is local to this background.
            totals = _operator_totals(learners)
            operators = dict(stats=dict(totals - initial), cumulative=dict(totals),
                             qualified_before_refit=sum(len(m.operator_bank.operators()) for m in learners))
        # Use the identical held-out actions for both backgrounds. Do not let
        # pre-fit predictions choose actions or change the learned rule bank.
        prior = deepcopy(system.world) if any(m.active() for m in learners) else None
        system.fit(training)
        if i == 0:  # No residual trials before the initial world fit.
            continue
        events = Counter()
        truncated = False
        for m, start in zip(learners, clocks, strict=True):
            events.update(e["action"] for e in m.events if e["step"] > start)
            if len(m.events) == m.events.maxlen and m.events[0]["step"] > start:
                truncated = True
        feedback = _training_feedback(batch, weighted_predictions)
        base = 10_000_000 + seed + i * worlds
        rows, returns = _evaluate(system, worlds, base)
        snapshot = pickle.dumps(system.world)
        encoded = system.encode_transitions(rows, observe_regions=False, observe_edges=False)
        report = audit_rule_trajectories(system.world, encoded)
        if transition_operators:
            operators["qualified_after_refit"] = sum(len(m.operator_bank.operators()) for m in learners)
            report["transition_operators"] = operators
        if prior is not None:
            report["before_refit"] = audit_rule_trajectories(prior, encoded)
        if snapshot != pickle.dumps(system.world):
            raise AssertionError("the diagnostic changed the trained world")
        repeat, repeated_returns = _evaluate(system, worlds, base)
        if repeated_returns != returns or pickle.dumps(rows) != pickle.dumps(repeat):
            raise AssertionError("the diagnostic changed a real trajectory")
        checkpoints.append(dict(round=i+1, base=base, steps=len(rows), returns=returns,
                                training_events=dict(events), possibly_truncated=truncated,
                                **feedback,
                                unchanged_world=True, unchanged_trajectory=True,
                                digest=sha256(pickle.dumps(rows)).hexdigest(), **report))
    result = dict(task=name, seed=seed, train_steps=len(training), checkpoints=checkpoints)
    if weighted_predictions:
        result["weighted_predictions"] = True
    if transition_operators:
        result["transition_operator_config"] = asdict(operator_config)
    if adaptive_proposals:
        result["adaptive_proposals"] = dict(config=asdict(proposal_config),
                                            counts=[dict(m.proposal_stats) for m in learners])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=list(FACTORIES), choices=list(FACTORIES))
    parser.add_argument("--seed", type=int, default=22101)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--steps", type=int, default=384)
    parser.add_argument("--worlds", type=int, default=3)
    parser.add_argument("--transition-operators", action="store_true",
                        help="Learn reusable operators from factual world-rule predictions")
    parser.add_argument("--adaptive-proposals", action="store_true",
                        help="Reduce discovery for consistent high-credit predictions")
    parser.add_argument("--regional-proposals", action="store_true",
                        help="Focus adaptive proposals on regions with high past error")
    parser.add_argument("--weighted-predictions", action="store_true",
                        help="Combine active predictions and compare with the same pool's winner")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.regional_proposals and not args.adaptive_proposals:
        parser.error("--regional-proposals requires --adaptive-proposals")
    if args.output is None and args.weighted_predictions:
        args.output = Path(f"results/transition_operators/weighted_control{args.seed}.json")
    if args.output is None and args.adaptive_proposals:
        mode = "regional" if args.regional_proposals else "adaptive"
        args.output = Path(f"results/transition_operators/{mode}_control{args.seed}.json")
    if args.output is None:
        args.output = (Path(f"results/transition_operators/control{args.seed}.json")
                       if args.transition_operators else Path("results/rule_trajectory_audit.json"))
    if args.rounds < 2 or min(args.steps, args.worlds) < 1:
        parser.error("need at least two training rounds and positive steps and worlds")
    reports = []
    for task in args.tasks:
        report = run(task, args.seed, args.rounds, args.steps, args.worlds,
                     transition_operators=args.transition_operators,
                     adaptive_proposals=args.adaptive_proposals,
                     regional_proposals=args.regional_proposals,
                     weighted_predictions=args.weighted_predictions)
        reports.append(report)
        for cp in report["checkpoints"]:
            print(task, "round", cp["round"], "windows", cp["windows"],
                  "active", len(cp["rules"]), "unchanged", cp["unchanged_trajectory"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(reports, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
