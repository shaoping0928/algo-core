"""Validate ordered frame requirements for uncovered Phase B macro states."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import Rule, RuleSelector, State, TransitionRequest  # noqa: E402
from probes.architecture_learned_macro import (  # noqa: E402
    MICRO, MacroStateEnv, _macro_candidate,
)
from probes.architecture_macro_trace import TOLERANCE, Trace, arrival, observation  # noqa: E402
from probes.architecture_rule_q_diagnosis import build_artifacts  # noqa: E402


def turning_points(path):
    """Keep reversals and the endpoint of an observed frame trajectory."""
    points = []
    direction = 0
    previous = path[0]
    for position in path[1:]:
        change = position - previous
        if abs(change) <= TOLERANCE:
            continue
        incoming = 1 if change > 0.0 else -1
        if direction and incoming != direction:
            points.append(previous)
        direction = incoming
        previous = position
    return (*points, previous)


@dataclass
class Route:
    rule: Rule
    start: float
    points: tuple[float, ...]
    target_key: tuple[int, ...]
    training_worlds: int

    @property
    def target(self):
        return {
            "position": self.points[-1], "key": self.target_key,
            "done": self.rule.effect.terminal, "goal": self.rule.effect.goal,
        }


class RouteCursor:
    """Request the next waypoint from existing frame rules at each step."""

    def __init__(self, route, bank):
        self.route = route
        self.bank = bank
        self.selector = RuleSelector()
        self.index = 0
        self.steps = 0
        self.predicted = None

    def choose(self, state):
        values = state.as_array()
        position = float(values[MICRO][0])
        if self.predicted is not None and abs(self.predicted - position) > TOLERANCE:
            return None, "frame_prediction_mismatch"
        while self.index < len(self.route.points):
            if abs(self.route.points[self.index] - position) > TOLERANCE:
                break
            self.index += 1
        if self.index == len(self.route.points):
            return None, "waypoints_complete"
        if self.steps >= self.route.rule.effect.duration:
            return None, "deadline"
        target = self.route.points[self.index]
        desired = values.copy()
        desired[MICRO] = target
        mask = np.zeros(state.dim, dtype=bool)
        mask[MICRO] = True
        candidates = self.selector.select(
            self.bank, 0, state, TransitionRequest(0, desired, mask),
            top_k=len(self.bank.rules(0)),
        ).candidates
        for _, rule in candidates:
            predicted = float(rule.effect.outcome(state)[MICRO][0])
            if rule.action is not None and abs(predicted - target) < abs(position - target):
                self.predicted = predicted
                self.steps += 1
                return int(rule.action), None
        return None, "no_frame_progress"


def make_env(artifacts, world, prefix=()):
    env = MacroStateEnv(world, artifacts["encoder"], artifacts["segmenter"])
    state = State(env.reset())
    for action in prefix:
        values, _, done = env.step(action)
        if done:
            raise ValueError("prefix ended before the recorded macro start")
        state = State(values)
    return env, state


def validate_route(artifacts, route, start):
    env, state = make_env(artifacts, start["world_seed"], start["prefix_actions"])
    if not np.allclose(state.as_array(), start["start"].as_array()):
        raise ValueError("validation replay did not reproduce the start")
    cursor = RouteCursor(route, artifacts["bank"])
    observed = observation(state, env)
    while True:
        action, reason = cursor.choose(state)
        if action is None:
            return arrival(route.target, observed) if reason == "waypoints_complete" else reason
        values, signal, done = env.step(action)
        state = State(values)
        observed = observation(state, env, signal)
        if done:
            result = arrival(route.target, observed)
            if result == "reached" and cursor.index != len(route.points) - 1:
                return "terminated_before_last_waypoint"
            return result


def fit_routes(artifacts):
    covered = {rule.condition.value for rule in artifacts["bank"].rules(1)}
    routes = defaultdict(list)
    details = []
    for source, segments in artifacts["training_segments"].items():
        if source in covered:
            continue
        shapes = defaultdict(list)
        for segment in segments:
            path = segment["micro_path"]
            points = turning_points(path)
            if len(points) > 1:
                key = (path[0], points, segment["end_key"], segment["terminal"], segment["goal"])
                shapes[key].append(segment)
        by_start = defaultdict(list)
        for key, support in shapes.items():
            worlds = len({segment["world_seed"] for segment in support})
            if worlds >= 2:
                by_start[key[0]].append((worlds, key, support))
        for start, candidates in by_start.items():
            starts = {}
            for segment in artifacts["heldout_segments"].get(source, ()):
                if abs(segment["micro_path"][0] - start) <= TOLERANCE:
                    starts.setdefault(segment["world_seed"], segment)
            for count, key, support in sorted(candidates, key=lambda item: (-item[0], item[1]))[:8]:
                example = min(support, key=lambda segment: segment["duration"])
                route = Route(_macro_candidate(source, example), start, key[1], key[2], count)
                results = Counter(validate_route(artifacts, route, node) for node in starts.values())
                reached = results["reached"]
                accepted = len(starts) >= 3 and 2 * reached >= len(starts)
                details.append({"source": source, "start": start, "points": route.points,
                                "target": route.target, "duration": route.rule.effect.duration,
                                "training_worlds": count, "heldout": dict(results), "accepted": accepted})
                if accepted:
                    route.rule.support = len(starts)
                    route.rule.successes = reached
                    routes[source].append(route)
    return routes, details


def episode(artifacts, trace, routes, world):
    env, state = make_env(artifacts, world)
    rows = []
    cursor = None
    observed = observation(state, env)
    route_results = []
    selector = RuleSelector()
    for _ in range(16):
        action = None
        if cursor is not None:
            action, reason = cursor.choose(state)
            if action is None:
                result = arrival(cursor.route.target, observed) if reason == "waypoints_complete" else reason
                route_results.append(result)
                cursor = None
        if action is None:
            decision = trace.decision(env, state)
            action = decision["action"]
            source = decision["source"]
            if source == "default_action":
                options = []
                request = trace.goal.request(state)
                for route in routes.get(observed["key"], ()):
                    if abs(route.start - observed["position"]) <= TOLERANCE:
                        branch = RouteCursor(route, artifacts["bank"])
                        next_action, _ = branch.choose(state)
                        if next_action is not None:
                            options.append((selector.score(route.rule, state, request), branch, next_action))
                if options:
                    _, cursor, action = max(options, key=lambda item: item[0])
        if cursor is not None:
            source = "ordered_requirement"
        values, signal, done = env.step(action)
        state = State(values)
        after = observation(state, env, signal)
        rows.append({"action": action, "source": source, "before": observed, "after": after,
                     "waypoint": cursor.route.points[cursor.index] if cursor else None})
        observed = after
        if done:
            if cursor is not None:
                result = arrival(cursor.route.target, observed)
                if result == "reached" and cursor.index != len(cursor.route.points) - 1:
                    result = "terminated_before_last_waypoint"
                route_results.append(result)
                cursor = None
            break
    if cursor is not None:
        result = arrival(cursor.route.target, observed)
        if result != "reached" or cursor.index != len(cursor.route.points) - 1:
            result = "episode_budget"
        route_results.append(result)
    return {"world": world, "success": observed["goal"], "routes": route_results, "steps": rows}


def run(seeds, training_episodes, worlds, seed_base):
    rows = []
    for seed in seeds:
        artifact = build_artifacts(seed, training_episodes, compare_admission=True, include_segments=True)
        artifact = artifact["replay_admission"]
        trace = Trace(artifact, audit_peers=False)
        routes, admission = fit_routes(artifact)
        runs = []
        for world in range(seed_base + seed * worlds, seed_base + (seed + 1) * worlds):
            base = trace.episode(world)
            candidate = episode(artifact, trace, routes, world)
            runs.append({"baseline": base, "ordered": candidate})
        wins = sum(pair["ordered"]["success"] and not pair["baseline"]["success"] for pair in runs)
        losses = sum(pair["baseline"]["success"] and not pair["ordered"]["success"] for pair in runs)
        counts = Counter(result for pair in runs for result in pair["ordered"]["routes"])
        baseline = sum(pair["baseline"]["success"] for pair in runs)
        row = {"seed": seed, "baseline_successes": baseline,
               "ordered_successes": baseline + wins - losses, "wins": wins, "losses": losses,
               "route_outcomes": dict(counts), "admission": admission, "worlds": runs}
        print(f"seed={seed} {baseline}/{worlds} -> {row['ordered_successes']}/{worlds}, routes={dict(counts)}", flush=True)
        rows.append(row)
    return {"seed_base": seed_base, "worlds_per_seed": worlds, "training_episodes": training_episodes, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="8")
    parser.add_argument("--worlds", type=int, default=20)
    parser.add_argument("--seed-base", type=int, default=1_100_000)
    parser.add_argument("--training-episodes", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run([int(seed) for seed in args.seeds.split(",")],
                 args.training_episodes, args.worlds, args.seed_base)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
