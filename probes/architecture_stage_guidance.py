"""Trace the value and credit of a stage request on paired CueGate starts."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from core.arch import RuleSelector, State, TransitionRequest
from core.arch.stage_guidance import StageAttempt, StageGuidance
from probes.architecture_learned_macro import MICRO
from probes.architecture_macro_progress import fit_routes, make_env
from probes.architecture_macro_trace import TOLERANCE, Trace, arrival, observation
from probes.architecture_rule_q_diagnosis import build_artifacts


def find_start(artifacts, trace, routes, seed):
    env, state = make_env(artifacts, seed)
    prefix = []
    for _ in range(16):
        observed = observation(state, env)
        decision = trace.decision(env, state)
        options = [
            (rule_id, route) for rule_id, route in routes.get(observed["key"], ())
            if abs(route.start - observed["position"]) <= TOLERANCE
        ]
        if decision["source"] == "default_action" and options:
            return prefix, state, observed, options
        action = decision["action"]
        values, _, done = env.step(action)
        if done:
            break
        prefix.append(action)
        state = State(values)
    return None


def candidate_rows(estimates):
    return [
        {"action": item.rule.action, "rule_id": item.rule.id, "local": item.local,
         "distance": item.distance, "demand_gain": item.gain, "guided": item.guided}
        for item in estimates
    ]


def rank_proposals(options, selector, guidance, state, request):
    ranked = []
    for rule_id, route in options:
        prior = route.rule.reliability
        confidence = guidance.forecast(rule_id, prior)
        score = selector.score(route.rule, state, request) * confidence / prior
        ranked.append((score, confidence, rule_id, route))
    return ranked


def replay(artifacts, guidance, seed, prefix, route, attempt, enabled):
    env, state = make_env(artifacts, seed, prefix)
    waypoint = 0
    rows = []
    starts = []
    observed = observation(state, env)
    outcome = "deadline"
    reached = False
    for _ in range(attempt.remaining):
        target = route.points[waypoint]
        desired = state.as_array().copy()
        desired[MICRO] = target
        mask = np.zeros(state.dim, dtype=bool)
        mask[MICRO] = True
        request = TransitionRequest(0, desired, mask, parent_rule=attempt.rule_id,
                                    deadline=attempt.remaining)
        estimates = guidance.score(state, request, attempt.predicted_arrival)
        if not estimates:
            outcome, reached = "no_eligible_frame_rule", None
            break
        local = max(estimates, key=lambda item: item.local)
        guided = max(estimates, key=lambda item: item.guided)
        picked = guided if enabled else local
        values, signal, done = env.step(picked.rule.action)
        attempt.commit(picked.rule.id)
        after_state = State(values)
        after = observation(after_state, env, signal)
        rows.append({
            "before": observed, "after": after, "waypoint": target,
            "candidates": candidate_rows(estimates), "local_choice": local.rule.action,
            "guided_choice": guided.rule.action, "committed": picked.rule.action,
            "committed_rule": picked.rule.id,
            "dopamine": signal.dopamine, "pain": signal.pain,
            "actual_distance": float(abs(after["position"] - target)),
        })
        starts.append((state, request))
        if abs(after["position"] - target) <= TOLERANCE:
            waypoint += 1
        if done or waypoint == len(route.points):
            outcome = arrival(route.target, after)
            if outcome == "reached" and waypoint != len(route.points):
                outcome = "terminated_before_last_waypoint"
            reached = outcome == "reached"
            break
        state, observed = after_state, after
    return {"outcome": outcome, "reached": reached, "frames": rows}, starts


def replay_online(artifacts, online, seed, prefix, proposals):
    score, prior, rule_id, route = max(proposals, key=lambda item: item[0])
    if score <= 0.0:
        return None
    attempt = StageAttempt(rule_id, prior, route.rule.effect.duration)
    rollout, _ = replay(artifacts, online, seed, prefix, route, attempt, True)
    feedback = online.settle(attempt, rollout["reached"])
    return {"rule_id": rule_id, "rollout": rollout, "feedback": feedback,
            "updated_forecast": online.forecast(rule_id, route.rule.reliability)}


def run(seed, training_episodes, worlds, world_base):
    artifacts = build_artifacts(
        seed, training_episodes, compare_admission=True, include_segments=True,
    )["replay_admission"]
    trace = Trace(artifacts, audit_peers=False)
    fitted, admission = fit_routes(artifacts)
    routes = {}
    rule_id = 0
    for key, options in fitted.items():
        routes[key] = []
        for route in options:
            routes[key].append((rule_id, route))
            rule_id += 1
    selector = RuleSelector()
    online = StageGuidance(artifacts["bank"])
    rows = []
    counts = Counter()
    for world in range(world_base, world_base + worlds):
        start = find_start(artifacts, trace, routes, world)
        if start is None:
            counts["no_request"] += 1
            continue
        prefix, state, observed, options = start
        guidance = StageGuidance(artifacts["bank"])
        request = trace.goal.request(state)
        proposals = rank_proposals(options, selector, guidance, state, request)
        score, confidence, rule_id, route = max(proposals, key=lambda item: item[0])
        if score <= 0.0:
            counts["no_ranked_request"] += 1
            continue
        deadline = route.rule.effect.duration
        local, _ = replay(artifacts, guidance, world, prefix, route,
                          StageAttempt(rule_id, confidence, deadline), False)
        attempt = StageAttempt(rule_id, confidence, deadline)
        guided, starts = replay(artifacts, guidance, world, prefix, route, attempt, True)
        feedback = guidance.settle(attempt, guided["reached"])
        updated = guidance.forecast(rule_id, route.rule.reliability)
        updated_proposals = rank_proposals(options, selector, guidance, state, request)
        for frame, (start_state, frame_request) in zip(guided["frames"], starts):
            estimates = guidance.score(start_state, frame_request, updated)
            frame["reread_after_feedback"] = candidate_rows(estimates)

        # Keep a separate online replay, so earlier evaluation outcomes cannot
        # change either member of the frozen pair.
        online_result = replay_online(
            artifacts, online, world, prefix,
            rank_proposals(options, selector, online, state, request),
        )
        first = guided["frames"][0] if guided["frames"] else None
        if first and first["local_choice"] != first["guided_choice"]:
            counts["first_action_changed"] += 1
        counts["requests"] += 1
        counts["local_reached"] += int(local["reached"] is True)
        counts["guided_reached"] += int(guided["reached"] is True)
        counts["censored"] += int(guided["reached"] is None)
        counts["positive_credit"] += int(feedback["stage_change"] > 0.0)
        counts["negative_credit"] += int(feedback["stage_change"] < 0.0)
        counts["online_reached"] += int(
            online_result is not None and online_result["rollout"]["reached"] is True
        )
        rows.append({
            "world": world, "prefix": prefix, "start": observed, "rule_id": rule_id,
            "target": route.target, "waypoints": route.points, "deadline": deadline,
            "proposals": [
                {"rule_id": alternative_id, "score": value, "arrival_prior": prior,
                 "score_after_feedback": revised[0],
                 "target": alternative.target, "training_worlds": alternative.training_worlds,
                 "validation_support": alternative.rule.support}
                for (value, prior, alternative_id, alternative), revised
                in zip(proposals, updated_proposals)
            ],
            "local": local, "guided": guided, "feedback": feedback,
            "arrival_after_feedback": updated,
            "online": online_result,
        })
    return {"training_seed": seed, "world_base": world_base, "worlds": worlds,
            "counts": dict(counts), "admission": admission, "episodes": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="8")
    parser.add_argument("--training-episodes", type=int, default=200)
    parser.add_argument("--worlds", type=int, default=40)
    parser.add_argument("--world-base", type=int, default=1_800_000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    for seed in map(int, args.seeds.split(",")):
        result = run(seed, args.training_episodes, args.worlds, args.world_base + seed * args.worlds)
        print(f"seed={seed} {result['counts']}", flush=True)
        results.append(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
