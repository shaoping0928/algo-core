"""Trace Phase B rule admission, selection, simulated plans and real arrivals."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import RuleExecutor, State  # noqa: E402
from probes.architecture_learned_macro import (  # noqa: E402
    EVAL_SEED_BASE, LearnedMacroGoal, MacroSelector, MacroStateEnv, _state_macro_key,
)
from probes.architecture_rule_q_diagnosis import build_artifacts  # noqa: E402

TOLERANCE = 0.02


def observation(state, env, signal=None):
    return {
        "key": _state_macro_key(state),
        "position": float(state.as_array()[0]),
        "true_phase": env.env.phase,
        "done": bool(signal and signal.done),
        "goal": bool(signal and signal.done and signal.dopamine > 0.5),
    }


def arrival(target, observed):
    if abs(observed["position"] - target["position"]) > TOLERANCE:
        return "requirement_unreached"
    if (observed["done"], observed["goal"]) != (target["done"], target["goal"]):
        return "terminal_or_goal_mismatch"
    if observed["key"][:2] != target["key"][:2]:
        return "stage_mismatch"
    if observed["key"] != target["key"]:
        return "belief_mismatch"
    return "reached"


class Trace:
    def __init__(self, artifacts, *, soft_belief=False, audit_peers=True):
        self.artifacts = artifacts
        self.soft_belief = soft_belief
        self.audit_peers = audit_peers
        self.bank = artifacts["bank"]
        self.selector = MacroSelector()
        self.executor = RuleExecutor(
            self.bank, self.selector, learn=False, tolerance=TOLERANCE,
        )
        self.goal = LearnedMacroGoal(artifacts["goal_macro"])
        macro = artifacts["macro"]
        self.targets = {
            rule_id: {"key": key[1], "done": key[2], "goal": key[3]}
            for key, rule_id in macro["accepted"].items()
        }
        self.admission = {}
        for (source, *_), candidate in macro["validation"].items():
            self.admission.setdefault(source, []).append(candidate)
        self.sources = {rule.condition.value for rule in self.bank.rules(1)}

    def predict_rule(self, state, request, rule):
        outcome = self.executor.execute(state, request, rule=rule)
        target = dict(
            self.targets[rule.id], position=float(rule.requirement.target[0]),
            deadline=rule.effect.duration,
        )
        return {
            "rule_id": rule.id, "target": target, "actions": outcome.actions,
            "imagined_success": bool(outcome.success and outcome.actions and outcome.states),
            "imagined_error": float(outcome.error) if outcome.states else None,
        }
    def replay_plan(self, env, detail):
        if detail["imagined_success"]:
            branch = copy.deepcopy(env)
            frames = []
            for action in detail["actions"]:
                values, signal, done = branch.step(action)
                frames.append(observation(State(values), branch, signal))
                if done:
                    break
            detail["real_plan_frames"] = frames
            detail["real_plan_outcome"] = arrival(detail["target"], frames[-1])
        return detail

    def inspect_rule(self, env, state, request, rule):
        return self.replay_plan(env, self.predict_rule(state, request, rule))

    def peer_plans(self, env, state, request, peers):
        model = env.segmenter.belief_model
        for peer in peers:
            peer_request = replace(request, context={"macro_key": peer})
            distance = 0.0
            if model is not None:
                belief = env.segmenter.model.belief
                distance = float(np.linalg.norm(belief - model.centers[peer[2]], ord=1))
            for score, rule in self.selector.select(
                self.bank, 1, state, peer_request, top_k=len(self.bank.rules(1)),
            ).candidates:
                plan = self.predict_rule(state, peer_request, rule)
                plan.update(belief_distance=distance, soft_score=score / (1.0 + distance))
                yield plan

    def decision(self, env, state):
        request = self.goal.request(state)
        key = request.context["macro_key"]
        selected = self.selector.select(self.bank, 1, state, request).rule
        peers = sorted(source for source in self.sources if source[:2] == key[:2])
        detail = {
            "start": observation(state, env), "source": "default_action",
            "action": 0, "base_key_covered": bool(peers),
        }
        if selected is not None:
            plan = self.inspect_rule(env, state, request, selected)
            detail["plan"] = plan
            if plan["imagined_success"]:
                detail.update(status="rule_action", source="rule", action=plan["actions"][0])
            else:
                detail["status"] = "imagined_requirement_unreached"
        elif key in self.sources:
            detail["status"] = "selector_filtered"
        elif key in self.admission:
            has_heldout = any(candidate["heldout"] for candidate in self.admission[key])
            detail["status"] = "replay_rejected" if has_heldout else "no_heldout_segment"
        elif self.artifacts["training_frame_keys"][key]:
            detail["status"] = "no_training_segment_from_key"
        else:
            detail["status"] = "unseen_training_key"

        if (self.audit_peers or self.soft_belief) and key not in self.sources and peers:
            alternatives = list(self.peer_plans(env, state, request, peers))
            if self.soft_belief:
                plan = max(
                    (plan for plan in alternatives if plan["imagined_success"]),
                    key=lambda plan: (plan["soft_score"], -plan["rule_id"]), default=None,
                )
                if plan is not None:
                    detail["exact_key_status"] = detail["status"]
                    detail.update(
                        status="soft_rule_action", source="rule", action=plan["actions"][0],
                        plan=self.replay_plan(env, plan),
                    )
            if self.audit_peers:
                detail["other_belief_plans"] = [self.replay_plan(env, plan) for plan in alternatives]
        return detail

    def episode(self, seed, forced_actions=None):
        env = MacroStateEnv(seed, self.artifacts["encoder"], self.artifacts["segmenter"])
        state = State(env.reset())
        rows = []
        steps = range(16) if forced_actions is None else range(len(forced_actions))
        for step in steps:
            row = self.decision(env, state)
            action = row["action"] if forced_actions is None else forced_actions[step]
            values, signal, done = env.step(action)
            state = State(values)
            row.update(committed_action=action, after=observation(state, env, signal))
            rows.append(row)
            if done:
                break
        if forced_actions is None:
            for step, row in enumerate(rows):
                if row["source"] != "rule":
                    continue
                plan = row["plan"]
                event = "deadline_or_episode_end"
                for cursor in range(step, min(step + plan["target"]["deadline"], len(rows))):
                    current = rows[cursor]
                    if current["source"] != "rule" or current["plan"]["rule_id"] != plan["rule_id"]:
                        event = "replanned_before_arrival"
                        break
                    if arrival(plan["target"], current["after"]) == "reached":
                        event = "reached"
                        break
                row["closed_loop_outcome"] = event
        return {"world": seed, "success": rows[-1]["after"]["goal"], "steps": rows}


def summarize(episodes):
    rows = [row for episode in episodes for row in episode["steps"]]
    failed = [row for episode in episodes if not episode["success"] for row in episode["steps"]]
    return {
        "successes": sum(episode["success"] for episode in episodes),
        "decisions": dict(Counter(row["status"] for row in rows)),
        "failed_episode_decisions": dict(Counter(row["status"] for row in failed)),
        "real_plan_outcomes": dict(Counter(
            row["plan"]["real_plan_outcome"] for row in rows if row["source"] == "rule"
        )),
        "closed_loop_outcomes": dict(Counter(
            row["closed_loop_outcome"] for row in rows if "closed_loop_outcome" in row
        )),
        "rule_frames_in_failed_episodes": sum(row["source"] == "rule" for row in failed),
        "other_belief_coverage": sum("other_belief_plans" in row for row in rows),
        "other_belief_real_arrival": sum(
            any(plan.get("real_plan_outcome") in ("reached", "belief_mismatch")
                for plan in row.get("other_belief_plans", ())) for row in rows
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="0,1,2,3,4,5")
    parser.add_argument("--training-episodes", type=int, default=200)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"training_episodes": args.training_episodes, "eval_episodes": args.eval_episodes, "rows": []}
    for seed in map(int, args.seeds.split(",")):
        cases = {}
        worlds = range(EVAL_SEED_BASE + seed * args.eval_episodes,
                       EVAL_SEED_BASE + (seed + 1) * args.eval_episodes)
        for name, clusters in (("hmm", 0), ("belief", 4)):
            artifacts = build_artifacts(seed, args.training_episodes, clusters)
            trace = Trace(artifacts)
            episodes = [trace.episode(world) for world in worlds]
            macro = artifacts["macro"]
            cases[name] = {
                "admission": [
                    {"source": key[0], "end": key[1], "terminal": key[2], "goal": key[3],
                     "accepted": key in macro["accepted"], **value}
                    for key, value in macro["validation"].items()
                ],
                "summary": summarize(episodes), "episodes": episodes,
            }
            if name == "belief":
                shadow = [trace.episode(episode["world"], [
                    row["committed_action"] for row in episode["steps"]
                ]) for episode in cases["hmm"]["episodes"]]
                cases[name]["on_hmm_prefixes"] = {"summary": summarize(shadow), "episodes": shadow}
            print(f"seed={seed} mode={name} {cases[name]['summary']}", flush=True)
        report["rows"].append({"seed": seed, **cases})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
