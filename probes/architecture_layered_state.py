"""Phase A probe: persistent macro state and macro-state transitions.

State layout:

    [position, phase, goal_id, alignment, cue]

    position  : micro state
    phase     : 0 approach, 1 return, 2 done
    goal_id   : 0 gate, 1 origin, 2 right, 3 done
    alignment : progress toward the active goal
    cue       : 0/1, fixed per episode

The macro coordinates are persistent and change only at macro events (gate
reached, goal reached).  Frame rules are learned on the micro coordinate only.
Macro rules are learned from real macro-state jumps:

    before: (phase, goal, cue)
    after : (phase', goal', alignment', cue)
    requirement: the micro position at the jump

This is a probe.  The core rule layer only knows `RuleEffect.indices` and
`Rule.requirement`; the phase/goal semantics live here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    EdgeBank,
    RuleBank,
    RuleEffect,
    RuleExecutor,
    RuleLearner,
    RulePlanner,
    RuleSelector,
    ScalarObjective,
    Signal,
    SlotNodeBank,
    State,
    SystemConfig,
    TransitionRequest,
    VectorCondition,
    build_reference_q_system,
    state_distance,
)


MICRO = np.asarray([0], dtype=int)
MACRO = np.asarray([1, 2, 3, 4], dtype=int)
FRAME_CONDITION = np.asarray([0, 1, 2, 4], dtype=int)
MACRO_CONDITION = np.asarray([1, 2, 4], dtype=int)


class CueGateMacro:
    action_space = (0, 1)
    obs_dim = 5

    def __init__(
        self, seed: int = 0, gate: float = 0.5, step: float = 0.25,
    ):
        self.seed = int(seed)
        self.gate = float(gate)
        self.step_size = float(step)
        self.rng = np.random.RandomState(self.seed)
        self.reset()

    def reset(self) -> np.ndarray:
        self.position = 0.0
        self.phase = 0
        self.goal_id = 0
        self.alignment = 0.0
        self.cue = int(self.rng.randint(2))
        return self.obs()

    def obs(self) -> np.ndarray:
        return np.asarray([
            self.position, float(self.phase), float(self.goal_id),
            self.alignment, float(self.cue),
        ])

    def step(self, action: int):
        direction = 1.0 if int(action) == 1 else -1.0
        self.position = float(np.clip(
            self.position + direction * self.step_size, 0.0, 1.0,
        ))
        signal = Signal()
        done = False
        if self.phase == 0:
            self.alignment = float(np.clip(
                self.position / self.gate, 0.0, 1.0,
            ))
            if self.position >= self.gate - 1e-9:
                self.phase = 1
                self.goal_id = 1 if self.cue == 0 else 2
                self.alignment = 0.0
        elif self.phase == 1:
            target = 0.0 if self.cue == 0 else 1.0
            self.alignment = float(np.clip(
                1.0 - abs(self.position - target), 0.0, 1.0,
            ))
            if abs(self.position - target) <= 1e-9:
                self.phase = 2
                self.goal_id = 3
                self.alignment = 1.0
                done = True
                signal = Signal(dopamine=1.0, done=True)
        return self.obs(), signal, done


def _macro_key(state: State):
    values = state.as_array()
    return (
        int(round(float(values[1]))),
        int(round(float(values[2]))),
        int(round(float(values[4]))),
    )


class MacroGoal:
    level = 1

    def request(self, state: State) -> TransitionRequest:
        values = state.as_array()
        cue = float(values[4])
        desired = np.asarray([0.0, 2.0, 3.0, 1.0, cue])
        mask = np.zeros(5, dtype=bool)
        mask[MACRO] = True
        return TransitionRequest(
            level=1, desired=desired, desired_mask=mask,
        )

    def distance(self, state: State) -> float:
        values = state.as_array()
        cue = float(values[4])
        desired = np.asarray([0.0, 2.0, 3.0, 1.0, cue])
        mask = np.zeros(5, dtype=bool)
        mask[MACRO] = True
        return state_distance(state, desired, mask=mask)

    def satisfied(self, state: State) -> bool:
        return bool(round(float(state.as_array()[1])) == 2)


def _frame_condition(state: State, context):
    return VectorCondition(
        state.as_array()[FRAME_CONDITION].copy(),
        radius=0.02,
        indices=FRAME_CONDITION,
    )


def _frame_rule(bank: RuleBank, state: State, action: int):
    matches = [
        rule for rule in bank.match(0, state, {})
        if rule.action is not None and int(rule.action) == int(action)
    ]
    if not matches:
        return None
    return max(matches, key=lambda item: (item.reliability, item.support))


def _frame_error(rule: RuleEffect, state: State, next_state: State) -> float:
    predicted = rule.outcome(state)
    return float(abs(
        next_state.as_array()[MICRO] - predicted[MICRO]
    ).sum())


def learn_frame_rules(
    episodes: int = 200, seed: int = 0, max_steps: int = 16,
) -> RuleBank:
    rng = np.random.RandomState(seed)
    bank = RuleBank()
    learner = RuleLearner(
        bank, error_threshold=0.05, effect_rate=0.5,
        condition_factory=_frame_condition,
    )
    env = CueGateMacro(seed=seed)
    for _ in range(int(episodes)):
        obs = env.reset()
        for _ in range(int(max_steps)):
            state = State(np.asarray(obs))
            action = int(rng.randint(2))
            next_obs, signal, done = env.step(action)
            next_state = State(np.asarray(next_obs))
            rule = _frame_rule(bank, state, action)
            error = (
                float("inf") if rule is None
                else _frame_error(rule.effect, state, next_state)
            )
            learner.observe(
                0, state, action, next_state, signal,
                prediction_error=error,
                effect_indices=MICRO,
            )
            obs = next_obs
            if done:
                break
    return bank


def collect_macro_transitions(
    bank: RuleBank, episodes: int = 100, seed: int = 0,
    max_steps: int = 16,
) -> dict:
    rng = np.random.RandomState(seed + 20_000)
    env = CueGateMacro(seed=seed + 20_000)
    segments = {}
    for _ in range(int(episodes)):
        obs = env.reset()
        state = State(np.asarray(obs))
        segment_start = state
        segment_key = _macro_key(state)
        rule_ids = []
        used = 0
        for _ in range(int(max_steps)):
            action = int(rng.randint(2))
            rule = _frame_rule(bank, state, action)
            if rule is not None:
                rule_ids.append(rule.id)
            next_obs, signal, done = env.step(action)
            next_state = State(np.asarray(next_obs))
            used += 1
            next_key = _macro_key(next_state)
            if next_key != segment_key or done:
                if rule_ids:
                    segments.setdefault(segment_key, []).append({
                        "start": segment_start,
                        "end": next_state,
                        "rule_ids": tuple(rule_ids),
                        "duration": used,
                        "done": bool(done),
                    })
                if done:
                    break
                state = next_state
                segment_start = next_state
                segment_key = next_key
                rule_ids = []
                used = 0
            else:
                state = next_state
    return segments


def learn_macro_rules(
    bank: RuleBank, train: dict, heldout: dict,
) -> dict:
    learner = RuleLearner(bank)
    accepted = {}
    rejected = {}
    for key, candidates in train.items():
        candidate = min(candidates, key=lambda item: item["duration"])
        before = candidate["start"].as_array()
        after = candidate["end"].as_array()
        condition = VectorCondition(
            before[MACRO_CONDITION].copy(),
            radius=0.1,
            indices=MACRO_CONDITION,
        )
        effect = RuleEffect(
            target=after[MACRO].copy(),
            indices=MACRO,
            duration=candidate["duration"],
        )
        requirement = RuleEffect(
            target=after[MICRO].copy(),
            indices=MICRO,
        )

        def validate(rule, key=key, effect=effect, requirement=requirement):
            segments = heldout.get(key)
            if not segments:
                return False
            probe = min(segments, key=lambda item: item["duration"])
            # The candidate effect must agree with the held-out macro jump.
            if not np.allclose(
                probe["end"].as_array()[MACRO], effect.target,
            ):
                return False
            executor = RuleExecutor(
                bank, RuleSelector(), learn=False, tolerance=0.02,
            )
            mask = np.ones(requirement.target.size, dtype=bool)
            request = TransitionRequest(
                level=0,
                desired=requirement.target,
                desired_mask=mask,
                deadline=effect.duration,
            )
            outcome = executor.execute(probe["start"], request)
            return bool(outcome.success)

        rule = learner.compose_if_better(
            candidate["rule_ids"], 1, condition, effect,
            validate=validate, requirement=requirement,
        )
        if rule is None:
            rejected[key] = {
                "duration": int(candidate["duration"]),
                "effect": effect.target.tolist(),
            }
        else:
            accepted[key] = int(rule.id)
    return {
        "accepted": accepted,
        "rejected": rejected,
        "macro_rules": len(bank.rules(1)),
    }


def evaluate_rule(
    bank: RuleBank, episodes: int = 20, seed: int = 0,
    max_steps: int = 16,
) -> dict:
    planner = RulePlanner(
        MacroGoal(), bank, RuleSelector(), fallback=None, tolerance=0.02,
    )
    env = CueGateMacro(seed=seed)
    successes = 0
    steps = []
    for _ in range(int(episodes)):
        obs = env.reset()
        state = State(np.asarray(obs))
        used = 0
        for _ in range(int(max_steps)):
            plan = planner.plan(
                state, None, None, ScalarObjective(0.9), (0, 1),
                np.zeros(0),
            )
            if not plan.actions:
                break
            next_obs, signal, done = env.step(int(plan.actions[0]))
            used += 1
            state = State(np.asarray(next_obs))
            if done:
                if signal.dopamine > 0.5:
                    successes += 1
                break
        steps.append(used)
    return {
        "success_rate": successes / float(max(episodes, 1)),
        "mean_steps": float(np.mean(steps)) if steps else 0.0,
    }


def evaluate_q(
    mode: str, seed: int = 0, episodes: int = 20,
) -> dict:
    config = SystemConfig(
        rounds=3, steps_per_round=300, max_episode_steps=16,
        horizon=2, epsilon=0.3, epsilon_decay=0.5, seed=seed,
    )
    kwargs = dict(
        quadratic=True, ridge=1e-2, inner_iters=4, tau=0.3,
        feature_map="quadratic", replay_size=1200,
    )
    if mode == "edge":
        bank = SlotNodeBank(
            max_nodes=5, slot_dim=1, active=5,
            kinds=["observed"] * 5,
        )
        edges = EdgeBank(record_cross=True)
        system = build_reference_q_system(
            lambda value: CueGateMacro(seed=value), config,
            edge_lookahead=True, node_bank=bank, edge_bank=edges,
            **kwargs,
        )
    else:
        system = build_reference_q_system(
            lambda value: CueGateMacro(seed=value), config,
            lookahead=(mode == "lookahead"), **kwargs,
        )
    system.run()
    metrics = system.evaluate(
        worlds=int(episodes), seed_base=95_000 + int(seed) * int(episodes),
    )
    return {
        "success_rate": float(metrics["success_rate"]),
        "mean_steps": float(metrics["mean_steps"]),
        "mean_return": float(metrics["mean_return"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--learn-episodes", type=int, default=220)
    parser.add_argument("--segment-episodes", type=int, default=120)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument(
        "--output", type=Path,
        default=_ROOT / "results" / "architecture_layered_state.json",
    )
    args = parser.parse_args()

    report = {
        "task": "cue_gate_macro",
        "seeds": int(args.seeds),
        "learn_episodes": int(args.learn_episodes),
        "segment_episodes": int(args.segment_episodes),
        "eval_episodes": int(args.eval_episodes),
        "rule": [],
        "q": [],
        "lookahead": [],
        "edge": [],
    }
    for seed in range(int(args.seeds)):
        bank = learn_frame_rules(
            episodes=args.learn_episodes, seed=seed,
        )
        train = collect_macro_transitions(
            bank, episodes=args.segment_episodes, seed=seed,
        )
        heldout = collect_macro_transitions(
            bank, episodes=max(args.segment_episodes // 3, 20),
            seed=seed + 100,
        )
        macro = learn_macro_rules(bank, train, heldout)
        rule_metrics = evaluate_rule(
            bank, episodes=args.eval_episodes, seed=seed,
        )
        rule_metrics.update({
            "training_seed": seed,
            "frame_rules": len(bank.rules(0)),
            "macro_rules": int(macro["macro_rules"]),
            "accepted": {
                str(key): value for key, value in macro["accepted"].items()
            },
            "rejected": {
                str(key): value for key, value in macro["rejected"].items()
            },
        })
        report["rule"].append(rule_metrics)
        for mode in ("q", "lookahead", "edge"):
            metrics = evaluate_q(
                mode, seed=seed, episodes=args.eval_episodes,
            )
            metrics["training_seed"] = seed
            report[mode].append(metrics)
        print(
            "seed=%d rule=%.2f q=%.2f look=%.2f edge=%.2f "
            "frame=%d macro=%d accepted=%d"
            % (
                seed, rule_metrics["success_rate"],
                report["q"][-1]["success_rate"],
                report["lookahead"][-1]["success_rate"],
                report["edge"][-1]["success_rate"],
                rule_metrics["frame_rules"],
                rule_metrics["macro_rules"],
                len(rule_metrics["accepted"]),
            ),
            flush=True,
        )

    for name in ("rule", "q", "lookahead", "edge"):
        rows = report[name]
        report[name] = {
            "rows": rows,
            "mean_success_rate": float(np.mean([
                row["success_rate"] for row in rows
            ])),
            "mean_steps": float(np.mean([
                row["mean_steps"] for row in rows
            ])),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for name in ("rule", "q", "lookahead", "edge"):
        values = report[name]
        print(
            "%s success=%.3f steps=%.2f"
            % (
                name, values["mean_success_rate"],
                values["mean_steps"],
            )
        )
    print("report=%s" % args.output)


if __name__ == "__main__":
    main()
