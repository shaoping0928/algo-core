"""Staged gate probe for the discrete rule transition loop.

The task is deliberately small and deterministic:

    state = [position, stage]
    stage 0: move right to the gate (position 0.5); reaching it switches to stage 1
    stage 1: move left back to the origin (position 0.0); that is the goal

So the correct direction reverses after the stage change.  Q can learn this
from the explicit stage coordinate, but the rule layer must use the stage
context to select the right macro rule and then the right frame rules.

This is a probe, not a core task adapter.  The core rule layer has no task
vocabulary; the stage mapping lives here.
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
    ContextCondition,
    RuleBank,
    RuleEffect,
    RuleLearner,
    RulePlanner,
    RuleSelector,
    ScalarObjective,
    Signal,
    State,
    SystemConfig,
    TransitionRequest,
    VectorCondition,
    build_reference_q_system,
    state_distance,
)


class StagedGate:
    """Scalar position plus a stage bit; direction reverses at the gate."""

    action_space = (0, 1)
    obs_dim = 2

    def __init__(
        self, seed: int = 0, gate: float = 0.5,
        goal: float = 0.0, step: float = 0.25,
    ):
        self.seed = int(seed)
        self.gate = float(gate)
        self.goal = float(goal)
        self.step_size = float(step)
        self.reset()

    def reset(self) -> np.ndarray:
        self.position = 0.0
        self.stage = 0
        return self.obs()

    def obs(self) -> np.ndarray:
        return np.asarray([self.position, float(self.stage)])

    def step(self, action: int):
        direction = 1.0 if int(action) == 1 else -1.0
        self.position = float(np.clip(
            self.position + direction * self.step_size, 0.0, 1.0,
        ))
        if self.position >= self.gate - 1e-9:
            self.stage = 1
        done = bool(
            self.stage == 1 and self.position <= self.goal + 1e-9
        )
        if done:
            return self.obs(), Signal(dopamine=1.0, done=True), True
        return self.obs(), Signal(), False


def _stage_of(state: State) -> int:
    return int(round(float(state.as_array()[1])))


class StageGoal:
    """Root goal: return to the origin after the gate, with stage context."""

    level = 1

    def __init__(self, gate: float = 0.5, goal: float = 0.0):
        self.target = np.asarray([goal, 1.0], dtype=float)
        self.gate = float(gate)

    def request(self, state: State) -> TransitionRequest:
        return TransitionRequest(
            level=self.level,
            desired=self.target,
            desired_mask=np.asarray([True, True]),
            context={"stage": _stage_of(state)},
        )

    def distance(self, state: State) -> float:
        return state_distance(state, self.target)

    def satisfied(self, state: State) -> bool:
        return self.distance(state) <= 0.02


def _condition_factory(state: State, context):
    return VectorCondition(
        state.as_array().copy(), radius=0.02,
    )


def _prediction_error(bank: RuleBank, state: State, action: int,
                      next_state: State, context) -> float:
    matches = [
        rule for rule in bank.match(0, state, context)
        if rule.action is not None and int(rule.action) == int(action)
    ]
    if not matches:
        return float("inf")
    rule = max(matches, key=lambda item: (item.reliability, item.support))
    predicted = rule.effect.outcome(state)
    return float(np.linalg.norm(next_state.as_array() - predicted))


def learn_rules(
    episodes: int = 200, seed: int = 0, gate: float = 0.5,
    goal: float = 0.0, max_steps: int = 12,
) -> dict:
    rng = np.random.RandomState(seed)
    bank = RuleBank()
    learner = RuleLearner(
        bank, error_threshold=0.05, effect_rate=0.5,
        condition_factory=_condition_factory,
    )
    env = StagedGate(seed=seed, gate=gate, goal=goal)
    for _ in range(int(episodes)):
        obs = env.reset()
        for _ in range(int(max_steps)):
            state = State(np.asarray(obs))
            context = {"stage": _stage_of(state)}
            action = int(rng.randint(2))
            next_obs, signal, done = env.step(action)
            next_state = State(np.asarray(next_obs))
            error = _prediction_error(
                bank, state, action, next_state, context,
            )
            learner.observe(
                0, state, action, next_state, signal,
                context=context, prediction_error=error,
            )
            obs = next_obs
            if done:
                break

    children = [rule.id for rule in bank.rules(0)]
    if children:
        bank.compose(
            children, 1, ContextCondition("stage", 0),
            RuleEffect(
                target=np.asarray([gate, 1.0]), duration=3,
            ),
        )
        bank.compose(
            children, 1, ContextCondition("stage", 1),
            RuleEffect(
                target=np.asarray([goal, 1.0]), duration=3,
            ),
        )
    return {
        "bank": bank,
        "rules": len(bank),
        "composites": len(bank.rules(1)),
    }


def evaluate_rule(
    bank: RuleBank, episodes: int = 20, seed: int = 0,
    gate: float = 0.5, goal: float = 0.0, max_steps: int = 12,
) -> dict:
    planner = RulePlanner(
        StageGoal(gate=gate, goal=goal), bank, RuleSelector(),
        fallback=None, tolerance=0.02,
    )
    env = StagedGate(seed=seed, gate=gate, goal=goal)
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
    lookahead: bool, seed: int = 0, episodes: int = 20,
    gate: float = 0.5, goal: float = 0.0,
) -> dict:
    config = SystemConfig(
        rounds=3, steps_per_round=300, max_episode_steps=12,
        horizon=2, epsilon=0.3, epsilon_decay=0.5, seed=seed,
    )
    system = build_reference_q_system(
        lambda value: StagedGate(seed=value, gate=gate, goal=goal),
        config, quadratic=True, ridge=1e-2, inner_iters=4, tau=0.3,
        feature_map="quadratic", replay_size=1000, lookahead=lookahead,
    )
    system.run()
    metrics = system.evaluate(
        worlds=int(episodes), seed_base=80_000 + int(seed) * int(episodes),
    )
    return {
        "success_rate": float(metrics["success_rate"]),
        "mean_steps": float(metrics["mean_steps"]),
        "mean_return": float(metrics["mean_return"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--learn-episodes", type=int, default=200)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument(
        "--output", type=Path,
        default=_ROOT / "results" / "architecture_rule_transition.json",
    )
    args = parser.parse_args()

    report = {
        "task": "staged_gate",
        "seeds": int(args.seeds),
        "learn_episodes": int(args.learn_episodes),
        "eval_episodes": int(args.eval_episodes),
        "rule": [],
        "q": [],
        "lookahead": [],
    }
    for seed in range(int(args.seeds)):
        learned = learn_rules(
            episodes=args.learn_episodes, seed=seed,
        )
        rule_metrics = evaluate_rule(
            learned["bank"], episodes=args.eval_episodes, seed=seed,
        )
        rule_metrics.update({
            "training_seed": seed,
            "rules": int(learned["rules"]),
            "composites": int(learned["composites"]),
        })
        report["rule"].append(rule_metrics)
        q_metrics = evaluate_q(
            False, seed=seed, episodes=args.eval_episodes,
        )
        q_metrics["training_seed"] = seed
        report["q"].append(q_metrics)
        look_metrics = evaluate_q(
            True, seed=seed, episodes=args.eval_episodes,
        )
        look_metrics["training_seed"] = seed
        report["lookahead"].append(look_metrics)
        print(
            "seed=%d rule=%.2f q=%.2f lookahead=%.2f"
            % (
                seed, rule_metrics["success_rate"],
                q_metrics["success_rate"], look_metrics["success_rate"],
            ),
            flush=True,
        )

    for name in ("rule", "q", "lookahead"):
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
    for name in ("rule", "q", "lookahead"):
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
