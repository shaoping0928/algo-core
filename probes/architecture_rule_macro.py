"""Learn stage macro rules from real segments and compare with continuous Q.

Task ``CueGate``:

    state = [position, stage, cue]
    stage 0: move right to the gate (0.5); reaching it switches to stage 1
    stage 1: move to the side selected by the cue
             cue=1 -> 1.0, cue=0 -> 0.0

So the second stage reverses direction depending on a cue observed from the
start.  The rule layer must learn frame rules for (position, stage, cue) and
compose stage macro rules from real successful segments.  Macro candidates are
created from training episodes and accepted only if the lower-level frame rules
reach the candidate effect from a held-out segment start.

This is a probe.  The core rule layer has no task vocabulary; the segment
definition and the goal live here.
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


class CueGate:
    action_space = (0, 1)
    obs_dim = 3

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
        self.stage = 0
        self.cue = int(self.rng.randint(2))
        return self.obs()

    def obs(self) -> np.ndarray:
        return np.asarray([
            self.position, float(self.stage), float(self.cue),
        ])

    def step(self, action: int):
        direction = 1.0 if int(action) == 1 else -1.0
        self.position = float(np.clip(
            self.position + direction * self.step_size, 0.0, 1.0,
        ))
        if self.position >= self.gate - 1e-9:
            self.stage = 1
        target = 1.0 if self.cue == 1 else 0.0
        done = bool(
            self.stage == 1 and abs(self.position - target) <= 1e-9
        )
        if done:
            return self.obs(), Signal(dopamine=1.0, done=True), True
        return self.obs(), Signal(), False


def _segment_key(state: State):
    values = state.as_array()
    stage = int(round(float(values[1])))
    cue = int(round(float(values[2])))
    return (stage, cue)


class SegmentGoal:
    """Final goal depends on the cue; context identifies the stage segment."""

    level = 1

    def request(self, state: State) -> TransitionRequest:
        values = state.as_array()
        stage = int(round(float(values[1])))
        cue = int(round(float(values[2])))
        target = np.asarray([
            1.0 if cue == 1 else 0.0, 1.0, float(cue),
        ])
        return TransitionRequest(
            level=self.level,
            desired=target,
            desired_mask=np.asarray([True, True, True]),
            context={"segment": (stage, cue)},
        )

    def distance(self, state: State) -> float:
        values = state.as_array()
        cue = int(round(float(values[2])))
        target = np.asarray([1.0 if cue == 1 else 0.0, 1.0, float(cue)])
        return state_distance(state, target)

    def satisfied(self, state: State) -> bool:
        return self.distance(state) <= 0.02


def _condition_factory(state: State, context):
    return VectorCondition(state.as_array().copy(), radius=0.02)


def _matching_frame_rule(
    bank: RuleBank, state: State, action: int, context,
):
    matches = [
        rule for rule in bank.match(0, state, context)
        if rule.action is not None and int(rule.action) == int(action)
    ]
    if not matches:
        return None
    return max(matches, key=lambda item: (item.reliability, item.support))


def learn_frame_rules(
    episodes: int = 200, seed: int = 0, max_steps: int = 12,
) -> RuleBank:
    rng = np.random.RandomState(seed)
    bank = RuleBank()
    learner = RuleLearner(
        bank, error_threshold=0.05, effect_rate=0.5,
        condition_factory=_condition_factory,
    )
    env = CueGate(seed=seed)
    for _ in range(int(episodes)):
        obs = env.reset()
        for _ in range(int(max_steps)):
            state = State(np.asarray(obs))
            context = {"segment": _segment_key(state)}
            action = int(rng.randint(2))
            next_obs, signal, done = env.step(action)
            next_state = State(np.asarray(next_obs))
            rule = _matching_frame_rule(
                bank, state, action, context,
            )
            if rule is None:
                error = float("inf")
            else:
                predicted = rule.effect.outcome(state)
                error = float(np.linalg.norm(
                    next_state.as_array() - predicted
                ))
            learner.observe(
                0, state, action, next_state, signal,
                context=context, prediction_error=error,
            )
            obs = next_obs
            if done:
                break
    return bank


def collect_segments(
    bank: RuleBank, episodes: int = 100, seed: int = 0,
    max_steps: int = 12,
) -> dict:
    """Collect successful real segments grouped by (stage, cue)."""
    rng = np.random.RandomState(seed + 10_000)
    env = CueGate(seed=seed + 10_000)
    segments = {}
    for _ in range(int(episodes)):
        obs = env.reset()
        state = State(np.asarray(obs))
        key = _segment_key(state)
        start = state
        rule_ids = []
        used = 0
        for _ in range(int(max_steps)):
            context = {"segment": key}
            action = int(rng.randint(2))
            rule = _matching_frame_rule(bank, state, action, context)
            if rule is not None:
                rule_ids.append(rule.id)
            next_obs, signal, done = env.step(action)
            next_state = State(np.asarray(next_obs))
            used += 1
            next_key = _segment_key(next_state)
            if next_key != key or done:
                # Only keep segments that ended at a stage change or goal,
                # not those cut off by the step budget.
                if rule_ids:
                    segments.setdefault(key, []).append({
                        "start": start,
                        "end": next_state,
                        "rule_ids": tuple(rule_ids),
                        "duration": used,
                        "done": bool(done),
                    })
                if done:
                    break
                state = next_state
                key = next_key
                start = next_state
                rule_ids = []
                used = 0
            else:
                state = next_state
    return segments


def learn_macro_rules(
    bank: RuleBank, train_segments: dict, heldout_segments: dict,
) -> dict:
    """Compose one macro rule per segment key, accepted on held-out starts."""
    learner = RuleLearner(bank)
    accepted = {}
    rejected = {}
    for key, candidates in train_segments.items():
        # Prefer the shortest successful segment; it is the cleanest
        # demonstration of the segment effect.
        candidate = min(candidates, key=lambda item: item["duration"])
        condition = ContextCondition("segment", key)
        effect = RuleEffect(
            target=candidate["end"].as_array().copy(),
            duration=candidate["duration"],
        )

        def validate(rule, key=key, effect=effect):
            heldout = heldout_segments.get(key)
            if not heldout:
                return False
            probe = min(heldout, key=lambda item: item["duration"])
            executor = RuleExecutor(
                bank, RuleSelector(), learn=False, tolerance=0.02,
            )
            request = TransitionRequest(
                level=0,
                desired=effect.target,
                context={"segment": key},
                deadline=effect.duration,
            )
            outcome = executor.execute(probe["start"], request)
            return bool(outcome.success)

        rule = learner.compose_if_better(
            candidate["rule_ids"], 1, condition, effect,
            validate=validate,
        )
        if rule is None:
            rejected[key] = {
                "duration": int(candidate["duration"]),
                "target": candidate["end"].as_array().tolist(),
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
    max_steps: int = 12,
) -> dict:
    planner = RulePlanner(
        SegmentGoal(), bank, RuleSelector(),
        fallback=None, tolerance=0.02,
    )
    env = CueGate(seed=seed)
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
        rounds=3, steps_per_round=300, max_episode_steps=12,
        horizon=2, epsilon=0.3, epsilon_decay=0.5, seed=seed,
    )
    kwargs = dict(
        quadratic=True, ridge=1e-2, inner_iters=4, tau=0.3,
        feature_map="quadratic", replay_size=1000,
    )
    if mode == "edge":
        bank = SlotNodeBank(
            max_nodes=3, slot_dim=1, active=3,
            kinds=["observed"] * 3,
        )
        edges = EdgeBank(record_cross=True)
        system = build_reference_q_system(
            lambda value: CueGate(seed=value), config,
            edge_lookahead=True, node_bank=bank, edge_bank=edges,
            **kwargs,
        )
    else:
        system = build_reference_q_system(
            lambda value: CueGate(seed=value), config,
            lookahead=(mode == "lookahead"), **kwargs,
        )
    system.run()
    metrics = system.evaluate(
        worlds=int(episodes), seed_base=90_000 + int(seed) * int(episodes),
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
    parser.add_argument("--segment-episodes", type=int, default=120)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument(
        "--output", type=Path,
        default=_ROOT / "results" / "architecture_rule_macro.json",
    )
    args = parser.parse_args()

    report = {
        "task": "cue_gate",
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
        train_segments = collect_segments(
            bank, episodes=args.segment_episodes, seed=seed,
        )
        heldout_segments = collect_segments(
            bank, episodes=max(args.segment_episodes // 3, 20),
            seed=seed + 100,
        )
        macro = learn_macro_rules(
            bank, train_segments, heldout_segments,
        )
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
            "macros=%d accepted=%d"
            % (
                seed, rule_metrics["success_rate"],
                report["q"][-1]["success_rate"],
                report["lookahead"][-1]["success_rate"],
                report["edge"][-1]["success_rate"],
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
