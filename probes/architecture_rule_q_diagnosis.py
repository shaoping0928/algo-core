"""Diagnose the discrete rule layer against Q on HMM macro states.

For each training seed:

1. build the HMM macro state and rule bank as in the Phase B probe;
2. train the Q-macro policy on the same macro state;
3. evaluate rule-only, Q-only, and rule-first-with-Q-fallback;
4. compare rule and Q actions at the states the rule policy visits;
5. count whether a macro rule exists for the current macro key.

The diagnostic is intentionally read-only: it does not change the rule layer
or the default stack.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    QPlanner,
    RulePlanner,
    RuleSelection,
    ScalarObjective,
    State,
    SystemConfig,
    build_reference_q_system,
)
from probes.architecture_learned_macro import (  # noqa: E402
    EVAL_SEED_BASE,
    GaussianHMM,
    HMMSegmenter,
    KMeansModel,
    LearnedMacroGoal,
    MacroEncoder,
    MacroSelector,
    MacroStateEnv,
    _encode_sequence,
    _goal_features,
    _macro_key,
    collect_macro_segments,
    collect_sequences,
    learn_frame_rules,
    learn_macro_rules,
)


class ReliableMacroSelector(MacroSelector):
    """Filter macro candidates by support/reliability before Q fallback."""

    def __init__(
        self, min_support: int = 0, min_reliability: float = 0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.min_support = int(min_support)
        self.min_reliability = float(min_reliability)

    def select(self, bank, level, state, request, top_k=1):
        base = super().select(
            bank, level, state, request,
            top_k=max(int(top_k) * 16, 16),
        )
        if level != 1:
            return base
        filtered = [
            (score, rule) for score, rule in base.candidates
            if (
                int(rule.support) >= self.min_support
                and float(rule.reliability) >= self.min_reliability
            )
        ]
        filtered = filtered[:max(int(top_k), 1)]
        selected = (
            filtered[0][1]
            if filtered and filtered[0][0] >= self.min_score
            else None
        )
        return RuleSelection(
            rule=selected,
            score=float(filtered[0][0]) if filtered else 0.0,
            candidates=tuple(filtered),
        )


def build_artifacts(seed: int, episodes: int = 150, belief_clusters: int = 0,
                    *, compare_admission: bool = False, include_segments: bool = False):
    sequences = collect_sequences(episodes=episodes, seed=seed)
    encoder = MacroEncoder().fit(sequences)
    z_sequences = []
    for sequence in sequences:
        history = []
        values = []
        for row in sequence:
            history.append(row["obs"])
            values.append(encoder.encode(history))
        z_sequences.append(np.asarray(values))
    hmm = GaussianHMM(
        n_states=6, sticky=5.0, iterations=30, seed=seed,
    ).fit(z_sequences)
    belief_model = None
    if belief_clusters:
        belief_model = KMeansModel(clusters=belief_clusters, seed=seed).fit(
            hmm.filter_beliefs(z_sequences),
        )
    segmenter = HMMSegmenter(hmm, persistence=2, belief_model=belief_model)
    encoded = [
        _encode_sequence(encoder, segmenter, sequence)
        for sequence in sequences
    ]
    bank = learn_frame_rules(encoded, seed=seed)
    segments = collect_macro_segments(encoded, bank, seed=seed)
    heldout_sequences = collect_sequences(
        episodes=max(int(episodes) // 3, 20), seed=seed + 100,
    )
    heldout_encoded = [
        _encode_sequence(encoder, segmenter, sequence)
        for sequence in heldout_sequences
    ]
    heldout_segments = collect_macro_segments(
        heldout_encoded, bank, seed=seed + 100,
    )
    replay_bank = copy.deepcopy(bank) if compare_admission else None
    macro = learn_macro_rules(bank, segments, heldout_segments, encoder, segmenter)
    goal_macro = _goal_features(encoded)
    artifacts = {
        "encoder": encoder,
        "segmenter": segmenter,
        "bank": bank,
        "goal_macro": goal_macro,
        "macro": macro,
        "training_frame_keys": Counter(_macro_key(row) for rows in encoded for row in rows),
    }
    if include_segments:
        artifacts.update(training_segments=segments, heldout_segments=heldout_segments)
    if replay_bank is not None:
        replay_macro = learn_macro_rules(
            replay_bank, segments, heldout_segments, encoder, segmenter,
            replay_selection=True,
        )
        artifacts["replay_admission"] = dict(artifacts, bank=replay_bank, macro=replay_macro)
    return artifacts


def train_q(artifacts, seed: int):
    config = SystemConfig(
        rounds=3, steps_per_round=300, max_episode_steps=16,
        horizon=2, epsilon=0.3, epsilon_decay=0.5, seed=seed,
    )
    kwargs = dict(
        quadratic=True, ridge=1e-2, inner_iters=4, tau=0.3,
        feature_map="quadratic", replay_size=1200,
    )
    system = build_reference_q_system(
        lambda value: MacroStateEnv(
            value, artifacts["encoder"], artifacts["segmenter"],
        ),
        config, **kwargs,
    )
    system.run()
    return system


def run_policy(
    kind: str, artifacts, q_system, seed_base: int,
    episodes: int = 10, min_support: int = 0,
    min_reliability: float = 0.0,
):
    bank = artifacts["bank"]
    goal = artifacts["goal_macro"]
    encoder = artifacts["encoder"]
    segmenter = artifacts["segmenter"]
    selector = ReliableMacroSelector(
        min_support=min_support, min_reliability=min_reliability,
    )
    planner = None
    if kind != "q":
        fallback = (
            q_system.policy.planner if kind == "hybrid" else None
        )
        planner = RulePlanner(
            LearnedMacroGoal(goal), bank, selector,
            fallback=fallback, tolerance=0.02,
        )
    successes = 0
    steps = []
    agree = 0
    missing = 0
    total = 0
    for episode in range(int(episodes)):
        env = MacroStateEnv(
            seed_base + episode, encoder, segmenter,
        )
        state = State(env.reset())
        used = 0
        for _ in range(16):
            if kind == "q":
                action = int(q_system.policy.act(state))
            else:
                plan = planner.plan(
                    state, q_system.world, q_system.value,
                    q_system.objective, (0, 1), np.zeros(0),
                )
                action = int(plan.actions[0]) if plan.actions else 0
            q_action = int(q_system.policy.act(state))
            total += 1
            agree += int(action == q_action)
            request = LearnedMacroGoal(goal).request(state)
            has_rule = any(
                rule.condition.matches(state, request.context)
                for rule in bank.rules(1)
            )
            if not has_rule:
                missing += 1
            next_state, signal, done = env.step(action)
            state = State(next_state)
            used += 1
            if done:
                if signal.dopamine > 0.5:
                    successes += 1
                break
        steps.append(used)
    return {
        "success_rate": successes / float(max(episodes, 1)),
        "mean_steps": float(np.mean(steps)) if steps else 0.0,
        "q_action_agreement": agree / float(max(total, 1)),
        "missing_macro_rule_rate": missing / float(max(total, 1)),
        "steps": int(total),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="1,3,4,5")
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument(
        "--output", type=Path,
        default=_ROOT / "results" / "architecture_rule_q_diagnosis.json",
    )
    args = parser.parse_args()
    seeds = [
        int(item) for item in str(args.seeds).split(",") if item.strip()
    ]
    report = {
        "seeds": seeds,
        "episodes": int(args.episodes),
        "eval_episodes": int(args.eval_episodes),
        "rows": [],
    }
    for seed in seeds:
        eval_seed_base = EVAL_SEED_BASE + seed * args.eval_episodes
        artifacts = build_artifacts(seed, episodes=args.episodes)
        q_system = train_q(artifacts, seed)
        row = {
            "seed": int(seed),
            "eval_seed_base": eval_seed_base,
            "macro_rules": len(artifacts["bank"].rules(1)),
            "accepted": len(artifacts["macro"]["accepted"]),
            "q": run_policy(
                "q", artifacts, q_system, eval_seed_base,
                episodes=args.eval_episodes,
            ),
            "rule": run_policy(
                "rule", artifacts, q_system, eval_seed_base,
                episodes=args.eval_episodes,
            ),
            "hybrid": {},
        }
        for min_support in (1, 2, 3):
            row["hybrid"][str(min_support)] = run_policy(
                "hybrid", artifacts, q_system, eval_seed_base,
                episodes=args.eval_episodes,
                min_support=min_support,
            )
        report["rows"].append(row)
        print(
            "seed=%d macro=%d q=%.2f rule=%.2f "
            "agree=%.2f missing=%.2f "
            "hybrid1=%.2f hybrid2=%.2f hybrid3=%.2f"
            % (
                seed, row["macro_rules"],
                row["q"]["success_rate"],
                row["rule"]["success_rate"],
                row["rule"]["q_action_agreement"],
                row["rule"]["missing_macro_rule_rate"],
                row["hybrid"]["1"]["success_rate"],
                row["hybrid"]["2"]["success_rate"],
                row["hybrid"]["3"]["success_rate"],
            ),
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("report=%s" % args.output)


if __name__ == "__main__":
    main()
