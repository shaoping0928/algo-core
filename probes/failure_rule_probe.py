"""Failure-driven associative lookup and pointer-rule induction probe.

A baseline symbol model is trained on seen entity-value pairs.  Held-out
novel pairs are then processed online without gradient updates:

  1. predict with the current model;
  2. if prediction disagrees with the observed next token (the real result),
     search the current memory prefix for the observed token;
  3. align the failed prediction context with the earlier occurrence via a
     shared anchor token, and derive a relative pointer rule
         (query_offset, memory_offset);
  4. apply the rule when its condition resolves uniquely on future episodes.

The rule is a relation pattern, not an entity-value lookup: the anchor token is
taken from the current query context at run time, so unseen bindings can use
the same rule.  No task reward or hand-written utility is used; the only
signal is next-token prediction error.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import build_symbol_world
from probes.memory_code_knn import model_probs
from probes.reference_binding_probe import (
    IDS, NOVEL_PAIRS, SEEN_PAIRS, VOCAB, make_episode, make_test,
)


def apply_rule(prefix, answer_pos, rule):
    """Resolve a relative pointer rule uniquely, or abstain."""
    query_offset, memory_offset = rule
    anchor_pos = int(answer_pos) + int(query_offset)
    if anchor_pos < 0 or anchor_pos >= answer_pos:
        return None
    anchor = prefix[anchor_pos]
    predictions = set()
    for position in range(anchor_pos):
        if prefix[position] != anchor:
            continue
        target = position + int(memory_offset)
        if target < 0 or target >= answer_pos:
            return None
        predictions.add(int(prefix[target]))
    if len(predictions) == 1:
        return next(iter(predictions))
    return None


class FailureRuleLearner:
    """Derive relative pointer rules only from observed prediction failures."""

    def __init__(self, window: int = 8):
        if not isinstance(window, int) or window < 1:
            raise ValueError("positive window required")
        self.window = int(window)
        self.rules: list[tuple[int, int]] = []
        self.failures = 0
        self.derived = []

    def predict(self, prefix, answer_pos):
        for rule in self.rules:
            prediction = apply_rule(prefix, answer_pos, rule)
            if prediction is not None:
                return prediction, rule
        return None, None

    def observe_failure(self, prefix, answer_pos, actual):
        self.failures += 1
        actual_positions = [
            position for position in range(answer_pos)
            if prefix[position] == actual
        ]
        if not actual_positions:
            return None
        candidates = []
        for query_offset in range(-self.window, 0):
            anchor_pos = answer_pos + query_offset
            if anchor_pos < 0:
                continue
            anchor = prefix[anchor_pos]
            earlier = [
                position for position in range(anchor_pos)
                if prefix[position] == anchor
            ]
            if not earlier:
                continue
            for position in earlier:
                for target in actual_positions:
                    rule = (query_offset, target - position)
                    if apply_rule(prefix, answer_pos, rule) == actual:
                        candidates.append(rule)
        if not candidates:
            return None
        unique = list(dict.fromkeys(candidates))

        def rank(rule):
            query_offset, _ = rule
            anchor = prefix[answer_pos + query_offset]
            occurrences = sum(
                1 for position in range(answer_pos + query_offset)
                if prefix[position] == anchor
            )
            return (occurrences, abs(query_offset), rule)

        best = min(unique, key=rank)
        if best not in self.rules:
            self.rules.append(best)
        self.derived.append(best)
        return best

    def reject(self, rule):
        if rule in self.rules:
            self.rules.remove(rule)


def run(seed: int, episodes: int, epochs: int, test_count: int):
    training = [make_episode(
        random.Random(seed * 1000 + index), SEEN_PAIRS,
    ) for index in range(episodes)]
    train_ids = np.asarray([
        IDS[token] for episode, *_ in training for token in episode
    ], dtype=np.int32)
    model = build_symbol_world(
        VOCAB, hidden_dim=64, batch_size=128, seed=seed,
        propagation="conditional",
    )
    for _ in range(epochs):
        model.fit_stream(
            train_ids, epochs=1, stream_chunks=32, window_steps=64,
        )

    novel_raw = []
    for index in range(test_count):
        forced = random.Random(seed * 1000 + 20_000 + index).choice(NOVEL_PAIRS)
        novel_raw.append(make_episode(
            random.Random(seed * 1000 + 10_000 + index),
            SEEN_PAIRS,
            forced=forced,
        ))
    learner = FailureRuleLearner()
    baseline_hits = rule_hits = 0
    first_hit = None
    post_hits = post_total = 0
    for index, (episode, answer, *_rest) in enumerate(novel_raw):
        sequence = np.asarray([IDS[token] for token in episode], dtype=np.int32)
        answer_pos = len(sequence) - 2
        actual = int(sequence[answer_pos])
        probs = model_probs(model, sequence)
        base_prediction = int(probs[len(sequence) - 3].argmax())
        prefix = sequence[:answer_pos]
        rule_prediction, rule = learner.predict(prefix, answer_pos)
        prediction = base_prediction if rule_prediction is None else rule_prediction
        baseline_hits += int(base_prediction == actual)
        hit = int(prediction == actual)
        rule_hits += hit
        if hit and first_hit is None:
            first_hit = index
        if learner.rules:
            post_total += 1
            post_hits += hit
        if not hit:
            if rule is not None:
                learner.reject(rule)
            learner.observe_failure(prefix, answer_pos, actual)
    return dict(
        seed=seed,
        episodes=episodes,
        epochs=epochs,
        baseline=baseline_hits / len(novel_raw),
        failure_rule=rule_hits / len(novel_raw),
        post_rule=0.0 if not post_total else post_hits / post_total,
        first_hit_index=first_hit,
        failures=learner.failures,
        derived_rules=learner.derived,
        active_rules=learner.rules,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    parser.add_argument("--episodes", type=int, default=900)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--test-count", type=int, default=120)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    records = []
    for seed in args.seeds:
        record = run(seed, args.episodes, args.epochs, args.test_count)
        records.append(record)
        print(
            f"seed={seed} baseline={record['baseline']:.3f} "
            f"failure_rule={record['failure_rule']:.3f} "
            f"post_rule={record['post_rule']:.3f} "
            f"failures={record['failures']} "
            f"rules={record['active_rules']} first_hit={record['first_hit_index']}",
            flush=True,
        )
    summary = {
        "baseline": float(np.mean([r["baseline"] for r in records])),
        "failure_rule": float(np.mean([r["failure_rule"] for r in records])),
        "post_rule": float(np.mean([r["post_rule"] for r in records])),
        "mean_failures": float(np.mean([r["failures"] for r in records])),
    }
    print("\nmean:", summary)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(dict(records=records, summary=summary), indent=2),
            encoding="utf8",
        )


if __name__ == "__main__":
    main()
