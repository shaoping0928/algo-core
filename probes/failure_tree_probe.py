"""Integrated probe: failure-driven association on a compressed tree.

Uses the core :class:`ReferenceRuleController`:

  * a multi-level compressed tree stored in ``MemoryGraph``
    (leaf facts -> group summaries -> root);
  * a one-slot focus register backed by ``MemoryRuntime`` plus bounded named
    handles;
  * failure-triggered relative pointer rule induction from the observed real
    token inside the subtree reachable from the focused handle.

On a prediction failure, the controller takes an anchor token from the recent
query context and searches the focused subtree, expanding summary children
until leaf content is reached.  The derived rule is a relative pointer pair
``(query_offset, memory_offset)``, not a flat entity-value lookup and not a
fixed token or slot address.

A flat-rule control is restricted to the active context window and cannot
reach archived facts outside that window.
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

from core.arch import ReferenceRuleController, build_symbol_world
from probes.failure_rule_probe import FailureRuleLearner
from probes.memory_code_knn import model_probs
from probes.reference_tree_probe import (
    IDS, NOVEL_PAIRS, SEEN_PAIRS, VOCAB, make_episode, make_test,
)

FACT, PACK, KEEP, FOCUS, ASK = (
    IDS["fact"], IDS["pack"], IDS["keep"], IDS["focus"], IDS["ask"],
)


def replay_prefix(controller: ReferenceRuleController, prefix_ids):
    """Replay observed structural events into the integrated controller."""
    controller.begin_episode()
    handles = {}
    named = set()
    index = 0
    while index < len(prefix_ids):
        token = int(prefix_ids[index])
        if token == FACT:
            entity = int(prefix_ids[index + 1])
            leaf = tuple(int(item) for item in prefix_ids[index:index + 5])
            handles[entity] = controller.remember_leaf(leaf)
            index += 5
        elif token == PACK:
            name = int(prefix_ids[index + 1])
            left = handles[int(prefix_ids[index + 3])]
            right = handles[int(prefix_ids[index + 5])]
            handles[name] = controller.group((left, right))
            index += 7
        elif token == KEEP:
            key = ("handle", int(prefix_ids[index + 1]))
            target = handles[int(prefix_ids[index + 3])]
            controller.keep(key, target)
            named.add(key)
            index += 5
        elif token == FOCUS:
            target = int(prefix_ids[index + 1])
            key = ("handle", target)
            if key in named:
                controller.focus(key)
            else:
                controller.focus(handles[target])
            index += 3
        elif token == ASK:
            break
        else:
            index += 1
    return controller


def run(seed: int, episodes: int, epochs: int, test_count: int):
    training = []
    rng = random.Random(seed)
    for _ in range(episodes):
        training.append(make_episode(rng, SEEN_PAIRS))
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
    data = make_test(seed + 202, NOVEL_PAIRS, test_count)
    flat = FailureRuleLearner(window=8)
    tree = ReferenceRuleController(window=8)
    base_hits = flat_hits = tree_hits = 0
    first_tree_hit = None
    post_tree_hits = post_tree_total = 0
    by_level = {}
    post_by_level = {}
    visited = {"leaf": [], "group": [], "root": []}
    derived = []
    for index, (episode, answer, target, level) in enumerate(data):
        sequence = np.asarray([IDS[token] for token in episode], dtype=np.int32)
        answer_pos = len(sequence) - 2
        actual = int(sequence[answer_pos])
        prefix = sequence[:answer_pos]
        context = tuple(int(item) for item in prefix)
        probs = model_probs(model, sequence)
        base_prediction = int(probs[len(sequence) - 3].argmax())
        # Flat control only sees the active recent window.
        active = prefix[-flat.window:]
        flat_prediction, flat_rule = flat.predict(active, len(active))
        flat_choice = base_prediction if flat_prediction is None else flat_prediction
        replay_prefix(tree, prefix)
        had_rules = bool(tree.rules.rules)
        tree_prediction, tree_rule = tree.select(context)
        tree_choice = base_prediction if tree_prediction is None else tree_prediction
        base_hits += int(base_prediction == actual)
        flat_hits += int(flat_choice == actual)
        tree_hit = int(tree_choice == actual)
        tree_hits += tree_hit
        if tree_hit and first_tree_hit is None:
            first_tree_hit = index
        if had_rules:
            post_tree_total += 1
            post_tree_hits += tree_hit
            stats = post_by_level.setdefault(level, [0, 0])
            stats[0] += tree_hit
            stats[1] += 1
        if tree_rule is not None:
            visited[level].append(len(tree.tree.records()))
        if not tree_hit:
            observation = tree.observe_result(
                context, actual, prediction=tree_choice, rule=tree_rule,
            )
            if observation.proposed:
                derived_rule = observation.proposed[0]
                derived.append(
                    (derived_rule.query_offset, derived_rule.memory_offset),
                )
        if not int(flat_choice == actual):
            if flat_rule is not None:
                flat.reject(flat_rule)
            flat.observe_failure(active, len(active), actual)
        stats = by_level.setdefault(level, [0, 0])
        stats[0] += tree_hit
        stats[1] += 1
    return dict(
        seed=seed, baseline=base_hits / len(data),
        flat_rule=flat_hits / len(data),
        tree_rule=tree_hits / len(data),
        post_tree=post_tree_hits / post_tree_total if post_tree_total else 0.0,
        failures=tree.rules.failures,
        rules=[
            (rule.query_offset, rule.memory_offset)
            for rule in tree.rules.rules
        ],
        derived=derived,
        first_tree_hit=first_tree_hit,
        by_level={level: hits / total for level, (hits, total) in by_level.items()},
        post_by_level={
            level: hits / total
            for level, (hits, total) in post_by_level.items()
        },
        visited_leaves={level: float(np.mean(values)) if values else 0.0
                        for level, values in visited.items()},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--test-count", type=int, default=90)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    records = []
    for seed in args.seeds:
        record = run(seed, args.episodes, args.epochs, args.test_count)
        records.append(record)
        print(
            f"seed={seed} baseline={record['baseline']:.3f} "
            f"flat={record['flat_rule']:.3f} tree={record['tree_rule']:.3f} "
            f"post_tree={record['post_tree']:.3f} failures={record['failures']} "
            f"rules={record['rules']} post_by_level={record['post_by_level']} "
            f"visited_leaves={record['visited_leaves']}",
            flush=True,
        )
    summary = {
        key: float(np.mean([record[key] for record in records]))
        for key in ("baseline", "flat_rule", "tree_rule", "post_tree")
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
