"""Controlled probe: lookup memorization vs dynamic reference binding.

The synthetic language has two facts, a focus pointer and a query:

    fact e_a = v_a .
    fact e_b = v_b .
    focus e_a .
    ask it = ? v_a .

Training contains only a restricted set of entity-value pairs.  Held-out test
episodes contain either a seen pair or a novel pair (both tokens seen, pair
never seen together).  A lookup table can fit the seen split but should fail
when the context fact contradicts the memorized mapping.

The probe measures:
  * the symbol model alone;
  * hidden/content kNN memory from the training stream;
  * online TransitionMemory recall on each test prefix;
  * a probe-only pointer/binding upper bound driven by generic role events.

The pointer result is a mechanism upper bound using the synthetic adapter's
role stream, not a learned core model.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import RecallConfig, build_symbol_world
from probes.memory_code_knn import (
    build_graph, content_keys, hidden_stream, key_matrix,
    memory_distribution, model_probs,
)

TOKENS = ["<UNK>", "fact", "focus", "ask", "it", "=", ".", "?"]
ENTITIES = [f"e{i}" for i in range(8)]
VALUES = [f"v{i}" for i in range(8)]
VOCAB = TOKENS + ENTITIES + VALUES
IDS = {token: index for index, token in enumerate(VOCAB)}

SEEN_PAIRS = (
    [(ENTITIES[i], VALUES[i]) for i in range(len(ENTITIES))]
    + [(ENTITIES[i], VALUES[(i + 1) % len(VALUES)]) for i in range(len(ENTITIES))]
)
NOVEL_PAIRS = (
    [(ENTITIES[i], VALUES[(i + 2) % len(VALUES)]) for i in range(len(ENTITIES))]
    + [(ENTITIES[i], VALUES[(i + 3) % len(VALUES)]) for i in range(len(ENTITIES))]
)


def make_episode(rng: random.Random, fact_pool, *, forced=None):
    """Generate one episode and return tokens, answer, focused entity, facts."""
    if forced is None:
        entity, value = rng.choice(fact_pool)
    else:
        entity, value = forced
    distractor_entity, distractor_value = rng.choice(fact_pool)
    while distractor_entity == entity:
        distractor_entity, distractor_value = rng.choice(fact_pool)
    facts = [(entity, value), (distractor_entity, distractor_value)]
    rng.shuffle(facts)
    tokens = []
    for fact_entity, fact_value in facts:
        tokens.extend(["fact", fact_entity, "=", fact_value, "."])
    tokens.extend(["focus", entity, ".", "ask", "it", "=", "?"])
    tokens.extend([value, "."])
    return tokens, value, entity, facts


def make_test(seed: int, pairs, count: int):
    rng = random.Random(seed)
    result = []
    for _ in range(count):
        forced = rng.choice(pairs)
        result.append(make_episode(rng, SEEN_PAIRS, forced=forced))
    return result


def pointer_answer(tokens):
    """Bounded role-driven binding table: entity -> value, focus -> entity."""
    bindings = {}
    focus = None
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "fact":
            entity, value = tokens[index + 1], tokens[index + 3]
            bindings[entity] = value
            index += 5
        elif token == "focus":
            focus = tokens[index + 1]
            index += 3
        elif token == "ask":
            return bindings.get(focus)
        else:
            index += 1
    return None


def _prepare(model, data):
    sequences = [np.asarray([IDS[t] for t in ep], dtype=np.int32)
                 for ep, *_ in data]
    probs = np.stack([
        model_probs(model, sequence)[len(sequence) - 3]
        for sequence in sequences
    ])
    hidden = np.stack([
        hidden_stream(model, sequence)[len(sequence) - 3]
        for sequence in sequences
    ])
    content = np.stack([
        content_keys(sequence, 16, len(VOCAB))[len(sequence) - 3]
        for sequence in sequences
    ])
    targets = np.asarray([IDS[ans] for _, ans, *_ in data], dtype=np.int32)
    return probs, hidden, content, targets


def evaluate(model, data, hidden_keys, content_keys_m, memory_targets, *,
             pointer=True):
    probs, hidden, content, targets = _prepare(model, data)
    base_probs = probs.argmax(axis=1) == targets
    hidden_memory = memory_distribution(
        hidden, hidden_keys, memory_targets, len(VOCAB), 16, .1,
    )
    content_memory = memory_distribution(
        content, content_keys_m, memory_targets, len(VOCAB), 16, .1,
    )
    result = dict(
        baseline=float(base_probs.mean()),
        hidden_memory=float((hidden_memory.argmax(axis=1) == targets).mean()),
        content_memory=float((content_memory.argmax(axis=1) == targets).mean()),
        mixed_hidden=float(((.8 * probs + .2 * hidden_memory).argmax(axis=1)
                            == targets).mean()),
    )
    if pointer:
        result["pointer_binding"] = float(sum(
            int(pointer_answer(ep) == ans) for ep, ans, *_ in data
        ) / len(data))
    cfg = RecallConfig(capacity=256, neighbors=8, max_order=8)
    hits = 0
    for ep, ans, *_ in data:
        context = model.context_stream(cfg)
        prediction = None
        for token in ep[:-2]:
            prediction = context.observe(IDS[token])
        hits += int(int(prediction.argmax()) == IDS[ans])
    result["transition_recall"] = float(hits / len(data))
    return result


def run(seed: int, episodes: int, epochs: int, test_count: int):
    train_rng = random.Random(seed)
    train_episodes = [make_episode(train_rng, SEEN_PAIRS)
                      for _ in range(episodes)]
    train_ids = np.asarray([
        IDS[token] for ep, *_ in train_episodes for token in ep
    ], dtype=np.int32)
    model = build_symbol_world(
        VOCAB, hidden_dim=64, batch_size=128, seed=seed,
        propagation="conditional",
    )
    for _ in range(epochs):
        model.fit_stream(
            train_ids, epochs=1, stream_chunks=32, window_steps=64,
        )
    train_hidden = hidden_stream(model, train_ids)
    train_targets = train_ids[1:1 + len(train_hidden)]
    train_content = content_keys(train_ids, 16, len(VOCAB))[:len(train_hidden)]
    graph = build_graph(train_hidden, train_content, train_targets, 8)
    hidden_keys, memory_targets = key_matrix(graph, "hidden")
    content_keys_m, _ = key_matrix(graph, "content")
    seen = make_test(seed + 101, SEEN_PAIRS, test_count)
    novel = make_test(seed + 202, NOVEL_PAIRS, test_count)
    return dict(
        seed=seed,
        episodes=episodes,
        epochs=epochs,
        nodes=len(graph),
        seen=evaluate(model, seen, hidden_keys, content_keys_m, memory_targets),
        novel=evaluate(model, novel, hidden_keys, content_keys_m, memory_targets),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    parser.add_argument("--episodes", type=int, default=1600)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--test-count", type=int, default=160)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    records = []
    for seed in args.seeds:
        record = run(seed, args.episodes, args.epochs, args.test_count)
        records.append(record)
        print(
            f"seed={seed} seen=" + " ".join(
                f"{key}={value:.3f}" for key, value in record["seen"].items()
            ),
            flush=True,
        )
        print(
            f"seed={seed} novel=" + " ".join(
                f"{key}={value:.3f}" for key, value in record["novel"].items()
            ),
            flush=True,
        )
    summary = {}
    for split in ("seen", "novel"):
        keys = sorted(records[0][split])
        summary[split] = {
            key: float(np.mean([record[split][key] for record in records]))
            for key in keys
        }
    print("\nmean:")
    for split in ("seen", "novel"):
        print(split, {key: round(value, 3)
                      for key, value in summary[split].items()})
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(
            dict(records=records, summary=summary), indent=2,
        ), encoding="utf8")


if __name__ == "__main__":
    main()
