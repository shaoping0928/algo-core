"""Controlled probe: pointer to a compressed summary node plus drill-down.

Each episode states four entity-value facts, packs them into two summary
groups, focuses one group, and asks for the value of one member entity:

    fact e_a = v_a .
    fact e_b = v_b .
    ...
    pack g0 : e_a , e_b .
    pack g1 : e_c , e_d .
    focus g0 .
    ask it e_a = ?  -> v_a .

Training contains only restricted entity-value pairs.  Test episodes contain
either a seen pair or a novel pair.  The summary node only stores handles to
its child entity facts; the probe pointer mechanism must dereference the
focused group, drill down to the requested child leaf, and return its value.

This isolates the "compressed tree node as entity/reference target" mechanism
from the flat lookup model.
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

TOKENS = [
    "<UNK>", "fact", "pack", "focus", "ask", "it", "=", ",", ":", ".", "?",
]
ENTITIES = [f"e{i}" for i in range(8)]
VALUES = [f"v{i}" for i in range(8)]
GROUPS = [f"g{i}" for i in range(2)]
VOCAB = TOKENS + ENTITIES + VALUES + GROUPS
IDS = {token: index for index, token in enumerate(VOCAB)}

SEEN_PAIRS = (
    [(ENTITIES[i], VALUES[i]) for i in range(len(ENTITIES))]
    + [(ENTITIES[i], VALUES[(i + 1) % len(VALUES)]) for i in range(len(ENTITIES))]
)
NOVEL_PAIRS = (
    [(ENTITIES[i], VALUES[(i + 2) % len(VALUES)]) for i in range(len(ENTITIES))]
    + [(ENTITIES[i], VALUES[(i + 3) % len(VALUES)]) for i in range(len(ENTITIES))]
)


def make_episode(rng: random.Random, pool, *, forced=None):
    if forced is None:
        target_entity, target_value = rng.choice(pool)
    else:
        target_entity, target_value = forced
    pairs = [(target_entity, target_value)]
    used = {target_entity}
    while len(pairs) < 4:
        entity, value = rng.choice(pool)
        if entity in used:
            continue
        used.add(entity)
        pairs.append((entity, value))
    rng.shuffle(pairs)
    tokens = []
    for entity, value in pairs:
        tokens.extend(["fact", entity, "=", value, "."])
    entities = [entity for entity, _ in pairs]
    rng.shuffle(entities)
    group0, group1 = list(GROUPS)
    groups = [(group0, entities[:2]), (group1, entities[2:])]
    rng.shuffle(groups)
    target_group = None
    for group, members in groups:
        tokens.extend(["pack", group, ":", members[0], ",", members[1], "."])
        if target_entity in members:
            target_group = group
    tokens.extend(["focus", target_group, ".", "ask", "it", target_entity, "=", "?"])
    tokens.extend([target_value, "."])
    return tokens, target_value, target_entity, target_group


def pointer_answer(tokens):
    """Group summary stores child handles; dereference and drill down once."""
    leaves = {}
    groups = {}
    reference = None
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "fact":
            entity, value = tokens[index + 1], tokens[index + 3]
            leaves[entity] = value
            index += 5
        elif token == "pack":
            group = tokens[index + 1]
            members = (tokens[index + 3], tokens[index + 5])
            groups[group] = members
            index += 7
        elif token == "focus":
            reference = tokens[index + 1]
            index += 3
        elif token == "ask":
            wanted = tokens[index + 2]
            if wanted in groups.get(reference, ()):
                return leaves.get(wanted)
            return None
        else:
            index += 1
    return None


def make_test(seed: int, pairs, count: int):
    rng = random.Random(seed)
    return [make_episode(rng, SEEN_PAIRS, forced=rng.choice(pairs))
            for _ in range(count)]


def run(seed: int, episodes: int, epochs: int, test_count: int):
    rng = random.Random(seed)
    train_episodes = [make_episode(rng, SEEN_PAIRS) for _ in range(episodes)]
    train_ids = np.asarray([
        IDS[token] for episode, *_ in train_episodes for token in episode
    ], dtype=np.int32)
    model = build_symbol_world(
        VOCAB, hidden_dim=64, batch_size=128, seed=seed,
        propagation="conditional",
    )
    for _ in range(epochs):
        model.fit_stream(
            train_ids, epochs=1, stream_chunks=32, window_steps=64,
        )

    def evaluate(data):
        base_hits = pointer_hits = 0
        for episode, answer, *_ in data:
            sequence = np.asarray([IDS[token] for token in episode], dtype=np.int32)
            probs = model_probs(model, sequence)
            prediction = int(probs[len(sequence) - 3].argmax())
            base_hits += int(prediction == IDS[answer])
            pointer_hits += int(pointer_answer(episode) == answer)
        return dict(baseline=base_hits / len(data),
                    pointer_summary=pointer_hits / len(data))

    seen = make_test(seed + 101, SEEN_PAIRS, test_count)
    novel = make_test(seed + 202, NOVEL_PAIRS, test_count)
    return dict(
        seed=seed, episodes=episodes, epochs=epochs,
        train_tokens=int(len(train_ids)), seen=evaluate(seen),
        novel=evaluate(novel),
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
            f"seed={seed} seen={record['seen']} novel={record['novel']}",
            flush=True,
        )
    summary = {
        split: {
            key: float(np.mean([record[split][key] for record in records]))
            for key in ("baseline", "pointer_summary")
        }
        for split in ("seen", "novel")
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
