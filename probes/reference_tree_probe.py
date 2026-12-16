"""Controlled probe: multi-level summary handles and a one-slot focus register.

The compressed tree has three access levels for the same entity:

    leaf fact:   e = v
    group node:  pack g : e , e2
    root node:   pack top : g0 , g1

A one-slot focus register can point to a leaf, group, or root summary.  A
named handle survives focus-register overwrite and can be restored by a later
``focus``:

    keep h0 = <handle> .
    focus <other handle> .
    focus h0 .
    ask it <entity> = ?  -> value

The pointer probe resolves the focused handle recursively: leaf match, group
child, or root -> group -> leaf.  Training uses only restricted entity-value
pairs; held-out test episodes include seen and novel pairs.  The baseline
symbol model is compared with this bounded-register pointer mechanism.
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
    "<UNK>", "fact", "pack", "keep", "focus", "ask", "it", "=", ",",
    ":", ".", "?",
]
ENTITIES = [f"e{i}" for i in range(8)]
VALUES = [f"v{i}" for i in range(8)]
GROUPS = ["g0", "g1"]
HANDLES = ["h0", "h1"]
ROOT = "top"
VOCAB = TOKENS + ENTITIES + VALUES + GROUPS + HANDLES + [ROOT]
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
    groups = [(GROUPS[0], entities[:2]), (GROUPS[1], entities[2:])]
    rng.shuffle(groups)
    other_handle = None
    target_group = None
    for group, members in groups:
        tokens.extend(["pack", group, ":", members[0], ",", members[1], "."])
        if target_entity in members:
            target_group = group
        elif other_handle is None:
            other_handle = members[0]
    tokens.extend(["pack", ROOT, ":", groups[0][0], ",", groups[1][0], "."])
    level = rng.choice(("leaf", "group", "root"))
    if level == "root":
        target_handle = ROOT
    elif level == "leaf":
        target_handle = target_entity
    else:
        target_handle = target_group
    if other_handle is None:
        other_handle = next(entity for entity in entities if entity != target_entity)
    # Named handle survives one-slot focus-register overwrite and restore.
    tokens.extend(["keep", HANDLES[0], "=", target_handle, "."])
    tokens.extend(["focus", other_handle, "."])
    tokens.extend(["focus", HANDLES[0], "."])
    tokens.extend(["ask", "it", target_entity, "=", "?"])
    tokens.extend([target_value, "."])
    return tokens, target_value, target_entity, level


def pointer_answer(tokens):
    leaves = {}
    summary = {}
    named = {}
    register = None

    def resolve(handle, wanted):
        if handle in leaves:
            return leaves[handle] if handle == wanted else None
        for child in summary.get(handle, ()):
            found = resolve(child, wanted)
            if found is not None:
                return found
        return None

    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "fact":
            leaves[tokens[index + 1]] = tokens[index + 3]
            index += 5
        elif token == "pack":
            name = tokens[index + 1]
            summary[name] = (tokens[index + 3], tokens[index + 5])
            index += 7
        elif token == "keep":
            named[tokens[index + 1]] = tokens[index + 3]
            index += 5
        elif token == "focus":
            target = tokens[index + 1]
            register = named.get(target, target)
            index += 3
        elif token == "ask":
            return resolve(register, tokens[index + 2])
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
        by_level = {}
        for episode, answer, target, level in data:
            sequence = np.asarray([IDS[token] for token in episode], dtype=np.int32)
            probs = model_probs(model, sequence)
            prediction = int(probs[len(sequence) - 3].argmax())
            base_hits += int(prediction == IDS[answer])
            pointer_hits += int(pointer_answer(episode) == answer)
            slot = by_level.setdefault(level, [0, 0])
            slot[0] += int(prediction == IDS[answer])
            slot[1] += 1
        return dict(
            baseline=base_hits / len(data),
            pointer_tree=pointer_hits / len(data),
            baseline_by_level={
                level: hits / total for level, (hits, total) in by_level.items()
            },
        )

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
            f"seed={seed} seen_base={record['seen']['baseline']:.3f} "
            f"novel_base={record['novel']['baseline']:.3f} "
            f"pointer={record['seen']['pointer_tree']:.3f}/"
            f"{record['novel']['pointer_tree']:.3f}",
            flush=True,
        )
    summary = {
        split: {
            key: float(np.mean([record[split][key] for record in records]))
            for key in ("baseline", "pointer_tree")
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
