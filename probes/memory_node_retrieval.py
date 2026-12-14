"""Memory-node retrieval probe on the simple dialogue preference task.

The probe measures key geometry, not key extraction.  One memory node is
written per dialogue at the target ``i like <colour> .`` turn:

* ``hidden``  - model hidden state at that turn;
* ``content`` - bag of words of the dialogue prefix up to that turn;
* ``entity``  - multi-hot of colours mentioned in the prefix;
* ``focus``   - one-hot of the stored target colour (a caller-defined space).

At question time the same four keys are built from the prompt.  ``content``
and ``entity`` are available from the prompt without knowing the answer;
``focus`` uses the last mentioned colour, which is the current focus in this
simple dialogue.  The probe asks whether those keys survive filler,
distractors and paraphrases better than the hidden state does.

Usage:
    python probes/memory_node_retrieval.py --seeds 7 17
    python probes/memory_node_retrieval.py --seeds 7 --memory 20 --queries 20
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import build_symbol_world  # noqa: E402
from core.arch.memory_nodes import (  # noqa: E402
    MemoryContext, MemoryGraph, MemoryKeys, MemoryStats,
)


COLORS = ["red", "blue", "green"]
VOCAB = ["<UNK>", "<SEP>"] + sorted(set(
    ["A", "B", ":", ".", "?", ",", "what", "is", "your", "name", "my",
     "i", "am", "how", "are", "you", "do", "like", "not", "yes", "no",
     "the", "a", "very", "hi", "hello", "bye", "goodbye", "good", "sad",
     "fine", "sam", "ann", "bob", "max", "cat", "dog", "bird"]
    + COLORS
))
TOKEN_INDEX = {token: index for index, token in enumerate(VOCAB)}
CONDITIONS = {
    "f0": dict(filler=0),
    "f2": dict(filler=2),
    "f4": dict(filler=4),
    "f8": dict(filler=8),
    "f16": dict(filler=16),
    "d1": dict(distractors=("red",)),
    "d2": dict(distractors=("red", "blue")),
}
SEEN = ("f0", "f2", "f4", "d1", "d2")
SPACES = ("hidden", "content", "entity", "focus")


def turn(speaker: str, words: list[str], end: str = ".") -> list[str]:
    return [speaker, ":"] + words + [end]


def dialogue(
    target: str,
    *,
    filler: int = 0,
    distractors: tuple[str, ...] = (),
    question: str = "canonical",
) -> list[list[str]]:
    turns: list[list[str]] = []
    for colour in distractors:
        turns.append(turn("A", ["i", "like", colour]))
        turns.append(turn("B", ["good"]))
    turns.append(turn("A", ["i", "like", target]))
    turns.append(turn("B", ["good"]))
    for _ in range(filler):
        turns.append(turn("A", ["hi"]))
        turns.append(turn("B", ["hi"]))
    if question == "canonical":
        turns.append(turn("A", ["what", "do", "you", "like"], "?"))
    elif question == "you_what":
        turns.append(turn("A", ["you", "like", "what"], "?"))
    else:
        turns.append(turn("A", ["what", "do", "you", "like", "very"], "?"))
    turns.append(turn("B", ["i", "like", target]))
    turns.append(turn("A", ["bye"]))
    turns.append(turn("B", ["bye"]))
    return turns


def flatten(turns: list[list[str]]) -> list[str]:
    return list(itertools.chain.from_iterable(turns))


def encode(encoder, tokens: list[str]) -> np.ndarray:
    return np.asarray(
        [encoder.vocab.get(token, 0) for token in tokens], dtype=np.int32,
    )


def prompt(turns: list[list[str]], question: str) -> list[str]:
    body = turns[:-4]
    if question == "canonical":
        query = turn("A", ["what", "do", "you", "like"], "?")
    elif question == "you_what":
        query = turn("A", ["you", "like", "what"], "?")
    else:
        query = turn("A", ["what", "do", "you", "like", "very"], "?")
    return flatten(body + [query]) + ["B", ":"]


def train_stream(seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    out: list[str] = []
    for _ in range(160):
        for condition in (
            dict(filler=0), dict(filler=2), dict(filler=4),
            dict(distractors=("red",)), dict(distractors=("red", "blue")),
        ):
            target = str(rng.choice(COLORS))
            distractors = tuple(
                str(colour) for colour in rng.choice(
                    COLORS, size=len(condition.get("distractors", ())),
                    replace=False,
                )
            )
            out.extend(flatten(dialogue(
                target,
                filler=condition.get("filler", 0),
                distractors=distractors,
            )))
    return out


def bag_of_words(tokens: list[str]) -> np.ndarray:
    vector = np.zeros(len(VOCAB), dtype=float)
    for token in tokens:
        index = TOKEN_INDEX.get(token)
        if index is not None:
            vector[index] += 1.0
    return vector


def colour_bow(tokens: list[str]) -> np.ndarray:
    vector = np.zeros(len(COLORS), dtype=float)
    for token in tokens:
        if token in COLORS:
            vector[COLORS.index(token)] = 1.0
    return vector


def last_colour(tokens: list[str]):
    for token in reversed(tokens):
        if token in COLORS:
            return token
    return None


def focus_key(colour) -> np.ndarray:
    vector = np.zeros(len(COLORS), dtype=float)
    if colour in COLORS:
        vector[COLORS.index(colour)] = 1.0
    return vector


def preference_span(turns: list[list[str]], target: str):
    flat = flatten(turns)
    best = None
    cursor = 0
    for words in turns:
        for index in range(len(words) - 2):
            if (
                words[index:index + 2] == ["i", "like"]
                and words[index + 2] == target
            ):
                best = cursor + index + 3
        cursor += len(words)
    return best, flat


def hidden_at(model, tokens: list[str]) -> np.ndarray:
    ids = encode(model.encoder, tokens)
    x, _ = model._rollout_circuit_window_cpu(ids[None])
    hidden, _ = model._hidden(x[0, -1:])
    return np.asarray(hidden[0], dtype=float)


def build_memory(model, seed: int, per_condition: int = 40) -> MemoryGraph:
    graph = MemoryGraph()
    rng = np.random.default_rng(seed)
    for condition_name in SEEN:
        condition = CONDITIONS[condition_name]
        for _ in range(per_condition):
            target = str(rng.choice(COLORS))
            distractors = tuple(
                str(colour) for colour in rng.choice(
                    COLORS, size=len(condition.get("distractors", ())),
                    replace=False,
                )
            )
            turns = dialogue(
                target,
                filler=condition.get("filler", 0),
                distractors=distractors,
            )
            end, flat = preference_span(turns, target)
            if end is None:
                continue
            prefix = flat[:end]
            graph.add(
                "preference",
                hidden_at(model, prefix),
                {
                    "target": target,
                    "colours": [token for token in prefix if token in COLORS],
                    "condition": condition_name,
                    "net": 1.0,
                    "pain": 0.0,
                },
                keys=MemoryKeys(
                    content=bag_of_words(prefix),
                    entity=colour_bow(prefix),
                    extra={"focus": focus_key(target)},
                ),
                context=MemoryContext(
                    level=0, step=end, schema="preference",
                ),
                stats=MemoryStats(
                    count=1, support=1.0, recency=float(end),
                ),
            )
    return graph


def evaluate(
    model, graph: MemoryGraph, seed: int, per_condition: int = 40,
    question: str = "canonical",
) -> dict:
    rng = np.random.default_rng(seed)
    result = {}
    for condition_name, condition in CONDITIONS.items():
        top1 = {space: 0 for space in SPACES}
        top5 = {space: 0 for space in SPACES}
        total = 0
        for _ in range(per_condition):
            target = str(rng.choice(COLORS))
            distractors = tuple(
                str(colour) for colour in rng.choice(
                    COLORS, size=len(condition.get("distractors", ())),
                    replace=False,
                )
            )
            turns = dialogue(
                target,
                filler=condition.get("filler", 0),
                distractors=distractors,
            )
            query_tokens = prompt(turns, question)
            keys = {
                "hidden": hidden_at(model, query_tokens),
                "content": bag_of_words(query_tokens),
                "entity": colour_bow(query_tokens),
                "focus": focus_key(last_colour(query_tokens)),
            }
            total += 1
            for space, key in keys.items():
                hits = graph.query(key, space=space, k=5)
                targets = [node.value.get("target") for node, _ in hits]
                top1[space] += int(bool(targets) and targets[0] == target)
                top5[space] += int(target in targets)
        result[condition_name] = {
            space: (top1[space] / total, top5[space] / total)
            for space in SPACES
        }
    return result


def print_table(data: dict, title: str) -> None:
    print(title)
    print("%-4s " % "cond" + " ".join(
        "%-16s" % space for space in SPACES
    ))
    for name, scores in data.items():
        print("%-4s " % name + " ".join(
            "%6.3f/%6.3f" % scores[space] for space in SPACES
        ))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17])
    parser.add_argument("--memory", type=int, default=40)
    parser.add_argument("--queries", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=128)
    args = parser.parse_args()

    for seed in args.seeds:
        model = build_symbol_world(
            VOCAB, hidden_dim=args.hidden, batch_size=64, seed=seed,
            propagation="conditional",
        )
        stream = encode(model.encoder, train_stream(seed))
        for _ in range(args.epochs):
            model.fit_stream(
                stream, epochs=1, stream_chunks=16, window_steps=64,
            )
        graph = build_memory(model, seed + 100, per_condition=args.memory)
        print("\nseed", seed, "memory nodes", len(graph))
        print_table(
            evaluate(
                model, graph, seed + 200, per_condition=args.queries,
            ),
            "canonical",
        )
        for question in ("you_what", "very"):
            print_table(
                evaluate(
                    model, graph, seed + 300,
                    per_condition=args.queries, question=question,
                ),
                "paraphrase %s" % question,
            )


if __name__ == "__main__":
    main()
