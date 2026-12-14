"""Memory-node retrieval probe on the simple dialogue preference task.

Memory records contain the observed dialogue before the question. The answer
is a training payload only. Queries compare the hidden state, bag of words,
colour set and a label-blind signature of adjacent symbols ("focus"). The
latter is a fixed representation, not evidence of learned focus selection.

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
from core.arch.memory_readout import MemoryReadout  # noqa: E402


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


def fact_turns(target, distractors, target_slot=0):
    """Mix the user's statement with unrelated facts on either side."""
    facts = [turn("A", ["my", "cat", "is", colour]) for colour in distractors]
    facts.insert(target_slot, turn("A", ["i", "like", target]))
    return [item for fact in facts for item in (fact, turn("B", ["good"]))]


def dialogue(
    target: str,
    *,
    filler: int = 0,
    distractors: tuple[str, ...] = (),
    question: str = "canonical",
    target_slot: int = 0,
) -> list[list[str]]:
    turns = fact_turns(target, distractors, target_slot)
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
                target_slot=int(rng.integers(len(distractors) + 1)),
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


def focus_key(tokens: list[str]) -> np.ndarray:
    """Presence of ordered symbol pairs, independent of labels and repetition."""
    ids = [TOKEN_INDEX.get(token, 0) for token in tokens]
    vector = np.zeros((len(VOCAB), len(VOCAB)), dtype=float)
    if len(ids) > 1:
        vector[ids[:-1], ids[1:]] = 1.0
    return vector.ravel()


def memory_prefix(turns: list[list[str]]) -> list[str]:
    """Exclude the question, response and two closing turns."""
    return flatten(turns[:-4])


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
                target_slot=int(rng.integers(len(distractors) + 1)),
            )
            prefix = memory_prefix(turns)
            end = len(prefix) - 1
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
                    extra={"focus": focus_key(prefix)},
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
                target_slot=int(rng.integers(len(distractors) + 1)),
            )
            query_tokens = prompt(turns, question)
            keys = {
                "hidden": hidden_at(model, query_tokens),
                "content": bag_of_words(query_tokens),
                "entity": colour_bow(query_tokens),
                "focus": focus_key(query_tokens),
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


def position_control(graph):
    """Compare memory with the last-colour shortcut on every fact ordering."""
    readout = MemoryReadout(graph, space="focus", k=5, label_field="target")
    total = shortcut = retrieved = nonlast = 0
    for target, first, second, filler, slot in itertools.product(
        COLORS, COLORS, COLORS, (0, 4, 16, 64), range(3),
    ):
        turns = dialogue(target, filler=filler, distractors=(first, second),
                         target_slot=slot)
        tokens = prompt(turns, "canonical")
        labels = readout.read(focus_key(tokens)).labels
        correct = max(labels, key=labels.get, default=None) == target
        # This baseline is scored separately and never enters the query key.
        last = next(token for token in reversed(tokens) if token in COLORS)
        total += 1
        shortcut += int(last == target)
        retrieved += int(correct)
        nonlast += int(correct and last != target)
    return dict(cases=total, last_colour=shortcut, focus_top1=retrieved,
                nonlast_correct=nonlast, nonlast_total=total - shortcut)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17])
    parser.add_argument("--memory", type=int, default=40)
    parser.add_argument("--queries", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--position-control", action="store_true")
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
        if args.position_control:
            print("position control", position_control(graph))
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
