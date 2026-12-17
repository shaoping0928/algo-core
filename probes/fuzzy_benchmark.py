"""Expanded local benchmark for fuzzy pointer retrieval and rationality.

The benchmark is task-agnostic: all descriptors are caller-constructed unit
vectors, all losses are self-supervised next-content or next-observation
losses, and no task reward or hand-written utility label is used.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (
    ContextProfile,
    FailureDrivenPointerRules,
    FuzzyPointerConfig,
    FuzzyReferenceController,
    StageRecallConfig,
    State,
)
from core.arch.stage_bridge import StageBridge
from probes.fuzzy_stage_recall_probe import (
    demand, direction, episode_tree, mse,
)
from core.arch.stage_recall import StageRecall


def normalize(vector):
    vector = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-12 else vector


def orthogonal_basis(rng, dim):
    matrix, _ = np.linalg.qr(rng.normal(size=(dim, dim)))
    return matrix


def exact_offset_sweep():
    rules = FailureDrivenPointerRules(window=8)
    entities = [f"e{i}" for i in range(4)]
    seen = [("fact", entity, "=", f"v{i}", ".") for i, entity in enumerate(entities)]
    context = (99, entities[0], 98, 97)
    rule = rules.observe_failure(context, "v0", seen)
    rows = []
    for filler_count in range(4):
        hits = total = 0
        for index in range(32):
            entity = entities[index % 4]
            value = f"v{index % 4}"
            filler = tuple(f"x{index}_{j}" for j in range(filler_count))
            records = [
                ("fact", entity, "=", *filler, value, "."),
                ("fact", f"other{index}", "=", f"z{index}", "."),
            ]
            query_context = context[:1] + (entity,) + context[2:]
            prediction, _ = rules.select(query_context, records)
            total += 1
            hits += int(prediction == value)
        rows.append({
            "filler_count": filler_count,
            "accuracy": hits / total,
            "hits": hits,
            "total": total,
        })
    return {
        "derived_rule": None if rule is None else {
            "query_offset": rule.query_offset,
            "memory_offset": rule.memory_offset,
        },
        "by_filler_count": rows,
    }


def ambiguous_run(seed, dim, candidates, train_episodes=4, test_episodes=16):
    rng = np.random.default_rng(seed * 1000 + dim * 10 + candidates)
    basis = orthogonal_basis(rng, dim)
    query_vector = basis[:, 0]
    u = basis[:, 1]
    v = basis[:, 2]
    cos_theta = 0.55
    sin_theta = math.sqrt(1.0 - cos_theta * cos_theta)
    correct_vector = cos_theta * query_vector + sin_theta * u
    decoy_vector = cos_theta * query_vector + sin_theta * v
    query = ContextProfile(
        channels={"surface": tuple(query_vector)},
        context={"situation": tuple(query_vector)},
    )
    correct_profile = ContextProfile(
        channels={"surface": tuple(correct_vector)},
        context={"situation": tuple(query_vector)},
    )
    decoy_profile = ContextProfile(
        channels={"surface": tuple(query_vector)},
        context={"situation": tuple(decoy_vector)},
    )

    def episode(controller, index):
        controller.begin_episode()
        actual = f"value-{seed}-{dim}-{candidates}-{index}"
        correct = controller.remember(actual, correct_profile)
        decoys = [
            controller.remember(
                f"decoy-{seed}-{dim}-{candidates}-{index}-{j}",
                decoy_profile,
            )
            for j in range(candidates - 1)
        ]
        root = controller.group((correct, *decoys))
        controller.focus(root)
        return actual

    trained = FuzzyReferenceController(
        config=FuzzyPointerConfig(use_experience=True),
    )
    first_hit = None
    train_hits = 0
    for index in range(train_episodes):
        actual = episode(trained, index)
        result = trained.forecast(
            (index, "q"), query, baseline="fallback", learn=True,
        )
        hit = int(result.value == actual)
        train_hits += hit
        if hit and first_hit is None:
            first_hit = index
        trained.observe_result(
            actual, context=(index, "q"), prediction=result.value,
        )
    test_hits = 0
    for index in range(train_episodes, train_episodes + test_episodes):
        actual = episode(trained, index)
        result = trained.forecast(
            (index, "q"), query, baseline="fallback",
        )
        test_hits += int(result.value == actual)

    structured = FuzzyReferenceController(
        config=FuzzyPointerConfig(use_experience=False),
    )
    structured_hits = 0
    for index in range(test_episodes):
        actual = episode(structured, index)
        result = structured.forecast(
            (index, "q"), query, baseline="fallback",
        )
        structured_hits += int(result.value == actual)
    return {
        "seed": seed,
        "dim": dim,
        "candidates": candidates,
        "train_accuracy": train_hits / train_episodes,
        "first_hit": first_hit,
        "test_accuracy": test_hits / test_episodes,
        "structured_accuracy": structured_hits / test_episodes,
        "experience_entries": len(trained.experience.entries),
        "experience_step": trained.experience.step,
    }


def continuous_run(
    seed, dim, clusters=8, per_cluster=4, noise=0.0, max_regions=2,
    tests=24,
):
    rng = np.random.default_rng(
        seed * 100000 + dim * 1000 + int(round(noise * 10000))
        + max_regions
    )
    centroids = [normalize(rng.normal(size=dim)) for _ in range(clusters)]
    transform = orthogonal_basis(rng, dim)
    items = []
    by_cluster = []
    for cluster in range(clusters):
        members = []
        for _ in range(per_cluster):
            state = normalize(
                centroids[cluster] + 0.12 * rng.normal(size=dim),
            )
            successor = transform @ state
            node = len(items)
            items.append((state, successor, cluster))
            members.append(node)
        by_cluster.append(members)
    controller = FuzzyReferenceController(
        config=FuzzyPointerConfig(
            max_regions=max_regions,
            max_candidates=len(items) + 4,
            use_experience=False,
        ),
        loss=lambda prediction, actual: float(
            np.sum(
                (np.asarray(prediction, dtype=float)
                 - np.asarray(actual, dtype=float)) ** 2
            )
        ),
    )
    leaf_nodes = []
    for state, successor, _ in items:
        leaf_nodes.append(controller.remember(
            tuple(successor),
            ContextProfile(context={"state": tuple(state)}),
        ))
    summaries = [
        controller.group([leaf_nodes[index] for index in members])
        for members in by_cluster
    ]
    root = controller.group(summaries)
    controller.focus(root)

    exact_memory = {
        tuple(state): successor for state, successor, _ in items
    }
    states = np.stack([state for state, _, _ in items])
    exact_loss = flat_loss = fuzzy_loss = 0.0
    exact_resolved = fuzzy_resolved = 0
    for index in range(tests):
        base = items[int(rng.integers(len(items)))][0]
        if noise == 0.0:
            query = base.copy()
        else:
            query = normalize(base + noise * rng.normal(size=dim))
        actual = transform @ query
        baseline_loss = float(np.sum(actual ** 2))
        exact_pred = exact_memory.get(tuple(query))
        if exact_pred is not None:
            exact_resolved += 1
        else:
            exact_pred = np.zeros(dim)
        exact_loss += float(np.sum((exact_pred - actual) ** 2)) / baseline_loss
        similarities = states @ query
        flat_pred = items[int(np.argmax(similarities))][1]
        flat_loss += float(np.sum((flat_pred - actual) ** 2)) / baseline_loss
        result = controller.forecast(
            None,
            ContextProfile(context={"state": tuple(query)}),
            baseline=tuple(np.zeros(dim)),
        )
        fuzzy_pred = np.asarray(result.value, dtype=float)
        if fuzzy_pred.shape != (dim,):
            fuzzy_pred = np.zeros(dim)
        if result.candidate is not None:
            fuzzy_resolved += 1
        fuzzy_loss += float(np.sum((fuzzy_pred - actual) ** 2)) / baseline_loss
    return {
        "seed": seed,
        "dim": dim,
        "noise": noise,
        "max_regions": max_regions,
        "exact_mse": exact_loss / tests,
        "flat_mse": flat_loss / tests,
        "fuzzy_mse": fuzzy_loss / tests,
        "exact_resolved": exact_resolved,
        "fuzzy_resolved": fuzzy_resolved,
        "tests": tests,
    }


def stage_recall_run(angles, offset, tests=24, rotation=0.12):
    exact = StageRecall(
        StageRecallConfig(target="observation"), 2, StageBridge(),
    )
    fuzzy = StageRecall(
        StageRecallConfig(
            target="observation",
            fuzzy=FuzzyPointerConfig(
                max_candidates=angles + 4,
                max_content_items=max(1024, angles * 2),
                max_nodes=max(128, angles * 4 + 16),
            ),
        ),
        2, StageBridge(),
    )
    exact_loss = fuzzy_loss = 0.0
    exact_resolved = fuzzy_resolved = 0
    for index in range(tests):
        angle = 2.0 * math.pi * (index % angles + offset) / angles
        query_state = np.asarray(direction(angle), dtype=float)
        actual = np.asarray(direction(angle + rotation), dtype=float)
        tree = episode_tree(index, angles, rotation, angle)
        q_exact = exact.prepare(tree, index, State(query_state), demand())
        q_fuzzy = fuzzy.prepare(tree, index, State(query_state), demand())
        baseline = np.zeros((1, 2), dtype=float)
        exact_pred = q_exact.stage_states(baseline, [1])[0]
        fuzzy_pred = q_fuzzy.stage_states(baseline, [1])[0]
        exact_loss += mse(exact_pred, actual)
        fuzzy_loss += mse(fuzzy_pred, actual)
        exact_resolved += int(bool(q_exact.trace))
        fuzzy_resolved += int(bool(q_fuzzy.trace))
    return {
        "angles": angles,
        "offset": offset,
        "tests": tests,
        "exact_mse": exact_loss / tests,
        "fuzzy_mse": fuzzy_loss / tests,
        "exact_resolved": exact_resolved,
        "fuzzy_resolved": fuzzy_resolved,
    }


def aggregate(rows, keys):
    summary = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        summary.setdefault(key, []).append(row)
    result = {}
    for key, group in summary.items():
        name = "|".join(f"{k}={v}" for k, v in zip(keys, key))
        result[name] = {
            "n": len(group),
            **{
                metric: float(np.mean([row[metric] for row in group]))
                for metric in group[0]
                if metric not in keys
                and isinstance(group[0][metric], (int, float))
                and group[0][metric] is not None
            },
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    report = {
        "exact_offset": exact_offset_sweep(),
        "ambiguous": [
            ambiguous_run(seed, dim, candidates)
            for seed in args.seeds
            for dim in (4, 8, 16)
            for candidates in (2, 4, 8)
        ],
        "continuous": [
            continuous_run(seed, dim, noise=noise, max_regions=max_regions)
            for seed in args.seeds
            for dim in (2, 4, 8)
            for noise in (0.0, 0.05, 0.1, 0.2)
            for max_regions in (2, 4)
        ],
        "stage_recall": [
            stage_recall_run(angles, offset)
            for angles in (8, 16, 32)
            for offset in (0.0, 0.25, 0.5, 0.75)
        ],
    }
    report["ambiguous_summary"] = aggregate(
        report["ambiguous"], ["dim", "candidates"],
    )
    report["continuous_summary"] = aggregate(
        report["continuous"], ["dim", "noise", "max_regions"],
    )
    report["stage_recall_summary"] = aggregate(
        report["stage_recall"], ["angles", "offset"],
    )
    print(json.dumps({
        "exact_offset": report["exact_offset"],
        "ambiguous_summary": report["ambiguous_summary"],
        "continuous_summary": report["continuous_summary"],
        "stage_recall_summary": report["stage_recall_summary"],
    }, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
