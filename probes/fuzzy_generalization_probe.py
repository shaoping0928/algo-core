"""Generalization attempts beyond the base fuzzy benchmark.

Covers:
* positive transfer of an experience table across seeds, dimensions and
  candidate counts;
* negative transfer when a previously reinforced evidence pattern reverses;
* profile version isolation;
* discrete tags and missing/noisy profile channels;
* invariance to the numerical scale of the self-supervised loss.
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
    FuzzyPointerConfig,
    FuzzyReferenceController,
    RationalityScorer,
)
from probes.fuzzy_benchmark import normalize, orthogonal_basis


def ambiguous_profiles(seed, dim):
    rng = np.random.default_rng(seed * 1000 + dim * 10)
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
    correct = ContextProfile(
        channels={"surface": tuple(correct_vector)},
        context={"situation": tuple(query_vector)},
    )
    decoy = ContextProfile(
        channels={"surface": tuple(query_vector)},
        context={"situation": tuple(decoy_vector)},
    )
    return query, correct, decoy


def evaluate_ambiguous(
    scorer, *, seed, dim, candidates, episodes=4, learn=False,
    reversed_profiles=False, version=0,
):
    query, correct_profile, decoy_profile = ambiguous_profiles(seed, dim)
    if version:
        query = ContextProfile(
            query.channels, query.context, query.tags, version,
        )
        correct_profile = ContextProfile(
            correct_profile.channels, correct_profile.context,
            correct_profile.tags, version,
        )
        decoy_profile = ContextProfile(
            decoy_profile.channels, decoy_profile.context,
            decoy_profile.tags, version,
        )
    if reversed_profiles:
        correct_profile, decoy_profile = decoy_profile, correct_profile
    controller = FuzzyReferenceController(
        scorer=scorer,
        config=FuzzyPointerConfig(use_experience=True),
    )
    hits = 0
    first_hit = None
    for episode in range(episodes):
        controller.begin_episode()
        actual = f"v-{seed}-{dim}-{candidates}-{episode}"
        correct_node = controller.remember(actual, correct_profile)
        decoys = [
            controller.remember(f"d-{episode}-{j}", decoy_profile)
            for j in range(candidates - 1)
        ]
        root = controller.group((correct_node, *decoys))
        controller.focus(root)
        result = controller.forecast(
            (episode, "q"), query, baseline="fallback", learn=learn,
        )
        hit = int(result.value == actual)
        hits += hit
        if hit and first_hit is None:
            first_hit = episode
        if learn:
            controller.observe_result(
                actual, context=(episode, "q"), prediction=result.value,
            )
    return {
        "hits": hits,
        "episodes": episodes,
        "accuracy": hits / episodes,
        "first_hit": first_hit,
    }


def transfer_attempt(seeds):
    trainer = FuzzyReferenceController(
        config=FuzzyPointerConfig(use_experience=True),
    )
    query, correct, decoy = ambiguous_profiles(0, 4)
    for episode in range(3):
        trainer.begin_episode()
        actual = f"train-{episode}"
        children = [trainer.remember(actual, correct)]
        children.extend(
            trainer.remember(f"decoy-{episode}-{j}", decoy)
            for j in range(3)
        )
        trainer.focus(trainer.group(children))
        result = trainer.forecast(
            (episode, "q"), query, baseline="fallback", learn=True,
        )
        trainer.observe_result(
            actual, context=(episode, "q"), prediction=result.value,
        )
    shared = trainer.scorer
    step = shared.table.step
    cold = RationalityScorer(use_experience=True)
    rows = []
    for seed in seeds:
        for dim in (4, 8, 16):
            for candidates in (2, 4, 8):
                frozen = evaluate_ambiguous(
                    shared, seed=seed, dim=dim, candidates=candidates,
                    episodes=3,
                )
                cold_row = evaluate_ambiguous(
                    cold, seed=seed, dim=dim, candidates=candidates,
                    episodes=3,
                )
                rows.append({
                    "seed": seed,
                    "dim": dim,
                    "candidates": candidates,
                    "frozen_accuracy": frozen["accuracy"],
                    "cold_accuracy": cold_row["accuracy"],
                })
    tables_unchanged = shared.table.step == step
    return {
        "rows": rows,
        "mean_frozen_accuracy": float(np.mean([
            row["frozen_accuracy"] for row in rows
        ])),
        "mean_cold_accuracy": float(np.mean([
            row["cold_accuracy"] for row in rows
        ])),
        "frozen_eval_does_not_update_table": tables_unchanged,
    }


def negative_transfer_attempt():
    # Train a scorer on the standard orientation.
    scorer = RationalityScorer(use_experience=True)
    query, correct, decoy = ambiguous_profiles(0, 4)
    controller = FuzzyReferenceController(
        scorer=scorer, config=FuzzyPointerConfig(use_experience=True),
    )
    for episode in range(3):
        controller.begin_episode()
        actual = f"train-{episode}"
        children = [controller.remember(actual, correct)]
        children.extend(
            controller.remember(f"d-{episode}-{j}", decoy)
            for j in range(3)
        )
        controller.focus(controller.group(children))
        result = controller.forecast(
            (episode, "q"), query, baseline="fallback", learn=True,
        )
        controller.observe_result(
            actual, context=(episode, "q"), prediction=result.value,
        )
    frozen_before = evaluate_ambiguous(
        scorer, seed=1, dim=4, candidates=4, episodes=3,
        reversed_profiles=True, learn=False,
    )
    online = evaluate_ambiguous(
        scorer, seed=2, dim=4, candidates=4, episodes=12,
        reversed_profiles=True, learn=True,
    )
    frozen_after = evaluate_ambiguous(
        scorer, seed=3, dim=4, candidates=4, episodes=3,
        reversed_profiles=True, learn=False,
    )
    return {
        "reversed_cold_frozen_accuracy": frozen_before["accuracy"],
        "reversed_online_first_hit": online["first_hit"],
        "reversed_online_accuracy": online["accuracy"],
        "reversed_after_frozen_accuracy": frozen_after["accuracy"],
    }


def version_isolation_attempt():
    scorer = RationalityScorer(use_experience=True)
    query, correct, decoy = ambiguous_profiles(0, 4)
    controller = FuzzyReferenceController(
        scorer=scorer, config=FuzzyPointerConfig(use_experience=True),
    )
    for episode in range(2):
        controller.begin_episode()
        actual = f"v{episode}"
        children = [controller.remember(actual, correct)]
        children.extend(
            controller.remember(f"d{episode}-{j}", decoy)
            for j in range(2)
        )
        controller.focus(controller.group(children))
        result = controller.forecast(
            (episode, "q"), query, baseline="fallback", learn=True,
        )
        controller.observe_result(actual)
    same = evaluate_ambiguous(
        scorer, seed=1, dim=4, candidates=2, episodes=2, version=0,
    )
    changed = evaluate_ambiguous(
        scorer, seed=1, dim=4, candidates=2, episodes=2, version=1,
    )
    return {
        "same_version_accuracy": same["accuracy"],
        "new_version_accuracy": changed["accuracy"],
    }


def tags_attempt(seeds):
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        correct_tags = tuple(f"a{int(x)}" for x in rng.choice(8, 2, replace=False))
        decoy_tags = tuple(f"a{int(x)}" for x in rng.choice(8, 2, replace=False))
        shared = tuple(set(correct_tags) & set(decoy_tags))
        query_tags = tuple(dict.fromkeys((*correct_tags, shared[0] if shared else "q")))
        hits = 0
        for episode in range(4):
            controller = FuzzyReferenceController(
                config=FuzzyPointerConfig(use_experience=False),
            )
            controller.begin_episode()
            correct = controller.remember(
                "answer", ContextProfile(tags=correct_tags),
            )
            decoy = controller.remember(
                "wrong", ContextProfile(tags=decoy_tags),
            )
            root = controller.group((correct, decoy))
            controller.focus(root)
            query = ContextProfile(tags=query_tags)
            result = controller.forecast(
                (episode, "q"), query, baseline="fallback",
            )
            hits += int(result.value == "answer")
        rows.append(hits / 4)
    return {"accuracy": float(np.mean(rows)), "seeds": len(seeds)}


def missing_and_noisy_channels_attempt(seed=0):
    # Missing channels: a full-profile candidate should beat partial/missing.
    controller = FuzzyReferenceController(
        config=FuzzyPointerConfig(use_experience=False),
    )
    controller.begin_episode()
    query = ContextProfile(
        channels={"a": (1.0, 0.0), "b": (0.0, 1.0)},
    )
    full = controller.remember("full", ContextProfile(
        channels={"a": (1.0, 0.0), "b": (0.0, 1.0)},
    ))
    partial = controller.remember("partial", ContextProfile(
        channels={"a": (1.0, 0.0)},
    ))
    missing = controller.remember("missing", ContextProfile())
    controller.focus(controller.group((full, partial, missing)))
    missing_result = controller.forecast(None, query, baseline="fallback")

    # Noisy channels: two different channels each match one candidate.  The
    # current content aggregate gives both candidates the same structured score
    # and the same evidence signature; experience cannot separate them.
    noisy_query = ContextProfile(channels={
        "a": (1.0, 0.0), "b": (0.0, 1.0),
    })
    noisy_scorer = RationalityScorer(use_experience=True)
    noisy_hits = 0
    for episode in range(4):
        noisy = FuzzyReferenceController(
            scorer=noisy_scorer,
            config=FuzzyPointerConfig(use_experience=True),
        )
        noisy.begin_episode()
        correct = noisy.remember("correct", ContextProfile(channels={
            "a": (1.0, 0.0), "b": (1.0, 0.0),
        }))
        decoy = noisy.remember("decoy", ContextProfile(channels={
            "a": (0.0, 1.0), "b": (0.0, 1.0),
        }))
        noisy.focus(noisy.group((correct, decoy)))
        result = noisy.forecast(
            (episode, "q"), noisy_query, baseline="fallback", learn=True,
        )
        noisy_hits += int(result.value == "correct")
        noisy.observe_result("correct")
    return {
        "missing_channels_prediction": missing_result.value,
        "noisy_channel_hits": noisy_hits,
        "noisy_channel_episodes": 4,
        "noisy_channel_entries": len(noisy_scorer.table.entries),
    }


def loss_scale_attempt():
    def scaled(scale):
        def loss(prediction, actual):
            return 0.0 if prediction == actual else float(scale)
        return loss
    results = {}
    for scale in (1.0, 100.0):
        controller = FuzzyReferenceController(
            config=FuzzyPointerConfig(use_experience=True),
            loss=scaled(scale),
        )
        query, correct, decoy = ambiguous_profiles(0, 4)
        for episode in range(3):
            controller.begin_episode()
            actual = f"v{episode}"
            children = [controller.remember(actual, correct)]
            children.extend(
                controller.remember(f"d{episode}-{j}", decoy)
                for j in range(2)
            )
            controller.focus(controller.group(children))
            result = controller.forecast(
                (episode, "q"), query, baseline="fallback", learn=True,
            )
            controller.observe_result(
                actual, context=(episode, "q"), prediction=result.value,
            )
        # Frozen test on fresh symbols.
        controller.begin_episode()
        children = [controller.remember("test-answer", correct)]
        children.extend(
            controller.remember(f"test-decoy-{j}", decoy)
            for j in range(2)
        )
        controller.focus(controller.group(children))
        result = controller.forecast(
            ("test", "q"), query, baseline="fallback",
        )
        results[str(scale)] = {
            "selected": result.value,
            "correct": result.value == "test-answer",
            "mean_gain": max(
                entry.mean_gain
                for entry in controller.experience.entries.values()
            ),
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = {
        "transfer": transfer_attempt(args.seeds),
        "negative_transfer": negative_transfer_attempt(),
        "version_isolation": version_isolation_attempt(),
        "tags": tags_attempt(args.seeds),
        "channels": missing_and_noisy_channels_attempt(),
        "loss_scale": loss_scale_attempt(),
    }
    print(json.dumps(result, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
