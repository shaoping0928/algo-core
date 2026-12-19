"""Multi-tier simple-sentence curriculum diagnostic (v2 design).

Generates random simple Chinese sentences from a closed small vocabulary,
progressively adding structure:
  T0 minimal SV -> T1 SVO -> T2 optional modifier -> T3 place phrase ->
  T4 time phrase -> T5 two clauses -> T6 shared-subject cross-sentence.

Each tier has fixed deterministic splits (train/discovery/val/val_combo/
test_iid/test_combo), zero OOV in T0-T6, and diagnostic slot roles kept out
of the model input.  ``val_combo`` is a generalization validation stream
generated from reserved combinations disjoint from ``test_combo`` so
composition promotion must gain on both IID and held-out-combo streams.
Feature discovery runs with the same engine on every tier.
"""
from __future__ import annotations

import argparse
import bisect
import json
import random
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    ContextFeatureLibrary,
    FeatureCompositionTransition,
    FeatureContentGate,
    FeatureFactorConfig,
    FeatureProposalConfig,
    FeatureProposalEngine,
    FeatureProfiler,
    FeatureRejectionTransition,
    FeatureScanTransition,
    FeatureValidationTransition,
    SparseFeatureFactorHead,
    TransitionKernel,
    TransitionSession,
    TransitionState,
    feature_expression,
    joint_fit_factors,
)

SUBJECTS = ("猫", "狗", "鸟", "鱼")
VERBS = ("吃", "看", "找", "追")
OBJECTS = ("鱼", "肉", "虫", "米")
MODIFIERS = ("大", "小", "红", "白")
PLACES = ("家", "院", "树", "水")
LOCATIVES = ("里", "上")
TIMES = ("早上", "中午", "下午", "晚上")
END = "。"
COMMA = "，"


def _softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)


def _nll_top1(probs, targets):
    chosen = probs[np.arange(len(targets)), targets]
    nll = float(-np.mean(np.log(np.maximum(chosen, 1e-12))))
    top1 = float(np.mean(probs.argmax(axis=1) == targets))
    return {
        "tokens": int(len(targets)),
        "nll": nll,
        "top1": top1,
    }


def _content_samples(stream, node, vocab, profiler, limit=2):
    buckets = profiler.buckets(stream, node)
    tokens = np.asarray(stream, dtype=np.int64).reshape(-1)
    n = len(buckets)
    if n == 0:
        return []
    chosen = []
    seen = set()
    for position in range(0, n, max(1, n // 32)):
        bucket = int(buckets[position])
        if bucket in seen:
            continue
        seen.add(bucket)
        chosen.append((position, bucket))
        if len(chosen) >= limit:
            break
    rows = []
    for position, bucket in chosen:
        start = max(0, position - 10)
        context = "".join(
            vocab[int(token)]
            for token in tokens[start:position + 1]
        )
        target_id = (
            int(tokens[position + 1])
            if position + 1 < len(tokens) else None
        )
        rows.append({
            "position": int(position),
            "bucket": bucket,
            "context": context,
            "next_token": (
                vocab[target_id] if target_id is not None else None
            ),
        })
    return rows


def _role_mi(buckets, roles) -> float:
    buckets = np.asarray(buckets)
    roles = np.asarray(roles)
    total = len(buckets)
    if total == 0:
        return 0.0
    role_counts = Counter(roles.tolist())
    entropy_role = -sum(
        (count / total) * np.log(count / total)
        for count in role_counts.values()
        if count
    )
    if entropy_role <= 1e-12:
        return 0.0
    joint = Counter(zip(buckets.tolist(), roles.tolist()))
    bucket_totals = Counter(buckets.tolist())
    conditional = 0.0
    for (bucket, _), count in joint.items():
        conditional -= (count / total) * np.log(
            count / max(bucket_totals[bucket], 1)
        )
    return float(max(0.0, (entropy_role - conditional) / entropy_role))


def _partition_nmi(left, right) -> float:
    left = np.asarray(left)
    right = np.asarray(right)
    n = min(len(left), len(right))
    if n == 0:
        return 1.0
    left_list = left[:n].tolist()
    right_list = right[:n].tolist()
    left_counts = Counter(left_list)
    right_counts = Counter(right_list)
    joint_counts = Counter(zip(left_list, right_list))
    h_left = -sum(
        (count / n) * np.log(count / n)
        for count in left_counts.values()
    )
    h_right = -sum(
        (count / n) * np.log(count / n)
        for count in right_counts.values()
    )
    if h_left <= 1e-12 and h_right <= 1e-12:
        return 1.0
    if h_left <= 1e-12 or h_right <= 1e-12:
        return 0.0
    mutual = 0.0
    for (left_bucket, right_bucket), count in joint_counts.items():
        mutual += (count / n) * np.log(
            (count * n)
            / (left_counts[left_bucket] * right_counts[right_bucket])
        )
    normalized = mutual / np.sqrt(h_left * h_right)
    return float(max(0.0, min(1.0, normalized)))


def _split_holdout(combos, fraction, seed, char_fn):
    combos = list(combos)
    if not combos:
        return [], []
    rng = random.Random(seed)
    shuffled = list(combos)
    rng.shuffle(shuffled)
    counts = Counter()
    for combo in shuffled:
        counts.update(char_fn(combo))
    target = min(
        max(1, int(round(len(shuffled) * fraction))),
        max(1, len(shuffled) - 1),
    )
    allowed = []
    holdout = []
    for combo in shuffled:
        chars = Counter(char_fn(combo))
        if (
            len(holdout) < target
            and all(counts[ch] - value > 0 for ch, value in chars.items())
        ):
            for ch, value in chars.items():
                counts[ch] -= value
            holdout.append(combo)
        else:
            allowed.append(combo)
    if not allowed:
        raise RuntimeError("holdout split left no training combinations")
    return allowed, holdout


def _split_reserved(items, fraction, seed):
    items = list(items)
    if len(items) < 2:
        return [], items
    rng = random.Random(seed)
    shuffled = list(items)
    rng.shuffle(shuffled)
    count = int(round(len(shuffled) * fraction))
    count = min(max(count, 1), len(shuffled) - 1)
    return shuffled[:count], shuffled[count:]


def _render_sv(combo):
    subject, verb = combo
    text = f"{subject}{verb}{END}"
    return text, ["S", "V", "punct"]


def _render_svo(combo):
    subject, verb, obj = combo
    text = f"{subject}{verb}{obj}{END}"
    return text, ["S", "V", "O", "punct"]


def _render_optional_mod(combo):
    subject, verb, modifier, obj = combo
    text = f"{subject}{verb}{modifier or ''}{obj}{END}"
    roles = ["S", "V"]
    if modifier is not None:
        roles.append("Mod")
    roles += ["O", "punct"]
    return text, roles


def _render_place(combo):
    subject, place, locative, verb, obj = combo
    text = f"{subject}在{place}{locative}{verb}{obj}{END}"
    return text, ["S", "在", "P", "L", "V", "O", "punct"]


def _render_time_place(combo):
    time_word, subject, place, locative, verb, obj = combo
    text = f"{time_word}{COMMA}{subject}在{place}{locative}{verb}{obj}{END}"
    roles = ["Time"] * len(time_word) + ["punct"]
    roles += ["S", "在", "P", "L", "V", "O", "punct"]
    return text, roles


def _clause_text(combo):
    subject, place, locative, verb, obj = combo
    return f"{subject}在{place}{locative}{verb}{obj}"


def _render_two_clause(pair):
    first, second = pair
    text = f"{_clause_text(first)}{COMMA}{_clause_text(second)}{END}"
    roles = ["S", "在", "P", "L", "V", "O"]
    roles += ["punct"]
    roles += ["S", "在", "P", "L", "V", "O", "punct"]
    return text, roles


def _render_shared_subject(pair):
    first, second = pair
    subject = first[0]
    text = (
        f"{_clause_text(first)}{END}"
        f"{subject}又在{second[1]}{second[2]}{second[3]}{second[4]}{END}"
    )
    roles = ["S", "在", "P", "L", "V", "O", "punct"]
    roles += ["S", "又", "在", "P", "L", "V", "O", "punct"]
    return text, roles


def _render_variable_shared_subject(pair):
    first, second = pair
    subject = first[0]
    m1 = first[5] or ""
    m2 = second[5] or ""
    text = (
        f"{subject}在{first[1]}{first[2]}{first[3]}{m1}{first[4]}{END}"
        f"{subject}又在{second[1]}{second[2]}{second[3]}{m2}{second[4]}{END}"
    )
    r1 = ["S", "在", "P", "L", "V"] + (["Mod"] if m1 else []) + ["O", "punct"]
    r2 = ["S", "又", "在", "P", "L", "V"] + (["Mod"] if m2 else []) + ["O", "punct"]
    return text, r1 + r2


def build_tiers(seed: int = 7, *, include_variable_shared: bool = False):
    tiers = []

    # T0: 4 fixed shortest SV sentences.
    t0_combos = (
        ("猫", "叫"), ("狗", "跑"), ("鸟", "飞"), ("鱼", "游"),
    )
    tiers.append({
        "name": "t0_minimal_sv",
        "description": "four fixed minimal subject-verb sentences",
        "allowed": list(t0_combos),
        "holdout": [],
        "val_holdout": [],
        "render": _render_sv,
        "weights_fn": None,
        "sample_fn": None,
    })

    # T1: random SVO combinations, held-out combos reserved.
    t1_all = [
        (s, v, o) for s in SUBJECTS for v in VERBS for o in OBJECTS
    ]
    t1_allowed, t1_holdout = _split_holdout(
        t1_all, 0.25, seed + 101,
        lambda c: "".join(c) + END,
    )
    t1_val_holdout, t1_test_holdout = _split_reserved(
        t1_holdout, 0.35, seed + 301,
    )
    tiers.append({
        "name": "t1_svo_recombine",
        "description": "random simple SVO combinations",
        "allowed": t1_allowed,
        "holdout": t1_test_holdout,
        "val_holdout": t1_val_holdout,
        "render": _render_svo,
        "weights_fn": None,
        "sample_fn": None,
    })

    # T2: optional modifier, weighted 50% absence / 50% modifier.
    t2_all = [
        (s, v, mod, o)
        for s in SUBJECTS for v in VERBS
        for mod in (None, *MODIFIERS) for o in OBJECTS
    ]
    t2_allowed, t2_holdout = _split_holdout(
        t2_all, 0.2, seed + 102,
        lambda c: c[0] + c[1] + (c[2] or "") + c[3] + END,
    )
    t2_val_holdout, t2_test_holdout = _split_reserved(
        t2_holdout, 0.35, seed + 302,
    )
    t2_weights = lambda c: 4 if c[2] is None else 1
    tiers.append({
        "name": "t2_optional_modifier",
        "description": "SVO with optional modifier before object",
        "allowed": t2_allowed,
        "holdout": t2_test_holdout,
        "val_holdout": t2_val_holdout,
        "render": _render_optional_mod,
        "weights_fn": t2_weights,
        "sample_fn": None,
    })

    # T3: place phrase.
    t3_all = [
        (s, p, l, v, o)
        for s in SUBJECTS for p in PLACES for l in LOCATIVES
        for v in VERBS for o in OBJECTS
    ]
    t3_allowed, t3_holdout = _split_holdout(
        t3_all, 0.2, seed + 103,
        lambda c: c[0] + "在" + c[1] + c[2] + c[3] + c[4] + END,
    )
    t3_val_holdout, t3_test_holdout = _split_reserved(
        t3_holdout, 0.35, seed + 303,
    )
    tiers.append({
        "name": "t3_place_svo",
        "description": "SVO with place phrase",
        "allowed": t3_allowed,
        "holdout": t3_test_holdout,
        "val_holdout": t3_val_holdout,
        "render": _render_place,
        "weights_fn": None,
        "sample_fn": None,
    })

    # T4: time phrase + place phrase.
    t4_all = [
        (time_word, s, p, l, v, o)
        for time_word in TIMES for s in SUBJECTS
        for p in PLACES for l in LOCATIVES
        for v in VERBS for o in OBJECTS
    ]
    t4_allowed, t4_holdout = _split_holdout(
        t4_all, 0.2, seed + 104,
        lambda c: c[0] + COMMA + c[1] + "在" + c[2] + c[3] + c[4] + c[5] + END,
    )
    t4_val_holdout, t4_test_holdout = _split_reserved(
        t4_holdout, 0.35, seed + 304,
    )
    tiers.append({
        "name": "t4_time_place_svo",
        "description": "time phrase + place phrase + SVO",
        "allowed": t4_allowed,
        "holdout": t4_test_holdout,
        "val_holdout": t4_val_holdout,
        "render": _render_time_place,
        "weights_fn": None,
        "sample_fn": None,
    })

    # T5: two clauses.
    clause_all = t3_all
    clause_allowed, clause_holdout = _split_holdout(
        clause_all, 0.2, seed + 105,
        lambda c: _clause_text(c) + END,
    )
    clause_val_holdout, clause_test_holdout = _split_reserved(
        clause_holdout, 0.35, seed + 305,
    )

    def sample_two_clause(rng, pool_name):
        if pool_name == "val_combo":
            pool = clause_val_holdout or clause_allowed
        elif pool_name == "test_combo":
            pool = clause_test_holdout or clause_allowed
        else:
            pool = clause_allowed
        return (rng.choice(pool), rng.choice(pool))

    tiers.append({
        "name": "t5_two_clause_svo",
        "description": "two coordinated place-SVO clauses",
        "allowed": clause_allowed,
        "holdout": clause_test_holdout,
        "val_holdout": clause_val_holdout,
        "render": _render_two_clause,
        "weights_fn": None,
        "sample_fn": sample_two_clause,
        "holdout_clause_count": len(clause_test_holdout),
        "val_holdout_clause_count": len(clause_val_holdout),
    })

    # T6: cross-sentence shared subject.
    t6_allowed_by_s = {}
    t6_holdout_by_s = {}
    t6_val_by_s = {}
    for index, subject in enumerate(SUBJECTS):
        subject_combos = [c for c in clause_all if c[0] == subject]
        allowed_s, holdout_s = _split_holdout(
            subject_combos, 0.2, seed + 200 + index,
            lambda c: _clause_text(c) + END,
        )
        val_s, test_s = _split_reserved(
            holdout_s, 0.35, seed + 400 + index,
        )
        t6_allowed_by_s[subject] = allowed_s
        t6_holdout_by_s[subject] = test_s
        t6_val_by_s[subject] = val_s

    def sample_shared_subject(rng, pool_name):
        subject = rng.choice(SUBJECTS)
        if pool_name == "val_combo":
            pool = t6_val_by_s[subject] or t6_allowed_by_s[subject]
        elif pool_name == "test_combo":
            pool = t6_holdout_by_s[subject] or t6_allowed_by_s[subject]
        else:
            pool = t6_allowed_by_s[subject]
        return (rng.choice(pool), rng.choice(pool))

    tiers.append({
        "name": "t6_shared_subject",
        "description": "two sentences sharing the same subject",
        "allowed": [
            combo for subject in SUBJECTS
            for combo in t6_allowed_by_s[subject]
        ],
        "holdout": [
            combo for subject in SUBJECTS
            for combo in t6_holdout_by_s[subject]
        ],
        "val_holdout": [
            combo for subject in SUBJECTS
            for combo in t6_val_by_s[subject]
        ],
        "render": _render_shared_subject,
        "weights_fn": None,
        "sample_fn": sample_shared_subject,
        "holdout_clause_count": sum(
            len(values) for values in t6_holdout_by_s.values()
        ),
        "val_holdout_clause_count": sum(
            len(values) for values in t6_val_by_s.values()
        ),
    })

    if include_variable_shared:
        # T6b: variable-length cross-sentence shared subject (optional modifier
        # in both sentences breaks every fixed-offset lag shortcut!).
        var_clause_all = [
            (s, p, loc, v, o, mod)
            for s in SUBJECTS for p in PLACES for loc in LOCATIVES
            for v in VERBS for o in OBJECTS for mod in (None, *MODIFIERS)
        ]
        t6b_allowed_by_s = {}
        t6b_holdout_by_s = {}
        t6b_val_by_s = {}
        for index, subject in enumerate(SUBJECTS):
            sub = [c for c in var_clause_all if c[0] == subject]
            allowed_s, holdout_s = _split_holdout(
                sub, 0.2, seed + 500 + index,
                lambda c: f"{c[0]}在{c[1]}{c[2]}{c[3]}{c[5] or ''}{c[4]}{END}",
            )
            val_s, test_s = _split_reserved(holdout_s, 0.35, seed + 600 + index)
            t6b_allowed_by_s[subject] = allowed_s
            t6b_holdout_by_s[subject] = test_s
            t6b_val_by_s[subject] = val_s

        def _pick_var(rng, pool):
            with_mod = [c for c in pool if c[5] is not None]
            no_mod = [c for c in pool if c[5] is None]
            if with_mod and no_mod:
                return rng.choice(with_mod if rng.random() < 0.5 else no_mod)
            return rng.choice(pool)

        def sample_variable_shared(rng, pool_name):
            subject = rng.choice(SUBJECTS)
            if pool_name == "val_combo":
                pool = t6b_val_by_s[subject] or t6b_allowed_by_s[subject]
            elif pool_name == "test_combo":
                pool = t6b_holdout_by_s[subject] or t6b_allowed_by_s[subject]
            else:
                pool = t6b_allowed_by_s[subject]
            return (_pick_var(rng, pool), _pick_var(rng, pool))

        tiers.append({
            "name": "t6b_variable_shared_subject",
            "description": "variable-length two sentences sharing the same subject",
            "allowed": [c for s in SUBJECTS for c in t6b_allowed_by_s[s]],
            "holdout": [c for s in SUBJECTS for c in t6b_holdout_by_s[s]],
            "val_holdout": [c for s in SUBJECTS for c in t6b_val_by_s[s]],
            "render": _render_variable_shared_subject,
            "weights_fn": None,
            "sample_fn": sample_variable_shared,
            "holdout_clause_count": sum(len(v) for v in t6b_holdout_by_s.values()),
            "val_holdout_clause_count": sum(len(v) for v in t6b_val_by_s.values()),
        })
    return tiers


def _tier_vocab(tier):
    chars = set()
    combos = (
        list(tier["allowed"])
        + list(tier.get("val_holdout", []))
        + list(tier["holdout"])
    )
    for combo in combos:
        if tier["sample_fn"] is not None:
            # sample function exists for clause-pair tiers
            text, _ = tier["render"]((combo, combo))
        else:
            text, _ = tier["render"](combo)
        chars.update(text)
    for combo in tier["allowed"]:
        if tier["sample_fn"] is not None:
            text, _ = tier["render"]((combo, combo))
        else:
            text, _ = tier["render"](combo)
        chars.update(text)
    return sorted(chars)


def _choose(tier, rng, pool_name):
    if tier["sample_fn"] is not None:
        return tier["sample_fn"](rng, pool_name)
    if pool_name == "val_combo":
        pool = tier.get("val_holdout") or tier["allowed"]
    elif pool_name == "test_combo":
        pool = tier["holdout"] or tier["allowed"]
    else:
        pool = tier["allowed"]
    weights_fn = tier.get("weights_fn")
    if weights_fn is None:
        return rng.choice(pool)
    weights = [weights_fn(item) for item in pool]
    total = sum(weights)
    pick = rng.random() * total
    cumulative = 0.0
    for item, weight in zip(pool, weights):
        cumulative += weight
        if pick <= cumulative:
            return item
    return pool[-1]


def _generate_stream(tier, target_chars, rng, pool_name):
    texts = []
    roles = []
    total = 0
    count = 0
    while total < target_chars:
        combo = _choose(tier, rng, pool_name)
        text, role_row = tier["render"](combo)
        if len(text) != len(role_row):
            raise RuntimeError(
                f"role alignment mismatch in {tier['name']}: "
                f"{text!r} vs {role_row!r}"
            )
        texts.append(text)
        roles.extend(role_row)
        total += len(text)
        count += 1
    return "".join(texts), roles, count


def generate_tier_splits(
    tier, *, seed: int = 7, train_chars: int = 8000,
    discovery_chars: int = 2000, val_chars: int = 2000,
    test_chars: int = 2000,
):
    specs = (
        ("train", train_chars, "allowed"),
        ("discovery", discovery_chars, "allowed"),
        ("val", val_chars, "allowed"),
        ("val_combo", val_chars, "val_combo"),
        ("test_iid", test_chars, "allowed"),
        ("test_combo", test_chars, "test_combo"),
    )
    splits = {}
    for split_name, target, pool_name in specs:
        rng = random.Random(f"{seed}:{tier['name']}:{split_name}")
        text, roles, sentence_count = _generate_stream(
            tier, target, rng, pool_name,
        )
        splits[split_name] = {
            "text": text,
            "roles": roles,
            "sentence_count": sentence_count,
            "chars": len(text),
        }
    return splits


def run_tier(
    tier, *, seed: int = 7, train_chars: int = 8000,
    discovery_chars: int = 2000, val_chars: int = 2000,
    test_chars: int = 2000, max_offset: int = 24,
    max_primitive_proposals: int = 4, max_compositions: int = 3,
    max_bucket_count: int = 2048, composition_rounds: int = 3,
    factor_epochs: int = 4, factor_batch: int = 512,
    validation_folds: int = 2, include_zero_offset: bool = True,
    retrain_rounds: int = 0,
    include_symbol_classes: bool = False,
    include_anchor_features: bool = False,
    residual_scan: bool = False,
    joint_refit: bool = False,
    dedup_nmi: float | None = None,
):
    if type(retrain_rounds) is not int or retrain_rounds < 0:
        raise ValueError("retrain_rounds must be a nonnegative integer")
    splits = generate_tier_splits(
        tier, seed=seed, train_chars=train_chars,
        discovery_chars=discovery_chars, val_chars=val_chars,
        test_chars=test_chars,
    )
    vocab = ["<UNK>"] + _tier_vocab(tier)
    ids = {char: index for index, char in enumerate(vocab)}

    def encode(text):
        return np.asarray(
            [ids.get(char, 0) for char in text], dtype=np.int32,
        )

    train = encode(splits["train"]["text"])
    discovery = encode(splits["discovery"]["text"])
    train_targets = train[1:]

    counts = np.bincount(
        train_targets, minlength=len(vocab),
    ).astype(np.float64)
    counts[0] = 0.0
    prior = (counts + 1e-9) / (counts.sum() + 1e-9 * len(vocab))
    log_prior = np.log(prior).astype(np.float32)

    validation_data = {}
    for split_name in ("val", "val_combo"):
        stream = encode(splits[split_name]["text"])
        targets = stream[1:]
        positions = np.arange(len(targets))
        folds = [
            fold for fold in np.array_split(positions, validation_folds)
            if len(fold)
        ]
        initial_logits = np.tile(log_prior, (len(targets), 1))
        validation_data[split_name] = {
            "stream": stream,
            "targets": targets,
            "folds": folds,
            "logits": initial_logits,
            "probs": _softmax(initial_logits),
        }
    total_validation_folds = sum(
        len(data["folds"]) for data in validation_data.values()
    )
    eval_streams = {
        "test_iid": encode(splits["test_iid"]["text"]),
        "test_combo": encode(splits["test_combo"]["text"]),
    }

    # Simple shallow previous-token context baseline.
    bigram = np.zeros((len(vocab), len(vocab)), dtype=np.float64)
    for left, right in zip(train[:-1], train[1:]):
        bigram[int(left), int(right)] += 1.0
    row_totals = bigram.sum(axis=1, keepdims=True)
    bigram_probs = (
        bigram + 0.5 * prior[None, :]
    ) / (row_totals + 0.5)

    train_logits = np.tile(log_prior, (len(train_targets), 1))

    library = ContextFeatureLibrary(
        max_nodes=64,
        promotion_gain=1e-4,
        promotion_relative_gain=1e-4,
        min_validations=total_validation_folds,
        vocab_size=len(vocab),
    )
    profiler = FeatureProfiler(library, vocab)
    engine = FeatureProposalEngine(
        library, profiler,
        config=FeatureProposalConfig(
            max_offset=max_offset,
            max_primitive_proposals=max_primitive_proposals,
            windows=(8, 16),
            max_compositions=max_compositions,
            max_bucket_count=max_bucket_count,
            composition_mode="folded",
            max_composition_rounds=composition_rounds,
            include_zero_offset=include_zero_offset,
            include_symbol_classes=include_symbol_classes,
            include_anchor_features=include_anchor_features,
        ),
    )
    content_gate = FeatureContentGate()
    current_train_logits = train_logits.copy()
    current_discovery_logits = np.tile(log_prior, (max(len(discovery) - 1, 0), 1))
    accepted_factors = {}
    accepted_ids = []
    accepted_train_buckets = {}
    train_roles = splits["train"]["roles"]
    transition_kernel = TransitionKernel(max_episodes=4096)
    transition_session = TransitionSession(kernel=transition_kernel)
    scan_transition = transition_kernel.register(
        FeatureScanTransition(engine)
    )
    validation_transition = transition_kernel.register(
        FeatureValidationTransition()
    )
    rejection_transition = transition_kernel.register(
        FeatureRejectionTransition()
    )
    composition_transition = transition_kernel.register(
        FeatureCompositionTransition(engine)
    )

    def proposal_record(proposal, audit, role_mi):
        record = proposal.summary()
        record["bucket_audit"] = {
            "unique_buckets": audit.unique_buckets,
            "top_bucket": audit.top_bucket,
            "top_bucket_share": audit.top_bucket_share,
            "normalized_entropy": audit.normalized_entropy,
            "role_mutual_information": role_mi,
        }
        if proposal.node is not None:
            record["content_samples"] = _content_samples(
                train, proposal.node, vocab, profiler,
            )
        return record

    def _recompute_active_logits():
        nonlocal current_train_logits, current_discovery_logits
        active_nodes = [
            node for node in library.nodes() if node.key in accepted_factors
        ]
        if joint_refit and len(active_nodes) >= 2:
            factors = [accepted_factors[n.key] for n in active_nodes]
            b_list = [accepted_train_buckets[n.key] for n in active_nodes]
            joint_fit_factors(
                train_logits, factors, b_list, train_targets,
                FeatureFactorConfig(
                    lr=0.05, weight_decay=1e-4, epochs=factor_epochs,
                    batch_size=factor_batch, seed=7,
                ),
            )
        current_train_logits = train_logits.copy()
        current_discovery_logits = np.tile(log_prior, (max(len(discovery) - 1, 0), 1))
        for data in validation_data.values():
            data["logits"] = np.tile(log_prior, (len(data["targets"]), 1))
        for node in active_nodes:
            factor = accepted_factors[node.key]
            current_train_logits = current_train_logits + factor.W[accepted_train_buckets[node.key]]
            current_discovery_logits = (
                current_discovery_logits + factor.W[profiler.buckets(discovery, node)]
            )
            for data in validation_data.values():
                data["logits"] = data["logits"] + factor.W[profiler.buckets(data["stream"], node)]
        for data in validation_data.values():
            data["probs"] = _softmax(data["logits"])

    def evaluate_proposal(proposal):
        nonlocal current_train_logits, current_discovery_logits
        node = proposal.node
        buckets_train = profiler.buckets(train, node)
        audit = profiler.audit(train, node)
        role_mi = _role_mi(
            buckets_train,
            train_roles[1:1 + len(buckets_train)],
        )
        gate_reason = content_gate.check(audit, None)
        if gate_reason is None and dedup_nmi is not None and accepted_train_buckets:
            cand_bc = profiler.bucket_count(node)
            for active_key, active_b in accepted_train_buckets.items():
                active_node = library.get(*active_key.split("@")[0:1], int(active_key.split("@")[1]))
                if profiler.bucket_count(active_node) <= cand_bc:
                    if _partition_nmi(buckets_train, active_b) >= float(dedup_nmi):
                        gate_reason = "redundant_partition"
                        break
        if gate_reason is not None:
            rejection_result = transition_session.run(
                rejection_transition,
                TransitionState(
                    values={
                        "feature_id": node.feature_id,
                        "version": node.version,
                        "reason": gate_reason,
                    },
                    artifacts={"feature_library": library},
                ),
            )
            if not rejection_result.success:
                raise RuntimeError(
                    "feature rejection transition failed: "
                    f"{rejection_result.reason}"
                )
            proposal.status = "candidate"
            proposal.rejection_reason = gate_reason
            return proposal_record(proposal, audit, role_mi)
        factor = SparseFeatureFactorHead(
            len(vocab), profiler.bucket_count(node),
            FeatureFactorConfig(
                lr=0.05, weight_decay=1e-4, epochs=factor_epochs,
                batch_size=factor_batch, seed=7,
            ),
        )
        factor.fit(current_train_logits, buckets_train, train_targets)
        fold_gains = []
        split_gains = {}
        candidate_states = {}
        for split_name, data in validation_data.items():
            buckets_split = profiler.buckets(data["stream"], node)
            candidate_logits = data["logits"] + factor.W[buckets_split]
            candidate_probs = _softmax(candidate_logits)
            candidate_states[split_name] = (
                candidate_logits, candidate_probs,
            )
            gains_for_split = []
            for fold in data["folds"]:
                fold_targets = data["targets"][fold]
                before_true = data["probs"][fold, fold_targets]
                after_true = candidate_probs[fold, fold_targets]
                nll_before = float(-np.mean(np.log(np.maximum(
                    before_true, 1e-12,
                ))))
                nll_after = float(-np.mean(np.log(np.maximum(
                    after_true, 1e-12,
                ))))
                validation_result = transition_session.run(
                    validation_transition,
                    TransitionState(
                        values={
                            "feature_id": node.feature_id,
                            "version": node.version,
                            "nll_before": nll_before,
                            "nll_after": nll_after,
                            "tokens": int(len(fold)),
                        },
                        artifacts={"feature_library": library},
                    ),
                )
                if not validation_result.success:
                    raise RuntimeError(
                        "feature validation transition failed: "
                        f"{validation_result.reason}"
                    )
                gain = float(validation_result.outputs["gain"])
                fold_gains.append(gain)
                gains_for_split.append(gain)
            split_gains[split_name] = {
                "mean_gain": (
                    float(np.mean(gains_for_split))
                    if gains_for_split else 0.0
                ),
                "folds": gains_for_split,
            }
        proposal.validation_gains = fold_gains
        proposal.status = node.status
        if node.status == "active":
            accepted_factors[node.key] = factor
            accepted_ids.append(node.feature_id)
            accepted_train_buckets[node.key] = buckets_train
            if joint_refit and len(accepted_factors) >= 2:
                _recompute_active_logits()
            else:
                current_train_logits = (
                    current_train_logits + factor.W[buckets_train]
                )
                current_discovery_logits = (
                    current_discovery_logits
                    + factor.W[profiler.buckets(discovery, node)]
                )
                for split_name, data in validation_data.items():
                    data["logits"], data["probs"] = candidate_states[
                        split_name
                    ]
        else:
            proposal.rejection_reason = "validation_gain_below_threshold"
        record = proposal_record(proposal, audit, role_mi)
        record["validation_split_gains"] = split_gains
        return record

    primitive_proposals = []
    primitive_rows = []
    if residual_scan:
        # Iterative conditional residual scan: pick the top 1 conditional
        # primitive against the current active model logits at each step.
        for _ in range(max_primitive_proposals):
            scan_result = transition_session.run(
                scan_transition,
                TransitionState(
                    values={"top_k": 1},
                    artifacts={
                        "feature_engine": engine,
                        "feature_library": library,
                        "train_stream": train,
                        "discovery_stream": discovery,
                        "base_train_logits": current_train_logits,
                        "base_val_logits": current_discovery_logits,
                    },
                ),
            )
            if not scan_result.success:
                raise RuntimeError(
                    f"feature scan transition failed: {scan_result.reason}"
                )
            step_props = [
                p for p in scan_result.state.artifacts["last_feature_proposals"]
                if p.selected
            ]
            if not step_props:
                break
            for proposal in step_props:
                primitive_proposals.append(proposal)
                primitive_rows.append(evaluate_proposal(proposal))
    else:
        scan_result = transition_session.run(
            scan_transition,
            TransitionState(artifacts={
                "feature_engine": engine,
                "feature_library": library,
                "train_stream": train,
                "discovery_stream": discovery,
            }),
        )
        if not scan_result.success:
            raise RuntimeError(
                f"feature scan transition failed: {scan_result.reason}"
            )
        primitive_proposals = list(
            scan_result.state.artifacts["last_feature_proposals"]
        )
        for proposal in primitive_proposals:
            if not proposal.selected:
                primitive_rows.append(proposal.summary())
            else:
                primitive_rows.append(evaluate_proposal(proposal))

    composition_round_history = []
    for round_index in range(1, composition_rounds + 1):
        active_before_nodes = library.active_nodes()
        keys_before = {node.key for node in active_before_nodes}
        comp_artifacts = {
            "feature_engine": engine,
            "feature_library": library,
            "train_stream": train,
            "discovery_stream": discovery,
            "active_feature_nodes": active_before_nodes,
        }
        if residual_scan:
            comp_artifacts["base_train_logits"] = current_train_logits
            comp_artifacts["base_val_logits"] = current_discovery_logits
        composition_result = transition_session.run(
            composition_transition,
            TransitionState(
                values={"round_index": round_index},
                artifacts=comp_artifacts,
            ),
        )
        if not composition_result.success:
            raise RuntimeError(
                "feature composition transition failed: "
                f"{composition_result.reason}"
            )
        proposals = list(
            composition_result.state.artifacts[
                "last_feature_proposals"
            ]
        )
        assessed = []
        for proposal in proposals:
            if proposal.selected and proposal.node is not None:
                record = evaluate_proposal(proposal)
                assessed.append({
                    "feature_key": proposal.node.key,
                    "status": proposal.status,
                    "rejection_reason": proposal.rejection_reason,
                    "record": record,
                })
            else:
                assessed.append({
                    "feature_key": (
                        proposal.node.key
                        if proposal.node is not None
                        else f"{proposal.feature_id}@{proposal.version}"
                    ),
                    "status": proposal.status,
                    "rejection_reason": proposal.rejection_reason,
                    "record": None,
                })
        active_after_nodes = library.active_nodes()
        promoted = [
            node.key for node in active_after_nodes
            if node.key not in keys_before
        ]
        decisions = [
            dict(decision)
            for decision in engine.composition_decisions
            if decision["round"] == round_index
        ]
        stopped_reason = None
        if not proposals:
            stopped_reason = "no_new_composition_candidates"
        elif not promoted and not any(p.rejection_reason == "selection_budget" for p in proposals):
            stopped_reason = "no_promoted_compositions"
        elif round_index == composition_rounds:
            stopped_reason = "max_rounds_reached"
        composition_round_history.append({
            "round": round_index,
            "active_before": sorted(keys_before),
            "decisions": decisions,
            "proposal_summaries": [
                proposal.summary() for proposal in proposals
            ],
            "assessed": assessed,
            "active_after": sorted(
                node.key for node in active_after_nodes
            ),
            "promoted": promoted,
            "stopped_reason": stopped_reason,
        })
        if stopped_reason is not None:
            break

    composition_rounds_rows = []
    for round_record in composition_round_history:
        records_by_key = {}
        for item in round_record["assessed"]:
            if item["record"] is not None:
                records_by_key[item["feature_key"]] = item["record"]
        proposal_rows = []
        for summary in round_record["proposal_summaries"]:
            key = f"{summary['feature_id']}@{summary['version']}"
            proposal_rows.append(records_by_key.get(key, summary))
        composition_rounds_rows.append({
            "round": round_record["round"],
            "active_before": round_record["active_before"],
            "decisions": round_record["decisions"],
            "proposals": proposal_rows,
            "promoted": round_record["promoted"],
            "active_after": round_record["active_after"],
            "stopped_reason": round_record["stopped_reason"],
        })

    retrain_history = []
    if retrain_rounds > 0:
        accepted_node_order = [
            node for node in library.nodes()
            if node.key in accepted_factors
        ]
        for retrain_index in range(1, retrain_rounds + 1):
            current_train_logits = train_logits.copy()
            for data in validation_data.values():
                data["logits"] = np.tile(
                    log_prior, (len(data["targets"]), 1),
                )
                data["probs"] = _softmax(data["logits"])
            refit_factors = {}
            for node in accepted_node_order:
                buckets_train = profiler.buckets(train, node)
                factor = SparseFeatureFactorHead(
                    len(vocab), profiler.bucket_count(node),
                    FeatureFactorConfig(
                        lr=0.05, weight_decay=1e-4,
                        epochs=factor_epochs,
                        batch_size=factor_batch, seed=7,
                    ),
                )
                factor.fit(
                    current_train_logits, buckets_train, train_targets,
                )
                current_train_logits = (
                    current_train_logits + factor.W[buckets_train]
                )
                for data in validation_data.values():
                    buckets_val = profiler.buckets(
                        data["stream"], node,
                    )
                    data["logits"] = (
                        data["logits"] + factor.W[buckets_val]
                    )
                    data["probs"] = _softmax(data["logits"])
                refit_factors[node.key] = factor
            accepted_factors.clear()
            accepted_factors.update(refit_factors)
            retrain_history.append({
                "round": retrain_index,
                "train": _nll_top1(
                    _softmax(current_train_logits), train_targets,
                ),
                "validation": {
                    split_name: _nll_top1(
                        data["probs"], data["targets"],
                    )
                    for split_name, data in validation_data.items()
                },
            })

    def evaluate_stream(stream):
        targets = stream[1:]
        base_probs = np.tile(prior.astype(np.float32), (len(targets), 1))
        base_probs /= base_probs.sum(axis=1, keepdims=True)
        shallow = bigram_probs[stream[:-1]]
        # renormalize shallow (already probability rows)
        deep_logits = np.tile(log_prior, (len(targets), 1))
        for node in library.active_nodes():
            factor = accepted_factors.get(node.key)
            if factor is None:
                continue
            deep_logits = deep_logits + factor.W[
                profiler.buckets(stream, node)
            ]
        deep_probs = _softmax(deep_logits)
        return {
            "base": _nll_top1(base_probs, targets),
            "shallow": _nll_top1(shallow, targets),
            "deep": _nll_top1(deep_probs, targets),
        }

    frozen_test = {
        name: evaluate_stream(stream)
        for name, stream in eval_streams.items()
    }
    combo_gaps = {}
    for key in ("base", "shallow", "deep"):
        iid = frozen_test["test_iid"][key]["nll"]
        combo = frozen_test["test_combo"][key]["nll"]
        combo_gaps[key] = (
            (combo - iid) / max(abs(iid), 1e-12)
        )
    registry = []
    for node in library.nodes():
        registry.append({
            "feature_key": node.key,
            "feature_id": node.feature_id,
            "kind": node.kind,
            "status": node.status,
            "bucket_count": profiler.bucket_count(node),
            "expression": feature_expression(library, node),
            "reuse_count": node.metadata.get("reuse_count"),
            "composition_depth": node.metadata.get("composition_depth"),
            "evidence": {
                "evaluations": node.evidence.evaluations,
                "rejections": node.evidence.rejections,
                "mean_gain": node.evidence.mean_gain,
                "mean_relative_gain": node.evidence.mean_relative_gain,
                "mean_size_penalty": node.evidence.mean_size_penalty,
                "mean_adjusted_gain": (
                    node.evidence.mean_adjusted_gain
                ),
                "mean_adjusted_relative_gain": (
                    node.evidence.mean_adjusted_relative_gain
                ),
            },
            "rejection_reasons": node.metadata.get(
                "rejection_reasons", [],
            ),
        })
    split_stats = {
        name: {
            "chars": split["chars"],
            "sentences": split["sentence_count"],
            "roles": dict(Counter(split["roles"])),
        }
        for name, split in splits.items()
    }
    active_nodes = library.active_nodes()
    active_bucket_arrays = {
        node.key: profiler.buckets(train, node)
        for node in active_nodes
    }
    active_role_diagnostics = []
    for node in active_nodes:
        buckets_train = active_bucket_arrays[node.key]
        role_mi = _role_mi(
            buckets_train,
            train_roles[1:1 + len(buckets_train)],
        )
        active_role_diagnostics.append({
            "feature_key": node.key,
            "expression": feature_expression(library, node),
            "bucket_count": profiler.bucket_count(node),
            "unique_buckets": (
                int(len(np.unique(buckets_train)))
                if len(buckets_train) else 0
            ),
            "role_mutual_information": role_mi,
        })
    equivalence_pairs = []
    for left, right in combinations(active_nodes, 2):
        similarity = _partition_nmi(
            active_bucket_arrays[left.key],
            active_bucket_arrays[right.key],
        )
        equivalence_pairs.append({
            "left": left.key,
            "right": right.key,
            "nmi": similarity,
            "equivalent": similarity >= 0.99,
        })
    equivalent_pairs = [
        pair for pair in equivalence_pairs if pair["equivalent"]
    ]
    equivalence_audit = {
        "active_feature_count": len(active_nodes),
        "pair_count": len(equivalence_pairs),
        "equivalent_pair_count": len(equivalent_pairs),
        "max_nmi": max(
            (pair["nmi"] for pair in equivalence_pairs), default=0.0,
        ),
        "pairs": equivalence_pairs,
        "equivalent_pairs": equivalent_pairs,
    }
    transition_log = {
        "episode_count": len(transition_kernel.episodes),
        "episodes": [
            {
                "episode_id": episode.episode_id,
                "transition_id": episode.transition_id,
                "version": episode.version,
                "success": episode.result.success,
                "reason": episode.result.reason,
                "outputs": dict(episode.result.outputs),
                "artifact_changes": len(
                    episode.result.artifact_changes
                ),
            }
            for episode in transition_kernel.episodes
        ],
        "stats": {
            f"{transition.spec.transition_id}@{transition.spec.version}": {
                "attempts": stats.attempts,
                "successes": stats.successes,
                "failures": stats.failures,
                "feedback_count": stats.feedback_count,
                "mean_gain": stats.mean_gain,
            }
            for transition in (
                scan_transition, validation_transition,
                rejection_transition, composition_transition,
            )
            for stats in [transition_kernel.stats(
                transition.spec.transition_id,
                transition.spec.version,
            )]
        },
    }
    return {
        "name": tier["name"],
        "description": tier["description"],
        "discovery_config": {
            "include_zero_offset": include_zero_offset,
            "max_offset": max_offset,
            "max_primitive_proposals": max_primitive_proposals,
            "max_compositions": max_compositions,
            "max_bucket_count": max_bucket_count,
            "composition_rounds": composition_rounds,
            "factor_epochs": factor_epochs,
            "factor_batch": factor_batch,
            "validation_folds": validation_folds,
            "validation_splits": ["val", "val_combo"],
            "retrain_rounds": retrain_rounds,
        },
        "vocab": vocab,
        "vocab_size": len(vocab),
        "pattern_examples": (
            [
                tier["render"]((combo, combo))[0]
                for combo in tier["allowed"][:3]
            ]
            if tier["sample_fn"] is not None else [
                tier["render"](combo)[0]
                for combo in tier["allowed"][:3]
            ]
        ),
        "allowed_combos": len(tier["allowed"]),
        "holdout_combos": len(tier["holdout"]),
        "split_stats": split_stats,
        "selected_primitive_ids": [
            proposal.feature_id for proposal in primitive_proposals
            if proposal.selected
        ],
        "promoted_primitive_ids": [
            proposal.feature_id for proposal in primitive_proposals
            if proposal.selected and proposal.status == "active"
        ],
        "primitive_rows": primitive_rows,
        "composition_rounds": composition_rounds_rows,
        "composition_decisions": engine.composition_decisions,
        "active_registry": [
            node for node in registry if node["status"] == "active"
        ],
        "registry": registry,
        "accepted_ids": accepted_ids,
        "retrain_history": retrain_history,
        "active_role_diagnostics": active_role_diagnostics,
        "equivalence_audit": equivalence_audit,
        "transition_log": transition_log,
        "frozen_test": frozen_test,
        "combo_gaps": combo_gaps,
    }


def run_curriculum(**kwargs):
    tiers = build_tiers(seed=kwargs.get("seed", 7))
    return [
        run_tier(tier, **kwargs)
        for tier in tiers
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train-chars", type=int, default=8000)
    parser.add_argument("--discovery-chars", type=int, default=2000)
    parser.add_argument("--val-chars", type=int, default=2000)
    parser.add_argument("--test-chars", type=int, default=2000)
    parser.add_argument("--max-offset", type=int, default=24)
    parser.add_argument("--max-primitive-proposals", type=int, default=4)
    parser.add_argument("--max-compositions", type=int, default=3)
    parser.add_argument("--max-bucket-count", type=int, default=2048)
    parser.add_argument("--composition-rounds", type=int, default=3)
    parser.add_argument("--factor-epochs", type=int, default=4)
    parser.add_argument("--factor-batch", type=int, default=512)
    parser.add_argument("--validation-folds", type=int, default=2)
    parser.add_argument(
        "--include-zero-offset",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--retrain-rounds", type=int, default=0,
        help="additional full sequential refit passes over active factors",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run_curriculum(
        seed=args.seed,
        train_chars=args.train_chars,
        discovery_chars=args.discovery_chars,
        val_chars=args.val_chars,
        test_chars=args.test_chars,
        max_offset=args.max_offset,
        max_primitive_proposals=args.max_primitive_proposals,
        max_compositions=args.max_compositions,
        max_bucket_count=args.max_bucket_count,
        composition_rounds=args.composition_rounds,
        factor_epochs=args.factor_epochs,
        factor_batch=args.factor_batch,
        validation_folds=args.validation_folds,
        include_zero_offset=args.include_zero_offset,
        retrain_rounds=args.retrain_rounds,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf8",
        )


if __name__ == "__main__":
    main()
