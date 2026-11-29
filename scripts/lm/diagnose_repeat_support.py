"""Trace the history keys behind the two scores that rank a repeat first.

Class transitions and local symbol transitions use the same suffix keys as the
policy. Each order records its count, the discounted mass, and the backoff
weight passed to the shorter key. A corpus scan then records when a repeat
continues. Slow-state effect uses the policy's within-class normalization.
"""

import gzip
import json
import pickle

from diagnose_joint_ablation import CASE, STEPS, advance
from diagnose_loop_layers import distributions
from diagnose_rollout_context import sample, start_episode
from eval_action_increment_rollout import KERNEL, MODEL
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)
from sparse_index import _ordered_suffix_keys

OUT = BASE / "multiscale_stage_16m/sibling_value"
DISCOUNT = 0.5
SCAN = 1_000_000


def symbol_count(posting, symbol):
    if not posting or symbol not in posting:
        return 0.0, 1.0
    bucket = posting[symbol]
    if isinstance(bucket, list):
        count = float(bucket[0])
        rate = max(float(bucket[1]) / count, 0.0) if count else 0.0
        return count, rate
    return float(bucket), 1.0


def key_rows(index, keys, symbol):
    rows = []
    weight = 1.0
    for key in _ordered_suffix_keys(keys):
        posting = index._postings.get(key)
        total = float(index._key_totals.get(key, 0.0))
        count, rate = symbol_count(posting, symbol)
        added = 0.0
        if posting and total > 0.0:
            usable = max(count - DISCOUNT, 0.0)
            if usable > 0.0 and rate > 0.0:
                added = weight * (usable / total) * rate
            types = float(len(posting))
            leaving = weight * min((DISCOUNT * types) / total, 1.0)
        else:
            leaving = weight
        rows.append({
            "order": len(key) - 1,
            "count": count,
            "total": total,
            "raw_rate": 0.0 if total <= 0.0 else count / total,
            "incoming_weight": weight,
            "added_mass": added,
            "backoff_weight": leaving if posting and total > 0.0 else weight,
            "hit": bool(posting) and total > 0.0,
        })
        if posting and total > 0.0:
            weight = leaving
            if weight <= 1e-12:
                break
    return rows


def local_keys(policy, ctx):
    recent = [int(token) for token in ctx[-policy.local_ctx_len:]]
    keys = [(-1, recent[-1])]
    for order in range(2, len(recent) + 1):
        keys.append((10 + order,) + tuple(recent[-order:]))
    return keys


def class_keys(policy, ctx):
    classes = [int(policy.sym_to_class_[min(max(int(token), 0), policy.vocab_size - 1)])
               for token in ctx[-policy.class_ctx_len:]]
    keys = [(-1, classes[-1])]
    for order in range(2, len(classes) + 1):
        keys.append((10 + order,) + tuple(classes[-order:]))
    return keys


def official_slow(policy, symbol, slow, gamma):
    cid = int(policy.sym_to_class_[symbol])
    members = policy.class_members_[cid]
    emission = policy.class_emit_probs_[cid]
    found = np.flatnonzero(members == symbol)
    plain = float(emission[int(found[0])])
    direction = None
    if slow is not None and float(np.linalg.norm(slow)) > 1e-6:
        direction = np.asarray(slow, dtype=float) / float(np.linalg.norm(slow))
    if direction is None or gamma <= 0.0:
        return {"plain": plain, "normalized": plain, "delta": 0.0}
    emb = getattr(policy, "emb_centered_norm_", None)
    if emb is None:
        emb = policy.feature_map.embeddings_
    weights = emission * np.exp(gamma * (emb[members] @ direction))
    weights /= max(float(weights.sum()), 1e-12)
    normalized = float(weights[int(found[0])])
    return {"plain": round(plain, 4), "normalized": round(normalized, 4),
            "delta": round(normalized - plain, 4)}


def scan(policy, ids, space):
    """Continuation rate after a repeat has already started."""
    buckets = {}
    for index in range(2, len(ids) - 1):
        if int(ids[index - 1]) != int(ids[index - 2]):
            continue
        run = 2
        cursor = index - 2
        while cursor > 0 and int(ids[cursor]) == int(ids[index - 1]):
            run += 1
            cursor -= 1
        symbol = int(ids[index - 1])
        keys = local_keys(policy, ids[max(0, index - policy.local_ctx_len):index])
        supported = 0
        for key in _ordered_suffix_keys(keys):
            count, _ = symbol_count(policy.local_index._postings.get(key), symbol)
            if count > DISCOUNT:
                supported = len(key) - 1
                break
        label = "space" if symbol == space else "other"
        slot = buckets.setdefault((label, min(run, 5), supported), [0, 0])
        slot[0] += 1
        slot[1] += int(int(ids[index]) == symbol)
    rows = []
    for (label, run, order), (total, continued) in sorted(buckets.items()):
        rows.append({
            "symbol": label, "run_length": run, "longest_supported_order": order,
            "n": total, "continuation_rate": continued / total,
        })
    return rows


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    with gzip.open(MODEL, "rb") as stream:
        summarizer, readouts, settings = pickle.load(stream)
    with gzip.open(KERNEL, "rb") as stream:
        exact = pickle.load(stream)["leaf"]
    embeddings = bundle.stage_model.feature_map.embeddings_
    fields, strength = settings["leaf"]
    ids = encode(bundle, read_slice(CORPUS, CASE["offset"], EVAL_CHARS))
    block = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)[CASE["block"]]
    prompt = block[:128].tolist()
    draws = np.random.default_rng(118 + CASE["block"]).random(STEPS)
    ctrl, slow = start_episode(bundle, prompt)
    history, prefix, split, written = list(prompt), [], None, None
    for step, draw in enumerate(draws):
        row = distributions(ctrl, history, slow, embeddings, summarizer, readouts["leaf"], exact, fields, strength)
        local, _ = sample(row["actions"], np.exp(row["local"]), draw)
        guided, _ = sample(row["actions"], np.exp(row["guided"]), draw)
        action = guided if split is None and local != guided else local
        if split is None and local != guided:
            split, written = step, guided
        slow = advance(bundle, slow, history, action)
        prefix.append(action)
        if split is not None:
            break
    ctrl, slow = start_episode(bundle, prompt)
    history = list(prompt)
    for action in prefix:
        slow = advance(bundle, slow, history, action)
    policy = ctrl.class_policy
    steps = []
    for draw in draws[split + 1:split + 4]:
        ctx = history[-8:]
        cid = int(policy.sym_to_class_[written])
        steps.append({
            "local": key_rows(policy.local_index, local_keys(policy, ctx), written),
            "class": key_rows(policy.class_index, class_keys(policy, ctx), cid),
            "slow_within_class": official_slow(policy, written, slow, ctrl.semantic_gamma),
        })
        actions, probabilities, _ = ctrl.decide_distribution(ctx, slow, k=8)
        logp = np.log(np.maximum(np.asarray(probabilities, dtype=float), 1e-12))
        logp -= np.logaddexp.reduce(logp)
        action, _ = sample(list(map(int, actions)), np.exp(logp), draw)
        slow = advance(bundle, slow, history, action)
        print("STEP", json.dumps(steps[-1]), flush=True)
    print("SCAN", flush=True)
    corpus = encode(bundle, read_slice(CORPUS, 0, SCAN))
    report = {"written": bundle.itos[written], "steps": steps, "corpus": scan(policy, corpus, written)}
    path = OUT / "repeat_support.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
