"""Find where the true next symbol leaves the class-policy candidate list.

The same held-out prefixes are scored with the current fusion and with local-only
and class-only lists of the same length. Fusion weights are not changed. Recall,
paired NLL on jointly covered symbols, and continuation calibration are reported
separately for repeats that continue and repeats that end.
"""

import gzip
import json
import pickle

from diagnose_repeat_calibration import symbol_mass
from diagnose_repeat_support import class_keys, local_keys
from diagnose_rollout_context import start_episode
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, StructuralSubstrateBundle, encode, np, read_slice,
)

OUT = BASE / "multiscale_stage_16m/sibling_value"
OFFSET = 258_500_000
COUNT = 262_144
BUDGET = 16


def run_length(ids, end):
    symbol = int(ids[end])
    length, cursor = 1, end
    while cursor > 0 and int(ids[cursor - 1]) == symbol:
        length += 1
        cursor -= 1
    return length


def within_weights(policy, cid, slow, gamma):
    members = policy.class_members_[cid]
    emission = np.asarray(policy.class_emit_probs_[cid], dtype=float)
    direction = None
    if slow is not None and float(np.linalg.norm(slow)) > 1e-6 and gamma > 0.0:
        direction = np.asarray(slow, dtype=float) / float(np.linalg.norm(slow))
    if direction is None:
        return members, emission
    emb = getattr(policy, "emb_centered_norm_", None)
    if emb is None:
        emb = policy.feature_map.embeddings_
    weights = emission * np.exp(gamma * (emb[members] @ direction))
    total = float(weights.sum())
    return members, weights / total if total > 0.0 else emission


def kept_members(members, weights):
    if len(members) > BUDGET:
        chosen = np.argpartition(-weights, BUDGET - 1)[:BUDGET]
        return {int(members[int(index)]) for index in chosen}
    return {int(symbol) for symbol in members}


def class_scores(policy, ctx, slow, gamma):
    classes, probabilities = policy.predict_next_classes(ctx, top_c=BUDGET)
    scores = {}
    class_ids = []
    for cid, probability in zip(classes, probabilities):
        cid = int(cid)
        if cid <= 0 or probability <= 0.0 or cid not in policy.class_members_:
            continue
        class_ids.append(cid)
        members, weights = within_weights(policy, cid, slow, gamma)
        allowed = kept_members(members, weights)
        lookup = {int(symbol): float(weight) for symbol, weight in zip(members, weights)}
        for symbol in allowed:
            scores[symbol] = max(scores.get(symbol, 0.0), float(probability) * lookup[symbol])
    return class_ids, scores


def fuse(policy, ctx, scores, local_weight):
    local = {}
    if local_weight > 0.0:
        recent = [int(token) for token in ctx[-policy.local_ctx_len:]]
        keys = [(-1, recent[-1])]
        for order in range(2, len(recent) + 1):
            keys.append((10 + order,) + tuple(recent[-order:]))
        symbols, probabilities = policy.local_index.propose_cached(keys, k=64)
        local = {int(symbol): float(probability) for symbol, probability in zip(symbols, probabilities)
                 if int(symbol) > 0 and float(probability) > 0.0}
    fused = {}
    for symbol, class_score in scores.items():
        local_probability = local.get(symbol, 1e-4)
        fused[symbol] = (max(class_score, 1e-12) ** (1.0 - local_weight)) * (local_probability ** local_weight)
    return local, fused


def top_probability(scores, symbol, budget):
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:budget]
    total = sum(value for _, value in ordered)
    if total <= 0.0 or symbol not in dict(ordered):
        return None
    return float(dict(ordered)[symbol] / total)


def nll(probability):
    if probability is None or probability <= 0.0:
        return None
    return float(-np.log(max(probability, 1e-8)))


def empty():
    return {"n": 0, "order2": 0, "class_top": 0, "member": 0, "scored": 0, "final": 0,
            "order2_not_final": 0}


def add(stats, row):
    stats["n"] += 1
    for key in ("order2", "class_top", "member", "scored", "final"):
        stats[key] += int(row[key])
    stats["order2_not_final"] += int(row["order2"] and not row["final"])


def pack_nll(values):
    present = [value for value in values if value is not None]
    if not present:
        return {"n": len(values), "covered": 0, "nll": None}
    return {"n": len(values), "covered": len(present), "nll": float(np.mean(present))}


def paired(chunks):
    means = [float(np.mean(chunk)) for chunk in chunks if len(chunk)]
    if not means:
        return None
    samples = np.random.default_rng(0).choice(means, size=(1000, len(means)), replace=True).mean(axis=1)
    return {"chunks": len(means), "mean": float(np.mean(means)),
            "low": float(np.quantile(samples, 0.025)), "high": float(np.quantile(samples, 0.975))}


def calibrate(rows):
    bins = []
    for low in (0.0, 0.2, 0.4, 0.6, 0.8):
        chosen = [row for row in rows if row[0] is not None and low <= row[0] < low + 0.2]
        if not chosen:
            continue
        bins.append({"bin": [low, low + 0.2], "n": len(chosen),
                     "predicted": float(np.mean([row[0] for row in chosen])),
                     "observed": float(np.mean([row[1] for row in chosen]))})
    return bins


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    policy = bundle.class_policy
    ids = encode(bundle, read_slice(CORPUS, OFFSET, COUNT))
    ctrl, _ = start_episode(bundle, ids[:32].tolist())
    local_weight, gamma = float(ctrl.local_weight), float(ctrl.semantic_gamma)
    slow = np.zeros(policy.feature_map.embeddings_.shape[1], dtype=np.float32)
    for token in ids[:policy.class_ctx_len]:
        slow = policy.update_slow_state(slow, int(token))
    stats = {name: empty() for name in ("all", "continue", "leave")}
    recall = {name: {"local": 0, "class": 0, "fusion": 0, "n": 0} for name in stats}
    paired_chunks = {name: [[] for _ in range(8)] for name in ("fusion_local", "fusion_class")}
    calibration = {name: [] for name in ("local", "class", "fusion")}
    for index in range(policy.class_ctx_len, len(ids) - 1):
        true = int(ids[index])
        previous = int(ids[index - 1])
        if true <= 0 or previous <= 0 or int(policy.sym_to_class_[true]) not in policy.class_members_:
            slow = policy.update_slow_state(slow, max(true, 0))
            continue
        ctx = ids[max(0, index - 8):index]
        cid = int(policy.sym_to_class_[true])
        class_ids, scores = class_scores(policy, ctx, slow, gamma)
        _, fused = fuse(policy, ctx, scores, local_weight)
        order2 = symbol_mass(policy.local_index, local_keys(policy, ctx), true, 2)
        members, weights = within_weights(policy, cid, slow, gamma)
        row = {
            "order2": order2 is not None and order2 > 0.0,
            "class_top": cid in class_ids,
            "member": cid in class_ids and true in kept_members(members, weights),
            "scored": true in scores,
            "final": true in dict(sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:BUDGET]),
        }
        repeated = run_length(ids, index - 1)
        names = ["all"]
        if repeated >= 2:
            names.append("continue" if true == previous else "leave")
        local_top = dict(zip(*policy.local_index.propose_cached(local_keys(policy, ctx), BUDGET)))
        class_probability = top_probability(scores, true, BUDGET)
        fusion_probability = top_probability(fused, true, BUDGET)
        local_probability = float(local_top[true]) if true in local_top and local_top[true] > 0.0 else None
        chunk = min(index * 8 // len(ids), 7)
        for name in names:
            add(stats[name], row)
            recall[name]["n"] += 1
            recall[name]["local"] += int(local_probability is not None)
            recall[name]["class"] += int(class_probability is not None)
            recall[name]["fusion"] += int(fusion_probability is not None)
        if local_probability is not None and fusion_probability is not None:
            paired_chunks["fusion_local"][chunk].append(nll(fusion_probability) - nll(local_probability))
        if class_probability is not None and fusion_probability is not None:
            paired_chunks["fusion_class"][chunk].append(nll(fusion_probability) - nll(class_probability))
        if repeated >= 2:
            continued = int(true == previous)
            local_previous = float(local_top[previous]) if previous in local_top and local_top[previous] > 0.0 else None
            calibration["local"].append((local_previous, continued))
            calibration["class"].append((top_probability(scores, previous, BUDGET), continued))
            calibration["fusion"].append((top_probability(fused, previous, BUDGET), continued))
        slow = policy.update_slow_state(slow, true)
        if index % 50000 == 0:
            print("POS", index, flush=True)
    report = {
        "offset": OFFSET, "budget": BUDGET,
        "drop": stats,
        "recall": recall,
        "paired_nll": {name: paired(chunks) for name, chunks in paired_chunks.items()},
        "continuation_calibration": {name: calibrate(rows) for name, rows in calibration.items()},
    }
    path = OUT / "candidate_drop.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", json.dumps(report["drop"]), flush=True)
    print("RECALL", json.dumps(report["recall"]), flush=True)
    print("PAIRED", json.dumps(report["paired_nll"]), flush=True)


if __name__ == "__main__":
    main()
