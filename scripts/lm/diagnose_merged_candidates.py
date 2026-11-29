"""Merge local and class proposals without changing the fusion weight.

Each path nominates candidates. Symbols supported by both keep the current
geometric score. Symbols nominated only by the local index stay eligible, with
the smallest current class score as an explicit backoff. The final list is
still 16 symbols.
"""

import gzip
import json
import pickle

from diagnose_candidate_drop import class_scores, fuse, run_length, top_probability
from diagnose_repeat_support import local_keys
from diagnose_rollout_context import start_episode
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, StructuralSubstrateBundle, encode, np, read_slice,
)

OUT = BASE / "multiscale_stage_16m/sibling_value"
OFFSET = 259_300_000
COUNT = 262_144
BUDGET = 16


def nll(probability):
    if probability is None or probability <= 0.0:
        return None
    return float(-np.log(max(probability, 1e-8)))


def ranked(scores):
    ordered = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:BUDGET]
    total = sum(value for _, value in ordered)
    if total <= 0.0:
        return {}
    return {symbol: value / total for symbol, value in ordered}


def paired(chunks):
    means = [float(np.mean(chunk)) for chunk in chunks if len(chunk)]
    if not means:
        return None
    samples = np.random.default_rng(0).choice(means, size=(1000, len(means)), replace=True).mean(axis=1)
    return {"n_chunks": len(means), "mean": float(np.mean(means)),
            "low": float(np.quantile(samples, 0.025)), "high": float(np.quantile(samples, 0.975))}


def calibrate(rows):
    bins = []
    for low in (0.0, 0.2, 0.4, 0.6, 0.8):
        chosen = [row for row in rows if row[0] is not None and low <= row[0] < low + 0.2]
        if not chosen:
            continue
        bins.append({"bin": [low, low + 0.2], "n": len(chosen),
                     "predicted": float(np.mean([item[0] for item in chosen])),
                     "observed": float(np.mean([item[1] for item in chosen]))})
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
    summary = {name: {"n": 0, "fusion": 0, "merged": 0, "local_added": 0, "local_survived": 0,
                      "true_added": 0, "true_survived": 0, "scored": 0}
               for name in ("all", "leave")}
    chunks = [[] for _ in range(8)]
    calibration = {"fusion": [], "merged": []}
    recover_at = []
    for index in range(policy.class_ctx_len, len(ids) - 1):
        true = int(ids[index])
        previous = int(ids[index - 1])
        if true <= 0 or previous <= 0 or int(policy.sym_to_class_[true]) not in policy.class_members_:
            slow = policy.update_slow_state(slow, max(true, 0))
            continue
        ctx = ids[max(0, index - 8):index]
        _, scores = class_scores(policy, ctx, slow, gamma)
        _, fused = fuse(policy, ctx, scores, local_weight)
        local_top = {int(symbol): float(probability)
                     for symbol, probability in zip(*policy.local_index.propose_cached(local_keys(policy, ctx), BUDGET))
                     if int(symbol) > 0 and float(probability) > 0.0}
        floor = min(scores.values()) if scores else 1e-4
        merged = dict(fused)
        added = []
        for symbol, probability in local_top.items():
            if symbol not in merged:
                merged[symbol] = (max(floor, 1e-12) ** (1.0 - local_weight)) * (probability ** local_weight)
                added.append(symbol)
        final = ranked(merged)
        fusion_final = ranked(fused)
        survived = [symbol for symbol in added if symbol in final]
        repeated = run_length(ids, index - 1)
        names = ["all"]
        if repeated >= 2 and true != previous:
            names.append("leave")
        for name in names:
            slot = summary[name]
            slot["n"] += 1
            slot["fusion"] += int(true in fusion_final)
            slot["merged"] += int(true in final)
            slot["local_added"] += len(added)
            slot["local_survived"] += len(survived)
            slot["true_added"] += int(true in added)
            slot["true_survived"] += int(true in survived)
            slot["scored"] += len(merged)
        if true in final and true in fusion_final:
            chunks[min(index * 8 // len(ids), 7)].append(nll(final[true]) - nll(fusion_final[true]))
        if repeated >= 2:
            continued = int(true == previous)
            calibration["fusion"].append((fusion_final.get(previous), continued))
            calibration["merged"].append((final.get(previous), continued))
            if name_is_leave(repeated, true, previous) and true in local_top and true not in fusion_final and len(recover_at) < 96:
                recover_at.append(index)
        slow = policy.update_slow_state(slow, true)
        if index % 50000 == 0:
            print("POS", index, flush=True)
    recovered = 0
    for index in recover_at:
        prefix = ids[max(0, index - 48):index].tolist()
        ctrl, slow_state = start_episode(bundle, prefix)
        actions, _, _ = ctrl.decide_distribution(prefix[-8:], slow_state, k=BUDGET)
        recovered += int(int(ids[index]) in set(map(int, actions)))
    report = {
        "offset": OFFSET,
        "budget": BUDGET,
        "summary": summary,
        "paired_merged_minus_fusion": paired(chunks),
        "continuation_calibration": {name: calibrate(rows) for name, rows in calibration.items()},
        "controller_recovery": {"checked": len(recover_at), "recovered": recovered},
    }
    path = OUT / "merged_candidates.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", json.dumps(report["summary"]), flush=True)
    print("PAIRED", json.dumps(report["paired_merged_minus_fusion"]), flush=True)
    print("RECOVER", recovered, len(recover_at), flush=True)


def name_is_leave(repeated, true, previous):
    return repeated >= 2 and true != previous


if __name__ == "__main__":
    main()
