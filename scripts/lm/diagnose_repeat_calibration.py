"""Calibrate order-2, order-4 and their fusion on held-out prefixes.

Counts stay in the frozen training index. Each real prefix is scored by the
order-2 symbol key, the order-4 class key, and the policy's own fused
proposal. Repeats that continue are separated from repeats that end. Run length
counts the symbols already written, without counting one of them twice.
"""

import gzip
import json
import pickle

from diagnose_repeat_support import class_keys, local_keys, official_slow
from diagnose_rollout_context import start_episode
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)
from sparse_index import _ordered_suffix_keys

OUT = BASE / "multiscale_stage_16m/sibling_value"
OFFSET = 258_500_000
COUNT = 262_144
DISCOUNT = 0.5


def symbol_mass(index, keys, symbol, only_order):
    ordered = _ordered_suffix_keys(keys)
    if only_order is not None:
        ordered = [key for key in ordered if len(key) - 1 == only_order]
    if not ordered:
        return None
    weight = 1.0
    mass = 0.0
    seen = False
    for key in ordered:
        posting = index._postings.get(key)
        total = float(index._key_totals.get(key, 0.0))
        if not posting or total <= 0.0:
            if only_order is not None:
                return None
            continue
        seen = True
        bucket = posting.get(symbol)
        if bucket is not None:
            if isinstance(bucket, list):
                count, score = float(bucket[0]), float(bucket[1])
                usable = max(count - DISCOUNT, 0.0)
                if usable > 0.0 and count > 0.0:
                    mass += weight * (usable / total) * max(score / count, 0.0)
            else:
                count = float(bucket)
                usable = max(count - DISCOUNT, 0.0)
                if usable > 0.0:
                    mass += weight * (usable / total)
        if only_order is not None:
            return mass
        weight *= min((DISCOUNT * float(len(posting))) / total, 1.0)
        if weight <= 1e-12:
            break
    if not seen:
        return None
    if weight > 1e-12 and index._global_counts:
        grand = float(sum(index._global_counts.values()))
        count = index._global_counts.get(symbol, 0)
        if grand > 0.0 and count > 0:
            mass += weight * (float(count) / grand) * max(index._global_scores[symbol] / float(count), 0.0)
    return mass


def run_length(ids, end):
    symbol = int(ids[end])
    length = 1
    cursor = end
    while cursor > 0 and int(ids[cursor - 1]) == symbol:
        length += 1
        cursor -= 1
    return length


def class_run(policy, ids, end):
    target = int(policy.sym_to_class_[int(ids[end])])
    length = 1
    cursor = end
    while cursor > 0 and int(policy.sym_to_class_[int(ids[cursor - 1])]) == target:
        length += 1
        cursor -= 1
    return length


def nll(probability):
    if probability is None or probability <= 0.0:
        return None
    return float(-np.log(max(probability, 1e-8)))


def pack(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    if not values:
        return {"n": 0, "coverage": 0.0, "nll": None}
    return {"n": len(rows), "covered": len(values), "coverage": len(values) / len(rows),
            "nll": float(np.mean(values))}


def calibrate(rows, key):
    bins = []
    for low in (0.0, 0.2, 0.4, 0.6, 0.8):
        chosen = [row for row in rows if row[key] is not None and low <= row[key] < low + 0.2]
        if not chosen:
            continue
        bins.append({
            "bin": [low, low + 0.2],
            "n": len(chosen),
            "predicted": float(np.mean([row[key] for row in chosen])),
            "observed": float(np.mean([row["continued"] for row in chosen])),
        })
    return bins


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    policy = bundle.class_policy
    ids = encode(bundle, read_slice(CORPUS, OFFSET, COUNT))
    slow = np.zeros(policy.feature_map.embeddings_.shape[1], dtype=np.float32)
    for token in ids[:policy.class_ctx_len]:
        slow = policy.update_slow_state(slow, int(token))
    groups = {name: [] for name in ("all", "repeat", "continue", "leave", "run2", "run3", "run4")}
    gamma = 1.5
    # The live controller stores the weights actually used at decision time.
    ctrl, _ = start_episode(bundle, ids[:32].tolist())
    local_weight = float(ctrl.local_weight)
    gamma = float(ctrl.semantic_gamma)
    for index in range(policy.class_ctx_len, len(ids) - 1):
        ctx = ids[max(0, index - 8):index]
        true = int(ids[index])
        previous = int(ids[index - 1])
        if true <= 0 or previous <= 0 or int(policy.sym_to_class_[true]) not in policy.class_members_:
            slow = policy.update_slow_state(slow, true)
            continue
        repeated = run_length(ids, index - 1)
        order2 = symbol_mass(policy.local_index, local_keys(policy, ctx), true, 2)
        cid = int(policy.sym_to_class_[true])
        class_mass = symbol_mass(policy.class_index, class_keys(policy, ctx), cid, 4)
        within = official_slow(policy, true, slow, gamma)["normalized"]
        order4 = None if class_mass is None else class_mass * within
        proposal, probabilities = policy.propose_next_symbols(
            ctx, slow, k=16, top_c=16, local_weight=local_weight, semantic_gamma=gamma,
        )
        fused = None
        for symbol, probability in zip(proposal, probabilities):
            if int(symbol) == true:
                fused = float(probability)
                break
        row = {
            "continued": int(true == previous),
            "order2": nll(order2),
            "order4": nll(order4),
            "fusion": nll(fused),
            "p2": symbol_mass(policy.local_index, local_keys(policy, ctx), previous, 2),
            "p4": None,
            "pf": None,
        }
        previous_class = int(policy.sym_to_class_[previous])
        if previous_class not in policy.class_members_:
            slow = policy.update_slow_state(slow, true)
            continue
        previous_mass = symbol_mass(policy.class_index, class_keys(policy, ctx), previous_class, 4)
        if previous_mass is not None:
            row["p4"] = previous_mass * official_slow(policy, previous, slow, gamma)["normalized"]
        for symbol, probability in zip(proposal, probabilities):
            if int(symbol) == previous:
                row["pf"] = float(probability)
                break
        groups["all"].append(row)
        if repeated >= 2:
            groups["repeat"].append(row)
            groups["continue" if true == previous else "leave"].append(row)
            groups["run4" if repeated >= 4 else ("run3" if repeated == 3 else "run2")].append(row)
        slow = policy.update_slow_state(slow, true)
        if index % 50000 == 0:
            print("POS", index, flush=True)
    report = {"offset": OFFSET, "chars": len(ids), "run_length": "symbols already written", "groups": {}}
    for name, rows in groups.items():
        report["groups"][name] = {
            "predictors": {key: pack(rows, key) for key in ("order2", "order4", "fusion")},
            "continuation_calibration": {key: calibrate(rows, key) for key in ("p2", "p4", "pf")},
        }
        print(name, json.dumps(report["groups"][name]["predictors"]), flush=True)
    path = OUT / "repeat_calibration.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
