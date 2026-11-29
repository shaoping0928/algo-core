"""Apply the leaf-level action correction to a fixed summary prior.

The correction is the smoothed log-probability ratio of the same leaf with and
without the observed action. It is shrunk by that prefix's support and is zero
when the two leaf distributions agree. The existing linear mixture is kept as
a comparison. A shuffle exchanges only the action evidence among origins that
share a leaf and a similar support, leaving each origin's prior and label in
place. No continuation is sampled.
"""

import gzip
import json
import pickle

from diagnose_rollout_context import start_episode
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CHUNK_BLOCKS, CORPUS, DEVELOPMENT, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)
from stage_exit_kernel import CENSORED, EXIT, STAY

OUT = BASE / "multiscale_stage_16m/sibling_value"
MODEL = BASE / "multiscale_stage_16m/stage_summary_shadow/summary_model.pkl.gz"
KERNEL = BASE / "multiscale_stage_16m/stage_exit_shadow/kernel.pkl.gz"
HORIZONS = (16, 32, 64)
ORIGINS = 32
SEEN = (*DEVELOPMENT, 259_600_000)
CONFIRM = 258_000_000
TRAIN = 16_000_000


def first_exit(leaves, index, horizon):
    steps = horizon // 8
    future = leaves[index + 1:index + 1 + steps]
    if len(future) < steps:
        return None
    changed = np.flatnonzero(future != leaves[index])
    if len(changed):
        return int(future[changed[0]]), int((changed[0] + 1) * 8), EXIT
    return STAY, horizon, CENSORED


def nll(probability, target):
    if probability is None or target < 0 or target >= len(probability):
        return None
    return float(-np.log(max(float(probability[target]), 1e-8)))


def kernel_raw(estimate, readout):
    if estimate is None or not estimate.episodes:
        return None
    dist = np.zeros(readout.unknown + 1, dtype=float)
    for destination, probability in estimate.destination.items():
        index = readout.stay if destination == STAY else int(destination)
        if 0 <= index < len(dist):
            dist[index] += float(probability)
        else:
            dist[readout.unknown] += float(probability)
    dist[readout.terminal] += float(estimate.terminal)
    dist[readout.unknown] += float(estimate.unknown)
    total = dist.sum()
    if total <= 0:
        return None
    return dist / total


def smoothed(raw, support):
    dist = raw * max(float(support), 1.0) + 0.5
    return dist / dist.sum()


def correct(prior, action, marginal, support, marginal_support, strength):
    """Return the corrected distribution and the shrinkage actually applied."""
    if action is None or marginal is None or support <= 0 or np.allclose(action, marginal):
        return np.asarray(prior, dtype=float), 0.0
    shrink = float(support) / (float(support) + strength)
    ratio = np.log(smoothed(action, support)) - np.log(smoothed(marginal, marginal_support))
    logits = np.log(np.maximum(prior, 1e-12)) + shrink * ratio
    logits -= logits.max()
    updated = np.exp(logits)
    return updated / updated.sum(), shrink


def fit_fixed_stage(ids, embeddings, summarizer, fields):
    """Count the leaf present at a fixed offset, with and without the next character."""
    n_leaves = summarizer.n_leaves
    steps = {horizon: horizon // 8 for horizon in HORIZONS}
    marginal = {horizon: np.zeros((n_leaves, n_leaves)) for horizon in HORIZONS}
    conditional = {horizon: {} for horizon in HORIZONS}
    summary_counts = {horizon: {} for horizon in HORIZONS}
    farthest = max(steps.values())
    for start in range(0, len(ids) // WIDTH * WIDTH, WIDTH * CHUNK_BLOCKS):
        block = ids[start:start + WIDTH * CHUNK_BLOCKS]
        block = block[:len(block) // WIDTH * WIDTH].reshape(-1, WIDTH)
        summary = summarizer.summarize(embeddings[block])
        leaves, ends = summary.leaf, summary.ends
        keys = summary.keys(summarizer.n_leaves, summarizer.n_older)
        limit = len(ends) - farthest
        for time in range(max(limit, 0)):
            end = int(ends[time])
            if end + 1 >= WIDTH:
                continue
            source = leaves[:, time]
            action = block[:, end + 1]
            selected = keys[:, time][:, list(fields)]
            for horizon, step in steps.items():
                destination = leaves[:, time + step]
                np.add.at(marginal[horizon], (source, destination), 1)
                tables = conditional[horizon]
                key_tables = summary_counts[horizon]
                for row in range(len(block)):
                    token = (int(source[row]), int(action[row]))
                    table = tables.get(token)
                    if table is None:
                        table = tables[token] = np.zeros(n_leaves)
                    table[int(destination[row])] += 1
                    key = tuple(int(value) for value in selected[row])
                    summary_table = key_tables.get(key)
                    if summary_table is None:
                        summary_table = key_tables[key] = np.zeros(n_leaves)
                    summary_table[int(destination[row])] += 1
        print("FIXED", start, flush=True)
    return {"marginal": marginal, "conditional": conditional, "summary": summary_counts}


def fixed_prior(model, key, leaf, horizon, fields, strength):
    base = model["marginal"][horizon][leaf] + 0.5
    base /= base.sum()
    counts = model["summary"][horizon].get(tuple(int(value) for value in key[0, list(fields)]))
    if counts is None or counts.sum() == 0:
        return base
    mixed = counts + strength * base
    return mixed / mixed.sum()


def fixed_pair(model, leaf, action, horizon):
    marginal = model["marginal"][horizon][leaf]
    if marginal.sum() <= 0:
        return None, None, 0, 0
    raw_marginal = marginal / marginal.sum()
    counts = model["conditional"][horizon].get((int(leaf), int(action)))
    if counts is None or counts.sum() <= 0:
        return None, raw_marginal, 0, float(marginal.sum())
    return counts / counts.sum(), raw_marginal, float(counts.sum()), float(marginal.sum())


def audit(bundle, ids, embeddings, summarizer, exact, readout, fields, strength, fixed):
    blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    rows = []
    for index in np.linspace(8, len(blocks) - 2, ORIGINS, dtype=int):
        block = blocks[index]
        summary = summarizer.summarize(embeddings[block][None])
        origin = int(np.searchsorted(summary.ends, 127, side="right") - 1)
        if origin < 0:
            continue
        prefix = block[:int(summary.ends[origin]) + 1].tolist()
        ctrl, slow = start_episode(bundle, prefix)
        actions, _, _ = ctrl.decide_distribution(prefix[-8:], slow, k=8)
        actions = list(map(int, actions))
        truth = int(block[len(prefix)]) if len(prefix) < WIDTH else None
        key = np.asarray(summary.keys(summarizer.n_leaves, summarizer.n_older)[:, origin])
        if key.ndim == 1:
            key = key[None]
        leaf = int(summary.leaf[0, origin])
        record = {"leaf": leaf, "truth_in_pool": truth in actions, "supported_truth": False, "horizons": {}}
        for horizon in HORIZONS:
            target = first_exit(summary.leaf[0], origin, horizon)
            stage_index = origin + horizon // 8
            stage = int(summary.leaf[0, stage_index]) if stage_index < summary.leaf.shape[1] else None
            if target is None:
                record["horizons"][str(horizon)] = {"missing": True}
                continue
            destination, duration, event = target
            observed_exit = int(readout.outcome(
                np.asarray([destination]), np.asarray([duration]), np.asarray([event]), horizon)[0])
            prior = readout.probabilities(key, horizon, fields=fields, strength=strength)[0]
            estimate = exact.predict(leaf, (truth,), horizon) if truth is not None else None
            action = kernel_raw(estimate, readout)
            support = int(estimate.episodes) if estimate is not None else 0
            marginal_estimate = exact.predict(leaf, (), horizon)
            base = kernel_raw(marginal_estimate, readout)
            marginal_support = int(marginal_estimate.episodes)
            corrected, shrink = correct(prior, action, base, support, marginal_support, strength)
            mixture = readout.with_action(estimate, prior) if support else None
            distances, signatures = [], []
            for candidate in actions:
                candidate_estimate = exact.predict(leaf, (candidate,), horizon)
                candidate_action = kernel_raw(candidate_estimate, readout)
                candidate_support = int(candidate_estimate.episodes)
                candidate_corrected, _ = correct(
                    prior, candidate_action, base, candidate_support, marginal_support, strength)
                signatures.append(tuple(np.round(candidate_corrected, 5)))
                if candidate_support and candidate_action is not None and base is not None:
                    distances.append((
                        float(np.abs(candidate_corrected - prior).sum()),
                        float(np.abs(candidate_action - base).sum()),
                    ))
            stage_prior = stage_action = stage_marginal = None
            stage_support = 0
            stage_corrected = None
            if stage is not None and fixed is not None and truth is not None:
                stage_prior = fixed_prior(fixed, key, leaf, horizon, fields, strength)
                stage_action, stage_marginal, stage_support, stage_marginal_support = fixed_pair(fixed, leaf, truth, horizon)
                stage_corrected, _ = correct(
                    stage_prior, stage_action, stage_marginal, stage_support, stage_marginal_support, strength)
            record["supported_truth"] = record["supported_truth"] or bool(support)
            record["horizons"][str(horizon)] = {
                "missing": False,
                "summary_nll": nll(prior, observed_exit),
                "mixture_nll": nll(mixture, observed_exit) if mixture is not None else nll(prior, observed_exit),
                "correction_nll": nll(corrected, observed_exit),
                "leaf_marginal_nll": nll(smoothed(base, marginal_support), observed_exit) if base is not None else None,
                "leaf_action_nll": nll(smoothed(action, support), observed_exit) if action is not None else None,
                "supported": bool(support),
                "shrink": shrink,
                "leaf_l1": None if action is None or base is None else float(np.abs(action - base).sum()),
                "pool": len(actions),
                "pool_supported": len(distances),
                "pool_l1": float(np.mean([item[0] for item in distances])) if distances else 0.0,
                "pool_leaf_l1": float(np.mean([item[1] for item in distances])) if distances else 0.0,
                "distinct": len(set(signatures)),
                "stage_summary_nll": nll(stage_prior, stage),
                "stage_correction_nll": nll(stage_corrected, stage),
                "stage_leaf_marginal_nll": nll(smoothed(stage_marginal, stage_marginal_support), stage) if stage_marginal is not None else None,
                "stage_leaf_action_nll": nll(smoothed(stage_action, stage_support), stage) if stage_action is not None else None,
                "prior": np.asarray(prior, dtype=float),
                "action": None if action is None else np.asarray(action, dtype=float),
                "marginal": None if base is None else np.asarray(base, dtype=float),
                "support": support,
                "marginal_support": marginal_support,
                "target": observed_exit,
            }
        rows.append(record)
    return rows


def paired(rows, horizon, baseline, key):
    values = []
    for row in rows:
        item = row["horizons"][str(horizon)]
        if item.get("missing") or item.get(baseline) is None or item.get(key) is None:
            continue
        values.append(item[baseline] - item[key])
    if not values:
        return None
    values = np.asarray(values, dtype=float)
    samples = np.random.default_rng(horizon).choice(values, size=(1000, len(values)), replace=True).mean(axis=1)
    return {"n": int(len(values)), "mean": float(values.mean()),
            "low": float(np.quantile(samples, 0.025)), "high": float(np.quantile(samples, 0.975))}


def shuffled(rows, readout_strength):
    """Permute action evidence inside a leaf and a comparable support bin."""
    result = []
    for horizon in HORIZONS:
        present = [(row, row["horizons"][str(horizon)]) for row in rows
                   if row["horizons"][str(horizon)].get("supported") and row["horizons"][str(horizon)].get("action") is not None]
        groups = {}
        for index, (row, item) in enumerate(present):
            groups.setdefault((row["leaf"], int(np.log2(max(item["support"], 1)))), []).append(index)
        swappable = [index for indexes in groups.values() if len(indexes) > 1 for index in indexes]
        if len(swappable) < 4:
            continue
        real = float(np.mean([
            present[index][1]["summary_nll"] - present[index][1]["correction_nll"] for index in swappable
        ]))
        rng = np.random.default_rng(horizon)
        mixed = []
        for _ in range(20):
            donor = {}
            for indexes in groups.values():
                if len(indexes) < 2:
                    continue
                order = rng.permutation(indexes)
                for index, source in zip(indexes, order):
                    donor[index] = int(source)
            losses = []
            for index in swappable:
                _, item = present[index]
                source = present[donor[index]][1]
                updated, _ = correct(
                    item["prior"], source["action"], item["marginal"], source["support"],
                    item["marginal_support"], readout_strength)
                losses.append(item["summary_nll"] - nll(updated, item["target"]))
            mixed.append(float(np.mean(losses)))
        result.append({"horizon": horizon, "swapped": len(swappable),
                       "real_gain": real, "shuffled_gain": float(np.mean(mixed))})
    return result


def mean_or_none(values):
    values = [value for value in values if value is not None]
    if not values:
        return None
    return float(np.mean(values))


def summarize(rows, strength):
    result = {"decisions": len(rows), "truth_in_pool": int(sum(row["truth_in_pool"] for row in rows)),
              "supported_truth": int(sum(row["supported_truth"] for row in rows)),
              "horizons": {}, "shuffle": shuffled(rows, strength)}
    for horizon in HORIZONS:
        items = [row["horizons"][str(horizon)] for row in rows if not row["horizons"][str(horizon)].get("missing")]
        result["horizons"][str(horizon)] = {
            "summary_nll": mean_or_none(item["summary_nll"] for item in items),
            "mixture_nll": mean_or_none(item["mixture_nll"] for item in items),
            "correction_nll": mean_or_none(item["correction_nll"] for item in items),
            "leaf_marginal_nll": mean_or_none(item["leaf_marginal_nll"] for item in items),
            "leaf_action_nll": mean_or_none(item["leaf_action_nll"] for item in items),
            "mixture_gain": paired(rows, horizon, "summary_nll", "mixture_nll"),
            "correction_gain": paired(rows, horizon, "summary_nll", "correction_nll"),
            "stage_summary_nll": mean_or_none(item["stage_summary_nll"] for item in items),
            "stage_correction_nll": mean_or_none(item["stage_correction_nll"] for item in items),
            "stage_leaf_marginal_nll": mean_or_none(item["stage_leaf_marginal_nll"] for item in items),
            "stage_leaf_action_nll": mean_or_none(item["stage_leaf_action_nll"] for item in items),
            "stage_gain": paired(rows, horizon, "stage_summary_nll", "stage_correction_nll"),
            "candidates": {
                "pool": int(sum(item["pool"] for item in items)),
                "supported": int(sum(item["pool_supported"] for item in items)),
                "mean_l1_to_prior": mean_or_none(
                    item["pool_l1"] for item in items if item["pool_supported"]),
                "mean_leaf_l1": mean_or_none(
                    item["pool_leaf_l1"] for item in items if item["pool_supported"]),
                "decisions_with_distinct_distributions": int(sum(item["distinct"] > 1 for item in items)),
            },
        }
    return result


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
    print("FIT FIXED STAGE", flush=True)
    train = encode(bundle, read_slice(CORPUS, 0, TRAIN))
    fixed = fit_fixed_stage(train[:len(train) // WIDTH * WIDTH], embeddings, summarizer, fields)
    report = {"seen_offsets": list(SEEN), "confirmation_offset": CONFIRM,
              "shrinkage": "support / (support + calibrated strength)", "windows": {}}
    for offset in (*SEEN, CONFIRM):
        ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
        rows = audit(bundle, ids, embeddings, summarizer, exact, readouts["leaf"], fields, strength, fixed)
        report["windows"][str(offset)] = summarize(rows, strength)
        print("DEV", offset, json.dumps(report["windows"][str(offset)]), flush=True)
    path = OUT / "action_correction.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
