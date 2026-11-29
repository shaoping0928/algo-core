"""Test whether an observed action changes the exit forecast of a fixed summary.

The summary prior is computed once at the decision grid point. An action
changes that forecast only when the exit kernel has seen the ordered prefix.
Otherwise the candidate keeps the shared prior. A shuffle of actions against
later outcomes checks that any gain comes from their association. Development
text is not used to fit the summary. No continuation is sampled.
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
INDEPENDENT = 259_600_000


def first_exit(leaves, index, horizon):
    steps = horizon // 8
    future = leaves[index + 1:index + 1 + steps]
    if len(future) < steps:
        return None
    changed = np.flatnonzero(future != leaves[index])
    if len(changed):
        return int(future[changed[0]]), int((changed[0] + 1) * 8), EXIT
    return STAY, horizon, CENSORED


def fixed_stage(leaves, index, horizon):
    step = horizon // 8
    if index + step >= len(leaves):
        return None
    return int(leaves[index + step])


def nll(probability, target):
    if target < 0 or target >= len(probability):
        return None
    return float(-np.log(max(probability[target], 1e-8)))


def audit(bundle, ids, embeddings, summarizer, parent, exact, readout, fields, strength):
    blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    rows = []
    for index in np.linspace(8, len(blocks) - 2, ORIGINS, dtype=int):
        block = blocks[index]
        observed = embeddings[block][None]
        summary = summarizer.summarize(observed)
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
        record = {"truth_in_pool": truth in actions, "supported_truth": False, "horizons": {}}
        for horizon in HORIZONS:
            target = first_exit(summary.leaf[0], origin, horizon)
            stage = fixed_stage(summary.leaf[0], origin, horizon)
            if target is None:
                record["horizons"][str(horizon)] = {"missing": True}
                continue
            destination, duration, event = target
            observed_exit = int(readout.outcome(
                np.asarray([destination]), np.asarray([duration]), np.asarray([event]), horizon)[0])
            prior = readout.probabilities(key, horizon, fields=fields, strength=strength)[0]
            leaf_prior = readout.probabilities(key, horizon, fields=(), strength=strength)[0]
            estimate = exact.predict(leaf, (truth,), horizon) if truth is not None else None
            supported = bool(estimate is not None and estimate.episodes)
            combined = readout.with_action(estimate, prior) if supported else None
            leaf_action = readout.with_action(estimate, leaf_prior) if supported else None
            distinct = 0
            separated = 0
            if truth in actions:
                signatures = []
                for action in actions:
                    action_estimate = exact.predict(leaf, (action,), horizon)
                    distribution = readout.with_action(action_estimate, prior) if action_estimate.episodes else prior
                    signatures.append(tuple(np.round(distribution, 5)))
                    separated += int(distribution is not prior and not np.allclose(distribution, prior))
                distinct = len(set(signatures))
            record["supported_truth"] = record["supported_truth"] or supported
            record["horizons"][str(horizon)] = {
                "missing": False,
                "summary_nll": nll(prior, observed_exit),
                "leaf_action_nll": nll(leaf_action, observed_exit) if leaf_action is not None else nll(leaf_prior, observed_exit),
                "summary_action_nll": nll(combined, observed_exit) if combined is not None else nll(prior, observed_exit),
                "action_supported": supported,
                "distinct_predictions": distinct,
                "candidates_moved": separated,
                "fixed_stage": stage,
                "combined": None if combined is None else np.asarray(combined, dtype=float),
                "target": observed_exit,
            }
        rows.append(record)
    return rows


def shuffled_nll(rows):
    """Break the action-to-outcome pairing inside this window and rescore."""
    usable = [row for row in rows if row["supported_truth"]]
    if len(usable) < 4:
        return None
    losses = []
    for horizon in HORIZONS:
        present = [row["horizons"][str(horizon)] for row in usable if not row["horizons"][str(horizon)]["missing"]]
        real = [item["summary_action_nll"] for item in present]
        base = [item["summary_nll"] for item in present]
        if len(real) < 4:
            continue
        stored = [item.get("combined") for item in present]
        targets = [item.get("target") for item in present]
        if any(item is None for item in stored):
            continue
        rng = np.random.default_rng(horizon)
        mixed = []
        for _ in range(20):
            order = rng.permutation(len(stored))
            mixed.append(float(np.mean([
                -np.log(max(stored[int(source)][targets[index]], 1e-8))
                for index, source in enumerate(order)
            ])))
        losses.append({
            "horizon": horizon,
            "real_gain": float(np.mean(base) - np.mean(real)),
            "shuffled_gain": float(np.mean(base) - np.mean(mixed)),
        })
    return losses


def mean_field(rows, horizon, key):
    values = [row["horizons"][str(horizon)][key] for row in rows
              if not row["horizons"][str(horizon)].get("missing") and row["horizons"][str(horizon)][key] is not None]
    if not values:
        return None
    values = np.asarray(values, dtype=float)
    blocks = np.array_split(values, 4)
    block_means = [float(block.mean()) for block in blocks if len(block)]
    return {"n": int(len(values)), "mean": float(values.mean()),
            "block_low": float(min(block_means)), "block_high": float(max(block_means))}


def summarize(rows):
    result = {"decisions": len(rows), "truth_in_pool": sum(row["truth_in_pool"] for row in rows),
              "supported_truth": sum(row["supported_truth"] for row in rows), "horizons": {},
              "shuffle": shuffled_nll(rows)}
    for horizon in HORIZONS:
        summary = mean_field(rows, horizon, "summary_nll")
        action = mean_field(rows, horizon, "summary_action_nll")
        leaf_action = mean_field(rows, horizon, "leaf_action_nll")
        result["horizons"][str(horizon)] = {
            "summary": summary,
            "summary_plus_action": action,
            "leaf_plus_action": leaf_action,
            "gain": None if summary is None or action is None else summary["mean"] - action["mean"],
            "identical_or_unsupported": sum(
                row["horizons"][str(horizon)].get("distinct_predictions", 0) <= 1
                for row in rows if not row["horizons"][str(horizon)].get("missing")),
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
    with gzip.open(BASE / "multiscale_stage_16m/stage_model.pkl.gz", "rb") as stream:
        parent = pickle.load(stream)["parent"]
    embeddings = bundle.stage_model.feature_map.embeddings_
    fields, strength = settings["leaf"]
    report = {"independent_offset": INDEPENDENT, "windows": {}}
    for offset in (*DEVELOPMENT, INDEPENDENT):
        ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
        rows = audit(bundle, ids, embeddings, summarizer, parent, exact, readouts["leaf"], fields, strength)
        report["windows"][str(offset)] = summarize(rows)
        print("DEV", offset, json.dumps(report["windows"][str(offset)]), flush=True)
    path = OUT / "action_increment.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
