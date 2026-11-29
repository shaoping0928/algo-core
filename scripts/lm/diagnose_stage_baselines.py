"""Compare stage baselines with an SSM residual on the same origins.

Frequency and the leaf transition are counted on the probe fit window.
The saved multiscale summary supplies its own training frequency, its leaf
table and its summary prior. A linear residual is then added to that prior.
Intervals resample corpus blocks, because windows inside one block overlap.
"""

import gzip
import json
import pickle

from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, WIDTH, StructuralSubstrateBundle, encode, np, read_slice,
)

OUT = BASE / "multiscale_stage_16m/sibling_value"
SUMMARY = BASE / "multiscale_stage_16m/stage_summary_shadow/summary_model.pkl.gz"
MODEL_160 = BASE / "v4096_scale_160m/ssm_covered_160m.pkl.gz"
FIT_OFFSET = 256_200_000
EVAL_OFFSET = 258_500_000
COUNT = 262_144
HORIZONS = (8, 16, 32)
FIT_BLOCKS = 64
EVAL_BLOCKS = 32


def commit_symbol(model, token, recent, chunk_memory):
    """Commit one symbol with the same chunk id as a controller observe."""
    recent.append(int(token))
    chunk_id = 0 if chunk_memory is None else int(chunk_memory.committed_chunk_id(recent))
    model.observe(int(token), chunk_id=chunk_id, source="external")
    return chunk_id


def feed_block(model, tokens, ends, chunk_memory=None):
    model.state = model._make_zero_state()
    cursor = 0
    recent = []
    state, acted = [], []
    for end in ends:
        while cursor <= int(end):
            commit_symbol(model, tokens[cursor], recent, chunk_memory)
            cursor += 1
        state.append(np.asarray(
            model._effective_readout_vec(model.state, self_mode=False), dtype=np.float32).ravel().copy())
        if int(end) + 1 < len(tokens):
            commit_symbol(model, tokens[int(end) + 1], recent, chunk_memory)
            cursor = int(end) + 2
            acted.append(np.asarray(
                model._effective_readout_vec(model.state, self_mode=False), dtype=np.float32).ravel().copy())
        else:
            acted.append(state[-1])
    return state, acted


def gather(model, ids, embeddings, summarizer, block_ids, chunk_memory=None):
    blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    stay = summarizer.n_leaves
    steps = {horizon: horizon // summarizer.stride for horizon in HORIZONS}
    last = max(steps.values())
    state, acted, block, leaf, action, key = [], [], [], [], [], []
    fixed = {horizon: [] for horizon in HORIZONS}
    exit = {horizon: [] for horizon in HORIZONS}
    for index in block_ids:
        row = blocks[int(index)]
        summary = summarizer.summarize(embeddings[row][None])
        leaves, ends = summary.leaf[0], summary.ends
        keys = summary.keys(summarizer.n_leaves, summarizer.n_older)[0]
        seen, done = feed_block(model, row, ends, chunk_memory)
        for point in range(0, len(ends) - last):
            if int(ends[point]) + 1 >= WIDTH:
                continue
            state.append(seen[point])
            acted.append(done[point])
            block.append(int(index))
            leaf.append(int(leaves[point]))
            action.append(int(row[int(ends[point]) + 1]))
            key.append(np.asarray(keys[point], dtype=np.int64))
            for horizon, step in steps.items():
                fixed[horizon].append(int(leaves[point + step]))
                future = leaves[point + 1:point + 1 + step]
                changed = np.flatnonzero(future != leaves[point])
                exit[horizon].append(int(future[changed[0]]) if len(changed) else stay)
    return {
        "state": np.stack(state), "acted": np.stack(acted),
        "block": np.asarray(block), "leaf": np.asarray(leaf), "action": np.asarray(action),
        "key": np.stack(key),
        "fixed": {horizon: np.asarray(value) for horizon, value in fixed.items()},
        "exit": {horizon: np.asarray(value) for horizon, value in exit.items()},
    }


def fit_probe(features, prior, target, n_classes, seed):
    rng = np.random.default_rng(seed)
    if features is None:
        mean = scale = None
        data = np.zeros((len(target), 0), dtype=np.float32)
    else:
        mean = features.mean(axis=0)
        scale = features.std(axis=0) + 1e-4
        data = (features - mean) / scale
    weight = rng.normal(0.0, 0.01, size=(data.shape[1], n_classes)).astype(np.float32)
    bias = np.zeros(n_classes, dtype=np.float32)
    order = np.arange(len(data))
    base = None if prior is None else np.log(np.maximum(prior, 1e-12))
    for _ in range(6):
        rng.shuffle(order)
        for start in range(0, len(data), 64):
            batch = order[start:start + 64]
            logits = data[batch] @ weight + bias
            if base is not None:
                logits = logits + base[batch]
            logits -= logits.max(axis=1, keepdims=True)
            probability = np.exp(logits)
            probability /= probability.sum(axis=1, keepdims=True)
            probability[np.arange(len(batch)), target[batch]] -= 1.0
            if data.shape[1]:
                weight -= 0.3 * (data[batch].T @ probability / len(batch) + 1e-4 * weight)
            bias -= 0.3 * probability.mean(axis=0)
    return {"mean": mean, "scale": scale, "weight": weight, "bias": bias, "prior": prior is not None}


def nll(probe, features, prior, target):
    if features is None:
        residual = probe["bias"]
    else:
        residual = (features - probe["mean"]) / probe["scale"] @ probe["weight"] + probe["bias"]
    logits = residual if prior is None else np.log(np.maximum(prior, 1e-12)) + residual
    peak = logits.max(axis=1, keepdims=True)
    return peak.ravel() + np.log(np.exp(logits - peak).sum(axis=1)) - logits[np.arange(len(target)), target]


def count_tables(leaf, action, target, n_leaves, n_classes):
    freq = np.bincount(target, minlength=n_classes).astype(float) + 0.5
    freq /= freq.sum()
    table = np.full((n_leaves, n_classes), 0.5)
    np.add.at(table, (leaf, target), 1.0)
    table /= table.sum(axis=1, keepdims=True)
    pairs = {}
    for source, token, label in zip(leaf, action, target):
        key = (int(source), int(token))
        row = pairs.get(key)
        if row is None:
            row = pairs[key] = np.zeros(n_classes, dtype=float)
        row[int(label)] += 1.0
    return freq, table, pairs


def pair_probability(table, pairs, leaf, action, strength):
    out = np.empty((len(leaf), table.shape[1]))
    backed = 0
    for i, (source, token) in enumerate(zip(leaf, action)):
        counts = pairs.get((int(source), int(token)))
        base = table[int(source)]
        if counts is None or counts.sum() <= 0:
            out[i] = base
            backed += 1
            continue
        support = float(counts.sum())
        dist = (counts + 0.5)
        dist /= dist.sum()
        shrink = support / (support + strength)
        out[i] = shrink * dist + (1.0 - shrink) * base
    return out, backed / max(len(leaf), 1)


def picked(probability, target):
    return -np.log(np.maximum(probability[np.arange(len(target)), target], 1e-12))


def block_interval(values, blocks):
    values = np.asarray(values, dtype=float)
    blocks = np.asarray(blocks)
    means = np.array([values[blocks == item].mean() for item in np.unique(blocks)])
    samples = np.random.default_rng(0).choice(means, size=(1000, len(means)), replace=True).mean(axis=1)
    return {"n_blocks": int(len(means)), "n": int(len(values)), "mean": float(means.mean()),
            "low": float(np.quantile(samples, 0.025)), "high": float(np.quantile(samples, 0.975))}


def renorm(native, n_leaves, stay):
    chosen = np.concatenate((native[..., :n_leaves], native[..., stay:stay + 1]), axis=-1)
    total = chosen.sum(axis=-1, keepdims=True)
    return chosen / np.maximum(total, 1e-12), 1.0 - total.reshape(native.shape[:-1])


def saved_rows(readout, keys, horizon, fields, strength):
    leaf = readout.probabilities(keys, horizon, fields=())
    summary = readout.probabilities(keys, horizon, fields=fields, strength=strength)
    counts = readout.counts[horizon][0].sum(axis=0).astype(float)
    return leaf, summary, counts / counts.sum()


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    with gzip.open(MODEL_160, "rb") as stream:
        large = pickle.load(stream)
    with gzip.open(SUMMARY, "rb") as stream:
        summarizer, readouts, settings = pickle.load(stream)
    readout = readouts["leaf"]
    fields, strength = settings["leaf"]
    embeddings = bundle.stage_model.feature_map.embeddings_
    n_leaves = summarizer.n_leaves
    if readout.n_destinations != n_leaves:
        raise RuntimeError("summary destinations and stage leaves differ")
    models = {"64M": bundle.stateful_policy, "160M": large}
    fit_ids = encode(bundle, read_slice(CORPUS, FIT_OFFSET, COUNT))
    eval_ids = encode(bundle, read_slice(CORPUS, EVAL_OFFSET, COUNT))
    n_fit = len(fit_ids) // WIDTH
    n_eval = len(eval_ids) // WIDTH
    fit_blocks = np.linspace(1, n_fit - 2, FIT_BLOCKS, dtype=int)
    eval_blocks = np.linspace(1, n_eval - 2, EVAL_BLOCKS, dtype=int)
    stored = {}
    for name, model in models.items():
        print("COLLECT", name, flush=True)
        stored[name] = {
            "fit": gather(model, fit_ids, embeddings, summarizer, fit_blocks, bundle.chunk_memory),
            "eval": gather(model, eval_ids, embeddings, summarizer, eval_blocks, bundle.chunk_memory),
        }
    reference = stored["64M"]
    for name in models:
        for split in ("fit", "eval"):
            for task in ("fixed", "exit"):
                for horizon in HORIZONS:
                    if not np.array_equal(stored[name][split][task][horizon], reference[split][task][horizon]):
                        raise RuntimeError("stage labels differ across checkpoints")
    report = {
        "fit_offset": FIT_OFFSET, "eval_offset": EVAL_OFFSET, "n_leaves": n_leaves,
        "chance_nll": {"fixed": float(np.log(n_leaves)), "exit": float(np.log(n_leaves + 1))},
        "summary_horizons": list(readout.horizons),
        "samples": {"fit": int(len(reference["fit"]["block"])), "eval": int(len(reference["eval"]["block"])),
                    "eval_blocks": int(len(np.unique(reference["eval"]["block"]))),
                    "state_dim": int(reference["fit"]["state"].shape[1])},
        "intervals": "unweighted mean of block means; 1000 resamples; seed 0",
        "horizons": {},
    }
    for horizon in HORIZONS:
        entry = {}
        for task, n_classes in (("fixed", n_leaves), ("exit", n_leaves + 1)):
            fit_target = reference["fit"][task][horizon]
            eval_target = reference["eval"][task][horizon]
            freq, leaf_table, pairs = count_tables(
                reference["fit"]["leaf"], reference["fit"]["action"], fit_target, n_leaves, n_classes)
            eval_blocks = reference["eval"]["block"]
            leaf_prob = leaf_table[reference["eval"]["leaf"]]
            action_prob, backoff = pair_probability(
                leaf_table, pairs, reference["eval"]["leaf"], reference["eval"]["action"], strength)
            freq_loss = picked(np.broadcast_to(freq, (len(eval_target), n_classes)), eval_target)
            leaf_loss = picked(leaf_prob, eval_target)
            same = {
                "frequency": block_interval(freq_loss, eval_blocks),
                "leaf": block_interval(leaf_loss, eval_blocks),
                "leaf_action": block_interval(picked(action_prob, eval_target), eval_blocks),
                "leaf_gain_over_frequency": block_interval(freq_loss - leaf_loss, eval_blocks),
                "leaf_action_backoff": float(backoff),
            }
            linear = {}
            gains = {}
            seed = {"fixed": (10, 20), "exit": (30, 40)}[task]
            for name in models:
                fit, held = stored[name]["fit"], stored[name]["eval"]
                probes = {
                    "state": fit_probe(fit["state"], None, fit_target, n_classes, seed[0] + horizon),
                    "action": fit_probe(fit["acted"], None, fit_target, n_classes, seed[1] + horizon),
                }
                losses = {kind: nll(probes[kind], held[kind if kind == "state" else "acted"], None, eval_target)
                          for kind in ("state", "action")}
                linear[name] = {kind: block_interval(losses[kind], held["block"]) for kind in losses}
                gains[name] = losses["state"] - losses["action"]
            same["linear"] = linear
            same["action_gain"] = {name: block_interval(gains[name], eval_blocks) for name in models}
            same["gain_160_minus_64"] = block_interval(gains["160M"] - gains["64M"], eval_blocks)
            entry[task] = {"same_fit": same}
        if horizon in readout.horizons:
            fit_key, eval_key = reference["fit"]["key"], reference["eval"]["key"]
            fit_leaf, fit_summary, train_freq = saved_rows(readout, fit_key, horizon, fields, strength)
            eval_leaf, eval_summary, _ = saved_rows(readout, eval_key, horizon, fields, strength)
            target = reference["eval"]["exit"][horizon]
            fit_target = reference["fit"]["exit"][horizon]
            index = np.where(target < n_leaves, target, readout.stay)
            fit_index = np.where(fit_target < n_leaves, fit_target, readout.stay)
            width = readout.unknown + 1
            freq_native = np.broadcast_to(train_freq, (len(target), width))
            freq_loss = picked(freq_native, index)
            leaf_loss = picked(eval_leaf, index)
            summary_loss_native = picked(eval_summary, index)
            saved = {
                "frequency": block_interval(freq_loss, eval_blocks),
                "leaf": block_interval(leaf_loss, eval_blocks),
                "summary": block_interval(summary_loss_native, eval_blocks),
                "leaf_gain_over_frequency": block_interval(freq_loss - leaf_loss, eval_blocks),
                "summary_gain_over_leaf": block_interval(leaf_loss - summary_loss_native, eval_blocks),
            }
            fit_renorm, _ = renorm(fit_summary, n_leaves, readout.stay)
            eval_renorm, discarded = renorm(eval_summary, n_leaves, readout.stay)
            freq_renorm, _ = renorm(train_freq, n_leaves, readout.stay)
            leaf_renorm, _ = renorm(eval_leaf, n_leaves, readout.stay)
            saved["renorm"] = {
                "frequency": block_interval(picked(np.broadcast_to(freq_renorm, (len(target), n_leaves + 1)), target), eval_blocks),
                "leaf": block_interval(picked(leaf_renorm, target), eval_blocks),
                "summary": block_interval(picked(eval_renorm, target), eval_blocks),
                "discarded_mass": block_interval(discarded, eval_blocks),
            }
            added = {}
            state_gain = {}
            summary_loss = picked(eval_summary, index)
            for name in models:
                fit, held = stored[name]["fit"], stored[name]["eval"]
                modes = {
                    "bias": fit_probe(None, fit_summary, fit_index, width, 50 + horizon),
                    "state": fit_probe(fit["state"], fit_summary, fit_index, width, 60 + horizon),
                    "action": fit_probe(fit["acted"], fit_summary, fit_index, width, 70 + horizon),
                }
                losses = {
                    "bias": nll(modes["bias"], None, eval_summary, index),
                    "state": nll(modes["state"], held["state"], eval_summary, index),
                    "action": nll(modes["action"], held["acted"], eval_summary, index),
                }
                state_gain[name] = summary_loss - losses["state"]
                fit_state = nll(modes["state"], fit["state"], fit_summary, fit_index)
                added[name] = {
                    "nll": {kind: block_interval(loss, held["block"]) for kind, loss in losses.items()},
                    "fit_nll": {"summary": float(picked(fit_summary, fit_index).mean()),
                                "state": float(fit_state.mean())},
                    "gain_over_summary": {kind: block_interval(summary_loss - losses[kind], held["block"])
                                          for kind in ("state", "action")},
                    "state_over_bias": block_interval(losses["bias"] - losses["state"], held["block"]),
                }
            entry["exit"]["saved"] = saved
            entry["exit"]["summary_plus"] = added
            entry["exit"]["state_gain_160_minus_64"] = block_interval(
                state_gain["160M"] - state_gain["64M"], eval_blocks)
        report["horizons"][str(horizon)] = entry
        print("H", horizon, json.dumps(entry), flush=True)
    path = OUT / "stage_baselines.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
