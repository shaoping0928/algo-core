"""Test whether frozen SSM states predict the same future stages.

Stage labels come from one summarizer for both checkpoints. A linear readout of
fixed capacity is fit on one window and scored on another. It either sees the
state before the true symbol or the state after that symbol, then predicts the
fixed stage and the first exit 8, 16 and 32 steps later.
"""

import gzip
import json
import pickle

from diagnose_stage_baselines import commit_symbol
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


def fit_probe(features, target, n_classes, seed):
    rng = np.random.default_rng(seed)
    mean = features.mean(axis=0)
    scale = features.std(axis=0) + 1e-4
    data = (features - mean) / scale
    weight = rng.normal(0.0, 0.01, size=(data.shape[1], n_classes)).astype(np.float32)
    bias = np.zeros(n_classes, dtype=np.float32)
    order = np.arange(len(data))
    for _ in range(6):
        rng.shuffle(order)
        for start in range(0, len(data), 64):
            batch = order[start:start + 64]
            logits = data[batch] @ weight + bias
            logits -= logits.max(axis=1, keepdims=True)
            probability = np.exp(logits)
            probability /= probability.sum(axis=1, keepdims=True)
            probability[np.arange(len(batch)), target[batch]] -= 1.0
            weight -= 0.3 * (data[batch].T @ probability / len(batch) + 1e-4 * weight)
            bias -= 0.3 * probability.mean(axis=0)
    return {"mean": mean, "scale": scale, "weight": weight, "bias": bias}


def nll(probe, features, target):
    logits = (features - probe["mean"]) / probe["scale"] @ probe["weight"] + probe["bias"]
    peak = logits.max(axis=1, keepdims=True)
    return peak.ravel() + np.log(np.exp(logits - peak).sum(axis=1)) - logits[np.arange(len(target)), target]


def interval(values):
    values = np.asarray(values, dtype=float)
    samples = np.random.default_rng(0).choice(values, size=(1000, len(values)), replace=True).mean(axis=1)
    return {"n": int(len(values)), "mean": float(values.mean()),
            "low": float(np.quantile(samples, 0.025)), "high": float(np.quantile(samples, 0.975))}


def gather(model, ids, embeddings, summarizer, block_ids, chunk_memory=None):
    blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    chosen = np.linspace(1, len(blocks) - 2, len(block_ids), dtype=int) if False else block_ids
    state, acted = [], []
    fixed = {horizon: [] for horizon in HORIZONS}
    exit = {horizon: [] for horizon in HORIZONS}
    stay = summarizer.n_leaves
    steps = {horizon: horizon // summarizer.stride for horizon in HORIZONS}
    for index in chosen:
        block = blocks[int(index)]
        summary = summarizer.summarize(embeddings[block][None])
        leaves, ends = summary.leaf[0], summary.ends
        block_state, block_acted = feed_block(model, block, ends, chunk_memory)
        last = max(steps.values())
        for point in range(0, len(ends) - last):
            if int(ends[point]) + 1 >= WIDTH:
                continue
            state.append(block_state[point])
            acted.append(block_acted[point])
            for horizon, step in steps.items():
                fixed[horizon].append(int(leaves[point + step]))
                future = leaves[point + 1:point + 1 + step]
                changed = np.flatnonzero(future != leaves[point])
                exit[horizon].append(int(future[changed[0]]) if len(changed) else stay)
    return (np.stack(state), np.stack(acted),
            {key: np.asarray(value) for key, value in fixed.items()},
            {key: np.asarray(value) for key, value in exit.items()})


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    with gzip.open(MODEL_160, "rb") as stream:
        large = pickle.load(stream)
    with gzip.open(SUMMARY, "rb") as stream:
        summarizer, _, _ = pickle.load(stream)
    embeddings = bundle.stage_model.feature_map.embeddings_
    models = {"64M": bundle.stateful_policy, "160M": large}
    fit_ids = encode(bundle, read_slice(CORPUS, FIT_OFFSET, COUNT))
    eval_ids = encode(bundle, read_slice(CORPUS, EVAL_OFFSET, COUNT))
    n_blocks = len(fit_ids) // WIDTH
    fit_blocks = np.linspace(1, n_blocks - 2, FIT_BLOCKS, dtype=int)
    eval_blocks = np.linspace(1, len(eval_ids) // WIDTH - 2, EVAL_BLOCKS, dtype=int)
    stay = summarizer.n_leaves
    stored = {}
    for name, model in models.items():
        print("COLLECT", name, flush=True)
        fit = gather(model, fit_ids, embeddings, summarizer, fit_blocks, bundle.chunk_memory)
        held = gather(model, eval_ids, embeddings, summarizer, eval_blocks, bundle.chunk_memory)
        stored[name] = {"fit": fit, "eval": held, "probes": {}}
        for horizon in HORIZONS:
            print("PROBE", name, horizon, fit[0].shape[0], flush=True)
            stored[name]["probes"][horizon] = {
                "fixed": {
                    "state": fit_probe(fit[0], fit[2][horizon], stay, 10 + horizon),
                    "action": fit_probe(fit[1], fit[2][horizon], stay, 20 + horizon),
                },
                "exit": {
                    "state": fit_probe(fit[0], fit[3][horizon], stay + 1, 30 + horizon),
                    "action": fit_probe(fit[1], fit[3][horizon], stay + 1, 40 + horizon),
                },
            }
    report = {"fit_offset": FIT_OFFSET, "eval_offset": EVAL_OFFSET, "n_leaves": stay,
              "chance_nll": {"fixed": float(np.log(stay)), "exit": float(np.log(stay + 1))},
              "samples": {}, "horizons": {}}
    report["samples"] = {"fit": int(stored["64M"]["fit"][0].shape[0]),
                         "eval": int(stored["64M"]["eval"][0].shape[0])}
    for horizon in HORIZONS:
        entry = {}
        for task, source in (("fixed", 2), ("exit", 3)):
            gains = {}
            losses = {}
            for name in models:
                probes = stored[name]["probes"][horizon][task]
                target = stored[name]["eval"][source][horizon]
                state_loss = nll(probes["state"], stored[name]["eval"][0], target)
                action_loss = nll(probes["action"], stored[name]["eval"][1], target)
                losses[name] = {"state": interval(state_loss), "action": interval(action_loss)}
                gains[name] = state_loss - action_loss
            entry[task] = {
                "nll": losses,
                "action_gain": {name: interval(gains[name]) for name in models},
                "gain_160_minus_64": interval(gains["160M"] - gains["64M"]),
            }
        report["horizons"][str(horizon)] = entry
        print("H", horizon, json.dumps(entry), flush=True)
    path = OUT / "stage_horizon.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
