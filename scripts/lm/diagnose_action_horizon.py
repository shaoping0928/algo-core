"""Compare action-conditional future prediction for the frozen 64M and 160M SSMs.

Both readouts see the same prefixes and use the same linear capacity. One
reads the state before the true symbol. The other reads the state after that
symbol. Both score the symbols 8, 16 and 32 steps after it.
"""

import gzip
import json
import pickle

from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, StructuralSubstrateBundle, encode, np, read_slice,
)

OUT = BASE / "multiscale_stage_16m/sibling_value"
MODEL_160 = BASE / "v4096_scale_160m/ssm_covered_160m.pkl.gz"
FIT_OFFSET = 256_200_000
EVAL_OFFSET = 258_500_000
COUNT = 262_144
PREFIX = 64
HORIZONS = (8, 16, 32)
FIT_N = 512
EVAL_N = 128


def feed(model, tokens):
    model.state = model._make_zero_state()
    for token in tokens:
        model.observe(int(token), source="external")
    return np.asarray(model._effective_readout_vec(model.state, self_mode=False), dtype=np.float32).ravel().copy()


def positions(length, count):
    last = length - PREFIX - 1 - max(HORIZONS)
    return np.linspace(0, last, count, dtype=int)


def collect(model, ids, starts):
    state, acted, targets = [], [], {horizon: [] for horizon in HORIZONS}
    for start in starts:
        state.append(feed(model, ids[start:start + PREFIX]))
        action = int(ids[start + PREFIX])
        acted.append(feed(model, ids[start:start + PREFIX + 1]))
        for horizon in HORIZONS:
            targets[horizon].append(int(ids[start + PREFIX + horizon]))
    return np.stack(state), np.stack(acted), {horizon: np.asarray(values) for horizon, values in targets.items()}


def fit_probe(features, target, n_classes, seed):
    rng = np.random.default_rng(seed)
    mean = features.mean(axis=0)
    scale = features.std(axis=0) + 1e-4
    data = (features - mean) / scale
    weight = rng.normal(0.0, 0.01, size=(data.shape[1], n_classes)).astype(np.float32)
    bias = np.zeros(n_classes, dtype=np.float32)
    order = np.arange(len(data))
    for _ in range(4):
        rng.shuffle(order)
        for start in range(0, len(data), 64):
            batch = order[start:start + 64]
            logits = data[batch] @ weight + bias
            logits -= logits.max(axis=1, keepdims=True)
            probability = np.exp(logits)
            probability /= probability.sum(axis=1, keepdims=True)
            probability[np.arange(len(batch)), target[batch]] -= 1.0
            weight -= 0.2 * (data[batch].T @ probability / len(batch) + 1e-4 * weight)
            bias -= 0.2 * probability.mean(axis=0)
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


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    with gzip.open(MODEL_160, "rb") as stream:
        large = pickle.load(stream)
    models = {"64M": bundle.stateful_policy, "160M": large}
    n_classes = int(models["64M"].b_out_.shape[0])
    fit_ids = encode(bundle, read_slice(CORPUS, FIT_OFFSET, COUNT))
    eval_ids = encode(bundle, read_slice(CORPUS, EVAL_OFFSET, COUNT))
    fit_starts = positions(len(fit_ids), FIT_N)
    eval_starts = positions(len(eval_ids), EVAL_N)
    report = {"fit_offset": FIT_OFFSET, "eval_offset": EVAL_OFFSET, "horizons": {}}
    stored = {}
    for name, model in models.items():
        print("FIT", name, flush=True)
        state, acted, targets = collect(model, fit_ids, fit_starts)
        print("EVAL", name, flush=True)
        eval_state, eval_acted, eval_targets = collect(model, eval_ids, eval_starts)
        stored[name] = {"state": eval_state, "acted": eval_acted, "targets": eval_targets,
                        "probes": {}}
        for horizon in HORIZONS:
            stored[name]["probes"][horizon] = {
                "state": fit_probe(state, targets[horizon], n_classes, horizon),
                "action": fit_probe(acted, targets[horizon], n_classes, horizon),
            }
    for horizon in HORIZONS:
        gains = {}
        losses = {}
        for name in models:
            probes = stored[name]["probes"][horizon]
            target = stored[name]["targets"][horizon]
            state_loss = nll(probes["state"], stored[name]["state"], target)
            action_loss = nll(probes["action"], stored[name]["acted"], target)
            losses[name] = {"state": interval(state_loss), "action": interval(action_loss)}
            gains[name] = state_loss - action_loss
        report["horizons"][str(horizon)] = {
            "nll": losses,
            "action_gain": {name: interval(gains[name]) for name in models},
            "gain_160_minus_64": interval(gains["160M"] - gains["64M"]),
        }
        print("H", horizon, json.dumps(report["horizons"][str(horizon)]), flush=True)
    path = OUT / "action_horizon.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
