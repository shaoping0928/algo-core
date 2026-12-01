"""Compare which causal leaf summaries improve a frozen next-observation readout."""

import argparse
import gzip
import json
import pickle
from time import perf_counter

from eval_future_observation_training import (
    CHECKPOINT, ROOT, StructuralSubstrateBundle, encode, frozen_features, np, readout_states,
)
from eval_online_history_feedback import BASE, describe, paired
from online_compression_tree import OnlineCompressionTree


SOURCE = BASE / "online_history_16m/base.pkl.gz"
OUT = BASE / "tree_summary_information"
SPAN, WIDTH, DIM = 32, 512, 24
BOUNDARIES = np.arange(256, WIDTH, SPAN)
OLDER = (BOUNDARIES - 64) // SPAN
SPLITS = {"fit": (249_800_000, 1536), "dev_a": (252_800_000, 384), "dev_b": (255_200_000, 384)}
ARMS = ("observation_mean", "prediction_mean", "prediction_exit")
PENALTY = 0.01


def chunk_rows(memory, ids):
    # A zero delimiter prevents matches crossing independent streams.
    padded = np.pad(ids, ((0, 0), (1, 0))).ravel()
    return np.ascontiguousarray(memory.match_stream_chunks(padded).reshape(len(ids), -1)[:, 1:])


def recurrent_rows(model, ids, chunks, ends):
    capacity = max(32, 16384 // ids.shape[1])
    result = []
    for first in range(0, len(ids), capacity):
        region = slice(first, first + capacity)
        result.append(readout_states(model, ids[region], chunks[region])[:, ends].copy())
    return np.concatenate(result)


def predictive_leaves(model, ids, chunks, basis):
    means, exits = [], []
    for first in range(0, len(ids), 256):
        region = slice(first, first + 256)
        states = readout_states(model, ids[region], chunks[region])
        means.append(states.mean(axis=1) @ basis)
        exits.append(states[:, -1].copy())
    exit_states = np.concatenate(exits)
    return np.concatenate(means), exit_states @ basis, exit_states


def older_tree_features(leaves):
    rows = np.empty((len(leaves), len(OLDER), DIM * 3), dtype=np.float32)
    for i, segments in enumerate(leaves):
        tree = OnlineCompressionTree(DIM, span=1, detail_levels=1)
        for n, feature in enumerate(segments[:OLDER[-1]], 1):
            tree.observe(feature)
            if n >= OLDER[0]:
                rows[i, n - OLDER[0]] = tree.summary()
    return rows


def prepare(model, ids, chunks, memory, basis, observations):
    n = len(ids)
    stops = BOUNDARIES - 1
    full = recurrent_rows(model, ids, chunks, stops).reshape(-1, model.hidden_dim)
    leaves = ids.reshape(-1, SPAN)
    leaf_chunks = chunk_rows(memory, leaves)
    # Each leaf gets its own recent-only recurrence and summary.
    means, ends, recent = predictive_leaves(model, leaves, leaf_chunks, basis)
    short_states = recent.reshape(n, -1, model.hidden_dim)
    short = short_states[:, stops // SPAN].reshape(-1, model.hidden_dim)
    features = {
        "observation_mean": observations[leaves].mean(axis=1),
        "prediction_mean": means,
        "prediction_exit": ends,
    }
    target = ids[:, BOUNDARIES].ravel()
    valid = target > 0
    result = {
        "targets": target[valid],
        "groups": np.repeat(np.arange(n), len(stops))[valid],
        "short": short[valid],
        "full": full[valid],
        "features": {},
        "shuffled": {},
    }
    for arm, leaf in features.items():
        summary = older_tree_features(leaf.reshape(n, -1, DIM))
        result["features"][arm] = summary.reshape(-1, DIM * 3)[valid]
        result["shuffled"][arm] = np.roll(summary, n // 2, axis=0).reshape(-1, DIM * 3)[valid]
    return result


def native_logits(model, states):
    logits = states @ model.W_out_ + model.b_out_
    logits[:, 0] = -np.inf
    return logits


def fit(x, prior, target, readout):
    index = np.arange(len(target))
    shape = (x.shape[1], len(readout))

    def loss_grad(weight):
        logits = prior + (x @ weight) @ readout
        logits -= logits.max(axis=1, keepdims=True)
        chosen = logits[index, target].copy()
        np.exp(logits, out=logits)
        sums = logits.sum(axis=1, keepdims=True)
        loss = np.mean(np.log(sums[:, 0]) - chosen, dtype=np.float64) + 0.5 * PENALTY * np.sum(weight * weight)
        logits /= sums
        logits[index, target] -= 1
        grad = (x.T @ (logits @ readout.T)) / len(index)
        return loss, grad + PENALTY * weight

    weight = np.zeros(shape, dtype=np.float32)
    loss, grad = loss_grad(weight)
    initial_loss = loss
    step = 0.5
    converged = False
    for iteration in range(1, 41):
        squared = float(np.sum(grad * grad))
        if squared < 1e-8:
            converged = True
            break
        for _ in range(16):
            update = weight - step * grad
            new_loss, new_grad = loss_grad(update)
            if new_loss <= loss - 1e-4 * step * squared:
                break
            step *= 0.5
        else:
            break
        change, curvature = update - weight, new_grad - grad
        step = float(np.clip(np.sum(change * change) / max(np.sum(change * curvature), 1e-12),
                             0.0001, 10.0))
        weight, loss, grad = update, new_loss, new_grad
    if not np.isfinite(loss) or not np.isfinite(weight).all():
        raise FloatingPointError("Nonfinite fitted readout")
    return weight, {
        "iterations": iteration, "converged": converged, "initial_objective": float(initial_loss),
        "train_objective": float(loss), "gradient_norm": float(np.linalg.norm(grad)),
    }


def rows(logits, split):
    targets = split["targets"]
    groups = split["groups"]
    n = np.bincount(groups)
    picked = logits[np.arange(len(targets)), targets]
    maximum = logits.max(axis=1)
    loss = np.log(np.exp(logits - maximum[:, None]).sum(axis=1)) + maximum - picked
    top = np.argpartition(-logits, 7, axis=1)[:, :8]
    hit = (top == targets[:, None]).any(axis=1)
    return np.column_stack((n, np.bincount(groups, weights=loss), np.bincount(groups, weights=hit)))


def dump(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = OUT.with_name(f"{OUT.name}_smoke") if args.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    destination = out / "summary.json"
    if destination.exists():
        parser.error("this report already exists")
    with gzip.open(SOURCE, "rb") as stream:
        model = pickle.load(stream)
    if model.W_history_ is not None or model.vocab_size != 4096:
        raise ValueError("Expected the frozen V4096 control checkpoint")

    known = model.W_out_[:, 1:]
    _, eigenvectors = np.linalg.eigh(known @ known.T)
    basis = eigenvectors[:, -DIM:].copy()
    readout = np.ascontiguousarray(basis.T @ model.W_out_)
    observations = frozen_features(model.E_, width=DIM)
    corpus = ROOT.parent / "data/wiki_zhihu/corpus.txt"
    report = {"checkpoint": str(SOURCE), "leaf_span": SPAN, "block": WIDTH, "boundaries": BOUNDARIES.tolist(),
              "exclude_recent": 64, "dimension": DIM, "penalty": PENALTY, "splits": {}, "fit": {}, "dev": {}}
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    memory = bundle.chunk_memory
    splits = {}
    for name, (offset, n) in SPLITS.items():
        n = min(n, 12) if args.smoke else n
        begin = perf_counter()
        ids = encode(corpus, bundle, offset, n * WIDTH).reshape(-1, WIDTH)
        split = prepare(model, ids, chunk_rows(memory, ids), memory, basis, observations)
        splits[name] = split
        report["splits"][name] = {"offset": offset, "blocks": n, "n": len(split["targets"])}
        print("PREPARE", name, report["splits"][name], f"{perf_counter() - begin:.1f}s", flush=True)
    del bundle, memory

    training = splits.pop("fit")
    for history in ("short", "full"):
        prior_fit = native_logits(model, training[history])
        prior = {name: native_logits(model, split[history]) for name, split in splits.items()}
        reference = {name: rows(prior[name], split) for name, split in splits.items()}
        report["fit"][history] = {}
        for name, baseline in reference.items():
            report["dev"].setdefault(name, {})[history] = {"baseline": describe(baseline)}
            if history == "full":
                other = rows(native_logits(model, splits[name]["short"]), splits[name])
                report["dev"][name]["full_minus_short"] = paired(other, baseline)
        for arm in ARMS:
            inputs = training["features"][arm]
            center = inputs.mean(axis=0)
            scale = inputs.std(axis=0).clip(0.01)
            weight, info = fit((inputs - center) / scale, prior_fit, training["targets"], readout)
            report["fit"][history][arm] = info
            correction = weight @ readout
            for name, split in splits.items():
                actual = rows(prior[name] + ((split["features"][arm] - center) / scale) @ correction, split)
                wrong = rows(prior[name] + ((split["shuffled"][arm] - center) / scale) @ correction, split)
                values = {"actual": describe(actual), "shuffled": describe(wrong),
                          "actual_minus_base": paired(reference[name], actual),
                          "shuffled_minus_actual": paired(actual, wrong)}
                report["dev"][name][history][arm] = values
                print("DEV", name, history, arm, values, flush=True)
        del prior_fit, prior
    dump(destination, report)


if __name__ == "__main__":
    main()
