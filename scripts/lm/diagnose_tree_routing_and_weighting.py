"""Compare query-dependent leaf routing and nonuniform causal leaf summaries."""

import argparse
import gzip
import pickle
from time import perf_counter

from diagnose_tree_summary_information import (
    BOUNDARIES, CHECKPOINT, DIM, OLDER, ROOT, SOURCE, SPAN, WIDTH, StructuralSubstrateBundle,
    chunk_rows, dump, encode, native_logits, np, older_tree_features, readout_states, recurrent_rows, rows,
)
from diagnose_tree_teacher_delta import PENALTY, evaluate, fit_delta, log_probabilities, teacher_distance
from eval_online_history_feedback import BASE, paired


OUT = BASE / "tree_routing_and_weighting"
SPLITS = {"fit": (249_800_000, 1536), "dev_a": (251_600_000, 384), "dev_b": (256_450_000, 384)}
POOLING = ("uniform", "change", "surprise")
ROUTING = ("static", "top1", "top3")
PAIRS = (tuple((f"{pool}_static", "uniform_static") for pool in POOLING[1:])
         + tuple((f"{pool}_{route}", f"{pool}_static") for pool in POOLING for route in ROUTING[1:]))


def pool(states, score, valid):
    """Normalize within a leaf and limit one observation's contribution."""
    count = valid.sum(axis=1, keepdims=True).clip(1)
    scale = (score * valid).sum(axis=1, keepdims=True) / count
    weights = np.where(valid, np.clip(score / scale.clip(1e-6), 0.25, 4.0), 1.0)
    return (states * weights[..., None]).sum(axis=1) / weights.sum(axis=1, keepdims=True)


def next_surprises(model, states, ids):
    """Predict an observed symbol using the state immediately before it."""
    chosen = ids[:, 1:].ravel()
    source = np.ascontiguousarray(states[:, :-1]).reshape(len(chosen), -1)
    loss = np.zeros(len(chosen), dtype=np.float32)
    for low in range(0, len(chosen), 2048):
        region = slice(low, low + 2048)
        target = chosen[region]
        logits = native_logits(model, source[region])
        logits -= logits.max(axis=1, keepdims=True)
        observed = logits[np.arange(len(target)), target].copy()
        observed[target == 0] = 0
        np.exp(logits, out=logits)
        loss[region] = np.log(logits.sum(axis=1)) - observed
    surprise = np.zeros(ids.shape, dtype=np.float32)
    surprise[:, 1:] = loss.reshape(len(ids), -1)
    return surprise


def leaf_vectors(model, leaves, chunks, basis):
    result = {name: [] for name in POOLING}
    for low in range(0, len(leaves), 256):
        region = slice(low, low + 256)
        tokens = leaves[region]
        states = readout_states(model, tokens, chunks[region])
        projected = states @ basis
        valid = tokens > 0
        # Give the first symbol the same neutral weight under both scores.
        valid[:, 0] = False
        change = np.zeros(tokens.shape, dtype=np.float32)
        change[:, 1:] = np.linalg.norm(np.diff(projected, axis=1), axis=2)
        result["uniform"].append(projected.mean(axis=1))
        result["change"].append(pool(projected, change, valid))
        result["surprise"].append(pool(projected, next_surprises(model, states, tokens), valid))
    return {name: np.concatenate(parts) for name, parts in result.items()}


def route_indices(query, keys):
    query = query / np.linalg.norm(query, axis=-1, keepdims=True).clip(1e-6)
    keys = keys / np.linalg.norm(keys, axis=-1, keepdims=True).clip(1e-6)
    scores = query @ keys.transpose(0, 2, 1)
    eligible = np.arange(keys.shape[1])[None, :] < OLDER[:, None]
    scores = np.where(eligible[None], scores, -np.inf)
    choice = np.argsort(-scores, axis=2, kind="stable")[:, :, :3]
    return choice, np.take_along_axis(scores, choice, axis=2)


def routed_features(summary, leaves, indices, route):
    result = summary.copy()
    selected = leaves[np.arange(len(leaves))[:, None, None], indices]
    result[..., DIM:2 * DIM] = selected[:, :, 0]
    if route == "top3":
        result[..., 2 * DIM:] = selected[:, :, 1:].mean(axis=2)
    return result


def prepare(model, memory, ids, basis):
    stop = int(BOUNDARIES[-1])
    prefix = np.ascontiguousarray(ids[:, :stop])
    full = recurrent_rows(model, prefix, chunk_rows(memory, prefix), BOUNDARIES - 1)
    suffix = ids[:, BOUNDARIES[:, None] - np.arange(64, 0, -1)].reshape(-1, 64)
    recent = recurrent_rows(model, suffix, chunk_rows(memory, suffix), [-1])[:, 0].reshape(full.shape)
    older = np.ascontiguousarray(ids[:, :OLDER[-1] * SPAN]).reshape(-1, SPAN)
    leaves = {name: value.reshape(len(ids), -1, DIM)
              for name, value in leaf_vectors(model, older, chunk_rows(memory, older), basis).items()}
    target = ids[:, BOUNDARIES].ravel()
    valid = target > 0
    indices, similarities = route_indices(recent @ basis, leaves["uniform"])
    # Keep the available leaves and the age distribution; change only the routed indices.
    wrong = np.roll(indices, len(ids) // 2, axis=0)
    split = {"targets": target[valid], "groups": np.repeat(np.arange(len(ids)), len(OLDER))[valid],
             "full": full.reshape(-1, model.hidden_dim)[valid],
             "recent64": recent.reshape(-1, model.hidden_dim)[valid],
             "features": {}, "shuffled": {}, "routing_controls": {}}
    for name, value in leaves.items():
        fixed = older_tree_features(value)
        for route in ROUTING:
            label = f"{name}_{route}"
            features = fixed if route == "static" else routed_features(fixed, value, indices, route)
            split["features"][label] = features.reshape(-1, 3 * DIM)[valid]
            split["shuffled"][label] = np.roll(features, len(ids) // 2, axis=0).reshape(-1, 3 * DIM)[valid]
            if route != "static":
                control = routed_features(fixed, value, wrong, route)
                split["routing_controls"][label] = control.reshape(-1, 3 * DIM)[valid]
    stats = {
        "leaves_scored_per_query": float(np.mean(np.broadcast_to(OLDER, indices.shape[:2]).ravel()[valid])),
        "top1_matches_latest_eligible": float(np.mean((indices[:, :, 0] == OLDER - 1).ravel()[valid])),
        "top1_same_as_wrong_route": float(np.mean((indices[:, :, 0] == wrong[:, :, 0]).ravel()[valid])),
        "top1_similarity": float(np.mean(similarities[:, :, 0].ravel()[valid])),
    }
    return split, stats


def compare_reference_ranks(model, split, vectors):
    prior = native_logits(model, split["recent64"])
    full = native_logits(model, split["full"])
    full_log = log_probabilities(full[:, 1:])
    teacher = np.exp(full_log), full_log
    base_nll = rows(prior, split)
    base_kl = teacher_distance(prior, teacher, split)
    delta = split["full"] - split["recent64"]
    result = {}
    for rank in (48, 96):
        basis = vectors[:, -rank:].copy()
        logits = prior + (delta @ basis) @ (basis.T @ model.W_out_)
        result[str(rank)] = {
            "native_minus_recent": paired(base_nll, rows(logits, split)),
            "teacher_kl_minus_recent": paired(base_kl, teacher_distance(logits, teacher, split))["nll"],
        }
    return result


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
        raise ValueError("Expected the frozen 176M V4096 control")
    known = model.W_out_[:, 1:]
    _, vectors = np.linalg.eigh(known @ known.T)
    basis = vectors[:, -DIM:].copy()
    readout = np.ascontiguousarray(basis.T @ model.W_out_)
    corpus = ROOT.parent / "data/wiki_zhihu/corpus.txt"
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    report = {"source": str(SOURCE), "leaf": SPAN, "rank": DIM, "recent": 64, "penalty": PENALTY,
              "splits": {}, "dev": {}}
    for name, (offset, count) in SPLITS.items():
        count = min(count, 12) if args.smoke else count
        start = perf_counter()
        ids = encode(corpus, bundle, offset, count * WIDTH).reshape(-1, WIDTH)
        split, stats = prepare(model, bundle.chunk_memory, ids, basis)
        report["splits"][name] = {"offset": offset, "blocks": count, "n": len(split["targets"]), "routing": stats}
        print("PREPARE", name, report["splits"][name], f"{perf_counter() - start:.1f}s", flush=True)
        if name == "fit":
            difference = (split["full"] - split["recent64"]) @ basis
            fitted = {label: fit_delta(features, difference) for label, features in split["features"].items()}
            bias = difference.mean(axis=0)
            continue
        result = evaluate(model, split, "recent64", basis, readout, fitted, bias, comparisons=PAIRS)
        result["larger_known_difference_references"] = compare_reference_ranks(model, split, vectors)
        report["dev"][name] = result
        print("DEV", name, {label: (value["native_minus_recent"]["nll"]["delta"],
                                   value["teacher_kl"]["minus_recent"]["delta"])
                            for label, value in result["arms"].items()}, flush=True)
    dump(destination, report)


if __name__ == "__main__":
    main()
