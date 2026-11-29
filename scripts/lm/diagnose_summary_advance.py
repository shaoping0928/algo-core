"""Compare a summary before and after each candidate takes one step.

The candidate pool and the frozen state model stay fixed. The summary uses the
second-nearest leaf, stage entry, dwell, and older history. Targets are the
observed stage and first exit 16, 32, and 64 characters later. No continuation
is sampled.
"""

import gzip
import json
import pickle

from diagnose_rollout_context import start_episode
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, DEVELOPMENT, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)
from stage_exit_kernel import CENSORED, EXIT, STAY

OUT = BASE / "multiscale_stage_16m/sibling_value"
MODEL = BASE / "multiscale_stage_16m/stage_summary_shadow/summary_model.pkl.gz"
HORIZONS = (16, 32, 64)
ORIGINS = 32


def future_target(leaves, index, horizon):
    steps = horizon // 8
    future = leaves[index + 1:index + 1 + steps]
    if len(future) < steps:
        return None
    changed = np.flatnonzero(future != leaves[index])
    if len(changed):
        return int(future[changed[0]]), int((changed[0] + 1) * 8), EXIT
    return STAY, horizon, CENSORED


def prediction(readout, key, horizon, fields, strength):
    key = np.asarray(key)
    if key.ndim == 1:
        key = key[None]
    return readout.probabilities(key, horizon, fields=fields, strength=strength)[0]


def audit(bundle, ids, embeddings, summarizer, parent, readouts, settings):
    blocks = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
    rows = []
    for index in np.linspace(8, len(blocks) - 2, ORIGINS, dtype=int):
        block = blocks[index]
        history = block[:128].tolist()
        ctrl, slow = start_episode(bundle, history)
        actions, _, _ = ctrl.decide_distribution(history[-8:], slow, k=8)
        actions = list(map(int, actions))
        before = summarizer.latest(embeddings[np.asarray(history, dtype=np.int64)])
        whole = summarizer.summarize(embeddings[block][None])
        origin = int(np.searchsorted(whole.ends, 127, side="right") - 1)
        if before is None or origin < 0:
            continue
        before_key = before.keys(summarizer.n_leaves, summarizer.n_older)[:, -1]
        truth = int(block[128])
        after = {}
        for action in actions:
            summary = summarizer.latest(embeddings[np.asarray(history + [action], dtype=np.int64)])
            after[action] = None if summary is None else summary
        record = {"truth_in_pool": truth in actions, "horizons": {}}
        for horizon in HORIZONS:
            target = future_target(whole.leaf[0], origin, horizon)
            if target is None:
                record["horizons"][str(horizon)] = {"missing": True}
                continue
            destination, duration, event = target
            observed = int(readouts["leaf"].outcome(
                np.asarray([destination]), np.asarray([duration]), np.asarray([event]), horizon)[0])
            leaf_fields, leaf_strength = settings["leaf"]
            parent_fields, parent_strength = settings["parent"]
            leaf_before = prediction(readouts["leaf"], before_key, horizon, (), leaf_strength)
            summary_before = prediction(readouts["leaf"], before_key, horizon, leaf_fields, leaf_strength)
            signatures = []
            parent_signatures = []
            summary_after_true = None
            for action, summary in after.items():
                if summary is None:
                    continue
                key = summary.keys(summarizer.n_leaves, summarizer.n_older)[:, -1]
                distribution = prediction(readouts["leaf"], key, horizon, leaf_fields, leaf_strength)
                signatures.append(int(np.argmax(distribution)))
                parent_distribution = prediction(readouts["parent"], key, horizon, parent_fields, parent_strength)
                parent_signatures.append(int(np.argmax(parent_distribution)))
                if action == truth:
                    summary_after_true = distribution
            def loss(distribution):
                return None if distribution is None else float(-np.log(max(distribution[min(observed, len(distribution) - 1)], 1e-8)))
            record["horizons"][str(horizon)] = {
                "missing": False,
                "leaf_nll": loss(leaf_before),
                "summary_before_nll": loss(summary_before),
                "summary_after_nll": loss(summary_after_true),
                "distinct_after": len(set(signatures)),
                "candidates": len(signatures),
                "distinct_parent_after": len(set(parent_signatures)),
                "child_difference_collapsed": len(set(signatures)) > len(set(parent_signatures)),
            }
        rows.append(record)
    return rows


def average(rows, horizon, key):
    values = [row["horizons"][str(horizon)][key] for row in rows
              if not row["horizons"][str(horizon)].get("missing") and row["horizons"][str(horizon)][key] is not None]
    return None if not values else float(np.mean(values))


def summarize(rows):
    result = {"decisions": len(rows), "truth_in_pool": sum(row["truth_in_pool"] for row in rows), "horizons": {}}
    for horizon in HORIZONS:
        present = [row["horizons"][str(horizon)] for row in rows if not row["horizons"][str(horizon)].get("missing")]
        result["horizons"][str(horizon)] = {
            "complete": len(present),
            "leaf_nll": average(rows, horizon, "leaf_nll"),
            "summary_before_nll": average(rows, horizon, "summary_before_nll"),
            "summary_after_true_nll": average(rows, horizon, "summary_after_nll"),
            "identical_candidate_predictions": sum(item["distinct_after"] <= 1 for item in present),
            "parent_merge_removed_difference": sum(item["child_difference_collapsed"] for item in present),
        }
    return result


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    with gzip.open(BASE / "multiscale_stage_16m/stage_model.pkl.gz", "rb") as stream:
        parent = pickle.load(stream)["parent"]
    with gzip.open(MODEL, "rb") as stream:
        summarizer, readouts, settings = pickle.load(stream)
    embeddings = bundle.stage_model.feature_map.embeddings_
    report = {"horizons": HORIZONS, "development": {}}
    for offset in DEVELOPMENT:
        ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
        rows = audit(bundle, ids, embeddings, summarizer, parent, readouts, settings)
        report["development"][str(offset)] = summarize(rows)
        print("DEV", offset, json.dumps(report["development"][str(offset)]), flush=True)
    path = OUT / "summary_advance.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
