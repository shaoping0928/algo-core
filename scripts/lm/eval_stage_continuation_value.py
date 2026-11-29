"""Fit endpoint continuation value from 16M characters and audit beam decisions."""

import argparse
import gzip
import json
import pickle

from diagnose_rollout_context import decode, sample, start_episode
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CHUNK_BLOCKS, CORPUS, DEVELOPMENT, EVAL_CHARS, STRIDE, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice, summaries,
)
from multiscale_stage_model import stage_descriptors
from stage_continuation_value import StageContinuationValue

STAGE = BASE / "multiscale_stage_16m"
OUT = STAGE / "continuation_value"
READOUT_CHARS = 2_097_152
TRAIN_CHARS = 16_000_000
HOPS = 4
ARMS = {"baseline": (0.0, 0.0), "prune": (0.25, 0.0), "prune_and_final": (0.25, 0.25)}


class TextEndpointValue:
    """Convert hypothetical symbol histories to the same stage features as fitting."""

    def __init__(self, embeddings, encoder, value):
        self.embeddings, self.encoder, self.value = embeddings, encoder, value

    def __call__(self, histories):
        result = np.zeros(len(histories))
        valid = [i for i, row in enumerate(histories) if len(row) >= 32]
        if valid:
            ids = np.array([histories[i][-32:] for i in valid], dtype=np.int64)
            _, _, features = stage_descriptors(self.embeddings[ids], stride=STRIDE)
            result[valid] = self.value.centered(self.encoder.encode(features)[:, 0])
        return result


def fit_observation_readout(ids, vocab):
    """A frozen local predictive baseline using a disjoint portion of the 16M span."""
    flat = ids[:-1].astype(np.int64) * vocab + ids[1:]
    counts = np.bincount(flat, minlength=vocab * vocab).reshape(vocab, vocab)
    marginal = (counts.sum(axis=0) + 1) / (len(flat) + vocab)
    return counts, counts.sum(axis=1), marginal


def recorded_batches(ids, embeddings, encoder, readout):
    pair, totals, marginal = readout
    for i in range(0, len(ids), CHUNK_BLOCKS * WIDTH):
        rows = ids[i:i + CHUNK_BLOCKS * WIDTH].reshape(-1, WIDTH)
        ends, _, features = summaries(rows.ravel(), embeddings)
        leaves = encoder.encode(features)
        prev, target = rows[:, :-1], rows[:, 1:]
        feedback = np.log((pair[prev, target] + 16.0 * marginal[target]) / (totals[prev] + 16.0))
        cumulative = np.pad(np.cumsum(feedback, axis=1), ((0, 0), (1, 0)))
        reward = (cumulative[:, ends[1:]] - cumulative[:, ends[:-1]]) / STRIDE
        yield leaves, reward


def fit_value(ids, embeddings, stage, readout):
    parent = stage["parent"]
    count = len(parent)
    edges = np.zeros((count, count), dtype=np.int64)
    reward = np.zeros(count)
    for leaves, feedback in recorded_batches(ids, embeddings, stage["encoder"], readout):
        source = leaves[:, :-1].ravel()
        dest = leaves[:, 1:].ravel()
        edges += np.bincount(source * count + dest, minlength=count ** 2).reshape(count, count)
        reward += np.bincount(source, weights=feedback.ravel(), minlength=count)
    return StageContinuationValue().fit(parent, edges, reward, steps=HOPS)


def assess(ids, embeddings, encoder, value, readout):
    losses = dict(global_mean=0.0, one_interval=0.0, continuation=0.0)
    wins = orders = n = 0
    for state, feedback in recorded_batches(ids, embeddings, encoder, readout):
        leaf = state[:, :-HOPS]
        actual = np.lib.stride_tricks.sliding_window_view(feedback, HOPS, axis=1).mean(axis=-1)
        # The outcome is independent of any model-generated branch.
        expected = value.value[leaf]
        for name, pred in (("global_mean", value.baseline), ("one_interval", value.interval_value[leaf]),
                           ("continuation", expected)):
            losses[name] += float(np.square(pred - actual).sum())
        n += actual.size
        # Compare different realized endpoints within each observed block.
        gap = actual[:, HOPS:] - actual[:, :-HOPS]
        delta = expected[:, HOPS:] - expected[:, :-HOPS]
        valid = (gap != 0) & (delta != 0)
        wins += int(((gap * delta > 0) & valid).sum())
        orders += int(valid.sum())
    return {"n": n, "mse": {key: loss / n for key, loss in losses.items()},
            "pair_order_accuracy": wins / max(orders, 1), "order_comparisons": orders}


def run(bundle, prompt, draws, adapter, arm, replay=None):
    ctrl, slow = start_episode(bundle, list(prompt))
    ctrl.continuation_value = adapter
    ctrl.continuation_prune_weight, ctrl.continuation_final_weight = ARMS[arm]
    history, output, rows = list(prompt), [], []
    for i, draw in enumerate(draws):
        trace = {}
        acts, probs, _ = ctrl.decide_with_lookahead(history[-8:], slow, k=8, depth=3, trace=trace)
        selected, _ = sample(acts, probs, draw)
        output.append(selected)
        rows.append({"paths": trace["retained_paths"], "chosen": selected,
                     "value": trace["continuation_beams"]})
        symbol = selected if replay is None else replay[i]
        bundle.temp_memory.observe(symbol, source="self")
        slow = bundle.class_policy.update_slow_state(slow, symbol)
        history.append(symbol)
    return output, rows


def rep3(tokens):
    triples = list(zip(tokens, tokens[1:], tokens[2:]))
    return 1.0 - len(set(triples)) / len(triples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic-rollouts", action="store_true",
                        help="Audit beam mechanics even when the value quality gate fails")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    embeddings = bundle.stage_model.feature_map.embeddings_
    with gzip.open(STAGE / "stage_model.pkl.gz", "rb") as stream:
        stage = pickle.load(stream)
    ids = encode(bundle, read_slice(CORPUS, 0, TRAIN_CHARS))
    readout = fit_observation_readout(ids[:READOUT_CHARS], bundle.vocab_size)
    value = fit_value(ids[READOUT_CHARS:], embeddings, stage, readout)
    print("FIT", json.dumps({"readout_chars": READOUT_CHARS, "value_chars": TRAIN_CHARS - READOUT_CHARS,
                             "intervals": int(value.support.sum()), "horizon": STRIDE * HOPS}), flush=True)
    adapter = TextEndpointValue(embeddings, stage["encoder"], value)
    development = {}
    for offset in DEVELOPMENT:
        dev = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
        development[offset] = assess(dev, embeddings, stage["encoder"], value, readout)
        print("DEVELOPMENT", offset, json.dumps(development[offset]), flush=True)
    audited = all(r["mse"]["continuation"] < min(r["mse"]["global_mean"], r["mse"]["one_interval"])
                  and r["pair_order_accuracy"] > 0.5 for r in development.values())
    run_rollouts = audited or args.diagnostic_rollouts
    report = {"fit_chars": TRAIN_CHARS, "readout_fit_chars": READOUT_CHARS,
              "n_intervals": int(value.support.sum()), "horizon": HOPS * STRIDE,
              "development": development, "value_gate": audited,
              "diagnostic_rollouts": run_rollouts and not audited, "rollouts": []}
    with gzip.open(OUT / "value.pkl.gz", "wb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
    if run_rollouts:
        for offset in DEVELOPMENT:
            raw = read_slice(CORPUS, offset + 32768, 121000)
            for start in (0, 40000, 80000, 120000):
                prompt = encode(bundle, raw[start:start + 256]).tolist()
                draws = np.random.default_rng(118).random(64)
                baseline, original = run(bundle, prompt, draws, adapter, "baseline")
                row = {"offset": offset + 32768 + start, "baseline": decode(bundle, baseline),
                       "baseline_rep3": rep3(baseline), "arms": {}}
                for arm in ("prune", "prune_and_final"):
                    _, paired = run(bundle, prompt, draws, adapter, arm, replay=baseline)
                    output, _ = run(bundle, prompt, draws, adapter, arm)
                    row["arms"][arm] = {
                        "output": decode(bundle, output), "rep3": rep3(output),
                        "intermediate_path_changes": sum(set(a["paths"][0]) != set(b["paths"][0])
                                                         for a, b in zip(original, paired)),
                        "final_path_changes": sum(set(a["paths"][-1]) != set(b["paths"][-1])
                                                  for a, b in zip(original, paired)),
                        "same_prefix_draw_changes": sum(a["chosen"] != b["chosen"]
                                                        for a, b in zip(original, paired)),
                        "scored_branch_depths": [item["depth"] for item in paired[0]["value"]],
                    }
                report["rollouts"].append(row)
                print("ROLLOUT", row["offset"], {k: {m: v for m, v in a.items() if m != "output"}
                                                for k, a in row["arms"].items()}, flush=True)
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
