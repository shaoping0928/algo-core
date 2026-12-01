"""Compare next-token and interval gradients on the same real prefixes.

The two losses are backpropagated separately from the shared readout state.
Parameter groups are the recurrent layers and the fast and slow associative heads.
"""

import json

from diagnose_stage_baselines import np
from eval_future_observation_targets import LENGTH, TRAIN_OFFSET
from eval_future_observation_training import CHECKPOINT, ROOT, StructuralSubstrateBundle, encode


OUT = ROOT / "results/ssm_training_check/future_gradient_parts.json"
SHARED = ROOT / "results/ssm_training_check/future_observation_target_weights_4m/window_w05.pkl.gz"
WIDTH = 96
STREAMS = 8
BATCHES = 4


def load(path):
    import gzip
    import pickle
    with gzip.open(path, "rb") as stream:
        return pickle.load(stream)


def main():
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    model = load(SHARED)
    model.close_gpu()
    tokens = encode(ROOT.parent / "data/wiki_zhihu/corpus.txt", bundle, TRAIN_OFFSET, LENGTH)
    chunks = bundle.chunk_memory.match_stream_chunks(tokens)
    limit = STREAMS * ((len(tokens) // STREAMS))
    streams = tokens[:limit].reshape(STREAMS, -1)
    chunk_streams = chunks[:limit].reshape(STREAMS, -1)
    grouped = {name: [] for name in ("layer1", "layer2", "fast", "slow")}
    for step in range(BATCHES):
        start = step * WIDTH
        future = model._future_targets(streams, start, WIDTH, step)
        if future is None:
            raise RuntimeError("this prefix does not cover the interval target")
        incoming = np.ascontiguousarray(streams[:, start:start + WIDTH].T)
        target = np.ascontiguousarray(streams[:, start + 1:start + WIDTH + 1].T)
        chunk = np.ascontiguousarray(chunk_streams[:, start:start + WIDTH].T)
        print("BATCH", step, flush=True)
        stats = model.loss_gradient_alignment(incoming, target, chunk, future)
        for name, row in stats.items():
            grouped[name].append(row)
            print(name, json.dumps(row), flush=True)
    report = {
        "checkpoint": str(SHARED),
        "train_offset": TRAIN_OFFSET,
        "batch": {"streams": STREAMS, "width": WIDTH, "batches": BATCHES},
        "groups": {},
    }
    for name, rows in grouped.items():
        if not rows:
            continue
        report["groups"][name] = {
            "next_norm": float(np.mean([row["next_norm"] for row in rows])),
            "interval_norm": float(np.mean([row["interval_norm"] for row in rows])),
            "cosine": {
                "mean": float(np.mean([row["cosine"] for row in rows])),
                "batches": [row["cosine"] for row in rows],
            },
        }
    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", OUT, flush=True)


if __name__ == "__main__":
    main()
