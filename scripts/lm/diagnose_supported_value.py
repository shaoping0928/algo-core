"""Attach observed suffix returns to supported controller prefixes.

The value and its interval come only from real training transitions. A candidate
the exit kernel has not seen stays unknown and cannot change the recorded
ranking. This does not enable online reranking.
"""

import gzip
import json
import pickle

from diagnose_candidate_evidence import OUT, collect, summarize
from diagnose_sibling_value import readout_tables
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CHUNK_BLOCKS, CORPUS, DEVELOPMENT, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice, summaries,
)
from eval_stage_exit_shadow import MAX_WINDOW, PREFIX, STRIDE, TextExitShadow, outcomes
from stage_exit_kernel import StageExitKernel

SUFFIX = 32


def training_rows(ids, embeddings, encoder, tables):
    leaves, actions, rewards = [], [], []
    width = MAX_WINDOW // STRIDE
    pair, totals, marginal = tables
    for start in range(0, len(ids), WIDTH * CHUNK_BLOCKS):
        block = ids[start:start + WIDTH * CHUNK_BLOCKS].reshape(-1, WIDTH)
        ends, _, desc = summaries(block.ravel(), embeddings)
        leaves.append(encoder.encode(desc))
        origins = ends[:-width]
        actions.append(block[:, origins[:, None] + np.arange(1, PREFIX + 1)])
        offset = origins[:, None] + 1 + np.arange(SUFFIX)
        nxt = block[:, offset]
        prev = block[:, offset - 1]
        score = np.log((pair[prev, nxt] + 16.0 * marginal[nxt]) / (totals[prev] + 16.0))
        rewards.append(score.mean(axis=-1))
    leaf = np.concatenate(leaves)
    return leaf, np.concatenate(actions).reshape(-1, PREFIX), np.concatenate(rewards).ravel()


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    with gzip.open(BASE / "multiscale_stage_16m/stage_model.pkl.gz", "rb") as stream:
        stage = pickle.load(stream)
    with gzip.open(BASE / "multiscale_stage_16m/stage_exit_shadow/kernel.pkl.gz", "rb") as stream:
        kernels = pickle.load(stream)
    embeddings = bundle.stage_model.feature_map.embeddings_
    raw = encode(bundle, read_slice(CORPUS, 0, 16_000_000))
    raw = raw[:len(raw) // WIDTH * WIDTH]
    tables = readout_tables(raw[:1_000_000], bundle.vocab_size)
    print("FIT", flush=True)
    leaves, actions, feedback = training_rows(raw, embeddings, stage["encoder"], tables)
    source, episodes, destination, duration, kind = outcomes(leaves)
    if len(feedback) != len(source):
        raise RuntimeError(f"feedback rows {len(feedback)} do not match exits {len(source)}")
    kernels = dict(kernels)
    kernels["leaf"] = StageExitKernel(len(stage["parent"]), len(embeddings), max_window=MAX_WINDOW).fit(
        source, actions, episodes, destination, duration, kind, feedback=feedback,
    )
    print("FEEDBACK", int(np.isfinite(feedback).sum()), float(np.nanmean(feedback)), flush=True)
    shadow = TextExitShadow(embeddings, stage["encoder"], stage["parent"], kernels)
    report = {"feedback": "observed_suffix_logprob", "suffix": SUFFIX, "development": {}}
    for offset in DEVELOPMENT:
        ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
        rows = collect(bundle, ids, shadow, kernels, tables)
        report["development"][str(offset)] = summarize(rows)
        print("DEV", offset, json.dumps(report["development"][str(offset)]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "supported_value.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("WROTE", OUT / "supported_value.json", flush=True)


if __name__ == "__main__":
    main()
