"""Compare ordinary continuation, cold resets, and sparse sampled input writeback."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import pickle
import re
import time

import numpy as np

from eval_s1_multihead_scale import (
    BASE_BUNDLE, DEV_WINDOWS, ROOT, StructuralSubstrateBundle, compare_arms,
    encode_text, evaluate_ssm_rollouts, evaluate_ssm_scopes, read_corpus_slices,
)


RESULTS = ROOT / "results" / "ssm_training_check"
SOURCE = RESULTS / "ffn_64m" / "base_1x64_t96_ffn1024.pkl.gz"
OUT = RESULTS / "ffn_short_context_4m_reset_adam"
OLD_PROMPTS = RESULTS / "structural_distill_32m" / "custom_prompt_comparison.json"
TRAIN_OFFSET, TRAIN_CHARS = 64_000_000, 4_000_000
STEPS, STREAMS, RESET_RATE = 64, 256, 0.35
SEEDS = (101, 202, 303, 404, 505, 606, 707, 808)
NEW_PROMPTS = (
    "清晨，河面上还浮着一层雾，岸边的老人解开绳子，把小船推向水中央。",
    "图书馆延长了周末的开放时间，附近的学生终于能在晚饭后到这里读书。",
    "我们测量了同一条路上四个时段的车辆数量，发现傍晚的变化最明显。",
    "小店门口新种了一棵桂花树，老板每天关门前都会提一桶水给它浇透。",
    "新桥开通之后，从村里到镇上的路缩短了许多，公交车也改了路线。",
    "她没有把旧照片扔掉，而是按拍摄时间排好，再把每一张贴进一本册子。",
    "这个装置白天把太阳能存起来，夜间用来照亮山路两边的指示牌。",
    "学校运动会突然遇上下雨，老师和同学一起把器材搬进了体育馆。",
)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def repair_chunks(memory, tokens, chunks, start, stop):
    for t in range(start, min(stop, len(tokens))):
        first = max(0, t + 1 - memory.max_chunk_len)
        for b in range(tokens.shape[1]):
            unit = memory.committed_chunk_id(tokens[first:t + 1, b])
            chunks[t, b] = unit - memory.vocab_size + 1 if unit else 0


def sample_symbols(logits, rng):
    scores = logits / np.float32(0.65)
    scores[:, 0] = -np.inf
    scores -= scores.max(axis=1, keepdims=True)
    np.exp(scores, out=scores)
    cdf = scores.cumsum(axis=1, dtype=np.float64)
    draws = rng.random(len(cdf)) * cdf[:, -1]
    return np.sum(cdf <= draws[:, None], axis=1).astype(np.int32)


def fit(model, tokens, aligned, memory, resets, *, cold, sampled):
    # Checkpoints omit Adam moments but retain the step counter. Restart both together.
    model.close_gpu()
    model._adam_m.clear()
    model._adam_v.clear()
    model._adam_t = 0
    if not model._ensure_gpu_trainer(STREAMS, STEPS):
        raise RuntimeError("The matched trial requires OpenCL")
    if model._gpu._k_sgemm_wide is None:
        raise RuntimeError("The matched trial requires the wide SGEMM kernel")
    model._gpu.wide_sgemm = True
    model.lr = 0.0004
    model.min_lr_ratio = 0.5
    rng = np.random.default_rng(301)
    replaced = written = resets_used = 0
    t0 = time.perf_counter()
    losses = []
    before = model.total_tokens_trained
    for batch in range(len(resets)):
        start = batch * STEPS
        x = np.ascontiguousarray(tokens[:, start:start + STEPS].T)
        y = np.ascontiguousarray(tokens[:, start + 1:start + STEPS + 1].T)
        chunk_ids = np.ascontiguousarray(aligned[:, start:start + STEPS].T)
        reset = batch == 0 or (cold and resets[batch])
        if reset:
            resets_used += 1
            repair_chunks(memory, x, chunk_ids, 0, memory.max_chunk_len - 1)
        if reset and sampled:
            # Preview only the true prefix before the sampled input. The update starts from
            # zero again, so neither the preview's state nor future symbols enter its prefix.
            position = int(rng.integers(24, 49))
            logits = model._gpu_bptt_step(x[:position], None, chk_in=chunk_ids[:position],
                                         reset_hidden=True, preview_logits=True)
            proposal = sample_symbols(logits, rng)
            replaced += int(np.count_nonzero(proposal != x[position]))
            written += len(proposal)
            x[position] = proposal
            repair_chunks(memory, x, chunk_ids, position, position + memory.max_chunk_len)
        read_loss = (batch + 1) % 40 == 0 or batch + 1 == len(resets)
        loss = model._gpu_bptt_step(x, y, chk_in=chunk_ids, reset_hidden=reset,
                                    read_loss=read_loss, total_steps=len(resets))
        if read_loss:
            losses.append(float(loss))
            print(f"Step {batch + 1}/{len(resets)} loss={loss:.3f} resets={resets_used} changed_inputs={replaced}", flush=True)
    model._sync_weights_from_gpu()
    model.close_gpu()
    model.reset_state()
    if model._adam_t != len(resets):
        raise RuntimeError("Unexpected optimizer step count in the matched continuation")
    return {"positions": model.total_tokens_trained - before, "updates": model._adam_t,
            "resets": resets_used, "sampled_inputs": written, "changed_inputs": replaced,
            "seconds": time.perf_counter() - t0, "loss_samples": losses}


def continuation_stats(rows):
    results = []
    for row in rows:
        matches = list(re.finditer(r" {2,}", row["text"]))
        results.append({"first_double_space": matches[0].start() + 1 if matches else None,
                        "first_long_run": next((m.start() + 1 for m in matches if len(m[0]) >= 8), None),
                        "longest": max((len(m[0]) for m in matches), default=0)})
    entered = [r["longest"] for r in results if r["first_double_space"] is not None]
    long = [r for r in results if r["first_long_run"] is not None]
    return {"count": len(rows), "entered": len(entered), "long_runs": len(long),
            "long_runs_from_first": sum(r["first_long_run"] == 1 for r in long),
            "median_longest_given_entry": float(np.median(entered)) if entered else 0.0, "rows": results}


def evaluate_arm(model, windows, vocab, memory, prompts, out, name):
    positions = []
    scopes = evaluate_ssm_scopes(model, windows, set(), positions)
    np.save(out / f"{name}_nll.npy", np.asarray(positions, dtype=np.float64))
    groups, stats = {}, {}
    for label, examples in prompts.items():
        rows = []
        evaluate_ssm_rollouts(model, vocab, memory, [(p, "") for p in examples],
                              seeds=SEEDS, gen_len=80, outputs=rows)
        groups[label] = rows
        stats[label] = continuation_stats(rows)
    write_json(out / f"{name}_outputs.json", groups)
    return {"scopes": scopes, "continuations": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    bundle = StructuralSubstrateBundle.load(str(BASE_BUNDLE))
    vocab, memory = dict(bundle.vocab), bundle.chunk_memory
    del bundle
    raw = read_corpus_slices([(TRAIN_OFFSET, TRAIN_CHARS), *DEV_WINDOWS])
    train = encode_text(raw[TRAIN_OFFSET], vocab)
    length = len(train) // STREAMS
    tokens = train[:STREAMS * length].reshape(STREAMS, length)
    aligned = memory.match_stream_chunks(train)[:tokens.size].reshape(tokens.shape)
    updates = (length - 1) // STEPS
    resets = np.random.default_rng(74).random(updates) < RESET_RATE
    windows = []
    for offset, _ in DEV_WINDOWS:
        ids = encode_text(raw[offset], vocab)
        windows.append((offset, ids, memory.match_stream_chunks(ids)))
    old = json.loads(OLD_PROMPTS.read_text(encoding="utf-8"))
    prompts = {"original": [row["prompt"] for row in old["examples"]], "new": NEW_PROMPTS}
    arms = (("frozen", False, False), ("continued", False, False),
            ("cold_reset", True, False), ("cold_reset_sampled", True, True))
    summary = {"train_offset": TRAIN_OFFSET, "train_chars": TRAIN_CHARS,
               "bptt": STEPS, "streams": STREAMS, "reset_rate": RESET_RATE,
               "adam_reset": True, "peak_lr": 0.0004, "floor_lr": 0.0002,
               "seeds": SEEDS, "arms": {}}
    for name, cold, sampled in arms:
        print(f"=== {name} ===", flush=True)
        with gzip.open(args.source, "rb") as stream:
            model = pickle.load(stream)
        training = None
        if name != "frozen":
            training = fit(model, tokens, aligned, memory, resets, cold=cold, sampled=sampled)
            with gzip.open(args.output / f"{name}.pkl.gz", "wb", compresslevel=1) as stream:
                pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
        report = evaluate_arm(model, windows, vocab, memory, prompts, args.output, name)
        summary["arms"][name] = {"training": training, **report}
        write_json(args.output / "summary.json", summary)
        counts = [(label, row["long_runs"], row["count"]) for label, row in report["continuations"].items()]
        print(f"{name} PPL={report['scopes']['all']['ppl']:.3f} long_runs={counts}", flush=True)
    for base, candidate in (("frozen", "continued"), ("continued", "cold_reset"),
                            ("continued", "cold_reset_sampled"), ("cold_reset", "cold_reset_sampled")):
        compare_arms(args.output, base, candidate, f"{base}_vs_{candidate}.json")


if __name__ == "__main__":
    main()
