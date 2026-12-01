"""S1 Reinforcement Experiment: From-scratch comparison of multi-head fast weights
and extended BPTT horizon on [0, 16M) with identical V=4096 vocab & DualChunk.

Arms (all matched to 24,576 tokens/step, trained from fresh init on [0, 16M)):
  - base_1x64_t96 : fw_heads=1, fw_dim=64,  fw_slow_heads=0, bptt_len=96,  batch_streams=256
  - s1_4x32_t192  : fw_heads=4, fw_dim=128, fw_slow_heads=2, bptt_len=192, batch_streams=128
  - s1_4x48_t192  : fw_heads=4, fw_dim=192, fw_slow_heads=2, bptt_len=192, batch_streams=128

Evaluates strictly on dev windows (@257.2M, @258.3M, @259.1M) across:
  - overall PPL / Top-1 / Top-8
  - long-range gap97_192, gap193_384, and rare97_192, rare193_384 subsets
  - paired 12-prompt episodic continuation (target hit rate & 3-gram repeat rate)
"""
from __future__ import annotations

import argparse
from collections import Counter
import gc
import gzip
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time
import numpy as np

ROOT = Path(r"c:\workspace\code\algo_core")
sys.path.insert(0, str(ROOT))
for dp, _, _ in os.walk(ROOT / "core"):
    if "__pycache__" not in dp:
        sys.path.insert(0, dp)

from learnable_ssm_policy import LearnableStateSpacePolicy
from memory_governor import current_rss_bytes
from substrate_bundle import StructuralSubstrateBundle

CORPUS = Path(r"C:\workspace\code\data\wiki_zhihu\corpus.txt")
BASE_BUNDLE = ROOT / "checkpoints" / "wiki_zhihu_64m_v4096_p01_p02.pkl.gz"
OUT_DIR = ROOT / "results" / "ssm_training_check" / "s1_scale_16m"

TRAIN_CHARS = 16_000_000
DEV_WINDOWS = [
    (257_200_000, 9600),
    (258_300_000, 9600),
    (259_100_000, 9600),
]
ROLLOUT_OFFSET = 259_050_000
ROLLOUT_LEN = 36_000

ARMS = {
    "base_1x64_t96": dict(fw_heads=1, fw_dim=64, fw_slow_heads=0, bptt_len=96, batch_streams=256),
    "base_1x64_t192": dict(fw_heads=1, fw_dim=64, fw_slow_heads=0, bptt_len=192, batch_streams=128),
    "s1_4x32_t192": dict(fw_heads=4, fw_dim=128, fw_slow_heads=2, bptt_len=192, batch_streams=128),
    "s1_4x48_t96": dict(fw_heads=4, fw_dim=192, fw_slow_heads=2, bptt_len=96, batch_streams=256),
    "s1_4x48_t192": dict(fw_heads=4, fw_dim=192, fw_slow_heads=2, bptt_len=192, batch_streams=128),
}


def read_corpus_slices(spans: list[tuple[int, int]]) -> dict[int, str]:
    needed = sorted(set(spans))
    out: dict[int, str] = {}
    pos = 0
    with open(CORPUS, "r", encoding="utf-8", errors="replace") as f:
        for offset, length in needed:
            while pos < offset:
                chunk = f.read(min(offset - pos, 16_000_000))
                if not chunk:
                    raise RuntimeError(f"Corpus ended before {offset:,}")
                pos += len(chunk)
            txt = f.read(length)
            pos += len(txt)
            out[offset] = txt
    return out


def encode_text(text: str, vocab: dict[str, int]) -> np.ndarray:
    vget = vocab.get
    return np.fromiter((vget(ch, 0) for ch in text), dtype=np.int32, count=len(text))


def evaluate_ssm_scopes(
    model: LearnableStateSpacePolicy,
    windows: list[tuple[int, np.ndarray, np.ndarray]],
    rare_tokens: set[int],
) -> dict:
    total_n = 0
    total_nll = 0.0
    total_t1 = 0
    total_t8 = 0
    scopes = {
        "gap97_192": [0, 0.0, 0, 0],
        "gap193_384": [0, 0.0, 0, 0],
        "rare97_192": [0, 0.0, 0, 0],
        "rare193_384": [0, 0.0, 0, 0],
    }

    for _, toks, chks in windows:
        model.reset_state()
        last_seen: dict[int, int] = {}
        n = len(toks)
        for t in range(n - 1):
            tok = int(toks[t])
            chk = int(chks[t]) if chks is not None else 0
            st = model.observe(tok, chunk_id=chk, source="external")
            tgt = int(toks[t + 1])
            if tgt <= 0 or tgt >= model.vocab_size:
                last_seen[tok] = t
                continue
            vec = model._effective_readout_vec(st, self_mode=False)
            logits = (vec @ model.W_out_ + model.b_out_).astype(np.float32)
            logits[0] = -1e9
            mx = float(np.max(logits))
            exps = np.exp(np.clip(logits - mx, -30.0, 0.0))
            denom = float(np.sum(exps))
            prob = float(exps[tgt] / max(denom, 1e-12))
            nll = -math.log(max(prob, 1e-12))
            top8 = np.argpartition(logits, -8)[-8:]
            t1 = int(int(np.argmax(logits)) == tgt)
            t8 = int(tgt in top8)

            total_n += 1
            total_nll += nll
            total_t1 += t1
            total_t8 += t8

            prev = last_seen.get(tgt)
            if prev is not None:
                gap = (t + 1) - prev
                if 97 <= gap <= 192:
                    s = scopes["gap97_192"]
                    s[0] += 1; s[1] += nll; s[2] += t1; s[3] += t8
                    if tgt in rare_tokens:
                        sr = scopes["rare97_192"]
                        sr[0] += 1; sr[1] += nll; sr[2] += t1; sr[3] += t8
                elif 193 <= gap <= 384:
                    s = scopes["gap193_384"]
                    s[0] += 1; s[1] += nll; s[2] += t1; s[3] += t8
                    if tgt in rare_tokens:
                        sr = scopes["rare193_384"]
                        sr[0] += 1; sr[1] += nll; sr[2] += t1; sr[3] += t8
            last_seen[tok] = t

    out = {
        "all": {
            "n": total_n,
            "ce": total_nll / max(total_n, 1),
            "ppl": math.exp(total_nll / max(total_n, 1)),
            "top1": total_t1 / max(total_n, 1),
            "top8": total_t8 / max(total_n, 1),
        }
    }
    for k, (cn, cnll, ct1, ct8) in scopes.items():
        out[k] = {
            "n": cn,
            "ce": (cnll / cn) if cn else None,
            "ppl": math.exp(cnll / cn) if cn else None,
            "top1": (ct1 / cn) if cn else None,
            "top8": (ct8 / cn) if cn else None,
        }
    return out


def ngram_rep_rate(seq: list[int], n_g: int = 3) -> float:
    if len(seq) < n_g:
        return 0.0
    grams = [tuple(seq[i : i + n_g]) for i in range(len(seq) - n_g + 1)]
    return 1.0 - (len(set(grams)) / float(max(len(grams), 1)))


def extract_episodic_prompts(text: str, n_prompts: int = 12) -> list[tuple[str, str]]:
    prompts: list[tuple[str, str]] = []
    step = max(len(text) // (n_prompts + 2), 800)
    pos = 600
    while len(prompts) < n_prompts and pos + 120 < len(text):
        prompt = text[pos - 500 : pos]
        # pick a 2-char content target from the prompt that appears in the next 100 chars or vice versa
        ref = text[pos : pos + 100]
        target = ""
        for j in range(len(ref) - 2):
            bg = ref[j : j + 2]
            if all("\u4e00" <= c <= "\u9fff" for c in bg) and bg in prompt[:400]:
                target = bg
                break
        if target:
            prompts.append((prompt, target))
            pos += step
        else:
            pos += 250
    return prompts


def evaluate_ssm_rollouts(
    model: LearnableStateSpacePolicy,
    vocab: dict[str, int],
    cm,
    prompts: list[tuple[str, str]],
    seeds: tuple[int, ...] = (101, 202),
    gen_len: int = 100,
    temp: float = 0.65,
) -> dict:
    hits = 0
    total = 0
    rep_rates = []
    for p_idx, (p_txt, target) in enumerate(prompts):
        p_toks = encode_text(p_txt, vocab)
        p_chks = cm.match_stream_chunks(p_toks) if hasattr(cm, "match_stream_chunks") else None
        for seed in seeds:
            rng = np.random.default_rng(seed + p_idx * 17)
            model.reset_state()
            st = model.state
            for t in range(len(p_toks)):
                chk = int(p_chks[t]) if p_chks is not None else 0
                st = model.observe(int(p_toks[t]), chunk_id=chk, source="external")
            model.pin_macro_anchor()
            gen: list[int] = []
            hist = list(int(x) for x in p_toks[-16:])
            for _ in range(gen_len):
                vec = model._effective_readout_vec(st, self_mode=True)
                logits = (vec @ model.W_out_ + model.b_out_).astype(np.float32)
                logits[0] = -1e9
                scaled = logits / temp
                scaled -= np.max(scaled)
                probs = np.exp(np.clip(scaled, -30.0, 0.0))
                probs /= np.sum(probs)
                nxt = int(rng.choice(len(probs), p=probs))
                gen.append(nxt)
                hist.append(nxt)
                chk = 0
                if hasattr(cm, "committed_chunk_id"):
                    chk = int(cm.committed_chunk_id(hist))
                st = model.observe(nxt, chunk_id=chk, source="self")
            rep_rates.append(ngram_rep_rate(gen, 3))
            # Check target match via token sequence
            tgt_toks = list(encode_text(target, vocab))
            matched = any(gen[j : j + len(tgt_toks)] == tgt_toks for j in range(len(gen) - len(tgt_toks) + 1))
            hits += int(matched)
            total += 1
    return {
        "hits": hits,
        "total": total,
        "hit_rate": hits / max(total, 1),
        "mean_3gram_rep": float(np.mean(rep_rates)) if rep_rates else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", default=list(ARMS.keys()))
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print(f"Loading base vocab & HierarchicalChunkMemory from {BASE_BUNDLE} ...", flush=True)
    bundle = StructuralSubstrateBundle.load(str(BASE_BUNDLE))
    vocab = dict(bundle.vocab)
    cm = bundle.chunk_memory
    c_vocab = int(bundle.stateful_policy.chunk_vocab_size)
    hidden_dim = int(bundle.stateful_policy.hidden_dim)
    embed_dim = int(bundle.stateful_policy.embed_dim)
    num_layers = int(bundle.stateful_policy.num_layers)
    del bundle
    gc.collect()

    spans = [(0, TRAIN_CHARS), (ROLLOUT_OFFSET, ROLLOUT_LEN)] + DEV_WINDOWS
    raw = read_corpus_slices(spans)
    train_toks = encode_text(raw[0], vocab)
    train_chks = cm.match_stream_chunks(train_toks)
    chunk_hit = float(np.mean(train_chks > 0)) * 100.0

    # Rare tokens = bottom 50% by frequency in [0, 16M) among valid non-UNK tokens
    counts = Counter(int(x) for x in train_toks if x > 0)
    sorted_toks = [tok for tok, _ in counts.most_common()]
    rare_tokens = set(sorted_toks[len(sorted_toks) // 2 :])

    dev_windows = []
    for off, _ in DEV_WINDOWS:
        dtoks = encode_text(raw[off], vocab)
        dchks = cm.match_stream_chunks(dtoks)
        dev_windows.append((off, dtoks, dchks))

    prompts = extract_episodic_prompts(raw[ROLLOUT_OFFSET], n_prompts=12)
    del raw
    gc.collect()

    print(
        f"Data ready [{time.perf_counter()-t0:.1f}s] | train={len(train_toks):,} chunk_hit={chunk_hit:.2f}% "
        f"prompts={len(prompts)} RSS={current_rss_bytes()/(1024**2):.1f} MB",
        flush=True,
    )

    summary_path = OUT_DIR / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    for arm_name in args.arms:
        cfg = ARMS[arm_name]
        print(f"\n=== TRAIN {arm_name}: {cfg} ===", flush=True)
        model = LearnableStateSpacePolicy(
            vocab_size=len(vocab),
            embed_dim=embed_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            fw_dim=cfg["fw_dim"],
            fw_heads=cfg["fw_heads"],
            fw_slow_heads=cfg["fw_slow_heads"],
            chunk_vocab_size=c_vocab,
            bptt_len=cfg["bptt_len"],
            batch_streams=cfg["batch_streams"],
            lr=0.0012,
            min_lr_ratio=0.1,
            use_gpu=True,
            seed=42,
        )
        t_fit = time.perf_counter()
        model.fit_stream(train_toks, chunk_ids=train_chks, epochs=1, log_every=50)
        fit_sec = time.perf_counter() - t_fit
        ktok_s = model.total_tokens_trained / max(fit_sec, 1e-6) / 1000.0
        vram_mb = model.vram_allocated_mb
        model.close_gpu()

        # Inspect learned fast-weight gate medians
        bq = model.b_qvg_.reshape(model.fw_heads, -1)[:, -3:]
        floor, span = model._fw_gate_params()
        sig = 1.0 / (1.0 + np.exp(-bq))
        lam_bias = (floor + span * sig[:, 0]).tolist()

        print(f"Trained {arm_name} in {fit_sec:.1f}s ({ktok_s:.1f} ktok/s, VRAM={vram_mb} MB)", flush=True)
        scopes = evaluate_ssm_scopes(model, dev_windows, rare_tokens)
        rollouts = evaluate_ssm_rollouts(model, vocab, cm, prompts)

        ckpt = OUT_DIR / f"{arm_name}.pkl.gz"
        with gzip.open(ckpt, "wb", compresslevel=3) as f:
            pickle.dump(model, f)

        summary[arm_name] = {
            "config": cfg,
            "train_sec": round(fit_sec, 2),
            "ktok_s": round(ktok_s, 2),
            "vram_mb": vram_mb,
            "lam_bias": [round(x, 5) for x in lam_bias],
            "scopes": scopes,
            "rollouts": rollouts,
        }
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"RESULT {arm_name}: all_ppl={scopes['all']['ppl']:.3f} top1={scopes['all']['top1']*100:.2f}% "
            f"top8={scopes['all']['top8']*100:.2f}% | gap97_192_ppl={scopes['gap97_192']['ppl']:.3f} "
            f"gap193_384_ppl={scopes['gap193_384']['ppl']:.3f} | "
            f"rollout_hits={rollouts['hits']}/{rollouts['total']} rep3={rollouts['mean_3gram_rep']*100:.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
