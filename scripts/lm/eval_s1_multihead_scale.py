"""Compare fast-weight configurations from scratch with identical V=4096 vocab and DualChunk.

Arms match at 24,576 positions per step. Train on [0, 16M) by default or
select [0, 64M) with --train-chars 64000000 and a separate --out-dir.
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
    "s1_4x48_t96_top_down": dict(fw_heads=4, fw_dim=192, fw_slow_heads=2, bptt_len=96, batch_streams=256, top_down_rank=32),
    "base_1x64_t96_ffn1024": dict(fw_heads=1, fw_dim=64, fw_slow_heads=0, bptt_len=96, batch_streams=256, ffn_dim=1024),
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


def live_chunk_ids(aligned: np.ndarray, vocab_size: int) -> np.ndarray:
    """Translate local embedding indices into unit IDs accepted by observe()."""
    return np.where(aligned > 0, aligned + vocab_size - 1, 0)


def evaluate_ssm_scopes(
    model: LearnableStateSpacePolicy,
    windows: list[tuple[int, np.ndarray, np.ndarray]],
    rare_tokens: set[int],
    blocks: list | None = None,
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

    for offset, toks, chks in windows:
        model.reset_state()
        if chks is not None:
            chks = live_chunk_ids(chks, model.vocab_size)
        last_seen: dict[int, int] = {}
        n = len(toks)
        # Keep the recurrence sequential and score its readouts in small GEMMs.
        readouts = np.empty((n - 1, model.hidden_dim), dtype=np.float32)
        for t in range(n - 1):
            tok = int(toks[t])
            chk = int(chks[t]) if chks is not None else 0
            st = model.observe(tok, chunk_id=chk, source="external")
            readouts[t] = model._effective_readout_vec(st, self_mode=False)
        scores = np.empty(n - 1, dtype=np.float64)
        first = np.empty(n - 1, dtype=bool)
        eight = np.empty(n - 1, dtype=bool)
        for start in range(0, n - 1, 256):
            stop = min(start + 256, n - 1)
            targets = toks[start + 1:stop + 1]
            logits = readouts[start:stop] @ model.W_out_ + model.b_out_
            logits[:, 0] = -1e9
            peaks = logits.max(axis=1, keepdims=True)
            exps = np.exp(np.clip(logits - peaks, -30.0, 0.0))
            probability = exps[np.arange(len(targets)), targets] / exps.sum(axis=1)
            scores[start:stop] = -np.log(np.maximum(probability, 1e-12))
            first[start:stop] = logits.argmax(axis=1) == targets
            eight[start:stop] = np.any(np.argpartition(logits, -8, axis=1)[:, -8:] == targets[:, None], axis=1)
        for t, tok in enumerate(toks[:-1]):
            tgt = int(toks[t + 1])
            last_seen[int(tok)] = t
            if tgt <= 0 or tgt >= model.vocab_size:
                continue
            nll, t1, t8 = float(scores[t]), int(first[t]), int(eight[t])
            prev = last_seen.get(tgt)
            gap = (t + 1) - prev if prev is not None else -1
            if blocks is not None:
                blocks.append((offset, t // 256, t, nll, gap, t8))

            total_n += 1
            total_nll += nll
            total_t1 += t1
            total_t8 += t8

            if prev is not None:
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


def compare_arms(out_dir: Path, baseline_name: str, candidate_name: str, report_name: str) -> None:
    """Pair loss by position and resample 256-character blocks within each window."""
    paths = [out_dir / f"{arm}_nll.npy" for arm in (baseline_name, candidate_name)]
    if not all(path.exists() for path in paths):
        return
    baseline, candidate = (np.load(path) for path in paths)
    if not np.array_equal(baseline[:, [0, 1, 2, 4]], candidate[:, [0, 1, 2, 4]]):
        raise ValueError("Paired development positions differ between the two arms")
    delta = candidate[:, 3] - baseline[:, 3]
    delta_top8 = candidate[:, 5] - baseline[:, 5]
    gap = baseline[:, 4]
    rng = np.random.default_rng(42)
    report = {}
    for scope, selected in (("all", np.ones(len(gap), dtype=bool)),
                            ("gap97_192", (97 <= gap) & (gap <= 192)),
                            ("gap193_384", (193 <= gap) & (gap <= 384))):
        sampled_sum = np.zeros(5000)
        sampled_hits = np.zeros(5000)
        sampled_n = np.zeros(5000)
        windows = {}
        for offset in np.unique(baseline[:, 0]):
            within = baseline[:, 0] == offset
            rows = within & selected
            block = baseline[rows, 1].astype(int)
            n_blocks = int(baseline[within, 1].max()) + 1
            sums = np.bincount(block, weights=delta[rows], minlength=n_blocks)
            hits = np.bincount(block, weights=delta_top8[rows], minlength=n_blocks)
            counts = np.bincount(block, minlength=n_blocks)
            draws = rng.integers(n_blocks, size=(len(sampled_sum), n_blocks))
            sum_draws, n_draws = sums[draws].sum(1), counts[draws].sum(1)
            hit_draws = hits[draws].sum(1)
            sampled_sum += sum_draws
            sampled_hits += hit_draws
            sampled_n += n_draws
            windows[str(int(offset))] = {
                "delta_nll": float(delta[rows].mean()) if rows.any() else None,
                "delta_top8": float(delta_top8[rows].mean()) if rows.any() else None,
                "ci95": np.quantile(sum_draws[n_draws > 0] / n_draws[n_draws > 0], [0.025, 0.975]).tolist()
                if np.any(n_draws) else None,
            }
        report[scope] = {
            "n": int(selected.sum()),
            "delta_nll": float(delta[selected].mean()) if selected.any() else None,
            "ci95": np.quantile(sampled_sum[sampled_n > 0] / sampled_n[sampled_n > 0], [0.025, 0.975]).tolist()
            if np.any(sampled_n) else None,
            "delta_top8": float(delta_top8[selected].mean()) if selected.any() else None,
            "top8_ci95": np.quantile(sampled_hits[sampled_n > 0] / sampled_n[sampled_n > 0], [0.025, 0.975]).tolist()
            if np.any(sampled_n) else None,
            "windows": windows,
        }
    (out_dir / report_name).write_text(json.dumps(report, indent=2), encoding="utf-8")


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
    outputs: list | None = None,
) -> dict:
    hits = 0
    total = 0
    rep_rates = []
    symbols = {index: symbol for symbol, index in vocab.items()} if outputs is not None else {}
    for p_idx, (p_txt, target) in enumerate(prompts):
        p_toks = encode_text(p_txt, vocab)
        p_chks = (live_chunk_ids(cm.match_stream_chunks(p_toks), model.vocab_size)
                  if hasattr(cm, "match_stream_chunks") else None)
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
            matched = bool(tgt_toks) and any(
                gen[j : j + len(tgt_toks)] == tgt_toks for j in range(len(gen) - len(tgt_toks) + 1)
            )
            hits += int(matched)
            total += 1
            if outputs is not None:
                outputs.append({"prompt": p_txt, "target": target, "seed": seed,
                                "text": "".join(symbols.get(i, "�") for i in gen),
                                "hit": matched, "repeat_3gram": rep_rates[-1]})
    return {
        "hits": hits,
        "total": total,
        "hit_rate": hits / max(total, 1),
        "mean_3gram_rep": float(np.mean(rep_rates)) if rep_rates else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    default_arms = [name for name, cfg in ARMS.items() if "top_down_rank" not in cfg and "ffn_dim" not in cfg]
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=default_arms)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--reuse", type=Path, help="Folder with existing arm checkpoints")
    parser.add_argument("--custom-prompts", type=Path, help="Prior comparison JSON with examples[].prompt")
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--train-chars", type=int, choices=(TRAIN_CHARS, 64_000_000), default=TRAIN_CHARS)
    parser.add_argument("--wide-sgemm", action="store_true", help="Use the 64x64 OpenCL tile where supported")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    if args.train_chars != TRAIN_CHARS and out_dir == OUT_DIR:
        parser.error("64M experiments require a separate --out-dir")
    out_dir.mkdir(parents=True, exist_ok=True)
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

    spans = [(0, args.train_chars), (ROLLOUT_OFFSET, ROLLOUT_LEN)] + DEV_WINDOWS
    raw = read_corpus_slices(spans)
    train_toks = encode_text(raw[0], vocab)
    train_chks = cm.match_stream_chunks(train_toks)
    chunk_hit = float(np.mean(train_chks > 0)) * 100.0

    # Rare tokens are the bottom half by training frequency among known tokens.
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

    summary_path = out_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    custom = []
    if args.custom_prompts:
        prior = json.loads(args.custom_prompts.read_text(encoding="utf-8"))
        custom = [(example["prompt"], "") for example in prior["examples"]]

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
            top_down_rank=cfg.get("top_down_rank", 0),
            ffn_dim=cfg.get("ffn_dim", 0),
            chunk_vocab_size=c_vocab,
            bptt_len=cfg["bptt_len"],
            batch_streams=cfg["batch_streams"],
            lr=0.0012,
            min_lr_ratio=0.1,
            use_gpu=True,
            seed=42,
        )
        fit_sec = ktok_s = None
        reusable = args.reuse / f"{arm_name}.pkl.gz" if args.reuse else None
        if reusable and reusable.is_file():
            with gzip.open(reusable, "rb") as f:
                model = pickle.load(f)
            tokens = cfg["bptt_len"] * cfg["batch_streams"]
            expected = ((args.train_chars // cfg["batch_streams"] - 1) // cfg["bptt_len"]) * tokens
            if model.total_tokens_trained != expected:
                raise ValueError(f"{reusable} trained on a different number of positions")
        else:
            t_fit = time.perf_counter()
            if args.require_gpu or args.wide_sgemm:
                model._init_stream_params(train_toks)
                if not model._ensure_gpu_trainer(model.batch_streams, model.bptt_len):
                    raise RuntimeError("OpenCL training is required for this run")
                if args.wide_sgemm and model._gpu._k_sgemm_wide is None:
                    raise RuntimeError("OpenCL 64x64 SGEMM is unavailable")
                model._gpu.wide_sgemm = args.wide_sgemm
            log_every = 50 if args.train_chars == TRAIN_CHARS else 250
            model.fit_stream(train_toks, chunk_ids=train_chks, epochs=1, log_every=log_every)
            fit_sec = time.perf_counter() - t_fit
            ktok_s = model.total_tokens_trained / max(fit_sec, 1e-6) / 1000.0
            with gzip.open(out_dir / f"{arm_name}.pkl.gz", "wb", compresslevel=3) as f:
                pickle.dump(model, f)
            print(f"Trained {arm_name} in {fit_sec:.1f}s ({ktok_s:.1f} ktok/s)", flush=True)
        vram_mb = model.vram_allocated_mb
        model.close_gpu()

        # Inspect learned fast-weight gate medians
        bq = model.b_qvg_.reshape(model.fw_heads, -1)[:, -3:]
        floor, span = model._fw_gate_params()
        sig = 1.0 / (1.0 + np.exp(-bq))
        lam_bias = (floor + span * sig[:, 0]).tolist()

        blocks, episodic, custom_outputs = [], [], []
        scopes = evaluate_ssm_scopes(model, dev_windows, rare_tokens, blocks)
        rollouts = evaluate_ssm_rollouts(model, vocab, cm, prompts, outputs=episodic)
        if custom:
            evaluate_ssm_rollouts(model, vocab, cm, custom, seeds=(101,), gen_len=80, outputs=custom_outputs)
        np.save(out_dir / f"{arm_name}_nll.npy", np.asarray(blocks, dtype=np.float64))
        (out_dir / f"{arm_name}_outputs.json").write_text(
            json.dumps({"episodic": episodic, "custom": custom_outputs}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        summary[arm_name] = {
            "config": cfg,
            "train_chars": args.train_chars,
            "train_positions": model.total_tokens_trained,
            "wide_sgemm": args.wide_sgemm if fit_sec is not None else None,
            "train_sec": round(fit_sec, 2) if fit_sec is not None else None,
            "ktok_s": round(ktok_s, 2) if ktok_s is not None else None,
            "checkpoint": str(reusable) if reusable and reusable.is_file() else str(out_dir / f"{arm_name}.pkl.gz"),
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
    if "s1_4x48_t96_top_down" in args.arms:
        compare_arms(out_dir, "s1_4x48_t96", "s1_4x48_t96_top_down", "paired_top_down.json")
    if "s1_4x48_t96" in args.arms or "base_1x64_t96" in args.arms:
        compare_arms(out_dir, "base_1x64_t96", "s1_4x48_t96", "paired_multihead.json")
    if "base_1x64_t96_ffn1024" in args.arms:
        compare_arms(out_dir, "base_1x64_t96", "base_1x64_t96_ffn1024", "paired_ffn.json")


if __name__ == "__main__":
    main()
