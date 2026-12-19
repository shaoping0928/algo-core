"""P0-2 (Shared-KV Speedup) & P0-3 (Residual-over-Base + Unsupervised Chunking)
on frozen real_zh_v1 Chinese corpora (``stories`` and ``c3``).

Strictly read-only wrt ``results/real_zh_v1/*/model.pkl`` and ``heads.pkl``.
Zero test-set usage: evaluates strictly on held-out ``val`` with paired
document-level 95% bootstrap CIs.
"""
from __future__ import annotations

import json
from pathlib import Path
import pickle
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REAL_ZH = ROOT / "results" / "real_zh_v1"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(REAL_ZH) not in sys.path:
    sys.path.insert(0, str(REAL_ZH))

from core.arch.memory_tree_qkv import (
    MemoryTreeQKV,
    MemoryTreeQKVConfig,
    segment_token_stream,
)
from core.arch.symbol_chunker import ChunkerConfig, UnsupervisedSymbolChunker
from fit_heads import Pack, load_task  # noqa: E402
from residual_controls import paired  # noqa: E402
import probes.wiki_zhihu_text_probe as wiki  # noqa: E402

OUT_JSON = ROOT / "results" / "structured_text" / "memory_tree_real_zh_probe.json"


def _split_pack_logits(pack: Pack) -> List[np.ndarray]:
    """Slice concatenated Pack.logits back into per-document arrays."""
    out: List[np.ndarray] = []
    start = 0
    for a in pack.docs:
        end = start + len(a) - 1
        out.append(pack.logits[start:end].astype(np.float64))
        start = end
    return out


def _eval_pack_probs(
    model: MemoryTreeQKV, pack: Pack, *, coarse_k: int | None = None,
) -> np.ndarray:
    """Run read-only shared-KV document prediction aligned 1-to-1 with Pack.logits."""
    base_probs = wiki._softmax(pack.logits).astype(np.float64)
    out = base_probs.copy()
    doc_logits = _split_pack_logits(pack)
    start = 0
    for a, b_log in zip(pack.docs, doc_logits):
        end = start + len(a) - 1
        probs, q_pos = model.predict_document_probs(a, base_logits=b_log, coarse_k=coarse_k)
        if len(q_pos) > 0:
            out[start + q_pos] = probs
        start = end
    return out


def _apply_full_stack(
    pack: Pack, h: dict, base_probs_or_logits: np.ndarray, *, is_probs: bool,
) -> np.ndarray:
    """Apply frozen real_zh_v1 local context + ContextCopyHead pipeline."""
    p0 = base_probs_or_logits if is_probs else wiki._softmax(base_probs_or_logits)
    probs = (1.0 - h["ft"]) * p0 + h["ft"] * pack.ctx
    if h["fullcopy"].active_rules:
        start = 0
        for a in pack.docs:
            end = start + len(a) - 1
            probs[start:end] = h["fullcopy"].apply_stream_probs(a, probs[start:end])
            start = end
    return probs


def benchmark_shared_kv_speedup() -> Dict[str, float]:
    """Measure exact wall-clock speedup of Shared-KV fit_documents vs per-position fit_examples."""
    print("=== P0-2: Shared-KV Document Speedup Benchmark (stories) ===", flush=True)
    _, vocab, _, _, docs = load_task("stories")
    b_ids = tuple(i for i, ch in enumerate(vocab) if ch in ("。", "？", "！", "\n"))
    sample_docs = docs["train"][:10]  # ~2,500 chars across 10 docs

    # Build equivalent per-position examples
    per_pos = []
    for d in sample_docs:
        raw_segs = segment_token_stream(d, boundary_ids=b_ids, chunk_size=24)
        segs = [s[st : st + 24] for s in raw_segs for st in range(0, len(s), 24)]
        pos = 0
        for p_idx, seg in enumerate(segs):
            prior = [s.tolist() for s in segs[max(0, p_idx - 16) : p_idx]]
            for loc in range(len(seg)):
                g_t = pos + loc
                if g_t < len(d) - 1 and int(d[g_t + 1]) > 0:
                    per_pos.append((prior, seg[: loc + 1].tolist(), int(d[g_t + 1])))
            pos += len(seg)

    cfg = MemoryTreeQKVConfig(
        dim=32, num_heads=4, num_hops=2, max_segment_len=24, chunk_size=24,
        boundary_ids=b_ids, passage_mode="structured", enable_prev_link=True,
        symmetric_qk=True, enable_pointer=True, max_prior_passages=16, seed=7,
    )
    m_old = MemoryTreeQKV(len(vocab), config=cfg)
    t0 = time.perf_counter()
    m_old.fit_examples(per_pos, epochs=1, batch_size=64)
    old_sec = time.perf_counter() - t0

    m_new = MemoryTreeQKV(len(vocab), config=cfg)
    t1 = time.perf_counter()
    m_new.fit_documents(sample_docs, epochs=1, docs_per_step=4)
    new_sec = time.perf_counter() - t1

    speedup = old_sec / max(new_sec, 1e-6)
    res = {
        "tokens": len(per_pos),
        "per_position_sec": round(old_sec, 3),
        "shared_kv_sec": round(new_sec, 3),
        "speedup_x": round(speedup, 2),
        "shared_kv_tok_per_sec": round(len(per_pos) / max(new_sec, 1e-6), 1),
    }
    print(
        f"  {res['tokens']} tokens (1 epoch): per-position={res['per_position_sec']}s "
        f"vs shared-KV={res['shared_kv_sec']}s -> {res['speedup_x']}x faster ({res['shared_kv_tok_per_sec']} tok/s)",
        flush=True,
    )
    return res


def run_residual_and_chunking_audit() -> Dict[str, object]:
    print("\n=== P0-3: Residual-over-Base MemoryTreeQKV + Unsupervised Chunking (stories & c3) ===", flush=True)
    results: Dict[str, object] = {}

    for task in ("stories", "c3"):
        out_dir, vocab, w, _, docs = load_task(task)
        with (out_dir / "heads.pkl").open("rb") as f:
            h = pickle.load(f)
        for a in docs["train"]:
            w.context_features.fit(a)

        b_ids = tuple(i for i, ch in enumerate(vocab) if ch in ("。", "？", "！", "\n"))
        if task == "stories":
            tr_docs = docs["train"]
            dev_docs = docs["discovery"]
            va_docs = docs["val"]
            epochs = 12
            docs_per_step = 4
        else:
            # On c3, use strictly out-of-sample discovery split (600 docs = ~38k chars) to avoid
            # any in-sample bias from frozen model.pkl, validate stopping on discovery[600:], eval on val!
            tr_docs = docs["discovery"][:600]
            dev_docs = docs["discovery"][600:]
            va_docs = docs["val"]
            epochs = 8
            docs_per_step = 16

        tr_pack = Pack(w, tr_docs, False)
        dev_pack = Pack(w, dev_docs, False)
        va_pack = Pack(w, va_docs, True)
        tr_base_logits = _split_pack_logits(tr_pack)

        # ---- A. Unsupervised Symbol Chunking diagnostics (strictly train-only!) ----
        chunker = UnsupervisedSymbolChunker(
            len(vocab),
            ChunkerConfig(max_merges=256, min_pair_count=10, max_chunk_len=4, stop_ids=b_ids),
        ).fit(tr_docs).freeze()
        raw_va_len = sum(len(a) for a in va_docs)
        chk_va_docs = [chunker.encode(a) for a in va_docs]
        chk_va_len = sum(len(a) for a in chk_va_docs)
        comp_ratio = raw_va_len / max(chk_va_len, 1)
        top_chunks = chunker.describe_top_chunks(vocab, limit=18)

        # Compare standalone MemoryTreeQKV on chunked stream vs raw char stream (exact bits-per-char!)
        chk_tr_docs = [chunker.encode(a) for a in tr_docs[: min(len(tr_docs), 200)]]
        chk_va_sub = chk_va_docs[: min(len(chk_va_docs), 120)]
        raw_va_sub = va_docs[: min(len(va_docs), 120)]
        raw_tr_sub = tr_docs[: min(len(tr_docs), 200)]

        cfg_raw_sa = MemoryTreeQKVConfig(
            dim=32, num_heads=4, num_hops=2, max_segment_len=24, chunk_size=24,
            boundary_ids=b_ids, passage_mode="structured", enable_prev_link=True,
            symmetric_qk=True, enable_pointer=False, lr=0.005, weight_decay=1e-3, seed=7,
        )
        m_raw_sa = MemoryTreeQKV(len(vocab), config=cfg_raw_sa)
        m_raw_sa.fit_documents(raw_tr_sub, epochs=6, docs_per_step=8)
        raw_nll_sum, raw_cnt = 0.0, 0
        for a in raw_va_sub:
            pr, qp = m_raw_sa.predict_document_probs(a)
            if len(qp):
                yy = np.asarray(a, dtype=np.int64)[qp + 1]
                raw_nll_sum += float(-np.sum(np.log(np.maximum(pr[np.arange(len(qp)), yy], 1e-12))))
                raw_cnt += len(qp)

        cfg_chk_sa = MemoryTreeQKVConfig(
            dim=32, num_heads=4, num_hops=2, max_segment_len=16, chunk_size=16,
            boundary_ids=b_ids, passage_mode="structured", enable_prev_link=True,
            symmetric_qk=True, enable_pointer=False, lr=0.005, weight_decay=1e-3, seed=7,
        )
        m_chk_sa = MemoryTreeQKV(chunker.vocab_size, config=cfg_chk_sa)
        m_chk_sa.fit_documents(chk_tr_docs, epochs=6, docs_per_step=8)
        chk_nll_sum, chk_char_cnt = 0.0, 0
        for a_chk in chk_va_sub:
            pr, qp = m_chk_sa.predict_document_probs(a_chk)
            if len(qp):
                yy = np.asarray(a_chk, dtype=np.int64)[qp + 1]
                chk_nll_sum += float(-np.sum(np.log(np.maximum(pr[np.arange(len(qp)), yy], 1e-12))))
                # Normalize by exact number of predicted atomic characters!
                chk_char_cnt += sum(len(chunker.id_to_atoms[int(c)]) for c in yy)

        raw_bpc = raw_nll_sum / max(raw_cnt, 1)
        chk_bpc = chk_nll_sum / max(chk_char_cnt, 1)

        # ---- B. Residual-over-Base MemoryTreeQKV (P0-1 + P0-2 + P0-3 full stack!) ----
        cfg_res = MemoryTreeQKVConfig(
            dim=32, num_heads=4, num_hops=2, max_segment_len=24, chunk_size=24,
            boundary_ids=b_ids, passage_mode="structured", enable_prev_link=True,
            symmetric_qk=True, enable_pointer=True, pointer_aux_weight=0.0,
            residual_zero_init=True, max_prior_passages=16,
            lr=0.003, weight_decay=2e-3, seed=7,
        )
        m_res = MemoryTreeQKV(len(vocab), config=cfg_res)
        # Start pointer gate conservatively low (~0.05) so residual starts strictly near frozen base
        m_res.params["b_ptr_gate"][0] = -3.0

        t0 = time.perf_counter()
        best_dev_nll = float("inf")
        best_params = None
        dev_base_p = wiki._softmax(dev_pack.logits)
        dev_y = dev_pack.stream[1:]
        dev_valid = dev_y > 0
        base_dev_nll = float(-np.mean(np.log(np.maximum(dev_base_p[dev_valid, dev_y[dev_valid]], 1e-12))))

        for ep in range(epochs):
            lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * ep / max(epochs - 1, 1)))
            m_res.fit_documents(
                tr_docs, base_logits_list=tr_base_logits,
                epochs=1, docs_per_step=docs_per_step, seed=7 + ep, cosine_lr=False,
            )
            # Check dev NLL for clean early stopping (never peeking at val!)
            dev_p = _eval_pack_probs(m_res, dev_pack)
            dev_nll = float(-np.mean(np.log(np.maximum(dev_p[dev_valid, dev_y[dev_valid]], 1e-12))))
            if dev_nll < best_dev_nll:
                best_dev_nll = dev_nll
                best_params = {k: v.copy() for k, v in m_res.params.items()}
        train_sec = time.perf_counter() - t0
        if best_params is not None:
            m_res.params = best_params

        # Strict read-only evaluation on untouched val!
        va_base_p = wiki._softmax(va_pack.logits)
        va_tree_p = _eval_pack_probs(m_res, va_pack)
        va_tree_k4_p = _eval_pack_probs(m_res, va_pack, coarse_k=4)

        va_full_base = _apply_full_stack(va_pack, h, va_base_p, is_probs=True)
        va_full_tree = _apply_full_stack(va_pack, h, va_tree_p, is_probs=True)

        vs_rc = paired(va_pack, va_base_p, va_tree_p)
        vs_rc_k4 = paired(va_pack, va_base_p, va_tree_k4_p)
        vs_full = paired(va_pack, va_full_base, va_full_tree)

        def nll_of(p_mat: np.ndarray) -> float:
            y_v = va_pack.stream[1:]
            m_v = y_v > 0
            return round(float(-np.mean(np.log(np.maximum(p_mat[m_v, y_v[m_v]], 1e-12)))), 5)

        row = {
            "train_docs": len(tr_docs),
            "train_chars": int(len(tr_pack.stream) - 1),
            "val_docs": len(va_docs),
            "val_chars": int(len(va_pack.stream) - 1),
            "train_sec": round(train_sec, 1),
            "dev_nll_base_to_best": [round(base_dev_nll, 5), round(best_dev_nll, 5)],
            "chunking": {
                "merges": len(chunker.merges),
                "compression_ratio": round(comp_ratio, 3),
                "top_discovered_chunks": top_chunks,
                "standalone_raw_char_nll": round(raw_bpc, 4),
                "standalone_chunk_equiv_char_nll": round(chk_bpc, 4),
                "chunk_nll_gain": round(raw_bpc - chk_bpc, 4),
            },
            "val_vs_frozen_RC": {
                "base_nll": nll_of(va_base_p),
                "tree_nll": nll_of(va_tree_p),
                "gain": round(float(vs_rc["gain"]), 5),
                "ci95": [round(float(x), 5) for x in vs_rc["ci"]],
                "net_hits": int(vs_rc["hit_change"]),
                "ci_top1": [round(float(x), 5) for x in vs_rc["ci_top1"]],
            },
            "val_vs_frozen_RC_coarseK4": {
                "gain": round(float(vs_rc_k4["gain"]), 5),
                "ci95": [round(float(x), 5) for x in vs_rc_k4["ci"]],
                "net_hits": int(vs_rc_k4["hit_change"]),
            },
            "val_vs_full_real_zh_stack": {
                "full_base_nll": nll_of(va_full_base),
                "full_plus_tree_nll": nll_of(va_full_tree),
                "gain": round(float(vs_full["gain"]), 5),
                "ci95": [round(float(x), 5) for x in vs_full["ci"]],
                "net_hits": int(vs_full["hit_change"]),
                "ci_top1": [round(float(x), 5) for x in vs_full["ci_top1"]],
            },
        }
        results[task] = row
        print(
            f"\n  [{task}] ({row['train_sec']}s on {row['train_chars']} chars, val={row['val_docs']} docs/{row['val_chars']} chars)",
            flush=True,
        )
        print(
            f"    Chunker: {row['chunking']['merges']} merges, ratio={row['chunking']['compression_ratio']}x, "
            f"equiv_char_NLL: raw={row['chunking']['standalone_raw_char_nll']} -> chunk={row['chunking']['standalone_chunk_equiv_char_nll']} "
            f"(gain={row['chunking']['chunk_nll_gain']:+.4f})",
            flush=True,
        )
        print(f"    Top chunks: {top_chunks[:12]}", flush=True)
        print(
            f"    Residual vs Frozen RC      : NLL {row['val_vs_frozen_RC']['base_nll']} -> {row['val_vs_frozen_RC']['tree_nll']} "
            f"(gain={row['val_vs_frozen_RC']['gain']:+.5f}, CI={row['val_vs_frozen_RC']['ci95']}, net_hits={row['val_vs_frozen_RC']['net_hits']:+d})",
            flush=True,
        )
        print(
            f"    Residual vs Frozen RC (k=4): gain={row['val_vs_frozen_RC_coarseK4']['gain']:+.5f}, "
            f"CI={row['val_vs_frozen_RC_coarseK4']['ci95']}, net_hits={row['val_vs_frozen_RC_coarseK4']['net_hits']:+d}",
            flush=True,
        )
        print(
            f"    On top of FULL stack (RC+Ctx+Copy): NLL {row['val_vs_full_real_zh_stack']['full_base_nll']} -> {row['val_vs_full_real_zh_stack']['full_plus_tree_nll']} "
            f"(gain={row['val_vs_full_real_zh_stack']['gain']:+.5f}, CI={row['val_vs_full_real_zh_stack']['ci95']}, net_hits={row['val_vs_full_real_zh_stack']['net_hits']:+d})",
            flush=True,
        )
    return results


def main() -> None:
    t0 = time.perf_counter()
    p02 = benchmark_shared_kv_speedup()
    p03 = run_residual_and_chunking_audit()
    report = {"p02_speedup": p02, "p03_real_zh": p03, "elapsed_sec": round(time.perf_counter() - t0, 1)}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to {OUT_JSON} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
