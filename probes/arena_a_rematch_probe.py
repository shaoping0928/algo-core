"""Arena A Rematch (CrossWOZ Multi-Turn Long Dialogues + 2x Length Extrapolation):

Tests the two exact fixes diagnosed from Arena A:
  1. ``include_prev_leaves=True`` (working-memory bridge across turn boundaries —
     eliminates amnesia right after ``\\n`` while keeping O(T*(2L+S+G)) linear scaling!)
  2. ``symmetric_qk=False`` (asymmetric QK restoring multi-layer induction heads)
  3. Proper optimizer step budget (``docs_per_step=4, epochs=5`` -> 1,125 AdamW steps
     for BOTH models equally, matching Arena B's ~1,200 tokens/step!).

Also reports standalone AND ``+ContextCopyHead`` (16 scalars, added symmetrically
to BOTH Transformer and DeepTree on a disjoint dev split) plus latency on 1,134-char docs.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Sequence
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REAL_ZH = ROOT / "results" / "real_zh_v1"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import core.arch.context_copy as cp_mod  # noqa: E402
from core.arch.context_copy import ContextCopyConfig, ContextCopyHead  # noqa: E402
from core.arch.memory_tree_qkv import MemoryTreeQKV, MemoryTreeQKVConfig  # noqa: E402
from probes.crosswoz_full_stack_scale_probe import (  # noqa: E402
    _eval_docs_probs,
    _load_jsonl,
    _long_range_repeat_mask,
    _paired_doc_ci,
)
from probes.memory_tree_vs_transformer_arena import (  # noqa: E402
    FlatCausalTransformer,
    _tree_eval_probs,
    _tree_generate,
    _tree_param_count,
)

OUT_JSON = ROOT / "results" / "structured_text" / "arena_a_rematch_probe.json"


def _fit_copy_on_dev(
    vocab: Sequence[str],
    dev_tr_docs: Sequence[np.ndarray],
    dev_tr_probs: Sequence[np.ndarray],
    dev_va_docs: Sequence[np.ndarray],
    dev_va_probs: Sequence[np.ndarray],
) -> ContextCopyHead:
    tr_s = np.concatenate([np.zeros(1, dtype=np.int32)] + [a[1:] for a in dev_tr_docs])
    va_s = np.concatenate([np.zeros(1, dtype=np.int32)] + [a[1:] for a in dev_va_docs])
    tr_p = np.vstack(dev_tr_probs).astype(np.float32)
    va_p = np.vstack(dev_va_probs).astype(np.float32)
    head = ContextCopyHead(
        vocab,
        ContextCopyConfig(suffix_orders=(1, 2, 3, 4), max_window=512, include_anchor_copy=False),
    )
    doc_map = {tr_s.tobytes(): dev_tr_docs, va_s.tobytes(): dev_va_docs}
    orig_ptr = cp_mod.PointerCopyRule.pointers_and_contexts

    def _doc_ptrs(rule, stream, profiler=None):
        dlist = doc_map.get(np.asarray(stream, dtype=np.int32).tobytes())
        if dlist is None:
            return orig_ptr(rule, stream, profiler)
        parts = [orig_ptr(rule, d, profiler) for d in dlist]
        return tuple(np.concatenate(x) for x in zip(*parts))

    with patch.object(cp_mod.PointerCopyRule, "pointers_and_contexts", _doc_ptrs):
        head.fit_and_validate(tr_s, tr_p, [(va_s, va_p)], validation_folds=2, from_logits=False)
    head.freeze()
    return head


def main() -> None:
    t_all = time.perf_counter()
    tr_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_train.jsonl")
    dev_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_dev.jsonl")
    te_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_test.jsonl")

    tr_short = [r["text"] for r in tr_rows if 100 <= len(r["text"]) <= 450]
    rng = np.random.default_rng(7)
    idx = rng.permutation(len(tr_short))[:900]
    tr_texts = [tr_short[i] for i in idx]

    dev_texts = [r["text"] for r in dev_rows[:120]]
    te_inlen = [r["text"] for r in te_rows if len(r["text"]) <= 450][:160]
    te_extrap = [r["text"] for r in te_rows if len(r["text"]) >= 520][:120]

    counts = Counter(c for t in tr_texts for c in t)
    vocab = ["<UNK>"] + [ch for ch, cnt in counts.most_common(1799) if cnt >= 2]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    b_ids = tuple(stoi[ch] for ch in ("。", "？", "！", "\n") if ch in stoi)

    tr_docs = [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in tr_texts]
    dev_docs = [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in dev_texts]
    te_in_docs = [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in te_inlen]
    te_ex_docs = [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in te_extrap]
    tr_chars = sum(len(a) for a in tr_docs)

    tree_cfg = MemoryTreeQKVConfig(
        dim=96, num_heads=4, num_hops=3, max_segment_len=28, chunk_size=28,
        boundary_ids=b_ids, passage_mode="structured", enable_prev_link=True,
        enable_local_attn=True, include_prev_leaves=True, deep_local_layers=True,
        symmetric_qk=False, enable_pointer=True, max_prior_passages=32,
        section_size=6, section_prior=0.5, dtype="float32", lr=0.003, weight_decay=1e-3, seed=7,
    )
    tree = MemoryTreeQKV(len(vocab), config=tree_cfg)
    tf = FlatCausalTransformer(
        len(vocab), dim=96, num_heads=4, num_layers=4, ff_mult=2,
        lr=0.003, weight_decay=1e-3, dtype="float32", seed=7,
    )
    print(
        f"Arena A Rematch | vocab={len(vocab)} | train={len(tr_docs)} docs ({tr_chars:,} chars, <=450) | "
        f"Params: DeepTree+PrevLeaves={_tree_param_count(tree):,} vs 4L-Transformer={tf.param_count():,}",
        flush=True,
    )

    epochs = 5
    dps = 4  # 900/4 * 5 = 1,125 AdamW updates (~1,220 tokens/step) for BOTH models!
    t0 = time.perf_counter()
    tree_hist = tree.fit_documents(tr_docs, epochs=epochs, docs_per_step=dps, num_workers=12, seed=7)
    tree_sec = time.perf_counter() - t0
    print(f"DeepTree+PrevLeaves trained {epochs} ep ({len(tr_docs)//dps*epochs} steps) in {tree_sec:.1f}s ({tr_chars * epochs / tree_sec:.0f} tok/s) | loss={[round(x, 4) for x in tree_hist]}", flush=True)

    t1 = time.perf_counter()
    tf_hist = tf.fit_documents(tr_docs, epochs=epochs, docs_per_step=dps, num_workers=12, seed=7)
    tf_sec = time.perf_counter() - t1
    print(f"4L-Transformer      trained {epochs} ep ({len(tr_docs)//dps*epochs} steps) in {tf_sec:.1f}s ({tr_chars * epochs / tf_sec:.0f} tok/s) | loss={[round(x, 4) for x in tf_hist]}", flush=True)

    # Inference timing + standalone probs
    t_ti = time.perf_counter()
    p_tree_in = _tree_eval_probs(tree, te_in_docs)
    tree_in_ms = (time.perf_counter() - t_ti) * 1000.0 / len(te_in_docs)

    t_fi = time.perf_counter()
    p_tf_in = [tf.predict_document_probs(a).astype(np.float64) for a in te_in_docs]
    tf_in_ms = (time.perf_counter() - t_fi) * 1000.0 / len(te_in_docs)

    t_te = time.perf_counter()
    p_tree_ex = _tree_eval_probs(tree, te_ex_docs)
    tree_ex_ms = (time.perf_counter() - t_te) * 1000.0 / len(te_ex_docs)

    t_fe = time.perf_counter()
    p_tf_ex = [tf.predict_document_probs(a).astype(np.float64) for a in te_ex_docs]
    tf_ex_ms = (time.perf_counter() - t_fe) * 1000.0 / len(te_ex_docs)

    # Symmetrically attach 16-scalar ContextCopyHead (fitted on disjoint dev_docs!) to BOTH
    p_tree_dev = _tree_eval_probs(tree, dev_docs)
    p_tf_dev = [tf.predict_document_probs(a).astype(np.float64) for a in dev_docs]
    copy_tree = _fit_copy_on_dev(vocab, dev_docs[:80], p_tree_dev[:80], dev_docs[80:], p_tree_dev[80:])
    copy_tf = _fit_copy_on_dev(vocab, dev_docs[:80], p_tf_dev[:80], dev_docs[80:], p_tf_dev[80:])

    p_tree_in_cp = [copy_tree.apply_stream_probs(a, p).astype(np.float64) for a, p in zip(te_in_docs, p_tree_in)]
    p_tf_in_cp = [copy_tf.apply_stream_probs(a, p).astype(np.float64) for a, p in zip(te_in_docs, p_tf_in)]
    p_tree_ex_cp = [copy_tree.apply_stream_probs(a, p).astype(np.float64) for a, p in zip(te_ex_docs, p_tree_ex)]
    p_tf_ex_cp = [copy_tf.apply_stream_probs(a, p).astype(np.float64) for a, p in zip(te_ex_docs, p_tf_ex)]

    rep_ex = [_long_range_repeat_mask(a, ngram=3, min_dist=25) for a in te_ex_docs]

    def _report(label, docs, p_tf, p_tr, masks=None):
        mtf, ntf, htf, dc = _eval_docs_probs(docs, p_tf, slice_masks=masks)
        mtr, ntr, htr, _ = _eval_docs_probs(docs, p_tr, slice_masks=masks)
        ci = _paired_doc_ci(ntf, ntr, htf, htr, dc)
        print(
            f"  [{label:20s}] TF: PPL={mtf['ppl']:5.2f} Top1={mtf['top1']:6.2%} | "
            f"Tree: PPL={mtr['ppl']:5.2f} Top1={mtr['top1']:6.2%} | "
            f"Tree-vs-TF dNLL={ci['nll_gain']:+.4f} {ci['nll_ci95']} hits={ci['net_hits']:+d}",
            flush=True,
        )
        return {"transformer": mtf, "deep_tree": mtr, "tree_vs_tf_ci": ci}

    res_in = _report("In-Len (Standalone)", te_in_docs, p_tf_in, p_tree_in)
    res_ex = _report("Extrap (Standalone)", te_ex_docs, p_tf_ex, p_tree_ex)
    res_rex = _report("RecallEx (Standalone)", te_ex_docs, p_tf_ex, p_tree_ex, masks=rep_ex)
    res_in_cp = _report("In-Len (+Copy16)", te_in_docs, p_tf_in_cp, p_tree_in_cp)
    res_ex_cp = _report("Extrap (+Copy16)", te_ex_docs, p_tf_ex_cp, p_tree_ex_cp)
    res_rex_cp = _report("RecallEx (+Copy16)", te_ex_docs, p_tf_ex_cp, p_tree_ex_cp, masks=rep_ex)
    print(f"  Latency: In-Len TF={tf_in_ms:.1f}ms Tree={tree_in_ms:.1f}ms | Extrap TF={tf_ex_ms:.1f}ms Tree={tree_ex_ms:.1f}ms", flush=True)

    conts = []
    for idx_c in range(2):
        turns = [u.strip() for u in te_extrap[idx_c].split("\n") if u.strip()]
        pr = "\n".join(turns[:5]) + "\n"
        truth = turns[5] if len(turns) > 5 else ""
        pr_ids = [stoi.get(c, 0) for c in pr]
        g_tf = "".join(vocab[t] for t in tf.generate(pr_ids, length=48, seed=17 + idx_c))
        g_tr = "".join(vocab[t] for t in _tree_generate(tree, pr_ids, length=48, seed=17 + idx_c))
        conts.append({"prompt_tail": pr[-140:], "truth": truth, "transformer": g_tf, "deep_tree": g_tr})
        print(f"  [Cont {idx_c + 1}] Tail: {pr[-100:]!r}", flush=True)
        print(f"    4L-Transformer : {g_tf!r}", flush=True)
        print(f"    DeepTree+Prev  : {g_tr!r}", flush=True)

    out = {
        "tree_params": _tree_param_count(tree),
        "transformer_params": tf.param_count(),
        "tree_train_sec": round(tree_sec, 1),
        "transformer_train_sec": round(tf_sec, 1),
        "tree_loss_hist": [round(x, 4) for x in tree_hist],
        "transformer_loss_hist": [round(x, 4) for x in tf_hist],
        "latency_ms_per_doc": {
            "inlen_tf": round(tf_in_ms, 2), "inlen_tree": round(tree_in_ms, 2),
            "extrap_tf": round(tf_ex_ms, 2), "extrap_tree": round(tree_ex_ms, 2),
        },
        "standalone": {"in_length": res_in, "extrap_length": res_ex, "recall_extrap": res_rex},
        "with_copy16": {"in_length": res_in_cp, "extrap_length": res_ex_cp, "recall_extrap": res_rex_cp},
        "continuations": conts,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} (total {out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
