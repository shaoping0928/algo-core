"""Scaled real-Chinese evaluation of MemoryTreeQKV (Within-Passage QKV + 3-Level
Sections + No-GIL Multi-Threaded float32 + Full Coverage Vocabulary).

Part A (Apples-to-apples 1024-vocab residual ablation on frozen real_zh_v1 c3):
  - Previous cross-passage-only residual tree vs Unified Local-QKV + 3-Level Section
    residual tree on 814 untouched validation dialogues (53,318 chars).

Part B (Scaled Full-Vocab Standalone MemoryTreeQKV on ALL 4,885 c3 train dialogues):
  - vocab=2,672 (99.88% val char coverage — eliminates <UNK> on real words!)
  - dim=96, 4 heads, 3 hops, enable_local_attn=True, enable_prev_link=True,
    section_size=6, enable_pointer=True, dtype="float32", num_workers=12.
  - Evaluates:
      1. Held-out val NLL / PPL / Top-1 (both full vocab and 1024-vocab aligned subset)
      2. Real Chinese 4-choice Dialogue Comprehension (pick the true reply among
         4 real candidate replies on 200 multi-turn held-out c3 val dialogues)
         comparing Chance (25%) vs Frozen RC vs Full real_zh_v1 Stack vs Scaled Tree
      3. Unedited open-loop Chinese continuations on the exact same prompts.
"""
from __future__ import annotations

from collections import Counter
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

from core.arch.memory_tree_qkv import MemoryTreeQKV, MemoryTreeQKVConfig
from fit_heads import Pack, load_task  # noqa: E402
from residual_controls import paired  # noqa: E402
from train_docs import documents  # noqa: E402
import probes.wiki_zhihu_text_probe as wiki  # noqa: E402

OUT_JSON = ROOT / "results" / "structured_text" / "memory_tree_scaled_c3_probe.json"


def _split_pack_logits(pack: Pack) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    start = 0
    for a in pack.docs:
        end = start + len(a) - 1
        out.append(pack.logits[start:end].astype(np.float32))
        start = end
    return out


def _eval_pack_probs(model: MemoryTreeQKV, pack: Pack) -> np.ndarray:
    base_probs = wiki._softmax(pack.logits).astype(np.float64)
    out = base_probs.copy()
    doc_logits = _split_pack_logits(pack)
    start = 0
    for a, b_log in zip(pack.docs, doc_logits):
        end = start + len(a) - 1
        probs, q_pos = model.predict_document_probs(a, base_logits=b_log)
        if len(q_pos) > 0:
            out[start + q_pos] = probs
        start = end
    return out


def _apply_full_stack(pack: Pack, h: dict, p0: np.ndarray) -> np.ndarray:
    probs = (1.0 - h["ft"]) * p0 + h["ft"] * pack.ctx
    if h["fullcopy"].active_rules:
        start = 0
        for a in pack.docs:
            end = start + len(a) - 1
            probs[start:end] = h["fullcopy"].apply_stream_probs(a, probs[start:end])
            start = end
    return probs


def run_part_a_residual_ablation() -> Dict[str, object]:
    print("=== Part A: C3 1024-Vocab Residual Ablation (Cross-Only vs Local-QKV + 3-Level Sections) ===", flush=True)
    out_dir, vocab, w, _, docs = load_task("c3")
    with (out_dir / "heads.pkl").open("rb") as f:
        h = pickle.load(f)
    for a in docs["train"]:
        w.context_features.fit(a)
    b_ids = tuple(i for i, ch in enumerate(vocab) if ch in ("。", "？", "！", "\n"))

    tr_docs, dev_docs, va_docs = docs["discovery"][:600], docs["discovery"][600:], docs["val"]
    tr_pack = Pack(w, tr_docs, False)
    dev_pack = Pack(w, dev_docs, False)
    va_pack = Pack(w, va_docs, True)
    tr_base_logits = _split_pack_logits(tr_pack)
    dev_y = dev_pack.stream[1:]
    dev_valid = dev_y > 0

    va_base_p = wiki._softmax(va_pack.logits)
    va_full_base = _apply_full_stack(va_pack, h, va_base_p)

    arms = [
        ("cross_only_2lvl", False, 0),
        ("local_plus_3lvl_S6", True, 6),
    ]
    res: Dict[str, object] = {}
    arm_full_p: Dict[str, np.ndarray] = {}
    for name, loc_attn, sec_sz in arms:
        cfg = MemoryTreeQKVConfig(
            dim=32, num_heads=4, num_hops=2, max_segment_len=24, chunk_size=24,
            boundary_ids=b_ids, passage_mode="structured", enable_prev_link=True,
            enable_local_attn=loc_attn, symmetric_qk=True, enable_pointer=True,
            residual_zero_init=True, max_prior_passages=16, section_size=sec_sz,
            section_prior=0.5, dtype="float32", lr=0.003, weight_decay=2e-3, seed=7,
        )
        m = MemoryTreeQKV(len(vocab), config=cfg)
        m.params["b_ptr_gate"][0] = np.float32(-3.0)

        t0 = time.perf_counter()
        best_dev = float("inf")
        best_p = None
        for ep in range(8):
            m.fit_documents(
                tr_docs, base_logits_list=tr_base_logits,
                epochs=1, docs_per_step=16, num_workers=12, seed=7 + ep, cosine_lr=False,
            )
            dp = _eval_pack_probs(m, dev_pack)
            dn = float(-np.mean(np.log(np.maximum(dp[dev_valid, dev_y[dev_valid]], 1e-12))))
            if dn < best_dev:
                best_dev = dn
                best_p = {k: v.copy() for k, v in m.params.items()}
        el = time.perf_counter() - t0
        if best_p is not None:
            m.params = best_p

        vp = _eval_pack_probs(m, va_pack)
        vfp = _apply_full_stack(va_pack, h, vp)
        arm_full_p[name] = vfp
        vs_rc = paired(va_pack, va_base_p, vp)
        vs_full = paired(va_pack, va_full_base, vfp)
        res[name] = {
            "train_sec": round(el, 1),
            "vs_rc_gain": round(float(vs_rc["gain"]), 5),
            "vs_rc_hits": int(vs_rc["hit_change"]),
            "vs_full_gain": round(float(vs_full["gain"]), 5),
            "vs_full_ci95": [round(float(x), 5) for x in vs_full["ci"]],
            "vs_full_hits": int(vs_full["hit_change"]),
            "vs_full_ci_top1": [round(float(x), 5) for x in vs_full["ci_top1"]],
        }
        print(
            f"  {name:20s} ({el:4.1f}s, 12 threads) | vs_RC={vs_rc['gain']:+.5f} ({vs_rc['hit_change']:+d}) | "
            f"vs_FULL={vs_full['gain']:+.5f} CI={[round(x,5) for x in vs_full['ci']]} hits={vs_full['hit_change']:+d}",
            flush=True,
        )

    ab = paired(va_pack, arm_full_p["cross_only_2lvl"], arm_full_p["local_plus_3lvl_S6"])
    res["local_3lvl_vs_cross_ab"] = {
        "gain": round(float(ab["gain"]), 5),
        "ci95": [round(float(x), 5) for x in ab["ci"]],
        "net_hits": int(ab["hit_change"]),
    }
    print(
        f"  A/B (local+3lvl - cross_only): gain={ab['gain']:+.5f} CI={[round(x,5) for x in ab['ci']]} net_hits={ab['hit_change']:+d}",
        flush=True,
    )
    return res


def _score_reply_nll_tree(
    model: MemoryTreeQKV, prefix_ids: List[int], reply_ids: List[int],
) -> float:
    full = np.asarray(prefix_ids + reply_ids, dtype=np.int64)
    probs, q_pos = model.predict_document_probs(full)
    # Reply targets correspond to q_pos >= len(prefix_ids) - 1
    start_q = len(prefix_ids) - 1
    mask = q_pos >= start_q
    if not np.any(mask):
        return 10.0
    sub_p = probs[mask]
    sub_y = full[q_pos[mask] + 1]
    return float(-np.mean(np.log(np.maximum(sub_p[np.arange(len(sub_y)), sub_y], 1e-12))))


def _score_reply_nll_rc(
    w, h: dict, prefix_ids: List[int], reply_ids: List[int], *, use_full_stack: bool,
) -> float:
    full = np.asarray(prefix_ids + reply_ids, dtype=np.int32)
    xw, _ = w.model._rollout_circuit_window_cpu(full[:-1].reshape(1, -1), None)
    logits = w.model._batch_logits(xw[0])
    p0 = wiki._softmax(logits)
    if use_full_stack:
        p_ctx = w.context_features.probabilities(full)
        probs = (1.0 - h["ft"]) * p0 + h["ft"] * p_ctx
        if h["fullcopy"].active_rules:
            probs = h["fullcopy"].apply_stream_probs(full, probs)
    else:
        probs = p0
    start_q = len(prefix_ids) - 1
    tgts = full[1:][start_q:]
    sub_p = probs[start_q:]
    valid = tgts > 0
    if not np.any(valid):
        return 10.0
    return float(-np.mean(np.log(np.maximum(sub_p[valid, tgts[valid]], 1e-12))))


def run_part_b_scaled_full_vocab_c3() -> Dict[str, object]:
    print("\n=== Part B: Scaled Full-Vocab MemoryTreeQKV on ALL 4,885 C3 Train Dialogues ===", flush=True)
    rows = documents("c3")
    cnt = Counter(c for r in rows["train"] for c in r["text"])
    vocab_full = ["<UNK>"] + [c for c, _ in cnt.most_common()]
    stoi_full = {c: i for i, c in enumerate(vocab_full)}
    b_ids_full = tuple(stoi_full[c] for c in ("。", "？", "！", "\n") if c in stoi_full)

    def enc_full(rlist):
        return [np.array([stoi_full.get(c, 0) for c in r["text"]], dtype=np.int64) for r in rlist]

    tr_docs = enc_full(rows["train"])
    va_docs = enc_full(rows["val"])
    tr_chars = sum(len(a) - 1 for a in tr_docs)
    va_chars = sum(len(a) - 1 for a in va_docs)
    va_cov = sum(int(np.count_nonzero(a[1:])) for a in va_docs) / max(va_chars, 1)
    print(f"  Full vocab={len(vocab_full)} (val coverage={va_cov:.4%}), train={len(tr_docs)} docs ({tr_chars:,} chars)", flush=True)

    cfg = MemoryTreeQKVConfig(
        dim=96, num_heads=4, num_hops=3, max_segment_len=24, chunk_size=24,
        boundary_ids=b_ids_full, passage_mode="structured", enable_prev_link=True,
        enable_local_attn=True, symmetric_qk=True, enable_pointer=True,
        section_size=6, section_prior=0.5, max_prior_passages=16,
        dtype="float32", lr=0.004, weight_decay=1e-4, seed=7,
    )
    m = MemoryTreeQKV(len(vocab_full), config=cfg)
    t0 = time.perf_counter()
    hist = m.fit_documents(
        tr_docs, epochs=5, docs_per_step=24, num_workers=12, seed=7, cosine_lr=True,
    )
    train_sec = time.perf_counter() - t0
    tok_per_sec = (tr_chars * 5) / max(train_sec, 1e-6)
    print(f"  Trained 5 epochs in {train_sec:.1f}s ({tok_per_sec:,.0f} tok/s) | loss: {[round(x, 4) for x in hist]}", flush=True)

    # 1. Held-out val NLL / PPL / Top-1 (both full 2,672 vocab and 1,024-vocab aligned subset)
    out_dir, vocab1k, w1k, _, docs1k = load_task("c3")
    with (out_dir / "heads.pkl").open("rb") as f:
        h1k = pickle.load(f)
    for a in docs1k["train"]:
        w1k.context_features.fit(a)
    v1k_set = set(vocab1k[1:])

    nll_all, hits_all, cnt_all = 0.0, 0, 0
    nll_1k, hits_1k, cnt_1k = 0.0, 0, 0
    for r, a in zip(rows["val"], va_docs):
        probs, q_pos = m.predict_document_probs(a)
        if len(q_pos) == 0:
            continue
        tgts = a[q_pos + 1]
        p_t = np.maximum(probs[np.arange(len(tgts)), tgts].astype(np.float64), 1e-12)
        preds = probs.argmax(axis=-1)
        nll_all += float(-np.sum(np.log(p_t)))
        hits_all += int(np.sum(preds == tgts))
        cnt_all += len(tgts)
        # Subset where target char is in the frozen 1024 vocab
        txt = r["text"]
        in_1k = np.array([txt[int(pos) + 1] in v1k_set for pos in q_pos], dtype=bool)
        if np.any(in_1k):
            nll_1k += float(-np.sum(np.log(p_t[in_1k])))
            hits_1k += int(np.sum(preds[in_1k] == tgts[in_1k]))
            cnt_1k += int(in_1k.sum())

    val_metrics = {
        "full_vocab_nll": round(nll_all / max(cnt_all, 1), 4),
        "full_vocab_ppl": round(float(np.exp(nll_all / max(cnt_all, 1))), 2),
        "full_vocab_top1": round(hits_all / max(cnt_all, 1), 4),
        "on_1k_subset_nll": round(nll_1k / max(cnt_1k, 1), 4),
        "on_1k_subset_ppl": round(float(np.exp(nll_1k / max(cnt_1k, 1))), 2),
        "on_1k_subset_top1": round(hits_1k / max(cnt_1k, 1), 4),
    }
    print(f"  Val Metrics (814 docs): {val_metrics}", flush=True)

    # 2. Real Chinese 4-Choice Dialogue Comprehension (200 multi-turn val dialogues!)
    multi_turn = []
    for r in rows["val"]:
        parts = [p for p in r["text"].split("\n") if len(p.strip()) >= 4]
        if len(parts) >= 2:
            prefix = "\n".join(parts[:-1]) + "\n"
            reply = parts[-1]
            if len(prefix) >= 8 and len(reply) >= 6:
                multi_turn.append((prefix, reply))
    rng = np.random.default_rng(2026)
    n_eval = min(200, len(multi_turn))
    eval_idx = rng.choice(len(multi_turn), size=n_eval, replace=False).tolist()
    stoi1k = {c: i for i, c in enumerate(vocab1k)}

    rc_ok, full1k_ok, tree_ok = 0, 0, 0
    qa_samples = []
    for qi, idx in enumerate(eval_idx):
        pref_str, true_rep = multi_turn[idx]
        # Sample 3 distinct distractor replies from other dialogues
        dist_idxs = []
        while len(dist_idxs) < 3:
            di = int(rng.integers(0, len(multi_turn)))
            if di != idx and di not in dist_idxs:
                dist_idxs.append(di)
        cands = [true_rep] + [multi_turn[di][1] for di in dist_idxs]

        p_full = [stoi_full.get(c, 0) for c in pref_str]
        p_1k = [stoi1k.get(c, 0) for c in pref_str]

        sc_rc = [_score_reply_nll_rc(w1k, h1k, p_1k, [stoi1k.get(c, 0) for c in rep], use_full_stack=False) for rep in cands]
        sc_f1 = [_score_reply_nll_rc(w1k, h1k, p_1k, [stoi1k.get(c, 0) for c in rep], use_full_stack=True) for rep in cands]
        sc_tr = [_score_reply_nll_tree(m, p_full, [stoi_full.get(c, 0) for c in rep]) for rep in cands]

        rc_ok += int(int(np.argmin(sc_rc)) == 0)
        full1k_ok += int(int(np.argmin(sc_f1)) == 0)
        tree_ok += int(int(np.argmin(sc_tr)) == 0)

        if qi < 4:
            qa_samples.append({
                "context": pref_str.replace("\n", "\\n"),
                "true_reply": true_rep,
                "tree_picked": cands[int(np.argmin(sc_tr))],
                "rc_picked": cands[int(np.argmin(sc_rc))],
                "tree_correct": int(np.argmin(sc_tr)) == 0,
            })

    qa_res = {
        "n_dialogues": n_eval,
        "chance": 0.25,
        "frozen_RC_acc": round(rc_ok / n_eval, 4),
        "full_real_zh_stack_acc": round(full1k_ok / n_eval, 4),
        "scaled_MemoryTreeQKV_acc": round(tree_ok / n_eval, 4),
        "samples": qa_samples,
    }
    print(
        f"  4-Choice Real Dialogue Comprehension ({n_eval} val dialogues): "
        f"Chance=25.0% | Frozen RC={qa_res['frozen_RC_acc']:.1%} | "
        f"Full real_zh Stack={qa_res['full_real_zh_stack_acc']:.1%} | "
        f"Scaled MemoryTreeQKV={qa_res['scaled_MemoryTreeQKV_acc']:.1%}",
        flush=True,
    )

    # 3. Real Open-Loop Chinese Continuation Samples (ZERO <UNK> + clean nucleus sampling!)
    prompts = [
        ("香蕉四块五一斤太贵了，便宜点儿!早市上才卖三块八。\n", "大姐，这还贵呀?您去大商场还有超市看看，都卖七八块呢。"),
        ("这些字写得真好，是谁写的?\n除了小丽还会有", "谁?咱们班再也找不出第二个人能写得这么好了。"),
        ("听说你们公司要派你去南方工作?\n", "是呀，虽说那边环境好，待遇也不错，可我还是觉得在家里最好。"),
    ]
    gen_samples = []
    gen_rng = np.random.default_rng(7)
    print("\n  [Unedited Open-Loop 32-Char Continuations (vocab=2,672, dim=96, 3-hop + Local QKV + 3-Lvl)]", flush=True)
    for p_str, truth in prompts:
        cur = [stoi_full.get(c, 0) for c in p_str]
        for _ in range(32):
            pr, _ = m.predict_document_probs(np.asarray(cur + [1], dtype=np.int64))
            nxt = MemoryTreeQKV.sample_next_token(
                pr[-1], recent_tokens=cur[-16:], temperature=0.7, top_p=0.9,
                repetition_penalty=1.25, ban_zero=True, rng=gen_rng,
            )
            cur.append(nxt)
        cont = "".join(vocab_full[i] for i in cur[len(p_str):]).replace("\n", "\\n")
        p_disp = p_str.replace("\n", "\\n")
        gen_samples.append({"prompt": p_disp, "truth": truth, "continuation": cont})
        print(f"    Prompt: {p_disp}", flush=True)
        print(f"      Truth : {truth}", flush=True)
        print(f"      Tree  : {cont}", flush=True)

    return {
        "vocab_size": len(vocab_full),
        "val_coverage": round(va_cov, 5),
        "train_sec": round(train_sec, 1),
        "tok_per_sec": round(tok_per_sec, 1),
        "loss_history": [round(x, 4) for x in hist],
        "val_metrics": val_metrics,
        "dialogue_4choice_qa": qa_res,
        "continuations": gen_samples,
    }


def main() -> None:
    t0 = time.perf_counter()
    pa = run_part_a_residual_ablation()
    pb = run_part_b_scaled_full_vocab_c3()
    report = {"part_a_residual_ablation": pa, "part_b_scaled_full_vocab_c3": pb, "elapsed_sec": round(time.perf_counter() - t0, 1)}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to {OUT_JSON} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
