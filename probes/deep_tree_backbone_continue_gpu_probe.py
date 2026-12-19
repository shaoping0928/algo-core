"""Continue Saved 6-Epoch 1.29M DeepTree (+3 GPU Epochs -> ep=9) on OpenCL RX 9070 XT.

Resumes from ``results/structured_text/deep_tree_backbone_multitopic_6ep_model.pkl``
(ep=6, dev_ppl=20.62, 6,435 steps), trains epochs 7..9 via full GPU-resident
``MemoryTreeQKV.fit_documents(..., use_gpu=True)`` (including exact GPU leaf pointer)
with gentle monotonic cooling LR ``0.00030 -> 0.00020 -> 0.00010`` @ ``dps=32``,
saves ``deep_tree_backbone_multitopic_9ep_model.pkl``, and runs full 6-topic blind
evaluation + live non-looping continuations.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import pickle
import sys
import time
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch.context_features import ContextFeatureConfig, ContextFeatureModel  # noqa: E402
from core.arch.memory_tree_qkv import MemoryTreeQKV  # noqa: E402
from probes.crosswoz_full_stack_scale_probe import _eval_docs_probs  # noqa: E402
from probes.deep_tree_backbone_continue_probe import _generate_guarded  # noqa: E402
from probes.deep_tree_backbone_multitopic_probe import _fit_copy_on_dev  # noqa: E402
from probes.memory_tree_vs_transformer_arena import _tree_eval_probs, _tree_param_count  # noqa: E402
from probes.multitopic_balanced_full_stack_probe import _build_balanced_splits, _encode_texts  # noqa: E402
from probes.multitopic_balanced_v2_probe import _blend_context  # noqa: E402

IN_BUNDLE = ROOT / "results" / "structured_text" / "deep_tree_backbone_multitopic_6ep_model.pkl"
OUT_BUNDLE = ROOT / "results" / "structured_text" / "deep_tree_backbone_multitopic_9ep_model.pkl"
PREV_6EP_JSON = ROOT / "results" / "structured_text" / "deep_tree_backbone_multitopic_6ep_probe.json"
PREV_V2_JSON = ROOT / "results" / "structured_text" / "multitopic_balanced_v2_probe.json"
OUT_JSON = ROOT / "results" / "structured_text" / "deep_tree_backbone_multitopic_9ep_probe.json"


def main() -> None:
    t_all = time.perf_counter()
    assert IN_BUNDLE.is_file(), f"Missing 6ep checkpoint: {IN_BUNDLE}"
    with IN_BUNDLE.open("rb") as f:
        bundle_in = pickle.load(f)
    vocab: List[str] = bundle_in["vocab"]
    model: MemoryTreeQKV = bundle_in["model"]
    loss_hist: List[float] = list(bundle_in.get("loss_hist", []))
    stoi = {ch: i for i, ch in enumerate(vocab)}

    splits = _build_balanced_splits()
    mix = splits["train_mix_stats"]
    off_st = mix["crosswoz"]["docs"] + mix["c3"]["docs"] + mix["tianji"]["docs"]
    n_st = mix["stories_x3"]["docs"]
    extra_stories = splits["train"][off_st : off_st + n_st]

    train_texts: List[str] = list(splits["train"]) + list(extra_stories)
    dev_tr_texts: List[str] = splits["dev_tr"]
    dev_es_texts: List[str] = splits["dev_es"]
    test_topics = splits["test_topics"]

    tr_docs = _encode_texts(train_texts, stoi)
    disc_tr = _encode_texts(dev_tr_texts, stoi)
    disc_dev = _encode_texts(dev_es_texts, stoi)
    tr_chars = sum(len(a) for a in tr_docs)

    print(
        f"Resuming 1.29M DeepTree ({_tree_param_count(model):,} params) on OpenCL GPU from ep=6 -> ep=9 | "
        f"train={len(tr_docs):,} docs ({tr_chars:,} chars) @ dps=32 (use_gpu=True)",
        flush=True,
    )

    # ---------------- Stage 1: +3 GPU Epochs @ dps=32 with gentle monotonic cooling LR ----------------
    t0 = time.perf_counter()
    lr_schedule = [(7, 0.00030), (8, 0.00020), (9, 0.00010)]
    ep_metrics = []
    for ep_num, lr_val in lr_schedule:
        t_ep = time.perf_counter()
        model.config = replace(model.config, lr=lr_val)
        ep_l = model.fit_documents(
            tr_docs, epochs=1, docs_per_step=32,
            seed=7 + ep_num * 37, cosine_lr=False, use_gpu=True,
        )
        t_train = time.perf_counter() - t_ep
        dev_p = _tree_eval_probs(model, disc_dev)
        m_dev, _, _, _ = _eval_docs_probs(disc_dev, dev_p)
        dt_ep = time.perf_counter() - t_ep
        loss_hist.append(round(ep_l[0], 4))
        ep_metrics.append({
            "epoch": ep_num, "lr": lr_val, "train_loss": round(ep_l[0], 4),
            "dev_nll": round(m_dev["nll"], 5), "dev_ppl": round(m_dev["ppl"], 2),
            "dev_top1": round(m_dev["top1"], 4), "train_sec": round(t_train, 1),
            "train_tok_per_sec": round(tr_chars / t_train, 0),
        })
        print(
            f"  ep={ep_num}/9 (lr={lr_val:.5f}) train_loss={ep_l[0]:.4f} dev_es_nll={m_dev['nll']:.5f} "
            f"dev_ppl={m_dev['ppl']:.2f} dev_top1={m_dev['top1']:.2%} "
            f"(GPU train={t_train:.1f}s @ {tr_chars / t_train:,.0f} tok/s, total={dt_ep:.1f}s)",
            flush=True,
        )
    cont_sec = time.perf_counter() - t0
    train_only_sec = sum(m["train_sec"] for m in ep_metrics)
    print(
        f"GPU 3-epoch continuation done: GPU train={train_only_sec:.1f}s "
        f"({tr_chars * 3 / train_only_sec:,.0f} tok/s avg), with dev eval={cont_sec:.1f}s",
        flush=True,
    )

    # ---------------- Stage 2: Fit ContextCopyHead (16 scalars) & Entropy-Gated Context ----------------
    print("\n=== Stage 2: Fitting Copy16 & Optional Entropy-Gated Context on Dev ===", flush=True)
    ctx_model = ContextFeatureModel(
        vocab,
        ContextFeatureConfig(
            orders=(2, 3, 4),
            boundary_ids=tuple(stoi[ch] for ch in ("\n", "。") if ch in stoi),
        ),
    )
    for a in tr_docs:
        ctx_model.fit(a)

    dev_tr_multi = [a for a in disc_tr if len(a) >= 16]
    dev_es_multi = [a for a in disc_dev if len(a) >= 16]
    p_dtr = _tree_eval_probs(model, dev_tr_multi)
    p_des = _tree_eval_probs(model, dev_es_multi)
    copy_pure = _fit_copy_on_dev(vocab, dev_tr_multi, p_dtr, dev_es_multi, p_des)

    dev_all_p = _tree_eval_probs(model, disc_dev)
    dev_all_ctx = [ctx_model.probabilities(a) for a in disc_dev]
    best_cw, best_es, best_nll = 0.0, 0.0, float("inf")
    for cw in (0.0, 0.15, 0.25, 0.35):
        for es in (0.0, 2.5, 3.5):
            if cw == 0.0 and es > 0.0:
                continue
            blended = _blend_context(dev_all_p, dev_all_ctx, cw, es)
            m, _, _, _ = _eval_docs_probs(disc_dev, blended)
            if m["nll"] < best_nll:
                best_nll, best_cw, best_es = m["nll"], cw, es
    print(
        f"Copy16 rules={[r.rule_id for r in copy_pure.active_rules]} | "
        f"Best gated ctx: cw={best_cw:.2f}, es={best_es:.1f} (dev NLL={best_nll:.5f})",
        flush=True,
    )

    dtr_ctx = [ctx_model.probabilities(a) for a in dev_tr_multi]
    des_ctx = [ctx_model.probabilities(a) for a in dev_es_multi]
    copy_full = _fit_copy_on_dev(
        vocab,
        dev_tr_multi, _blend_context(p_dtr, dtr_ctx, best_cw, best_es),
        dev_es_multi, _blend_context(p_des, des_ctx, best_cw, best_es),
    )

    with OUT_BUNDLE.open("wb") as f:
        pickle.dump(
            {"vocab": vocab, "model": model, "copy_head": copy_pure, "loss_hist": loss_hist},
            f, protocol=5,
        )
    print(f"Saved 9-epoch 1.29M DeepTree bundle to {OUT_BUNDLE} ({OUT_BUNDLE.stat().st_size / 1e6:.1f} MB)", flush=True)

    # ---------------- Stage 3: 6-Topic Blind Evaluation vs 6ep & Old 9M RC-v2 ----------------
    print("\n=== Stage 3: 6-Topic Blind Evaluation (DeepTree 9ep vs 6ep vs Old 9M RC-v2) ===", flush=True)
    v2_topics = json.loads(PREV_V2_JSON.read_text(encoding="utf-8")).get("topics", {}) if PREV_V2_JSON.is_file() else {}
    ep6_topics = json.loads(PREV_6EP_JSON.read_text(encoding="utf-8")).get("topics", {}) if PREV_6EP_JSON.is_file() else {}
    topic_results: Dict[str, dict] = {}
    for key, desc, texts in test_topics:
        docs = [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in texts if len(t) >= 3]
        p_tr = _tree_eval_probs(model, docs)
        p_cp = [copy_pure.apply_stream_probs(a, p).astype(np.float64) for a, p in zip(docs, p_tr)]
        ctx_p = [ctx_model.probabilities(a) for a in docs]
        p_full = [copy_full.apply_stream_probs(a, p).astype(np.float64) for a, p in zip(docs, _blend_context(p_tr, ctx_p, best_cw, best_es))]

        m_tr, _, _, _ = _eval_docs_probs(docs, p_tr)
        m_cp, _, _, _ = _eval_docs_probs(docs, p_cp)
        m_fl, _, _, _ = _eval_docs_probs(docs, p_full)

        v2_rc = v2_topics.get(key, {}).get("rc_base", {}).get("ppl")
        v2_fl = v2_topics.get(key, {}).get("full_stack", {}).get("ppl")
        v2_t1 = v2_topics.get(key, {}).get("full_stack", {}).get("top1")
        ep6_tr = ep6_topics.get(key, {}).get("deep_tree_6ep", {}).get("ppl")
        ep6_fl = ep6_topics.get(key, {}).get("deep_tree_6ep_full", {}).get("ppl")
        topic_results[key] = {
            "desc": desc,
            "deep_tree_9ep": m_tr,
            "deep_tree_9ep_copy16": m_cp,
            "deep_tree_9ep_full": m_fl,
            "deep_tree_6ep_ppl": ep6_tr,
            "deep_tree_6ep_full_ppl": ep6_fl,
            "v2_rc_ppl": v2_rc,
            "v2_full_ppl": v2_fl,
            "v2_full_top1": v2_t1,
        }
        ep6_s = f" | 6ep={ep6_tr:6.2f}/{ep6_fl:6.2f}" if ep6_tr is not None else ""
        v2_s = f" | Old9M={v2_fl:.2f}({v2_t1:.2%})" if v2_fl is not None else ""
        print(
            f"  [{key:17s}] 9ep={m_tr['ppl']:6.2f}({m_tr['top1']:5.2%}) | "
            f"+Copy16={m_cp['ppl']:6.2f}({m_cp['top1']:5.2%}) | "
            f"+Ctx+Copy={m_fl['ppl']:6.2f}({m_fl['top1']:5.2%}){ep6_s}{v2_s}",
            flush=True,
        )

    # ---------------- Stage 4: Live Unedited 48-Char Continuations ----------------
    print("\n=== Stage 4: Live Unedited 48-Char Continuations (9ep DeepTree + Bigram Guard) ===", flush=True)
    live_prompts = [
        ("旅游订店（CrossWOZ）", "你好，麻烦帮我推荐一个门票免费、评分4.5分以上的景点。\n"),
        ("日常买菜砍价（C3）", "香蕉四块五一斤太贵了，便宜点儿!早市上才卖三块八。\n"),
        ("职场工作聊天（C3）", "听说你们公司要派你去南方工作?\n"),
        ("小学短故事（Stories）", "从前有一只小猫，它非常喜欢去河边钓鱼。有一天早晨，小猫提着桶来到河边，"),
        ("人情礼仪问答（Tianji）", "饭局上给领导敬酒时怎么说？\n"),
        ("科技评测长文（未见OOD）", "回到一开始的对比视频，这款新车的隔音和底盘表现都很不错，"),
    ]
    conts = []
    for idx, (label, pr) in enumerate(live_prompts):
        pr_ids = [stoi.get(c, 0) for c in pr]
        g_pure = "".join(vocab[t] for t in _generate_guarded(model, None, pr_ids, length=48, bigram_penalty=3.0, seed=11 + idx))
        g_cp = "".join(vocab[t] for t in _generate_guarded(model, copy_pure, pr_ids, length=48, bigram_penalty=3.0, seed=11 + idx))
        conts.append({"topic": label, "prompt": pr, "deep_tree_pure": g_pure, "deep_tree_copy16_guarded": g_cp})
        print(f"  [{label}] {pr!r}", flush=True)
        print(f"    DeepTree Pure   : {g_pure!r}", flush=True)
        print(f"    DeepTree+Copy16 : {g_cp!r}", flush=True)

    out = {
        "model_bundle_path": str(OUT_BUNDLE),
        "model_bundle_mb": round(OUT_BUNDLE.stat().st_size / 1e6, 2),
        "params": _tree_param_count(model),
        "gpu_train_sec": round(train_only_sec, 1),
        "gpu_train_tok_per_sec": round(tr_chars * 3 / train_only_sec, 1),
        "ep_metrics": ep_metrics,
        "loss_hist_9ep": loss_hist,
        "best_gated_ctx": {"cw": best_cw, "ent_scale": best_es},
        "topics": topic_results,
        "live_continuations": conts,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_JSON} (total {out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
