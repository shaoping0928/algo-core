"""Route A Controlled Benchmark: Active High-Level Planning & Autonomous Stages on CrossWOZ.

Evaluates P1 #4 (Active Top-Down Planning + JEPA Macro Prediction + Autonomous Surprise-Driven
Stage Boundaries + On-Demand Tree Leaf Pointer) on a clean, controllable, multi-stage single
world (CrossWOZ: 5,012 train / 500 dev / 500 untouched test dialogues, ~2.26M train chars,
explicit Attraction -> Restaurant -> Hotel -> Taxi transitions & cross-turn entity persistence).

Strictly controlled 3-arm comparison (identical splits, vocab, seed, optimizer, schedule):
  - Arm A (Passive 3-Level Baseline): fixed section_size=6, no top-down plan, no pointer
  - Arm B (+ Active Top-Down Plan + JEPA Macro Loss): enable_topdown_plan=True, macro_pred_weight=0.25
  - Arm C (+ Autonomous Surprise Stages + On-Demand Tree Leaf Pointer): auto_section_threshold=0.55,
      enable_pointer=True

Five zero-leakage evaluation dimensions on held-out crosswoz_test (500 dialogues):
  1. Overall NLL / PPL / Top-1 / Top-5 + paired doc-level 95% bootstrap CI vs Arm A
  2. Long-range cross-turn entity recall (3-gram gap >= 25 chars) + selective pointer-gate audit
  3. Level-2 Macro Prediction quality: cos(plan_vec[p], c_mat[p]) vs cross-doc negatives & 16-way acc
  4. Direct Causal Top-Down Steering: dev-derived domain plan prototypes injected via plan_override
     onto test prefixes (pairwise KL / JS / L1 + concrete top-5 next-token shifts)
  5. Autonomous stage boundary visualization + unedited 120-char multi-turn continuations (T=0.35)
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REAL_ZH = ROOT / "results" / "real_zh_v1"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch.memory_tree_qkv import MemoryTreeQKV, MemoryTreeQKVConfig  # noqa: E402
from probes.crosswoz_full_stack_scale_probe import (  # noqa: E402
    _eval_docs_probs,
    _load_jsonl,
    _long_range_repeat_mask,
    _paired_doc_ci,
)
from probes.deep_tree_backbone_continue_probe import _generate_guarded  # noqa: E402
from probes.memory_tree_vs_transformer_arena import _tree_eval_probs, _tree_param_count  # noqa: E402

OUT_JSON = ROOT / "results" / "structured_text" / "route_a_topdown_planning_probe.json"
OUT_BUNDLE_DIR = ROOT / "results" / "structured_text"


def _build_vocab(train_texts: Sequence[str], max_vocab: int = 2560) -> Tuple[Dict[str, int], List[str]]:
    cnt = Counter()
    for t in train_texts:
        cnt.update(t)
    itos = ["<UNK>"] + [ch for ch, _ in cnt.most_common(max_vocab - 1)]
    stoi = {ch: i for i, ch in enumerate(itos)}
    return stoi, itos


def _encode_texts(texts: Sequence[str], stoi: Dict[str, int]) -> List[np.ndarray]:
    return [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in texts]


def _coverage(texts: Sequence[str], stoi: Dict[str, int]) -> float:
    tot = sum(len(t) for t in texts)
    hit = sum(1 for t in texts for c in t if c in stoi)
    return float(hit / max(tot, 1))


def _eval_macro_prediction(
    model: MemoryTreeQKV,
    docs: Sequence[np.ndarray],
    *,
    seed: int = 123,
) -> Dict[str, float]:
    """Measure strictly causal Level-2 macro prediction: how well plan_vec[p] predicts c_mat[p]
    BEFORE reading passage p, compared against random passages from other documents."""
    if not getattr(model.config, "enable_topdown_plan", False):
        return {}
    all_plans: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    all_doc_ids: List[int] = []
    for d_i, seq in enumerate(docs):
        doc = model._prepare_document(seq)
        if doc is None or doc["S"] < 2:
            continue
        _, cache = model._forward_document(doc)
        mc = cache.get("macro_cache")
        if mc is None:
            continue
        pv = mc["plan_vec"][1:].astype(np.float64)
        cm = cache["c_mat"][1:].astype(np.float64)
        pn = pv / np.maximum(np.linalg.norm(pv, axis=-1, keepdims=True), 1e-8)
        cn = cm / np.maximum(np.linalg.norm(cm, axis=-1, keepdims=True), 1e-8)
        all_plans.append(pn)
        all_targets.append(cn)
        all_doc_ids.extend([d_i] * len(pn))
    if not all_plans:
        return {}
    P = np.concatenate(all_plans, axis=0)
    C = np.concatenate(all_targets, axis=0)
    doc_ids = np.asarray(all_doc_ids, dtype=np.int32)
    true_cos = np.sum(P * C, axis=-1)

    rng = np.random.default_rng(seed)
    n = len(P)
    k_neg = min(15, max(n - 1, 1))
    neg_cos_list = []
    top1_hits = 0
    for i in range(n):
        # Sample negatives from OTHER documents
        cand = rng.integers(0, n, size=k_neg * 2)
        cand = cand[doc_ids[cand] != doc_ids[i]][:k_neg]
        if len(cand) < k_neg:
            cand = np.setdiff1d(np.arange(n), [i])[:k_neg]
        sims = C[cand] @ P[i]
        neg_cos_list.append(float(np.mean(sims)))
        if true_cos[i] > float(np.max(sims)):
            top1_hits += 1
    return {
        "passages_eval": int(n),
        "true_cos_mean": round(float(np.mean(true_cos)), 5),
        "true_cos_std": round(float(np.std(true_cos)), 5),
        "neg_cos_mean": round(float(np.mean(neg_cos_list)), 5),
        "cos_margin": round(float(np.mean(true_cos) - np.mean(neg_cos_list)), 5),
        "retrieval_16way_top1": round(float(top1_hits / max(n, 1)), 5),
        "random_baseline_top1": round(1.0 / float(k_neg + 1), 5),
    }


def _eval_pointer_gate_selectivity(
    model: MemoryTreeQKV,
    docs: Sequence[np.ndarray],
    lr_masks: Sequence[np.ndarray],
) -> Dict[str, float]:
    """Audit whether Arm C's on-demand tree leaf pointer opens selectively on long-range repeat positions."""
    if not model.config.enable_pointer:
        return {}
    g_rep: List[np.ndarray] = []
    g_other: List[np.ndarray] = []
    for seq, lrm in zip(docs, lr_masks):
        doc = model._prepare_document(seq)
        if doc is None:
            continue
        _, cache = model._forward_document(doc)
        pc = cache.get("ptr_cache")
        if pc is None:
            continue
        pg = pc["ptr_gate"].astype(np.float64)
        valid = (doc["q_tgt"] > 0) & pc["has_any_leaf"]
        if not np.any(valid):
            continue
        m_rep = valid & lrm
        m_oth = valid & (~lrm)
        if np.any(m_rep):
            g_rep.append(pg[m_rep])
        if np.any(m_oth):
            g_other.append(pg[m_oth])
    rep_arr = np.concatenate(g_rep) if g_rep else np.zeros(0)
    oth_arr = np.concatenate(g_other) if g_other else np.zeros(0)
    return {
        "gate_long_range_repeat_mean": round(float(np.mean(rep_arr)) if len(rep_arr) else 0.0, 5),
        "gate_other_mean": round(float(np.mean(oth_arr)) if len(oth_arr) else 0.0, 5),
        "selectivity_ratio": round(float(np.mean(rep_arr) / max(float(np.mean(oth_arr)), 1e-8)) if len(rep_arr) else 0.0, 3),
    }


def _eval_auto_stage_stats(
    model: MemoryTreeQKV,
    docs: Sequence[np.ndarray],
    texts: Sequence[str],
    *,
    max_examples: int = 3,
) -> Dict[str, object]:
    """Inspect autonomous surprise-driven stage spans on held-out test dialogues."""
    if float(getattr(model.config, "auto_section_threshold", 0.0)) <= 0.0:
        return {}
    all_lens: List[int] = []
    all_surp: List[float] = []
    boundary_surp: List[float] = []
    interior_surp: List[float] = []
    examples: List[Dict[str, object]] = []
    for idx, (seq, txt) in enumerate(zip(docs, texts)):
        doc = model._prepare_document(seq)
        if doc is None or doc["S"] < 3:
            continue
        _, cache = model._forward_document(doc)
        spans = cache.get("sec_spans")
        surp = cache.get("stage_surprise")
        if not spans or surp is None:
            continue
        for st, ed in spans:
            all_lens.append(int(ed - st))
        for p_i in range(1, doc["S"]):
            all_surp.append(float(surp[p_i]))
        b_set = {ed - 1 for st, ed in spans if (ed - st) < model.config.section_size and ed < doc["S"]}
        for p_i in range(1, doc["S"] - 1):
            if p_i in b_set:
                boundary_surp.append(float(surp[p_i]))
            else:
                interior_surp.append(float(surp[p_i]))
        if len(examples) < max_examples and doc["S"] >= 10 and len(spans) >= 3:
            seg_texts: List[str] = []
            pos = 0
            for ln in doc["seg_lens"]:
                seg_texts.append(txt[pos : pos + int(ln)].replace("\n", " / "))
                pos += int(ln)
            stage_desc = []
            for s_id, (st, ed) in enumerate(spans):
                stage_desc.append({
                    "stage_id": s_id,
                    "passages": [int(st), int(ed)],
                    "len": int(ed - st),
                    "end_surprise": round(float(surp[ed - 1]), 3),
                    "preview": " | ".join(seg_texts[st:ed])[:140],
                })
            examples.append({"doc_idx": idx, "num_passages": int(doc["S"]), "num_stages": len(spans), "stages": stage_desc})
    return {
        "mean_stage_len": round(float(np.mean(all_lens)) if all_lens else 0.0, 3),
        "min_stage_len": int(min(all_lens)) if all_lens else 0,
        "max_stage_len": int(max(all_lens)) if all_lens else 0,
        "mean_surprise": round(float(np.mean(all_surp)) if all_surp else 0.0, 4),
        "early_close_surprise_mean": round(float(np.mean(boundary_surp)) if boundary_surp else 0.0, 4),
        "continue_surprise_mean": round(float(np.mean(interior_surp)) if interior_surp else 0.0, 4),
        "examples": examples,
    }


def _eval_causal_steering(
    model: MemoryTreeQKV,
    dev_texts: Sequence[str],
    dev_docs: Sequence[np.ndarray],
    test_texts: Sequence[str],
    test_docs: Sequence[np.ndarray],
    itos: Sequence[str],
) -> Dict[str, object]:
    """Direct Causal Top-Down Steering Intervention Test (zero test leakage for prototypes!):

    1. Extract domain-specific plan_vec prototypes strictly from ``crosswoz_dev`` passages
       corresponding to Attraction (景点/门票), Restaurant (餐馆/人均/菜), Hotel (酒店/住宿/房),
       and Taxi (出租车/车型/车牌).
    2. Take real ``crosswoz_test`` prefixes cut right at a neutral transition cue (e.g., right
       after "好的，" or Turn 2 newline where the user could pivot to any domain).
    3. Override ONLY ``plan_vec`` via ``plan_override=proto`` (keeping all input characters 100%
       identical!) and measure pairwise KL / JS / L1 divergence & concrete top-5 next-token shifts.
    """
    if not getattr(model.config, "enable_topdown_plan", False):
        return {}
    domain_keywords = {
        "attraction": ("景点", "门票", "游玩"),
        "restaurant": ("餐馆", "人均", "推荐菜", "吃饭"),
        "hotel": ("酒店", "住宿", "房", "舒适型", "高档型"),
        "taxi": ("出租车", "车型", "车牌", "叫一辆"),
    }
    proto_vecs: Dict[str, List[np.ndarray]] = {k: [] for k in domain_keywords}
    for txt, seq in zip(dev_texts, dev_docs):
        doc = model._prepare_document(seq)
        if doc is None or doc["S"] < 3:
            continue
        _, cache = model._forward_document(doc)
        mc = cache.get("macro_cache")
        if mc is None:
            continue
        pv = mc["plan_vec"].astype(np.float64)
        pos = 0
        for p_i, ln in enumerate(doc["seg_lens"]):
            seg_txt = txt[pos : pos + int(ln)]
            pos += int(ln)
            if p_i < 1:
                continue
            hits = [dk for dk, kws in domain_keywords.items() if any(kw in seg_txt for kw in kws)]
            if len(hits) == 1:
                proto_vecs[hits[0]].append(pv[p_i])

    protos: Dict[str, np.ndarray] = {}
    for dk, arrs in proto_vecs.items():
        if arrs:
            m = np.mean(np.stack(arrs, axis=0), axis=0)
            # Match typical plan_vec L2 norm (LayerNorm output has norm ~ sqrt(d))
            mean_norm = float(np.mean([np.linalg.norm(a) for a in arrs]))
            m = m / max(float(np.linalg.norm(m)), 1e-8) * mean_norm
            protos[dk] = m.astype(model._dtype)
    if len(protos) < 2:
        return {"error": "insufficient_dev_prototypes", "counts": {k: len(v) for k, v in proto_vecs.items()}}

    # Pick 24 test prefixes right after turn 2's newline + "好的，我想" or actual turn boundary
    domains = sorted(protos.keys())
    eval_prefixes: List[Tuple[int, str, np.ndarray]] = []
    for idx, (txt, seq) in enumerate(zip(test_texts, test_docs)):
        # Find second newline (after 1 full User+System exchange, >40 chars so >= 2 passages!)
        nl1 = txt.find("\n")
        if nl1 < 15:
            continue
        nl2 = txt.find("\n", nl1 + 1)
        if nl2 < 45 or nl2 + 8 >= len(txt):
            continue
        # Cut right after a short neutral transition prefix (e.g. "好的，" or first 3 chars of turn 3)
        cut = nl2 + 4
        if cut >= len(seq):
            continue
        eval_prefixes.append((idx, txt[:cut], seq[:cut]))
        if len(eval_prefixes) >= 24:
            break

    kl_vals: List[float] = []
    js_vals: List[float] = []
    l1_vals: List[float] = []
    top1_flip = 0
    pair_cnt = 0
    sample_cases: List[Dict[str, object]] = []

    for p_idx, (doc_idx, p_txt, p_seq) in enumerate(eval_prefixes):
        # Need at least 2 tokens + dummy target so last position predicts next char after p_seq
        ext = np.concatenate([p_seq, np.array([1], dtype=np.int32)])
        doc = model._prepare_document(ext)
        if doc is None or doc["S"] < 2:
            continue
        probs_by_dom: Dict[str, np.ndarray] = {}
        for dk in domains:
            pr, _ = model._forward_document(doc, plan_override=protos[dk])
            probs_by_dom[dk] = np.maximum(pr[-1].astype(np.float64), 1e-12)
        for i in range(len(domains)):
            for j in range(i + 1, len(domains)):
                pa = probs_by_dom[domains[i]]
                pb = probs_by_dom[domains[j]]
                pm = 0.5 * (pa + pb)
                kl = float(np.sum(pa * np.log(pa / pb)))
                js = float(0.5 * np.sum(pa * np.log(pa / pm)) + 0.5 * np.sum(pb * np.log(pb / pm)))
                l1 = float(np.sum(np.abs(pa - pb)))
                kl_vals.append(kl)
                js_vals.append(js)
                l1_vals.append(l1)
                if int(np.argmax(pa)) != int(np.argmax(pb)):
                    top1_flip += 1
                pair_cnt += 1
        if len(sample_cases) < 3:
            dom_top5 = {}
            for dk in domains:
                pr = probs_by_dom[dk]
                top = np.argsort(-pr)[:5]
                dom_top5[dk] = [f"{itos[int(t)]}({pr[int(t)]:.2f})" for t in top]
            sample_cases.append({
                "doc_idx": doc_idx,
                "prefix_tail": p_txt[-45:].replace("\n", " \\n "),
                "top5_by_plan_override": dom_top5,
            })

    return {
        "prototype_counts_dev": {k: len(v) for k, v in proto_vecs.items()},
        "prefixes_tested": len(eval_prefixes),
        "pairwise_kl_mean": round(float(np.mean(kl_vals)) if kl_vals else 0.0, 5),
        "pairwise_js_mean": round(float(np.mean(js_vals)) if js_vals else 0.0, 5),
        "pairwise_l1_mean": round(float(np.mean(l1_vals)) if l1_vals else 0.0, 5),
        "pairwise_top1_flip_rate": round(float(top1_flip / max(pair_cnt, 1)), 4),
        "sample_cases": sample_cases,
    }


def _train_and_eval_arm(
    name: str,
    cfg: MemoryTreeQKVConfig,
    train_docs: Sequence[np.ndarray],
    dev_docs: Sequence[np.ndarray],
    dev_texts: Sequence[str],
    test_docs: Sequence[np.ndarray],
    test_texts: Sequence[str],
    lr_masks: Sequence[np.ndarray],
    stoi: Dict[str, int],
    itos: Sequence[str],
    *,
    epochs: int,
    docs_per_step: int,
    max_tokens_per_step: int,
    warmup_steps: int,
    save_path: Optional[Path] = None,
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray, List[int], np.ndarray, np.ndarray, List[int], MemoryTreeQKV]:
    model = MemoryTreeQKV(vocab_size=len(itos), config=cfg)
    n_params = _tree_param_count(model)
    print(f"\n=== [{name}] params={n_params:,} ({n_params * 4 / (1024 ** 2):.2f} MB) ===", flush=True)
    print(
        f"    topdown={cfg.enable_topdown_plan}, macro_w={cfg.macro_pred_weight}, "
        f"auto_sec_th={cfg.auto_section_threshold}, pointer={cfg.enable_pointer}",
        flush=True,
    )

    t0 = time.perf_counter()
    # Train epoch-by-epoch with cosine LR across the full budget so we track dev PPL cleanly!
    # Actually fit_documents_gpu has exact step-level warmup + cosine across ALL epochs in a single call,
    # keeping GPU buffers hot across epochs (fastest & cleanest). Let's run all epochs in one GPU call!
    hist = model.fit_documents(
        train_docs,
        epochs=epochs,
        docs_per_step=docs_per_step,
        max_tokens_per_step=max_tokens_per_step,
        warmup_steps=warmup_steps,
        cosine_lr=True,
        seed=cfg.seed,
        use_gpu=True,
        log_every=0 if epochs <= 1 else 1500,
    )
    train_sec = time.perf_counter() - t0
    tot_toks = sum(max(len(d) - 1, 0) for d in train_docs) * epochs
    tok_s = tot_toks / max(train_sec, 1e-6)
    print(
        f"    Trained {epochs} ep in {train_sec:.1f}s ({tok_s:,.0f} tok/s) | "
        f"loss_hist={[round(x, 4) for x in hist]}",
        flush=True,
    )

    t_eval = time.perf_counter()
    dev_probs = _tree_eval_probs(model, dev_docs)
    dev_m, _, _, _ = _eval_docs_probs(dev_docs, dev_probs)
    test_probs = _tree_eval_probs(model, test_docs)
    test_m, test_nll, test_hit, test_cnt = _eval_docs_probs(test_docs, test_probs)
    lr_m, lr_nll, lr_hit, lr_cnt = _eval_docs_probs(test_docs, test_probs, slice_masks=lr_masks)
    macro_m = _eval_macro_prediction(model, test_docs)
    ptr_m = _eval_pointer_gate_selectivity(model, test_docs, lr_masks)
    stage_m = _eval_auto_stage_stats(model, test_docs, test_texts)
    steer_m = _eval_causal_steering(model, dev_texts, dev_docs, test_texts, test_docs, itos)
    eval_sec = time.perf_counter() - t_eval

    print(
        f"    [dev]  ppl={dev_m['ppl']:.2f}  top1={dev_m['top1']*100:.2f}%  top5={dev_m['top5']*100:.2f}%\n"
        f"    [test] ppl={test_m['ppl']:.2f}  top1={test_m['top1']*100:.2f}%  top5={test_m['top5']*100:.2f}%\n"
        f"    [LR>=25] ppl={lr_m['ppl']:.2f}  top1={lr_m['top1']*100:.2f}%  (toks={lr_m['tokens']})",
        flush=True,
    )
    if macro_m:
        print(
            f"    [macro] cos_true={macro_m['true_cos_mean']:.4f} vs neg={macro_m['neg_cos_mean']:.4f} "
            f"(margin=+{macro_m['cos_margin']:.4f}) | 16-way Top1={macro_m['retrieval_16way_top1']*100:.2f}% "
            f"(rand={macro_m['random_baseline_top1']*100:.2f}%)",
            flush=True,
        )
    if steer_m and "pairwise_kl_mean" in steer_m:
        print(
            f"    [steer] pairwise KL={steer_m['pairwise_kl_mean']:.4f}, JS={steer_m['pairwise_js_mean']:.4f}, "
            f"L1={steer_m['pairwise_l1_mean']:.4f}, top1_flip={steer_m['pairwise_top1_flip_rate']*100:.1f}%",
            flush=True,
        )
    if ptr_m:
        print(
            f"    [ptr]   gate_LR={ptr_m['gate_long_range_repeat_mean']:.4f} vs other={ptr_m['gate_other_mean']:.4f} "
            f"(selectivity={ptr_m['selectivity_ratio']:.2f}x)",
            flush=True,
        )
    if stage_m:
        print(
            f"    [stage] mean_len={stage_m['mean_stage_len']:.2f} (min={stage_m['min_stage_len']}, max={stage_m['max_stage_len']}) | "
            f"early_close_surp={stage_m['early_close_surprise_mean']:.3f} vs cont={stage_m['continue_surprise_mean']:.3f}",
            flush=True,
        )

    # Live unedited multi-turn continuations on 4 held-out test dialogues
    gens: List[Dict[str, str]] = []
    picked = 0
    for idx, txt in enumerate(test_texts):
        nl1 = txt.find("\n")
        nl2 = txt.find("\n", nl1 + 1) if nl1 > 0 else -1
        if nl2 < 50 or nl2 + 120 >= len(txt):
            continue
        prompt = txt[: nl2 + 1]
        truth = txt[nl2 + 1 : nl2 + 121]
        prompt_ids = [stoi.get(c, 0) for c in prompt]
        gen_ids = _generate_guarded(
            model,
            None,
            prompt_ids,
            length=120,
            temperature=0.35,
            top_p=0.9,
            seed=2026 + idx,
        )
        cont = "".join(itos[int(t)] for t in gen_ids)
        gens.append({
            "doc_idx": idx,
            "prompt": prompt,
            "truth_120": truth,
            "generated_120": cont,
        })
        picked += 1
        if picked >= 4:
            break

    if save_path is not None:
        bundle = {
            "name": name,
            "config": cfg,
            "stoi": stoi,
            "itos": list(itos),
            "params": model.params,
        }
        with save_path.open("wb") as f:
            pickle.dump(bundle, f)

    report = {
        "name": name,
        "params": n_params,
        "weights_mb": round(n_params * 4 / (1024 ** 2), 2),
        "train_sec": round(train_sec, 2),
        "eval_sec": round(eval_sec, 2),
        "tok_per_sec": round(tok_s, 1),
        "loss_history": [round(float(x), 5) for x in hist],
        "dev": dev_m,
        "test": test_m,
        "long_range_repeat_25": lr_m,
        "macro_prediction": macro_m,
        "causal_steering": steer_m,
        "pointer_selectivity": ptr_m,
        "auto_stages": stage_m,
        "continuations_t035": gens,
    }
    return report, test_nll, test_hit, test_cnt, lr_nll, lr_hit, lr_cnt, model


def main() -> None:
    ap = argparse.ArgumentParser(description="Route A Active Top-Down Planning & Autonomous Stages on CrossWOZ")
    ap.add_argument("--smoke", action="store_true", help="Fast ~15s end-to-end verification")
    ap.add_argument("--epochs", type=int, default=6, help="Training epochs per arm (default 6)")
    ap.add_argument("--dim", type=int, default=192, help="Model dim (default 192)")
    ap.add_argument("--heads", type=int, default=6, help="Attention heads (default 6)")
    ap.add_argument("--hops", type=int, default=4, help="Deep tree hops (default 4)")
    ap.add_argument("--macro-weight", type=float, default=0.25, help="JEPA macro prediction loss weight")
    ap.add_argument("--auto-threshold", type=float, default=0.55, help="Autonomous stage surprise threshold")
    ap.add_argument("--lr", type=float, default=0.0009, help="Base learning rate")
    ap.add_argument("--seed", type=int, default=42, help="Random seed")
    ap.add_argument("--save-models", action="store_true", help="Save trained arm bundles to disk")
    args = ap.parse_args()

    train_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_train.jsonl")
    dev_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_dev.jsonl")
    test_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_test.jsonl")

    train_texts = [r["text"] for r in train_rows]
    dev_texts = [r["text"] for r in dev_rows]
    test_texts = [r["text"] for r in test_rows]

    if args.smoke:
        train_texts = train_texts[:120]
        dev_texts = dev_texts[:30]
        test_texts = test_texts[:40]
        epochs = 1
        dim = 64
        heads = 4
        hops = 2
        docs_per_step = 16
        max_tokens_per_step = 2560
        warmup_steps = 4
    else:
        epochs = int(args.epochs)
        dim = int(args.dim)
        heads = int(args.heads)
        hops = int(args.hops)
        docs_per_step = 32
        max_tokens_per_step = 2560
        warmup_steps = 150

    stoi, itos = _build_vocab(train_texts, max_vocab=2560)
    train_docs = _encode_texts(train_texts, stoi)
    dev_docs = _encode_texts(dev_texts, stoi)
    test_docs = _encode_texts(test_texts, stoi)
    lr_masks = [_long_range_repeat_mask(d, ngram=3, min_dist=25) for d in test_docs]

    print(
        f"CrossWOZ Route A ({'SMOKE' if args.smoke else 'FULL'}): "
        f"train={len(train_docs)} docs ({sum(len(t) for t in train_texts):,} chars), "
        f"dev={len(dev_docs)}, test={len(test_docs)}, vocab={len(itos)}, "
        f"test_cov={_coverage(test_texts, stoi)*100:.2f}%, LR_tokens={sum(int(m.sum()) for m in lr_masks):,}",
        flush=True,
    )

    base_kwargs = dict(
        dim=dim,
        num_heads=heads,
        num_hops=hops,
        ff_mult=4,
        ff_act="silu",
        max_segment_len=28,
        max_prior_passages=24,
        section_size=6,
        section_prior=0.35,
        enable_prev_link=True,
        enable_local_attn=True,
        include_prev_leaves=True,
        deep_local_layers=True,
        dropout=0.10,
        weight_decay=0.002,
        grad_clip=5.0,
        lr=float(args.lr),
        dtype="float32",
        seed=int(args.seed),
    )

    arms = [
        (
            "Arm_A_Passive_Baseline",
            MemoryTreeQKVConfig(
                **base_kwargs,
                enable_topdown_plan=False,
                macro_pred_weight=0.0,
                auto_section_threshold=0.0,
                enable_pointer=False,
            ),
        ),
        (
            "Arm_B_TopDown_JEPA",
            MemoryTreeQKVConfig(
                **base_kwargs,
                enable_topdown_plan=True,
                macro_pred_weight=float(args.macro_weight),
                auto_section_threshold=0.0,
                enable_pointer=False,
            ),
        ),
        (
            "Arm_C_TopDown_AutoStage_Pointer",
            MemoryTreeQKVConfig(
                **base_kwargs,
                enable_topdown_plan=True,
                macro_pred_weight=float(args.macro_weight),
                auto_section_threshold=float(args.auto_threshold),
                enable_pointer=True,
            ),
        ),
    ]

    results: Dict[str, Dict[str, object]] = {}
    arm_arrays: Dict[str, Tuple[np.ndarray, np.ndarray, List[int], np.ndarray, np.ndarray, List[int]]] = {}
    t_all = time.perf_counter()

    for arm_name, arm_cfg in arms:
        save_p = (OUT_BUNDLE_DIR / f"route_a_{arm_name.lower()}.pkl") if (args.save_models and not args.smoke) else None
        rep, t_nll, t_hit, t_cnt, lr_nll, lr_hit, lr_cnt, _ = _train_and_eval_arm(
            arm_name,
            arm_cfg,
            train_docs,
            dev_docs,
            dev_texts,
            test_docs,
            test_texts,
            lr_masks,
            stoi,
            itos,
            epochs=epochs,
            docs_per_step=docs_per_step,
            max_tokens_per_step=max_tokens_per_step,
            warmup_steps=warmup_steps,
            save_path=save_p,
        )
        results[arm_name] = rep
        arm_arrays[arm_name] = (t_nll, t_hit, t_cnt, lr_nll, lr_hit, lr_cnt)

    # Paired doc-level 95% bootstrap CIs vs Arm A
    base_name = "Arm_A_Passive_Baseline"
    b_tnll, b_thit, b_tcnt, b_lnll, b_lhit, b_lcnt = arm_arrays[base_name]
    paired_vs_a: Dict[str, Dict[str, object]] = {}
    for arm_name in ("Arm_B_TopDown_JEPA", "Arm_C_TopDown_AutoStage_Pointer"):
        tnll, thit, _, lnll, lhit, _ = arm_arrays[arm_name]
        paired_vs_a[arm_name] = {
            "test_overall": _paired_doc_ci(b_tnll, tnll, b_thit, thit, b_tcnt),
            "long_range_repeat_25": _paired_doc_ci(b_lnll, lnll, b_lhit, lhit, b_lcnt),
        }

    total_sec = time.perf_counter() - t_all
    print("\n================ ROUTE A SUMMARY ================", flush=True)
    for arm_name, rep in results.items():
        tm = rep["test"]
        lrm = rep["long_range_repeat_25"]
        print(
            f"  {arm_name:32s} | params={rep['params']:,} | test PPL={tm['ppl']:5.2f} Top1={tm['top1']*100:5.2f}% | "
            f"LR>=25 PPL={lrm['ppl']:5.2f} Top1={lrm['top1']*100:5.2f}%",
            flush=True,
        )
    for arm_name, p_ci in paired_vs_a.items():
        ov = p_ci["test_overall"]
        lr = p_ci["long_range_repeat_25"]
        print(
            f"  {arm_name} vs Arm A: "
            f"overall nll_gain={ov['nll_gain']:+.5f} CI=[{ov['nll_ci95'][0]:+.5f}, {ov['nll_ci95'][1]:+.5f}] net_hits={ov['net_hits']:+d} | "
            f"LR>=25 nll_gain={lr['nll_gain']:+.5f} CI=[{lr['nll_ci95'][0]:+.5f}, {lr['nll_ci95'][1]:+.5f}] net_hits={lr['net_hits']:+d}",
            flush=True,
        )
    print(f"Total elapsed: {total_sec:.1f}s", flush=True)

    summary = {
        "mode": "smoke" if args.smoke else "full",
        "dataset": "crosswoz",
        "train_docs": len(train_docs),
        "train_chars": sum(len(t) for t in train_texts),
        "dev_docs": len(dev_docs),
        "test_docs": len(test_docs),
        "vocab_size": len(itos),
        "test_coverage": round(_coverage(test_texts, stoi), 5),
        "hyperparams": {
            "dim": dim,
            "heads": heads,
            "hops": hops,
            "epochs": epochs,
            "lr": float(args.lr),
            "macro_weight": float(args.macro_weight),
            "auto_threshold": float(args.auto_threshold),
            "seed": int(args.seed),
        },
        "total_sec": round(total_sec, 2),
        "arms": results,
        "paired_vs_arm_a": paired_vs_a,
    }
    if not args.smoke:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved report -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
