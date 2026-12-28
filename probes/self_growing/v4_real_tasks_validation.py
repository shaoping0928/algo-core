"""Real-world task validation for v4 LearningCore.

Validates generalizable capability of the saved foundational ``LearningCore``
(``results/self_growing/base_learning_core.json``) across 4 genuinely real,
unseen domains strictly using local real datasets / nonlinear physics:

  - R1: Real Chinese Retrieval Reranking (DuReader-Retrieval dev.jsonl.gz)
        80 strictly held-out queries (train/test query-disjoint, train-only IDF)
  - R2: Real Hidden-Operator Symbolic Induction (math_op data.jsonl)
        4 real unknown binary operators (@, $, ^, &) + mixed 4-op stream
  - R3: Real Chinese Text Confidence Calibration (wiki_zhihu corpus_full.txt)
        Causal online 3-gram correctness calibration over 5,000 held-out chars
  - R4: Unseen Nonlinear Closed-Loop Physics Control
        R4a: DelayedMountainCar(lag=1, 3 actions, sparse momentum goal)
        R4b: Unseen Quadratic-Drag Flappy(drag=0.05, gravity=0.0018, flap=0.022)
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
from itertools import groupby
import json
import math
import os
import re
from statistics import mean
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

for _env_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env_var] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch import connect_world
from core.legacy.env.flappy import Flappy
from core.legacy.env.mountaincar_env import DelayedMountainCar
from core.self_growing.v4 import (
    LearningCore,
    PassiveConfig,
    SelfPlasticityConfig,
    UnifiedControlAgent,
    UnifiedControlConfig,
    UnifiedKernelConfig,
    UnifiedSelfGrowingAgent,
)

BASE_CORE_PATH = ROOT / "results/self_growing/base_learning_core.json"
DU_READER_PATH = Path(r"C:\workspace\code\data\dureader_retr\dev.jsonl.gz")
MATH_OP_PATH = Path(r"C:\workspace\code\data\math_op\data.jsonl")
WIKI_ZHIHU_PATH = Path(r"C:\workspace\code\data\wiki_zhihu\corpus_full.txt")
OUT_JSON = ROOT / "results/self_growing/v4_real_tasks_validation.json"


def _load_base_core() -> LearningCore:
    if not BASE_CORE_PATH.exists():
        raise FileNotFoundError(f"Missing foundational LearningCore at {BASE_CORE_PATH}")
    return LearningCore.load(BASE_CORE_PATH)


def _auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    total = float(len(pos) * len(neg))
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / total


# ---------------------------------------------------------------------------
# R1: Real Chinese Retrieval Reranking (DuReader-Retrieval)
# ---------------------------------------------------------------------------

def _tokenize_zh_chars(text: str) -> List[str]:
    return [ch for ch in text.strip() if not ch.isspace()]


def _extract_retrieval_features(
    q_chars: Sequence[str],
    q_text: str,
    p_text: str,
    idf_map: Dict[str, float],
    default_idf: float,
) -> np.ndarray:
    p_chars = _tokenize_zh_chars(p_text)
    if not q_chars or not p_chars:
        return np.zeros(8, dtype=np.float64)
    q_set = set(q_chars)
    p_set = set(p_chars)
    overlap = q_set & p_set
    char_rec = float(len(overlap)) / float(len(q_set))

    q_bi = {q_chars[i] + q_chars[i + 1] for i in range(len(q_chars) - 1)}
    p_bi = {p_chars[i] + p_chars[i + 1] for i in range(len(p_chars) - 1)}
    bi_rec = float(len(q_bi & p_bi)) / float(len(q_bi)) if q_bi else char_rec

    q_tri = {q_chars[i] + q_chars[i + 1] + q_chars[i + 2] for i in range(len(q_chars) - 2)}
    p_tri = {p_chars[i] + p_chars[i + 1] + p_chars[i + 2] for i in range(len(p_chars) - 2)}
    tri_rec = float(len(q_tri & p_tri)) / float(len(q_tri)) if q_tri else bi_rec

    tot_idf = sum(idf_map.get(c, default_idf) for c in q_set)
    hit_idf = sum(idf_map.get(c, default_idf) for c in overlap)
    idf_cov = float(hit_idf / max(tot_idf, 1e-8))

    q_clean = "".join(q_chars)
    p_clean = "".join(p_chars)
    exact_sub = 1.0 if (len(q_clean) >= 2 and q_clean in p_clean) else 0.0
    len_log_ratio = min(math.log1p(len(p_chars)) / 6.0, 1.5)
    pos_hits = [idx for idx, ch in enumerate(p_chars) if ch in q_set]
    first_pos = 1.0 - min(float(pos_hits[0]) / 80.0, 1.0) if pos_hits else 0.0
    density = float(len(pos_hits)) / float(max(len(p_chars), 1))
    return np.asarray(
        [char_rec, bi_rec, tri_rec, idf_cov, exact_sub, len_log_ratio, first_pos, min(density * 3.0, 1.0)],
        dtype=np.float64,
    )


def _eval_ranking_metrics(
    queries_scored: List[List[Tuple[float, int]]],
) -> Dict[str, float]:
    mrr10: List[float] = []
    rec1: List[float] = []
    hit1: List[float] = []
    constant_queries = 0
    ndcg5: List[float] = []
    all_labels: List[int] = []
    all_scores: List[float] = []
    for items in queries_scored:
        if not items or any(not math.isfinite(sc) for sc, _ in items):
            raise ValueError("expected non-empty queries with finite retrieval scores")
        ranked = sorted(items, key=lambda x: -x[0])
        for sc, y in ranked:
            all_scores.append(float(sc))
            all_labels.append(int(y))
        n_rel = sum(y for _, y in items)
        constant_queries += int(ranked[0][0] == ranked[-1][0])
        # Expected metrics under uniformly random permutations WITHIN exact ties.
        # For MRR, sample without replacement until the first positive in a block.
        rr = 0.0
        dcg = 0.0
        offset, survival = 0, 1.0
        for _, tied in groupby(ranked, key=lambda pair: pair[0]):
            group = list(tied)
            positives = sum(y for _, y in group)
            share = positives / len(group)
            if offset == 0:
                hit1.append(share)
                rec1.append(share / max(n_rel, 1))
            for i in range(min(len(group), 10 - offset)):
                rank = offset + i + 1
                if rank <= 5:
                    dcg += share / math.log2(rank + 1.0)
                if survival > 0.0:
                    hit = positives / (len(group) - i)
                    rr += survival * hit / rank
                    survival *= 1.0 - hit
            offset += len(group)
            if offset >= 10:
                break
        mrr10.append(rr)
        idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(5, n_rel) + 1))
        ndcg5.append(dcg / max(idcg, 1e-8))
    return {
        "mrr_10": round(float(mean(mrr10)), 4),
        "hit_1": round(float(mean(hit1)), 4),
        "recall_1": round(float(mean(rec1)), 4),
        "constant_query_frac": round(constant_queries / len(queries_scored), 4),
        "ndcg_5": round(float(mean(ndcg5)), 4),
        "auroc": round(_auroc(all_labels, all_scores), 4),
    }


def run_r1_dureader_rerank(
    base_core: LearningCore, seeds: Tuple[int, ...] = (10, 11), *, enable_regulation: Optional[bool] = None
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    with gzip.open(DU_READER_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if len(r.get("positive_passages", ())) >= 1 and len(r.get("negative_passages", ())) >= 5:
                rows.append(r)
            if len(rows) >= 200:
                break

    train_q = rows[:120]
    test_q = rows[120:200]

    # Build IDF strictly on train passages only (zero leakage)
    df: Counter = Counter()
    n_docs = 0
    for q in train_q:
        for psg in q["positive_passages"] + q["negative_passages"]:
            n_docs += 1
            for ch in set(_tokenize_zh_chars(psg["text"])):
                df[ch] += 1
    idf_map = {ch: math.log((n_docs + 1.0) / (cnt + 1.0)) + 1.0 for ch, cnt in df.items()}
    default_idf = math.log((n_docs + 1.0) / 1.0) + 1.0

    # Prepare held-out test features & lexical baseline (shuffled per query to avoid tie-order bias!)
    rng_eval = np.random.default_rng(12345)
    feat_names = ["char_rec", "bi_rec", "tri_rec", "idf_cov", "exact_sub", "len_log", "first_pos", "density"]
    test_packed: List[List[Tuple[np.ndarray, int]]] = []
    lex_scored: List[List[Tuple[float, int]]] = []
    for q in test_q:
        q_text = q["query"]
        q_chars = _tokenize_zh_chars(q_text)
        q_items: List[Tuple[np.ndarray, int]] = []
        q_lex: List[Tuple[float, int]] = []
        cands = [(p["text"], 1) for p in q["positive_passages"]] + [(p["text"], 0) for p in q["negative_passages"][:20]]
        perm = rng_eval.permutation(len(cands))
        cands = [cands[int(idx)] for idx in perm]
        for p_text, label in cands:
            fv = _extract_retrieval_features(q_chars, q_text, p_text, idf_map, default_idf)
            q_items.append((fv, label))
            q_lex.append((float(fv[3]), label))
        test_packed.append(q_items)
        lex_scored.append(q_lex)

    lex_metrics = _eval_ranking_metrics(lex_scored)

    arm_results: Dict[str, List[Dict[str, Any]]] = {"cold": [], "base_core": [], "base_core_passive": []}
    for seed in seeds:
        rng = np.random.default_rng(700 + seed)
        # Build balanced 360-step stream strictly from train_q
        pos_pool: List[Tuple[np.ndarray, float]] = []
        neg_pool: List[Tuple[np.ndarray, float]] = []
        for q in train_q:
            q_text = q["query"]
            q_chars = _tokenize_zh_chars(q_text)
            for p in q["positive_passages"]:
                pos_pool.append((_extract_retrieval_features(q_chars, q_text, p["text"], idf_map, default_idf), 1.0))
            # Pick higher-lexical negatives too (hard negatives) + sampled negatives
            neg_feats = [
                (_extract_retrieval_features(q_chars, q_text, p["text"], idf_map, default_idf), 0.0)
                for p in q["negative_passages"][:15]
            ]
            neg_feats.sort(key=lambda item: -float(item[0][3]))
            for nf in neg_feats[:4]:
                neg_pool.append(nf)

        stream_samples: List[Tuple[np.ndarray, float]] = []
        for step_idx in range(360):
            if step_idx % 2 == 0:
                stream_samples.append(pos_pool[int(rng.integers(0, len(pos_pool)))])
            else:
                stream_samples.append(neg_pool[int(rng.integers(0, len(neg_pool)))])

        for arm in ("cold", "base_core", "base_core_passive"):
            core = base_core.clone(seed_offset=seed) if arm != "cold" else None
            ag = UnifiedSelfGrowingAgent(
                feat_names,
                ("y",),
                max_history=200,
                enable_self_meta=True,
                enable_regulation=enable_regulation,
                plasticity_config=SelfPlasticityConfig(seed=seed),
                passive_config=PassiveConfig() if arm == "base_core_passive" else None,
                kernel_config=UnifiedKernelConfig(probability_ports=("y",)),
                seed=seed,
                learning_core=core,
                stream=f"r1_{arm}_{seed}",
            )
            for fv, label in stream_samples:
                ag.settle(ag.predict(fv), label)

            # Independent candidates use read-only predictions, without advancing time.
            obs_scores: List[List[Tuple[float, int]]] = []
            for q_items in test_packed:
                q_sc: List[Tuple[float, int]] = []
                for fv, label in q_items:
                    fr = ag.preview(fv)
                    q_sc.append((float(fr.formal_preds["y"]), label))
                obs_scores.append(q_sc)

            metrics = _eval_ranking_metrics(obs_scores)
            rules = [
                {"status": nd.status, "expr": nd.display()}
                for nd in ag.graph.active_nodes("y").values()
            ]
            arm_results[arm].append({
                **metrics,
                "internal": dict(ag.kernel.regulation.counts) if ag.kernel.regulation else {},
                "cost": round(float(ag.kernel.total_cost_spent), 3),
                "idle_frac": round(ag.plasticity_ctrl.summary()["idle_frac"], 3) if ag.plasticity_ctrl else 0.0,
                "rules": rules,
            })

    measures = (*lex_metrics, "cost", "idle_frac")
    return {
        "train_queries": len(train_q),
        "test_queries": len(test_q),
        "test_candidates": sum(map(len, test_packed)),
        "multi_positive_queries": sum(sum(y for _, y in row) > 1 for row in test_packed),
        "tie_handling": "expected_within_equal_scores",
        "lexical_baseline": lex_metrics,
        **{f"{arm}_mean": {k: round(float(mean(r[k] for r in runs)), 4) for k in measures}
           for arm, runs in arm_results.items()},
        "per_seed": arm_results,
    }


# ---------------------------------------------------------------------------
# R2: Real Hidden-Operator Symbolic Induction (math_op)
# ---------------------------------------------------------------------------

def run_r2_math_op_induction(
    base_core: LearningCore, seeds: Tuple[int, ...] = (10, 11), *, enable_regulation: Optional[bool] = None
) -> Dict[str, Any]:
    by_op: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)
    with open(MATH_OP_PATH, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            m = re.search(r"expression:\s*(.+)$", r["messages"][0]["content"])
            if not m:
                continue
            m2 = re.fullmatch(r"(\d+)\s*([@&^$])\s*(\d+)", m.group(1).strip())
            if m2:
                by_op[m2.group(2)].append((float(m2.group(1)), float(m2.group(3)), float(r["response"])))

    per_op_report: Dict[str, Any] = {}
    all_pairs_split: Dict[str, Tuple[List[Tuple[float, float, float]], List[Tuple[float, float, float]]]] = {}
    for op, pairs in sorted(by_op.items()):
        rng_split = np.random.default_rng(100 + ord(op))
        idx = rng_split.permutation(len(pairs))
        n_tr = max(16, int(0.70 * len(pairs)))
        tr_pairs = [pairs[i] for i in idx[:n_tr]]
        # Preserve the training stream, but score each unseen operator/input
        # pair only once. The source includes repeated expressions.
        seen_inputs = {(a, b) for a, b, _ in tr_pairs}
        te_pairs = []
        for i in idx[n_tr:]:
            a, b, y = pairs[i]
            if (a, b) not in seen_inputs:
                seen_inputs.add((a, b))
                te_pairs.append((a, b, y))
        all_pairs_split[op] = (tr_pairs, te_pairs)
        y_mean = float(mean(y for _, _, y in tr_pairs))
        base_mae = float(mean(abs(y - y_mean) for _, _, y in te_pairs))

        op_res: Dict[str, List[Dict[str, Any]]] = {"cold": [], "base_core": [], "base_core_passive": []}
        for seed in seeds:
            rng = np.random.default_rng(300 + seed + ord(op))
            order = [tr_pairs[int(rng.integers(0, len(tr_pairs)))] for _ in range(120)]
            for arm in ("cold", "base_core", "base_core_passive"):
                core = base_core.clone(seed_offset=seed) if arm != "cold" else None
                ag = UnifiedSelfGrowingAgent(
                    ["a", "b"],
                    ("y",),
                    max_history=150,
                    enable_self_meta=True,
                    enable_regulation=enable_regulation,
                    plasticity_config=SelfPlasticityConfig(seed=seed),
                    passive_config=PassiveConfig() if arm == "base_core_passive" else None,
                    seed=seed,
                    learning_core=core,
                    stream=f"r2_{op}_{arm}_{seed}",
                )
                for a, b, y in order:
                    ag.settle(ag.predict({"a": a, "b": b}), y)

                errs: List[float] = []
                for a, b, y in te_pairs:
                    fr = ag.preview({"a": a, "b": b})
                    errs.append(abs(float(fr.formal_preds["y"]) - y))
                mae = float(mean(errs))
                exact = float(mean(1.0 if e <= 0.1 else 0.0 for e in errs))
                op_res[arm].append({
                    "test_mae": round(mae, 4),
                    "exact_rate": round(exact, 4),
                    "cost": round(float(ag.kernel.total_cost_spent), 3),
                    "rules": [nd.display() for nd in ag.graph.active_nodes("y").values()],
                })
        per_op_report[op] = {
            "n_train": len(tr_pairs),
            "n_test": len(te_pairs),
            "mean_baseline_mae": round(base_mae, 4),
            "cold_mae": round(float(mean(r["test_mae"] for r in op_res["cold"])), 4),
            "base_core_mae": round(float(mean(r["test_mae"] for r in op_res["base_core"])), 4),
            "base_core_passive_mae": round(float(mean(r["test_mae"] for r in op_res["base_core_passive"])), 4),
            "cold_exact": round(float(mean(r["exact_rate"] for r in op_res["cold"])), 4),
            "base_core_exact": round(float(mean(r["exact_rate"] for r in op_res["base_core"])), 4),
            "base_core_passive_exact": round(float(mean(r["exact_rate"] for r in op_res["base_core_passive"])), 4),
            "base_core_cost": round(float(mean(r["cost"] for r in op_res["base_core"])), 3),
            "base_core_passive_cost": round(float(mean(r["cost"] for r in op_res["base_core_passive"])), 3),
            "cold_cost": round(float(mean(r["cost"] for r in op_res["cold"])), 3),
            "sample_rules": op_res["base_core"][0]["rules"],
            "sample_passive_rules": op_res["base_core_passive"][0]["rules"],
        }

    # Mixed 4-op interleaved stream with operator identity inputs
    ops_order = sorted(by_op.keys())
    mix_in = ["a", "b", "op_0", "op_1", "op_2", "op_3"]
    mix_tr: List[Tuple[np.ndarray, float]] = []
    mix_te: List[Tuple[np.ndarray, float]] = []
    for oi, op in enumerate(ops_order):
        tr_p, te_p = all_pairs_split[op]
        oh = [1.0 if j == oi else 0.0 for j in range(4)]
        for a, b, y in tr_p:
            mix_tr.append((np.asarray([a, b, *oh], dtype=np.float64), y))
        for a, b, y in te_p:
            mix_te.append((np.asarray([a, b, *oh], dtype=np.float64), y))

    mix_base_mae = float(mean(abs(y - mean(yy for _, yy in mix_tr)) for _, y in mix_te))
    mix_res: Dict[str, List[Dict[str, Any]]] = {"cold": [], "base_core": [], "base_core_passive": []}
    for seed in seeds:
        rng = np.random.default_rng(900 + seed)
        order = [mix_tr[int(rng.integers(0, len(mix_tr)))] for _ in range(280)]
        for arm in ("cold", "base_core", "base_core_passive"):
            core = base_core.clone(seed_offset=seed) if arm != "cold" else None
            ag = UnifiedSelfGrowingAgent(
                mix_in,
                ("y",),
                max_history=200,
                enable_self_meta=True,
                enable_regulation=enable_regulation,
                plasticity_config=SelfPlasticityConfig(seed=seed),
                passive_config=PassiveConfig() if arm == "base_core_passive" else None,
                seed=seed,
                learning_core=core,
                stream=f"r2_mix_{arm}_{seed}",
            )
            for fv, y in order:
                ag.settle(ag.predict(fv), y)
            errs = []
            for fv, y in mix_te:
                fr = ag.preview(fv)
                errs.append(abs(float(fr.formal_preds["y"]) - y))
            mix_res[arm].append({
                "test_mae": round(float(mean(errs)), 4),
                "internal": dict(ag.kernel.regulation.counts) if ag.kernel.regulation else {},
                "exact_rate": round(float(mean(1.0 if e <= 0.1 else 0.0 for e in errs)), 4),
                "cost": round(float(ag.kernel.total_cost_spent), 3),
            })

    return {
        "per_operator": per_op_report,
        "mixed_4op": {
            "n_train": len(mix_tr),
            "n_test": len(mix_te),
            "per_seed": mix_res,
            "mean_baseline_mae": round(mix_base_mae, 4),
            "cold_mae": round(float(mean(r["test_mae"] for r in mix_res["cold"])), 4),
            "base_core_mae": round(float(mean(r["test_mae"] for r in mix_res["base_core"])), 4),
            "base_core_passive_mae": round(float(mean(r["test_mae"] for r in mix_res["base_core_passive"])), 4),
            "base_core_exact": round(float(mean(r["exact_rate"] for r in mix_res["base_core"])), 4),
            "base_core_passive_exact": round(float(mean(r["exact_rate"] for r in mix_res["base_core_passive"])), 4),
            "cold_exact": round(float(mean(r["exact_rate"] for r in mix_res["cold"])), 4),
            "base_core_cost": round(float(mean(r["cost"] for r in mix_res["base_core"])), 3),
            "base_core_passive_cost": round(float(mean(r["cost"] for r in mix_res["base_core_passive"])), 3),
            "cold_cost": round(float(mean(r["cost"] for r in mix_res["cold"])), 3),
        },
    }


# ---------------------------------------------------------------------------
# R3: Real Chinese Text Confidence Calibration (wiki_zhihu)
# ---------------------------------------------------------------------------

def _calibration_metrics(labels: Sequence[int], raw_scores: Sequence[float]) -> Dict[str, float]:
    probs = [min(max(float(s), 0.0), 1.0) for s in raw_scores]
    y_arr = np.asarray(labels, dtype=np.float64)
    p_arr = np.asarray(probs, dtype=np.float64)
    brier = float(np.mean((p_arr - y_arr) ** 2))
    acc = float(np.mean((p_arr >= 0.5) == (y_arr >= 0.5)))
    ece = 0.0
    n = max(len(y_arr), 1)
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        if b == 9:
            mask = (p_arr >= lo) & (p_arr <= hi)
        else:
            mask = (p_arr >= lo) & (p_arr < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (float(cnt) / float(n)) * abs(float(np.mean(y_arr[mask])) - float(np.mean(p_arr[mask])))
    return {
        "brier": round(brier, 4),
        "ece_10": round(float(ece), 4),
        "auroc": round(_auroc(labels, probs), 4),
        "cal_acc": round(acc, 4),
    }


def run_r3_wiki_zhihu_calibration(
    base_core: LearningCore, seeds: Tuple[int, ...] = (10, 11), *, test_start: int = 17000,
    enable_regulation: Optional[bool] = None,
) -> Dict[str, Any]:
    if test_start < 17000:
        raise ValueError("Test window overlaps the training prefix")
    with open(WIKI_ZHIHU_PATH, "r", encoding="utf-8", errors="replace") as f:
        text = f.read(test_start + 5000)
    if len(text) != test_start + 5000:
        raise ValueError("Corpus ends before the requested test window")

    # Strictly causal online 3-gram predictor over continuous Chinese prose
    uni: Counter = Counter()
    bi: Dict[str, Counter] = defaultdict(Counter)
    tri: Dict[str, Counter] = defaultdict(Counter)
    hit_ema = 0.25

    train_frames: List[Tuple[np.ndarray, int]] = []
    test_frames: List[Tuple[np.ndarray, int]] = []

    for pos in range(2, len(text)):
        c1, c2 = text[pos - 1], text[pos - 2 : pos]
        true_ch = text[pos]

        if pos >= 5000:
            if len(tri[c2]) >= 1:
                dist = tri[c2]
                order = 3.0
            elif len(bi[c1]) >= 1:
                dist = bi[c1]
                order = 2.0
            else:
                dist = uni
                order = 1.0
            tot = max(sum(dist.values()), 1)
            top2 = dist.most_common(2)
            pred_ch = top2[0][0] if top2 else ""
            p1 = float(top2[0][1]) / float(tot) if top2 else 0.0
            p2 = float(top2[1][1]) / float(tot) if len(top2) > 1 else 0.0
            margin = max(0.0, p1 - p2)
            ent = 0.0
            for _, cnt in dist.most_common(12):
                pr = float(cnt) / float(tot)
                if pr > 0.0:
                    ent -= pr * math.log(pr)
            norm_ent = min(ent / math.log(12.0), 1.5)
            log_cnt = min(math.log1p(tot) / 8.0, 1.5)
            fv = np.asarray([order / 3.0, p1, margin, log_cnt, norm_ent, hit_ema], dtype=np.float64)
            hit = 1 if pred_ch == true_ch else 0

            if pos < 17000 and (pos - 5000) % 25 == 0:
                train_frames.append((fv, hit))
            elif pos >= 17000:
                test_frames.append((fv, hit))

            hit_ema = 0.90 * hit_ema + 0.10 * float(hit)

        # Causal update STRICTLY after observing true_ch
        uni[true_ch] += 1
        bi[c1][true_ch] += 1
        tri[c2][true_ch] += 1

    # Carry observed state through any gap without fitting or scoring those rows.
    gap = test_start - 17000
    warmup_frames, test_frames = test_frames[:gap], test_frames[gap:]
    test_labels = [y for _, y in test_frames]
    emp_scores = [float(fv[1]) for fv, _ in test_frames]
    emp_metrics = _calibration_metrics(test_labels, emp_scores)

    feat_names = ["order_n", "top1_p", "margin12", "log_cnt", "norm_ent", "hit_ema"]
    arm_results: Dict[str, List[Dict[str, Any]]] = {"cold": [], "base_core": [], "base_core_passive": []}
    for seed in seeds:
        for arm in ("cold", "base_core", "base_core_passive"):
            core = base_core.clone(seed_offset=seed) if arm != "cold" else None
            ag = UnifiedSelfGrowingAgent(
                feat_names,
                ("y",),
                max_history=200,
                enable_self_meta=True,
                enable_regulation=enable_regulation,
                plasticity_config=SelfPlasticityConfig(seed=seed),
                passive_config=PassiveConfig() if arm == "base_core_passive" else None,
                seed=seed,
                learning_core=core,
                kernel_config=UnifiedKernelConfig(probability_ports=("y",)),
                stream=f"r3_{arm}_{seed}",
            )
            for fv, hit in train_frames:
                ag.settle(ag.predict(fv), float(hit))

            preds: List[float] = []
            rule_preds: List[float] = []
            memory_hits = Counter()
            chosen = Counter()
            train_cost = ag.kernel.total_cost_spent
            for fv, hit in warmup_frames:
                ag.advance(ag.predict(fv), float(hit))
            for fv, hit in test_frames:
                fr = ag.predict(fv)
                preds.append(float(fr.formal_preds["y"]))
                rule_preds.append(float(fr.rule_preds["y"]))
                hit_policy = fr.chosen_memory_hits["y"]
                if hit_policy is not None:
                    memory_hits[hit_policy.policy_id] += 1
                chosen[fr.chosen_nodes["y"] or "baseline"] += 1
                ag.advance(fr, float(hit))
            m = _calibration_metrics(test_labels, preds)
            arm_results[arm].append({
                **m,
                "internal": dict(ag.kernel.regulation.counts) if ag.kernel.regulation else {},
                "cost": round(float(train_cost), 3),
                "eval_cost": round(float(ag.kernel.total_cost_spent - train_cost), 3),
                "chosen": dict(chosen),
                "memory_hits": dict(memory_hits),
                "rule_only_brier": _calibration_metrics(test_labels, rule_preds)["brier"],
                "idle_frac": round(ag.plasticity_ctrl.summary()["idle_frac"], 3) if ag.plasticity_ctrl else 0.0,
                "rules": [nd.display() for nd in ag.graph.active_nodes("y").values()],
            })

    return {
        "train_steps": len(train_frames),
        "test_start": test_start,
        "evaluation": "state_only",
        "train_mean_baseline": _calibration_metrics(test_labels, [mean(y for _, y in train_frames)] * len(test_labels)),
        "test_chars": len(test_frames),
        "base_hit_rate": round(float(mean(test_labels)), 4),
        "empirical_top1_baseline": emp_metrics,
        "cold_mean": {k: round(float(mean(r[k] for r in arm_results["cold"])), 4) for k in ("brier", "ece_10", "auroc", "cal_acc", "cost", "idle_frac")},
        "base_core_mean": {k: round(float(mean(r[k] for r in arm_results["base_core"])), 4) for k in ("brier", "ece_10", "auroc", "cal_acc", "cost", "idle_frac")},
        "base_core_passive_mean": {k: round(float(mean(r[k] for r in arm_results["base_core_passive"])), 4) for k in ("brier", "ece_10", "auroc", "cal_acc", "cost", "idle_frac")},
        "per_seed": arm_results,
    }


# ---------------------------------------------------------------------------
# R4: Unseen Real Nonlinear Physics Closed-Loop Control
# ---------------------------------------------------------------------------

def _core_snapshot(core: LearningCore) -> bytes:
    """Send every worker the same immutable input, even under spawn."""
    return json.dumps(core.to_dict(), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _r4a_worker(task: Tuple[str, int, bytes]) -> Tuple[str, int, Dict[str, Any]]:
    arm, seed, snapshot = task
    core = LearningCore.from_dict(json.loads(snapshot)).clone(seed_offset=seed) if arm != "cold" else None
    ag = UnifiedControlAgent(
        obs_dim=3,
        action_space=(0, 1, 2),
        config=UnifiedControlConfig(
            horizon=7,
            lag=1,
            max_rollout_seqs=27,
            cold_start_steps=60,
            enable_self_meta=True,
            seed=seed,
        ),
        stream=f"r4a_mc_{arm}_{seed}",
        learning_core=core,
        passive_config=PassiveConfig() if arm == "base_core_passive" else None,
    )
    for ep in range(25):
        env_tr = connect_world(DelayedMountainCar(seed=100 * seed + ep, lag=1, cap=200, progress_weight=0.25))
        ag.run_episode(env_tr, max_steps=200, train=True)

    train_cost = ag.agent.kernel.total_cost_spent
    goals, max_ps, steps_l, s1_c, s2_c = [], [], [], 0, 0
    actions = Counter()
    decision_gaps = []
    leaf_uses = 0
    for es in range(5000, 5010):
        raw_ev = DelayedMountainCar(seed=es, lag=1, cap=200, progress_weight=0.25)
        env_ev = connect_world(raw_ev)
        orig_step = raw_ev.step
        max_p = raw_ev.position

        def _track_step(act, _orig=orig_step, _raw=raw_ev):
            nonlocal max_p
            res = _orig(act)
            if _raw.position > max_p:
                max_p = _raw.position
            return res

        raw_ev.step = _track_step  # type: ignore[method-assign]
        out = ag.run_episode(env_ev, max_steps=200, train=False)
        for event in ag.last_episode_trace:
            actions[event["action"]] += 1
            if event["plan"] is not None:
                decision_gaps.append(event["plan"].gap)
                leaf_uses += int(event["plan"].leaf_value is not None)
        goals.append(int(raw_ev.passed > 0))
        max_ps.append(float(max_p))
        steps_l.append(int(out["steps"]))
        s1_c += int(out.get("system1_steps", 0))
        s2_c += int(out.get("system2_steps", 0))

    return arm, seed, {
        "seed": seed,
        "action_counts": dict(actions),
        "system2_ties": sum(gap == 0 for gap in decision_gaps),
        "system2_mean_gap": mean(decision_gaps) if decision_gaps else None,
        "leaf_uses": leaf_uses,
        "train_cost": round(train_cost, 2),
        "eval_cost": round(ag.agent.kernel.total_cost_spent - train_cost, 2),
        "goal_rate": round(float(mean(goals)), 4),
        "mean_max_pos": round(float(mean(max_ps)), 4),
        "mean_steps": round(float(mean(steps_l)), 2),
        "s1_ratio": round(float(s1_c) / max(s1_c + s2_c, 1), 3),
        "cost": round(float(ag.agent.kernel.total_cost_spent), 2),
    }


def _r4b_worker(task: Tuple[str, int, bytes]) -> Tuple[str, int, Dict[str, Any]]:
    arm, seed, snapshot = task
    core = LearningCore.from_dict(json.loads(snapshot)).clone(seed_offset=seed) if arm != "cold" else None
    ag = UnifiedControlAgent(
        obs_dim=6,
        action_space=(0, 1),
        config=UnifiedControlConfig(
            horizon=5,
            lag=0,
            max_rollout_seqs=32,
            cold_start_steps=80,
            enable_self_meta=True,
            seed=seed,
        ),
        stream=f"r4b_fl_{arm}_{seed}",
        learning_core=core,
        passive_config=PassiveConfig() if arm == "base_core_passive" else None,
    )
    for ep in range(30):
        raw_tr = Flappy(seed=200 * seed + ep, max_t=600, gravity=0.0018, flap=0.022, drag=0.05)
        ag.run_episode(connect_world(raw_tr), max_steps=600, train=True)

    train_cost = ag.agent.kernel.total_cost_spent
    st_l, pp_l, s1_c, s2_c = [], [], 0, 0
    for es in range(6000, 6010):
        raw_ev = Flappy(seed=es, max_t=600, gravity=0.0018, flap=0.022, drag=0.05)
        out = ag.run_episode(connect_world(raw_ev), max_steps=600, train=False)
        st_l.append(int(out["steps"]))
        pp_l.append(int(raw_ev.passed))
        s1_c += int(out.get("system1_steps", 0))
        s2_c += int(out.get("system2_steps", 0))

    return arm, seed, {
        "seed": seed,
        "train_cost": round(train_cost, 2),
        "eval_cost": round(ag.agent.kernel.total_cost_spent - train_cost, 2),
        "mean_steps": round(float(mean(st_l)), 2),
        "mean_pipes": round(float(mean(pp_l)), 2),
        "max_pipes": int(max(pp_l)),
        "s1_ratio": round(float(s1_c) / max(s1_c + s2_c, 1), 3),
        "cost": round(float(ag.agent.kernel.total_cost_spent), 2),
    }


def run_r4_physics_control(base_core: LearningCore, seeds: Tuple[int, ...] = (10, 11)) -> Dict[str, Any]:
    snapshot = _core_snapshot(base_core)
    arms = ("cold", "base_core", "base_core_passive")

    # R4a: DelayedMountainCar (lag=1, 3 actions, sparse momentum goal)
    mc_random_goals: List[int] = []
    mc_random_pos: List[float] = []
    rng_rand = np.random.default_rng(77)
    for es in range(5000, 5010):
        env_r = DelayedMountainCar(seed=es, lag=1, cap=200, progress_weight=0.25)
        env_r.reset()
        max_p = env_r.position
        for _ in range(200):
            _, _, done = env_r.step(int(rng_rand.integers(0, 3)))
            if env_r.position > max_p:
                max_p = env_r.position
            if done:
                break
        mc_random_goals.append(int(env_r.passed > 0))
        mc_random_pos.append(float(max_p))

    # R4b: Nonlinear quadratic-drag Flappy (unseen drag=0.05, gravity=0.0018, flap=0.022)
    fl_rand_steps: List[int] = []
    fl_rand_pipes: List[int] = []
    for es in range(6000, 6010):
        env_r = Flappy(seed=es, max_t=600, gravity=0.0018, flap=0.022, drag=0.05)
        # The controller also resets after construction, consuming the next world RNG draws.
        env_r.reset()
        while not env_r.dead:
            env_r.step(int(rng_rand.integers(0, 2)))
        fl_rand_steps.append(int(env_r.t))
        fl_rand_pipes.append(int(env_r.passed))

    mc_res: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    fl_res: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arms}
    with ProcessPoolExecutor(max_workers=4) as pool:
        jobs = [(arm, seed, snapshot if arm != "cold" else b"") for seed in seeds for arm in arms]
        mc_futs = [pool.submit(_r4a_worker, job) for job in jobs]
        fl_futs = [pool.submit(_r4b_worker, job) for job in jobs]
        for fut in mc_futs:
            arm, _, res = fut.result()
            mc_res[arm].append(res)
        for fut in fl_futs:
            arm, _, res = fut.result()
            fl_res[arm].append(res)

    return {
        "r4a_delayed_mountaincar": {
            "random_baseline": {
                "goal_rate": round(float(mean(mc_random_goals)), 4),
                "mean_max_pos": round(float(mean(mc_random_pos)), 4),
            },
            "cold_mean": {k: round(float(mean(r[k] for r in mc_res["cold"])), 4) for k in ("goal_rate", "mean_max_pos", "mean_steps", "s1_ratio", "cost")},
            "base_core_mean": {k: round(float(mean(r[k] for r in mc_res["base_core"])), 4) for k in ("goal_rate", "mean_max_pos", "mean_steps", "s1_ratio", "cost")},
            "base_core_passive_mean": {k: round(float(mean(r[k] for r in mc_res["base_core_passive"])), 4) for k in ("goal_rate", "mean_max_pos", "mean_steps", "s1_ratio", "cost")},
            "per_seed": mc_res,
        },
        "r4b_nonlinear_drag_flappy": {
            "random_baseline": {
                "mean_steps": round(float(mean(fl_rand_steps)), 2),
                "mean_pipes": round(float(mean(fl_rand_pipes)), 2),
            },
            "cold_mean": {k: round(float(mean(r[k] for r in fl_res["cold"])), 4) for k in ("mean_steps", "mean_pipes", "max_pipes", "s1_ratio", "cost")},
            "base_core_mean": {k: round(float(mean(r[k] for r in fl_res["base_core"])), 4) for k in ("mean_steps", "mean_pipes", "max_pipes", "s1_ratio", "cost")},
            "base_core_passive_mean": {k: round(float(mean(r[k] for r in fl_res["base_core_passive"])), 4) for k in ("mean_steps", "mean_pipes", "max_pipes", "s1_ratio", "cost")},
            "per_seed": fl_res,
        },
    }


def main() -> None:
    t0 = time.time()
    base_core = _load_base_core()
    fingerprint = hashlib.sha256(_core_snapshot(base_core)).hexdigest()
    source_hashes = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [Path(__file__).resolve(), *sorted((ROOT / "core/self_growing").rglob("*.py"))]
    }
    seeds = (10, 11)

    print("=== R1: Real Chinese Retrieval Reranking (DuReader-Retrieval) ===", flush=True)
    r1 = run_r1_dureader_rerank(base_core, seeds)
    print(f"  Lexical:   {r1['lexical_baseline']}", flush=True)
    print(f"  Cold:      {r1['cold_mean']}", flush=True)
    print(f"  Base Core: {r1['base_core_mean']}", flush=True)
    print(f"  Core+Pass: {r1['base_core_passive_mean']}", flush=True)

    print("=== R2: Real Hidden-Operator Symbolic Induction (math_op) ===", flush=True)
    r2 = run_r2_math_op_induction(base_core, seeds)
    for op, rep in r2["per_operator"].items():
        print(
            f"  Op {op!r}: base={rep['mean_baseline_mae']} cold={rep['cold_mae']} (ex={rep['cold_exact']}) "
            f"core={rep['base_core_mae']} (ex={rep['base_core_exact']}) "
            f"core+pass={rep['base_core_passive_mae']} (ex={rep['base_core_passive_exact']}) rules={rep['sample_rules']}",
            flush=True,
        )
    print(f"  Mixed 4-op: {r2['mixed_4op']}", flush=True)

    print("=== R3: Real Chinese Text Confidence Calibration (wiki_zhihu) ===", flush=True)
    r3 = run_r3_wiki_zhihu_calibration(base_core, seeds)
    print(f"  Empirical: {r3['empirical_top1_baseline']}", flush=True)
    print(f"  Cold:      {r3['cold_mean']}", flush=True)
    print(f"  Base Core: {r3['base_core_mean']}", flush=True)
    print(f"  Core+Pass: {r3['base_core_passive_mean']}", flush=True)

    print("=== R4: Real Nonlinear Physics Control (MountainCar + Drag-Flappy) ===", flush=True)
    r4 = run_r4_physics_control(base_core, seeds)
    print(f"  R4a MountainCar: rand={r4['r4a_delayed_mountaincar']['random_baseline']} cold={r4['r4a_delayed_mountaincar']['cold_mean']} core={r4['r4a_delayed_mountaincar']['base_core_mean']} pass={r4['r4a_delayed_mountaincar']['base_core_passive_mean']}", flush=True)
    print(f"  R4b Drag-Flappy: rand={r4['r4b_nonlinear_drag_flappy']['random_baseline']} cold={r4['r4b_nonlinear_drag_flappy']['cold_mean']} core={r4['r4b_nonlinear_drag_flappy']['base_core_mean']} pass={r4['r4b_nonlinear_drag_flappy']['base_core_passive_mean']}", flush=True)

    elapsed = round(time.time() - t0, 2)
    report = {
        "elapsed_s": elapsed,
        "base_core_path": str(BASE_CORE_PATH),
        "base_core_payload_sha256": fingerprint,
        "source_sha256": source_hashes,
        "seeds": seeds,
        "r1_dureader_retrieval": r1,
        "r2_math_op": r2,
        "r3_wiki_zhihu_calibration": r3,
        "r4_physics_control": r4,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full real-task report -> {OUT_JSON} ({elapsed}s)", flush=True)


if __name__ == "__main__":
    main()
