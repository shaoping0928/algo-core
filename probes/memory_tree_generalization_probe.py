"""Cross-task generalization audit for MemoryTreeQKV.

Tests the exact unmodified ``core/arch/memory_tree_qkv.py`` on two harder
regimes beyond M1-M4:
  Part 1 (M5 Hard Linguistic Reasoning):
    - M5a: Same-gender ambiguous pronouns (two males both using '他' ->
           gender cannot disambiguate; requires local antecedent binding)
    - M5b: Object handoff ('A把O给了B') + negation ('A没去R') + state update
    - M5c: Zero-shot unseen rooms on M5a + M5b via 2-level tree leaf pointer
  Part 2 (Real Open-Domain Chinese Text, read-only on frozen real_zh_v1):
    - Evaluates raw character-level MemoryTreeQKV (standalone & blended with
      frozen SymbolWorldModel) on held-out ``stories`` and ``c3`` validation
      positions, strictly causal with zero task heuristics.
"""
from __future__ import annotations

import json
from pathlib import Path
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
from core.arch.symbol_world import build_symbol_world

OUT_JSON = ROOT / "results" / "structured_text" / "memory_tree_generalization_probe.json"

# ---------------- Part 1: M5 (Ambiguous same-gender pronoun, handoff, negation) ----------------
MALES = ("小明", "小刚", "小强", "小伟", "小军", "小杰")
OBJECTS = ("苹果", "书本", "钥匙", "杯子", "雨伞", "手表")
SEEN_ROOMS = ("厨房", "卧室", "客厅", "花园", "书房", "阳台")
UNSEEN_ROOMS = ("阁楼", "仓库", "车库", "大厅")
M5_MARKERS = (
    "他", "去了", "进了", "没去", "后来", "随后",
    "拿起了", "把", "给了", "问", "在哪", "谁拿着", "？", "。", "答",
)
M5_VOCAB = ("<UNK>",) + MALES + OBJECTS + SEEN_ROOMS + UNSEEN_ROOMS + M5_MARKERS
M5_STOI = {w: i for i, w in enumerate(M5_VOCAB)}


def _enc(words: Sequence[str]) -> List[int]:
    return [M5_STOI[w] for w in words]


def _dec(ids: Sequence[int]) -> str:
    return "".join(M5_VOCAB[int(i)] for i in ids)


def _gen_m5a_same_gender_pronoun(
    rng: np.random.Generator, rooms: Sequence[str], *, query_kind: str = "obj_loc",
) -> Tuple[List[List[int]], List[int], int]:
    """Two DIFFERENT males both referred to as '他' — gender carries ZERO info!"""
    p1, p2 = rng.choice(MALES, size=2, replace=False).tolist()
    o1, o2 = rng.choice(OBJECTS, size=2, replace=False).tolist()
    rms = rng.choice(rooms, size=min(len(rooms), 4), replace=False).tolist()
    r1, r2 = rms[0], rms[1]
    loc = {p1: r1, p2: r2}
    # Both sentences use '他' — must resolve by local structural proximity!
    story = [
        [p1, "进了", r1, "。"],
        ["他", "拿起了", o1, "。"],
        [p2, "进了", r2, "。"],
        ["他", "拿起了", o2, "。"],
    ]
    movers = [p1, p2]
    rng.shuffle(movers)
    for p in movers:
        if rng.random() < 0.7:
            avail = [r for r in rooms if r != loc[p]]
            nr = avail[int(rng.integers(0, len(avail)))]
            loc[p] = nr
            verb = ["后来", "去了"] if rng.random() < 0.5 else ["随后", "去了"]
            story.append([p] + verb + [nr, "。"])

    pick_first = bool(rng.random() < 0.5)
    qp = p1 if pick_first else p2
    qo = o1 if pick_first else o2
    if query_kind == "obj_holder":
        return [_enc(s) for s in story], _enc(["问", qo, "谁拿着", "？", "答"]), M5_STOI[qp]
    return [_enc(s) for s in story], _enc(["问", qo, "在哪", "？", "答"]), M5_STOI[loc[qp]]


def _gen_m5b_handoff_negation(
    rng: np.random.Generator, rooms: Sequence[str], *, query_kind: str = "obj_loc",
) -> Tuple[List[List[int]], List[int], int]:
    """Negation ('没去') + Object handoff ('A把O给了B') + state overwrite."""
    ppl = rng.choice(MALES, size=3, replace=False).tolist()
    objs = rng.choice(OBJECTS, size=2, replace=False).tolist()
    rms = rng.choice(rooms, size=len(rooms), replace=False).tolist()
    loc = {ppl[i]: rms[i] for i in range(3)}

    story: List[List[str]] = []
    # Mix true moves and negated non-moves ('没去') in random order!
    init_sents: List[List[str]] = []
    for p in ppl:
        init_sents.append([p, "去了", loc[p], "。"])
        if rng.random() < 0.65:
            fake_r = [r for r in rooms if r != loc[p]][int(rng.integers(0, len(rooms) - 1))]
            init_sents.append([p, "没去", fake_r, "。"])
    rng.shuffle(init_sents)
    story.extend(init_sents)

    # Pick up 2 objects, then hand off one (or both) to another person!
    h1, h2 = ppl[0], ppl[1]
    holder = {objs[0]: h1, objs[1]: h2}
    story.append([h1, "拿起了", objs[0], "。"])
    story.append([h2, "拿起了", objs[1], "。"])

    # Handoff of objs[0] (70% chance) or objs[1] (70% chance) in random order
    handoff_objs = list(objs)
    rng.shuffle(handoff_objs)
    for o in handoff_objs:
        if rng.random() < 0.7:
            giver = holder[o]
            rcvs = [p for p in ppl if p != giver]
            rcvr = rcvs[int(rng.integers(0, len(rcvs)))]
            story.append([giver, "把", o, "给了", rcvr, "。"])
            holder[o] = rcvr

    # Late negated distractor after real moves!
    neg_p = ppl[int(rng.integers(0, 3))]
    fake_r2 = [r for r in rooms if r != loc[neg_p]][int(rng.integers(0, len(rooms) - 1))]
    story.append([neg_p, "没去", fake_r2, "。"])

    qo = objs[int(rng.integers(0, 2))]
    qp = holder[qo]
    if query_kind == "person_loc":
        p_ask = ppl[int(rng.integers(0, 3))]
        return [_enc(s) for s in story], _enc(["问", p_ask, "在哪", "？", "答"]), M5_STOI[loc[p_ask]]
    if query_kind == "obj_holder":
        return [_enc(s) for s in story], _enc(["问", qo, "谁拿着", "？", "答"]), M5_STOI[qp]
    return [_enc(s) for s in story], _enc(["问", qo, "在哪", "？", "答"]), M5_STOI[loc[qp]]


def run_part1_m5() -> Dict[str, object]:
    print("=== Part 1: M5 Hard Linguistic Reasoning (Same-Gender '他/他', Handoff, Negation) ===", flush=True)
    rng = np.random.default_rng(77)
    train = []
    for _ in range(550):
        train.append(_gen_m5a_same_gender_pronoun(rng, SEEN_ROOMS, query_kind="obj_holder"))
    for _ in range(950):
        train.append(_gen_m5a_same_gender_pronoun(rng, SEEN_ROOMS, query_kind="obj_loc"))
    for _ in range(450):
        train.append(_gen_m5b_handoff_negation(rng, SEEN_ROOMS, query_kind="person_loc"))
    for _ in range(550):
        train.append(_gen_m5b_handoff_negation(rng, SEEN_ROOMS, query_kind="obj_holder"))
    for _ in range(1100):
        train.append(_gen_m5b_handoff_negation(rng, SEEN_ROOMS, query_kind="obj_loc"))
    rng.shuffle(train)

    splits = {
        "M5a_same_gender_pron": [_gen_m5a_same_gender_pronoun(rng, SEEN_ROOMS, query_kind="obj_loc") for _ in range(250)],
        "M5b_handoff_neg": [_gen_m5b_handoff_negation(rng, SEEN_ROOMS, query_kind="obj_loc") for _ in range(250)],
        "M5b_neg_person_loc": [_gen_m5b_handoff_negation(rng, SEEN_ROOMS, query_kind="person_loc") for _ in range(200)],
        "M5c_unseen_M5a": [_gen_m5a_same_gender_pronoun(rng, UNSEEN_ROOMS, query_kind="obj_loc") for _ in range(150)],
        "M5c_unseen_M5b": [_gen_m5b_handoff_negation(rng, UNSEEN_ROOMS, query_kind="obj_loc") for _ in range(150)],
    }

    # Baseline: RC SymbolWorldModel
    rc = build_symbol_world(charset=list(M5_VOCAB), hidden_dim=64, batch_size=64, lr=0.015, seed=7, use_gpu=False)
    flat_tr = np.concatenate([
        np.asarray([t for seg in p for t in seg] + q + [y], dtype=np.int64) for p, q, y in train
    ])
    rc.fit_stream(flat_tr, epochs=12, stream_chunks=16)
    rc_scores = {}
    for k, exs in splits.items():
        hits = 0
        for p, q, y in exs:
            seq = np.asarray([t for seg in p for t in seg] + q, dtype=np.int32)
            xw, _ = rc._rollout_circuit_window_cpu(seq[None, :], None)
            lg = rc._batch_logits(xw[0])
            hits += int(int(np.argmax(lg[-1])) == int(y))
        rc_scores[k] = round(hits / len(exs), 4)
    print("  RC_SymbolWorldModel    :", rc_scores, flush=True)

    # MemoryTreeQKV (exact same unmodified class!)
    cfg = MemoryTreeQKVConfig(
        dim=48, num_heads=4, num_hops=3, passage_mode="structured",
        symmetric_qk=True, enable_pointer=True, pointer_aux_weight=1.0,
        coarse_k=0, lr=0.004, weight_decay=1e-3, seed=7,
    )
    t0 = time.perf_counter()
    m = MemoryTreeQKV(len(M5_VOCAB), config=cfg)
    hist = m.fit_examples(train, epochs=55, batch_size=32)
    el = time.perf_counter() - t0

    ptr_scores = {}
    vocab_scores = {}
    for k, exs in splits.items():
        qs = [(p, q) for p, q, _ in exs]
        ys = np.array([y for _, _, y in exs])
        ptr_scores[k] = round(float(np.mean(m.predict_examples(qs, use_pointer_only=True).argmax(-1) == ys)), 4)
        vocab_scores[k] = round(float(np.mean(m.predict_examples(qs, use_pointer_only=False).argmax(-1) == ys)), 4)
    print(f"  Tree_3hop_SymQK (vocab, {el:.1f}s, loss={hist[-1]:.4f}): {vocab_scores}", flush=True)
    print(f"  Tree_3hop_SymQK (2-lvl ptr): {ptr_scores}", flush=True)

    # Sample traces
    from dataclasses import replace
    orig_cfg = m.config
    m.config = replace(orig_cfg, pointer_only=True)
    traces = {}
    try:
        for k in ("M5a_same_gender_pron", "M5b_handoff_neg", "M5c_unseen_M5b"):
            p, q, y = splits[k][0]
            tr = m.trace_example(p, q)
            sents = [_dec(s) for s in p]
            traces[k] = {
                "passages": sents,
                "query": _dec(q),
                "true": M5_VOCAB[y],
                "pred": M5_VOCAB[tr["pred"]],
                "hops": [(h["hop"], sents[h["top_passage"]], round(h["top_weight"], 3)) for h in tr["hops"]],
                "pointer": (sents[tr["pointer"]["top_passage"]], M5_VOCAB[tr["pointer"]["top_leaf_token"]], tr["pointer"]["top_leaf_weight"]),
            }
            print(f"\n  [M5 Trace {k}] Q={_dec(q)} True={M5_VOCAB[y]} Pred={M5_VOCAB[tr['pred']]}", flush=True)
            for i, s in enumerate(sents):
                print(f"    P{i}: {s}", flush=True)
            print(f"    Hops: {traces[k]['hops']} | Ptr: {traces[k]['pointer']}", flush=True)
    finally:
        m.config = orig_cfg
    return {"rc_baseline": rc_scores, "tree_vocab": vocab_scores, "tree_ptr": ptr_scores, "traces": traces}


# ---------------- Part 2: Real Open-Domain Chinese Text (stories & c3) ----------------
def _sample_doc_examples(
    docs: Sequence[np.ndarray],
    boundary_ids: Tuple[int, ...],
    *,
    max_examples: int,
    max_prior_passages: int = 12,
    max_seg_len: int = 24,
    seed: int = 7,
) -> Tuple[List[Tuple[List[List[int]], List[int], int]], np.ndarray]:
    """Extract strictly causal (prior_passages, cur_prefix, next_char) + global offsets."""
    all_items = []
    offset = 0
    for doc in docs:
        segs = segment_token_stream(doc, boundary_ids=boundary_ids, chunk_size=max_seg_len)
        # Re-split overly long segments cleanly at max_seg_len
        clipped_segs: List[np.ndarray] = []
        for s in segs:
            for st in range(0, len(s), max_seg_len):
                clipped_segs.append(s[st : st + max_seg_len])
        pos = 0
        for p_idx, seg in enumerate(clipped_segs):
            prior = [s.tolist() for s in clipped_segs[max(0, p_idx - max_prior_passages) : p_idx]]
            for local_t in range(len(seg)):
                global_t = pos + local_t
                if global_t < len(doc) - 1:
                    nxt = int(doc[global_t + 1])
                    if nxt > 0:
                        all_items.append((prior, seg[: local_t + 1].tolist(), nxt, offset + global_t))
            pos += len(seg)
        offset += len(doc) - 1

    if len(all_items) > max_examples:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(len(all_items), size=max_examples, replace=False))
        chosen = [all_items[i] for i in idx]
    else:
        chosen = all_items
    examples = [(a, b, c) for a, b, c, _ in chosen]
    g_indices = np.array([d for _, _, _, d in chosen], dtype=np.int64)
    return examples, g_indices


def run_part2_real_zh() -> Dict[str, object]:
    print("\n=== Part 2: Real Open-Domain Chinese Character Stream (stories & c3, read-only) ===", flush=True)
    from fit_heads import Pack, load_task, take  # noqa: E402
    import probes.wiki_zhihu_text_probe as wiki  # noqa: E402

    out = {}
    for task in ("stories", "c3"):
        _, vocab, w, _, docs = load_task(task)
        b_ids = tuple(i for i, ch in enumerate(vocab) if ch in ("。", "？", "！", "\n"))
        tr_docs = take(docs["train"], 16000)
        va_docs = take(docs["val"], 4000)
        va_pack = Pack(w, va_docs, False)
        base_probs_all = wiki._softmax(va_pack.logits)

        tr_ex, _ = _sample_doc_examples(tr_docs, b_ids, max_examples=4000, seed=7)
        va_ex, va_gidx = _sample_doc_examples(va_docs, b_ids, max_examples=1500, seed=11)
        va_y = np.array([y for _, _, y in va_ex], dtype=np.int64)
        base_p = base_probs_all[va_gidx]

        def metrics(p_mat: np.ndarray) -> Dict[str, float]:
            pt = np.maximum(p_mat[np.arange(len(va_y)), va_y], 1e-12)
            nll = float(-np.mean(np.log(pt)))
            top1 = float(np.mean(p_mat.argmax(axis=-1) == va_y))
            return {"nll": round(nll, 4), "ppl": round(float(np.exp(nll)), 2), "top1": round(top1, 4)}

        cfg = MemoryTreeQKVConfig(
            dim=32, num_heads=4, num_hops=2, max_segment_len=24,
            boundary_ids=b_ids, passage_mode="structured",
            symmetric_qk=True, enable_pointer=True, pointer_aux_weight=0.2,
            coarse_k=0, lr=0.005, weight_decay=1e-3, seed=7,
        )
        t0 = time.perf_counter()
        m = MemoryTreeQKV(len(vocab), config=cfg)
        hist = m.fit_examples(tr_ex, epochs=12, batch_size=64)
        el = time.perf_counter() - t0
        tree_p = m.predict_examples([(a, b) for a, b, _ in va_ex], batch_size=128)
        base_m = metrics(base_p)
        tree_m = metrics(tree_p)

        # Check linear blend with frozen SymbolWorldModel (does tree add orthogonal signal?)
        best_alpha, best_blend = 0.0, base_m
        for alpha in (0.05, 0.1, 0.2, 0.3, 0.5):
            bm = metrics((1.0 - alpha) * base_p + alpha * tree_p)
            if bm["nll"] < best_blend["nll"]:
                best_alpha, best_blend = alpha, bm

        row = {
            "train_examples": len(tr_ex),
            "val_examples": len(va_ex),
            "train_sec": round(el, 1),
            "train_loss_end": round(hist[-1], 4),
            "frozen_SymbolWorldModel": base_m,
            "MemoryTreeQKV_standalone": tree_m,
            "best_blend_alpha": best_alpha,
            "blended_with_frozen": best_blend,
            "blend_nll_gain": round(base_m["nll"] - best_blend["nll"], 4),
        }
        out[task] = row
        print(
            f"  [{task:7s}] ({el:.1f}s) | Frozen RC: NLL={base_m['nll']} PPL={base_m['ppl']} Top1={base_m['top1']} | "
            f"Tree alone: NLL={tree_m['nll']} PPL={tree_m['ppl']} Top1={tree_m['top1']} | "
            f"Blend(a={best_alpha}): NLL={best_blend['nll']} (gain={row['blend_nll_gain']:+.4f}) Top1={best_blend['top1']}",
            flush=True,
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    p1 = run_part1_m5()
    p2 = run_part2_real_zh()
    report = {"part1_m5_hard": p1, "part2_real_zh": p2, "elapsed_sec": round(time.perf_counter() - t0, 1)}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to {OUT_JSON} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
