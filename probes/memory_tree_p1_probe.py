"""P1 verification:
  Part A: 3-Level Compression Tree (Section -> Passage -> Frame) on 20- to
          60-sentence long documents (including length extrapolation 3x longer
          than training, repeated state overwrites, 2-hop/3-hop reasoning,
          zero-shot unseen rooms, and section_k hard pruning).
  Part B: Strictly-causal Chunk-Augmented Residual MemoryTreeQKV A/B on
          frozen real_zh_v1 Chinese corpora (``stories`` and ``c3``).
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

from core.arch.memory_tree_qkv import MemoryTreeQKV, MemoryTreeQKVConfig
from core.arch.symbol_chunker import ChunkerConfig, UnsupervisedSymbolChunker
from fit_heads import Pack, load_task  # noqa: E402
from residual_controls import paired  # noqa: E402
import probes.wiki_zhihu_text_probe as wiki  # noqa: E402

OUT_JSON = ROOT / "results" / "structured_text" / "memory_tree_p1_probe.json"

# ---------------- Part A: Long-Document 3-Level Tree Stress Test ----------------
PEOPLE = ("小明", "小刚", "小强", "小伟", "小军", "小杰")
OBJECTS = ("苹果", "书本", "钥匙", "杯子", "雨伞", "手表")
SEEN_ROOMS = ("厨房", "卧室", "客厅", "花园", "书房", "阳台")
UNSEEN_ROOMS = ("阁楼", "仓库", "车库", "大厅")
NOISE_ACTS = ("坐下", "休息", "看书", "喝水", "思考", "散步")
MARKERS = ("去了", "后来", "随后", "拿起了", "在", "问", "在哪", "谁拿着", "？", "。", "答")

LD_VOCAB = ("<UNK>",) + PEOPLE + OBJECTS + SEEN_ROOMS + UNSEEN_ROOMS + NOISE_ACTS + MARKERS
LD_STOI = {w: i for i, w in enumerate(LD_VOCAB)}


def _enc(words: Sequence[str]) -> List[int]:
    return [LD_STOI[w] for w in words]


def _gen_long_doc_example(
    rng: np.random.Generator,
    rooms: Sequence[str],
    *,
    num_sentences: int,
    query_kind: str = "obj_loc",
) -> Tuple[List[List[int]], List[int], int]:
    """Generate a ``num_sentences``-long Chinese story with repeated overwrites & distractors."""
    ppl = rng.choice(PEOPLE, size=4, replace=False).tolist()
    objs = rng.choice(OBJECTS, size=3, replace=False).tolist()
    rms = rng.choice(rooms, size=min(len(rooms), 4), replace=False).tolist()
    loc = {ppl[i]: rms[i % len(rms)] for i in range(4)}
    holder = {objs[i]: ppl[i] for i in range(3)}

    story: List[List[str]] = [[p, "去了", loc[p], "。"] for p in ppl]
    rng.shuffle(story)

    # Pickups happen early-to-mid document; overwrites & noise distractors fill the rest!
    remaining = max(num_sentences - len(story) - len(objs), 2)
    pick_slots = sorted(rng.choice(remaining + len(objs), size=len(objs), replace=False).tolist())
    pick_map = {slot: [holder[objs[k]], "拿起了", objs[k], "。"] for k, slot in enumerate(pick_slots)}

    for step in range(remaining + len(objs)):
        if step in pick_map:
            story.append(pick_map[step])
        elif rng.random() < 0.35:
            # Real location overwrite
            p = ppl[int(rng.integers(0, len(ppl)))]
            avail = [r for r in rooms if r != loc[p]]
            nr = avail[int(rng.integers(0, len(avail)))]
            loc[p] = nr
            verb = ["后来", "去了"] if rng.random() < 0.5 else ["随后", "去了"]
            story.append([p] + verb + [nr, "。"])
        else:
            # Ambient distractor sentence (mentions a person/room/activity without changing location)
            p = ppl[int(rng.integers(0, len(ppl)))]
            act = NOISE_ACTS[int(rng.integers(0, len(NOISE_ACTS)))]
            story.append([p, "在", loc[p], act, "。"])

    q_obj = objs[int(rng.integers(0, len(objs)))]
    q_person = holder[q_obj]
    if query_kind == "person_loc":
        p_ask = ppl[int(rng.integers(0, len(ppl)))]
        return [_enc(s) for s in story], _enc(["问", p_ask, "在哪", "？", "答"]), LD_STOI[loc[p_ask]]
    if query_kind == "obj_holder":
        return [_enc(s) for s in story], _enc(["问", q_obj, "谁拿着", "？", "答"]), LD_STOI[q_person]
    return [_enc(s) for s in story], _enc(["问", q_obj, "在哪", "？", "答"]), LD_STOI[loc[q_obj] if q_obj in loc else loc[q_person]]


def run_part_a_long_docs() -> Dict[str, object]:
    print("=== Part A: 3-Level Compression Tree on 20- to 60-Sentence Long Documents ===", flush=True)
    rng = np.random.default_rng(101)
    # Train ONLY on 14-24 sentence stories (never sees 60-sentence length during training!)
    train = []
    for _ in range(500):
        L = int(rng.integers(14, 25))
        train.append(_gen_long_doc_example(rng, SEEN_ROOMS, num_sentences=L, query_kind="person_loc"))
    for _ in range(500):
        L = int(rng.integers(14, 25))
        train.append(_gen_long_doc_example(rng, SEEN_ROOMS, num_sentences=L, query_kind="obj_holder"))
    for _ in range(1400):
        L = int(rng.integers(14, 25))
        train.append(_gen_long_doc_example(rng, SEEN_ROOMS, num_sentences=L, query_kind="obj_loc"))
    rng.shuffle(train)

    test_splits = {
        "L20_2hop": [_gen_long_doc_example(rng, SEEN_ROOMS, num_sentences=20, query_kind="obj_loc") for _ in range(150)],
        "L40_2hop_extrap": [_gen_long_doc_example(rng, SEEN_ROOMS, num_sentences=40, query_kind="obj_loc") for _ in range(150)],
        "L60_2hop_extrap": [_gen_long_doc_example(rng, SEEN_ROOMS, num_sentences=60, query_kind="obj_loc") for _ in range(150)],
        "L60_unseen_rooms": [_gen_long_doc_example(rng, UNSEEN_ROOMS, num_sentences=60, query_kind="obj_loc") for _ in range(150)],
    }

    out: Dict[str, object] = {}
    for name, sec_sz in (("Tree_2level", 0), ("Tree_3level_S6", 6)):
        cfg = MemoryTreeQKVConfig(
            dim=40, num_heads=4, num_hops=3, passage_mode="structured",
            enable_prev_link=True, symmetric_qk=True, enable_pointer=True,
            pointer_aux_weight=1.0, section_size=sec_sz, section_k=0,
            section_prior=0.5, lr=0.004, weight_decay=1e-3, seed=7,
        )
        t0 = time.perf_counter()
        m = MemoryTreeQKV(len(LD_VOCAB), config=cfg)
        hist = m.fit_examples(train, epochs=45, batch_size=32)
        tr_sec = time.perf_counter() - t0

        eval_modes = [("full", 0)] if sec_sz == 0 else [("full", 0), ("sec_k=3", 3), ("sec_k=2", 2)]
        arm_res: Dict[str, object] = {"train_sec": round(tr_sec, 1), "loss_end": round(hist[-1], 4), "evals": {}}
        for tag, sk in eval_modes:
            sc = {}
            for sp, exs in test_splits.items():
                qs = [(p, q) for p, q, _ in exs]
                ys = np.array([y for _, _, y in exs])
                preds = m.predict_examples(qs, use_pointer_only=True, section_k=sk).argmax(-1)
                sc[sp] = round(float(np.mean(preds == ys)), 4)
            arm_res["evals"][tag] = sc
            print(f"  {name:15s} [{tag:7s}] ({tr_sec:.1f}s, loss={hist[-1]:.4f}): {sc}", flush=True)

        if sec_sz > 0:
            g60 = m.build_memory_graph(test_splits["L60_2hop_extrap"][0][0])
            arm_res["L60_graph_summary"] = g60.summary()
            print(f"    L60 MemoryGraph summary: {arm_res['L60_graph_summary']}", flush=True)
        out[name] = arm_res
    return out


# ---------------- Part B: Causal Chunk-Augmented Residual on Real Chinese ----------------
def _split_pack_logits(pack: Pack) -> List[np.ndarray]:
    out: List[np.ndarray] = []
    start = 0
    for a in pack.docs:
        end = start + len(a) - 1
        out.append(pack.logits[start:end].astype(np.float64))
        start = end
    return out


def _eval_pack_probs(
    model: MemoryTreeQKV, pack: Pack, chunk_ids_list: Sequence[np.ndarray] | None = None,
) -> np.ndarray:
    base_probs = wiki._softmax(pack.logits).astype(np.float64)
    out = base_probs.copy()
    doc_logits = _split_pack_logits(pack)
    start = 0
    for idx, (a, b_log) in enumerate(zip(pack.docs, doc_logits)):
        end = start + len(a) - 1
        c_ids = None if chunk_ids_list is None else chunk_ids_list[idx]
        probs, q_pos = model.predict_document_probs(a, base_logits=b_log, chunk_ids=c_ids)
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


def run_part_b_chunk_augmented_real_zh() -> Dict[str, object]:
    print("\n=== Part B: Strictly-Causal Chunk-Augmented Residual Tree A/B (stories & c3) ===", flush=True)
    out: Dict[str, object] = {}
    for task in ("stories", "c3"):
        out_dir, vocab, w, _, docs = load_task(task)
        with (out_dir / "heads.pkl").open("rb") as f:
            h = pickle.load(f)
        for a in docs["train"]:
            w.context_features.fit(a)

        b_ids = tuple(i for i, ch in enumerate(vocab) if ch in ("。", "？", "！", "\n"))
        if task == "stories":
            tr_docs, dev_docs, va_docs = docs["train"], docs["discovery"], docs["val"]
            epochs, docs_per_step = 12, 4
        else:
            tr_docs, dev_docs, va_docs = docs["discovery"][:600], docs["discovery"][600:], docs["val"]
            epochs, docs_per_step = 8, 16

        tr_pack = Pack(w, tr_docs, False)
        dev_pack = Pack(w, dev_docs, False)
        va_pack = Pack(w, va_docs, True)
        tr_base_logits = _split_pack_logits(tr_pack)
        dev_y = dev_pack.stream[1:]
        dev_valid = dev_y > 0

        # Train unsupervised chunker strictly on train split!
        chunker = UnsupervisedSymbolChunker(
            len(vocab),
            ChunkerConfig(max_merges=256, min_pair_count=10, max_chunk_len=4, stop_ids=b_ids),
        ).fit(tr_docs).freeze()
        tr_chunks = [chunker.causal_suffix_chunks(a) for a in tr_docs]
        dev_chunks = [chunker.causal_suffix_chunks(a) for a in dev_docs]
        va_chunks = [chunker.causal_suffix_chunks(a) for a in va_docs]

        va_base_p = wiki._softmax(va_pack.logits)
        va_full_base = _apply_full_stack(va_pack, h, va_base_p)

        arm_probs: Dict[str, np.ndarray] = {}
        task_res: Dict[str, object] = {"merges": len(chunker.merges)}
        for arm_name, use_chunks in (("char_only", False), ("chunk_augmented", True)):
            cfg = MemoryTreeQKVConfig(
                dim=32, num_heads=4, num_hops=2, max_segment_len=24, chunk_size=24,
                boundary_ids=b_ids, passage_mode="structured", enable_prev_link=True,
                symmetric_qk=True, enable_pointer=True, pointer_aux_weight=0.0,
                residual_zero_init=True, max_prior_passages=16,
                chunk_vocab_size=(1 + len(chunker.merges)) if use_chunks else 0,
                lr=0.003, weight_decay=2e-3, seed=7,
            )
            m = MemoryTreeQKV(len(vocab), config=cfg)
            m.params["b_ptr_gate"][0] = -3.0

            t0 = time.perf_counter()
            best_dev = float("inf")
            best_p = None
            for ep in range(epochs):
                m.fit_documents(
                    tr_docs, base_logits_list=tr_base_logits,
                    chunk_ids_list=tr_chunks if use_chunks else None,
                    epochs=1, docs_per_step=docs_per_step, seed=7 + ep, cosine_lr=False,
                )
                dp = _eval_pack_probs(m, dev_pack, dev_chunks if use_chunks else None)
                dn = float(-np.mean(np.log(np.maximum(dp[dev_valid, dev_y[dev_valid]], 1e-12))))
                if dn < best_dev:
                    best_dev = dn
                    best_p = {k: v.copy() for k, v in m.params.items()}
            el = time.perf_counter() - t0
            if best_p is not None:
                m.params = best_p

            vp = _eval_pack_probs(m, va_pack, va_chunks if use_chunks else None)
            vfp = _apply_full_stack(va_pack, h, vp)
            arm_probs[arm_name] = vfp

            vs_rc = paired(va_pack, va_base_p, vp)
            vs_full = paired(va_pack, va_full_base, vfp)
            task_res[arm_name] = {
                "train_sec": round(el, 1),
                "vs_rc_gain": round(float(vs_rc["gain"]), 5),
                "vs_rc_ci95": [round(float(x), 5) for x in vs_rc["ci"]],
                "vs_rc_hits": int(vs_rc["hit_change"]),
                "vs_full_gain": round(float(vs_full["gain"]), 5),
                "vs_full_ci95": [round(float(x), 5) for x in vs_full["ci"]],
                "vs_full_hits": int(vs_full["hit_change"]),
                "vs_full_ci_top1": [round(float(x), 5) for x in vs_full["ci_top1"]],
            }
            print(
                f"  [{task:7s}] {arm_name:15s} ({el:.1f}s) | vs_RC={vs_rc['gain']:+.5f} hits={vs_rc['hit_change']:+4d} | "
                f"vs_FULL={vs_full['gain']:+.5f} CI={[round(x,5) for x in vs_full['ci']]} hits={vs_full['hit_change']:+4d}",
                flush=True,
            )

        ab = paired(va_pack, arm_probs["char_only"], arm_probs["chunk_augmented"])
        task_res["chunk_vs_char_ab"] = {
            "gain": round(float(ab["gain"]), 5),
            "ci95": [round(float(x), 5) for x in ab["ci"]],
            "net_hits": int(ab["hit_change"]),
        }
        print(
            f"  [{task:7s}] A/B (chunk - char on full stack): gain={ab['gain']:+.5f} "
            f"CI={[round(x,5) for x in ab['ci']]} net_hits={ab['hit_change']:+4d}",
            flush=True,
        )
        out[task] = task_res
    return out


def main() -> None:
    t0 = time.perf_counter()
    pa = run_part_a_long_docs()
    pb = run_part_b_chunk_augmented_real_zh()
    report = {"part_a_long_docs": pa, "part_b_chunk_real_zh": pb, "elapsed_sec": round(time.perf_counter() - t0, 1)}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to {OUT_JSON} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
