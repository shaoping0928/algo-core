"""Multi-hop Chinese language understanding benchmark for MemoryTreeQKV.

Tests whether upgrading the Memory Compression Tree with:
  (1) asymmetric (W_Q, W_K, W_V) addressing,
  (2) multi-hop read-write state loops,
  (3) structure-preserving passage compression, and
  (4) coarse-to-fine leaf pointers
bridges the gap from shallow symbol statistics to multi-hop relational
understanding and zero-shot unseen-entity generalization.

Benchmarks (single unified model, zero task IDs, strictly causal):
  - M1  : 1-hop state update & temporal overwrite with distractors
  - M2  : 2-hop indirect object tracking + holder movement overwrite
  - M3  : 3-hop pronoun coreference (他/她) + object tracking + overwrite
  - M4a : Held-out unseen (person, object, room) combinations (M2 + M3)
  - M4b : Zero-shot brand-new unseen rooms (阁楼/仓库/车库/大厅, 0 train hits)
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch.context_copy import ContextCopyConfig, ContextCopyHead
from core.arch.context_features import ContextFeatureConfig, SuffixContextModel
from core.arch.memory_tree_qkv import (
    MemoryTreeQKV,
    MemoryTreeQKVConfig,
    segment_token_stream,
)
from core.arch.symbol_world import build_symbol_world
from core.arch.transition_memory import RecallConfig, TransitionMemory

OUT_JSON = ROOT / "results" / "structured_text" / "memory_tree_qkv_probe.json"

MALES = ("小明", "小刚", "小强", "小伟")
FEMALES = ("小红", "小丽", "小芳", "小敏")
PEOPLE = MALES + FEMALES
PRONOUNS = ("他", "她")
OBJECTS = ("苹果", "书本", "钥匙", "杯子", "雨伞", "手表")
SEEN_ROOMS = ("厨房", "卧室", "客厅", "花园", "书房", "阳台")
UNSEEN_ROOMS = ("阁楼", "仓库", "车库", "大厅")
MARKERS = (
    "去了", "进了", "后来", "随后", "拿起了",
    "问", "在哪", "谁拿着", "是谁", "？", "。", "答",
)

VOCAB: Tuple[str, ...] = (
    ("<UNK>",) + PEOPLE + PRONOUNS + OBJECTS + SEEN_ROOMS + UNSEEN_ROOMS + MARKERS
)
STOI: Dict[str, int] = {tok: i for i, tok in enumerate(VOCAB)}
BOUNDARY_IDS = (STOI["。"], STOI["？"])


def encode_words(words: Sequence[str]) -> List[int]:
    return [STOI[w] for w in words]


def decode_words(ids: Sequence[int]) -> str:
    return "".join(VOCAB[int(i)] for i in ids)


def _is_heldout_combo(person: str, obj: str, room: str) -> bool:
    if room not in SEEN_ROOMS or person not in PEOPLE or obj not in OBJECTS:
        return False
    return (
        (PEOPLE.index(person) % 2 == 0)
        and (OBJECTS.index(obj) % 2 == 0)
        and (SEEN_ROOMS.index(room) % 2 == 0)
    )


def _gen_m1_example(
    rng: np.random.Generator, rooms: Sequence[str],
) -> Tuple[List[List[int]], List[int], int]:
    """1-hop entity state update with distractors and unbiased temporal overwrite."""
    ppl = rng.choice(PEOPLE, size=3, replace=False).tolist()
    rms = rng.choice(rooms, size=len(rooms), replace=False).tolist()
    loc = {p: rms[i] for i, p in enumerate(ppl)}
    sents = [[p, "去了", loc[p], "。"] for p in ppl]
    rng.shuffle(sents)
    # Symmetrically update 2 random people in random order (zero verb/position shortcut!)
    movers = rng.choice(ppl, size=2, replace=False).tolist()
    for p in movers:
        avail = [r for r in rooms if r != loc[p]]
        new_r = avail[int(rng.integers(0, len(avail)))]
        loc[p] = new_r
        verb = ["后来", "去了"] if rng.random() < 0.5 else ["随后", "去了"]
        sents.append([p] + verb + [new_r, "。"])
    target_p = ppl[int(rng.integers(0, len(ppl)))]
    q = ["问", target_p, "在哪", "？", "答"]
    return [encode_words(s) for s in sents], encode_words(q), STOI[loc[target_p]]


def _gen_m2_example(
    rng: np.random.Generator,
    rooms: Sequence[str],
    *,
    query_kind: str = "obj_loc",
    require_heldout: bool = False,
    forbid_heldout: bool = False,
) -> Tuple[List[List[int]], List[int], int]:
    """2-hop object tracking + unbiased holder state overwrite."""
    for _ in range(200):
        ppl = rng.choice(PEOPLE, size=3, replace=False).tolist()
        objs = rng.choice(OBJECTS, size=3, replace=False).tolist()
        rms = rng.choice(rooms, size=min(len(rooms), 4), replace=False).tolist()
        loc = {ppl[i]: rms[i] for i in range(3)}
        holder = {objs[i]: ppl[i] for i in range(3)}
        sents = [[p, "去了", loc[p], "。"] for p in ppl]
        pick_sents = [[holder[o], "拿起了", o, "。"] for o in objs]
        rng.shuffle(sents)
        rng.shuffle(pick_sents)
        story = sents + pick_sents

        # Symmetrically update 2 random people in random order (zero verb/position shortcut!)
        movers = rng.choice(ppl, size=2, replace=False).tolist()
        for p in movers:
            avail = [r for r in rooms if r != loc[p]]
            new_r = avail[int(rng.integers(0, len(avail)))]
            loc[p] = new_r
            verb = ["后来", "去了"] if rng.random() < 0.5 else ["随后", "去了"]
            story.append([p] + verb + [new_r, "。"])

        q_idx = int(rng.integers(0, 3))
        q_obj = objs[q_idx]
        q_person = holder[q_obj]
        final_room = loc[q_person]
        is_ho = _is_heldout_combo(q_person, q_obj, final_room)
        if forbid_heldout and is_ho:
            continue
        if require_heldout and not is_ho:
            continue

        if query_kind == "obj_holder":
            q = ["问", q_obj, "谁拿着", "？", "答"]
            ans = STOI[q_person]
        else:
            q = ["问", q_obj, "在哪", "？", "答"]
            ans = STOI[final_room]
        return [encode_words(s) for s in story], encode_words(q), ans
    raise RuntimeError("failed to sample M2 example under combo constraints")


def _gen_m3_example(
    rng: np.random.Generator,
    rooms: Sequence[str],
    *,
    query_kind: str = "obj_loc",
    require_heldout: bool = False,
    forbid_heldout: bool = False,
) -> Tuple[List[List[int]], List[int], int]:
    """3-hop pronoun coreference (他/她) + object tracking + unbiased overwrite."""
    for _ in range(200):
        male = MALES[int(rng.integers(0, len(MALES)))]
        female = FEMALES[int(rng.integers(0, len(FEMALES)))]
        objs = rng.choice(OBJECTS, size=2, replace=False).tolist()
        rms = rng.choice(rooms, size=min(len(rooms), 4), replace=False).tolist()
        m_room, f_room = rms[0], rms[1]
        m_obj, f_obj = objs[0], objs[1]

        block_m = [
            [male, "进了", m_room, "。"],
            ["他", "拿起了", m_obj, "。"],
        ]
        block_f = [
            [female, "进了", f_room, "。"],
            ["她", "拿起了", f_obj, "。"],
        ]
        blocks = [block_m, block_f]
        if rng.random() < 0.5:
            blocks.reverse()
        story = blocks[0] + blocks[1]

        loc = {male: m_room, female: f_room}
        # Symmetrically overwrite both/either in random order with identical verbs
        movers = [male, female]
        rng.shuffle(movers)
        for p in movers:
            if rng.random() < 0.75:
                avail = [r for r in rooms if r != loc[p]]
                new_r = avail[int(rng.integers(0, len(avail)))]
                loc[p] = new_r
                verb = ["后来", "去了"] if rng.random() < 0.5 else ["随后", "去了"]
                story.append([p] + verb + [new_r, "。"])

        pick_male = bool(rng.random() < 0.5)
        q_person = male if pick_male else female
        q_pron = "他" if pick_male else "她"
        q_obj = m_obj if pick_male else f_obj
        final_room = loc[q_person]

        is_ho = _is_heldout_combo(q_person, q_obj, final_room)
        if forbid_heldout and is_ho:
            continue
        if require_heldout and not is_ho:
            continue

        if query_kind == "pronoun_id":
            q = ["问", q_pron, "是谁", "？", "答"]
            ans = STOI[q_person]
        elif query_kind == "obj_holder_pron":
            q = ["问", q_obj, "谁拿着", "？", "答"]
            ans = STOI[q_pron]
        else:
            q = ["问", q_obj, "在哪", "？", "答"]
            ans = STOI[final_room]
        return [encode_words(s) for s in story], encode_words(q), ans
    raise RuntimeError("failed to sample M3 example under combo constraints")


def build_datasets(seed: int = 2026) -> Dict[str, List[Tuple[List[List[int]], List[int], int]]]:
    rng = np.random.default_rng(seed)
    train: List[Tuple[List[List[int]], List[int], int]] = []
    # Unified multi-skill training set (strictly excludes held-out combos and UNSEEN_ROOMS)
    for _ in range(520):
        train.append(_gen_m1_example(rng, SEEN_ROOMS))
    for _ in range(400):
        train.append(_gen_m2_example(rng, SEEN_ROOMS, query_kind="obj_holder", forbid_heldout=True))
    for _ in range(900):
        train.append(_gen_m2_example(rng, SEEN_ROOMS, query_kind="obj_loc", forbid_heldout=True))
    for _ in range(360):
        train.append(_gen_m3_example(rng, SEEN_ROOMS, query_kind="pronoun_id", forbid_heldout=True))
    for _ in range(360):
        train.append(_gen_m3_example(rng, SEEN_ROOMS, query_kind="obj_holder_pron", forbid_heldout=True))
    for _ in range(1060):
        train.append(_gen_m3_example(rng, SEEN_ROOMS, query_kind="obj_loc", forbid_heldout=True))
    rng.shuffle(train)

    # Strictly held-out test splits
    test_m1 = [_gen_m1_example(rng, SEEN_ROOMS) for _ in range(200)]
    test_m2 = [_gen_m2_example(rng, SEEN_ROOMS, query_kind="obj_loc", forbid_heldout=True) for _ in range(200)]
    test_m3 = [_gen_m3_example(rng, SEEN_ROOMS, query_kind="obj_loc", forbid_heldout=True) for _ in range(200)]
    test_m4a_m2 = [_gen_m2_example(rng, SEEN_ROOMS, query_kind="obj_loc", require_heldout=True) for _ in range(150)]
    test_m4a_m3 = [_gen_m3_example(rng, SEEN_ROOMS, query_kind="obj_loc", require_heldout=True) for _ in range(150)]
    # Zero-shot brand-new rooms (0 occurrences in training!)
    test_m4b_m1 = [_gen_m1_example(rng, UNSEEN_ROOMS) for _ in range(150)]
    test_m4b_m2 = [_gen_m2_example(rng, UNSEEN_ROOMS, query_kind="obj_loc") for _ in range(150)]
    test_m4b_m3 = [_gen_m3_example(rng, UNSEEN_ROOMS, query_kind="obj_loc") for _ in range(150)]

    return {
        "train": train,
        "M1": test_m1,
        "M2": test_m2,
        "M3": test_m3,
        "M4a_unseen_combo": test_m4a_m2 + test_m4a_m3,
        "M4b_unseen_entity_M1": test_m4b_m1,
        "M4b_unseen_entity_M2": test_m4b_m2,
        "M4b_unseen_entity_M3": test_m4b_m3,
    }


def _flatten_example(passages: Sequence[Sequence[int]], q: Sequence[int], y: int) -> np.ndarray:
    toks: List[int] = []
    for p in passages:
        toks.extend(int(x) for x in p)
    toks.extend(int(x) for x in q)
    toks.append(int(y))
    return np.asarray(toks, dtype=np.int64)


def _eval_symbol_world_baseline(
    datasets: Dict[str, list],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Current RC circuit + single-layer tanh SymbolWorldModel (and + TransitionMemory)."""
    model = build_symbol_world(
        charset=list(VOCAB),
        hidden_dim=64,
        batch_size=64,
        lr=0.015,
        seed=7,
        use_gpu=False,
    )
    train_streams = [_flatten_example(p, q, y) for p, q, y in datasets["train"]]
    full_train = np.concatenate(train_streams)
    model.fit_stream(full_train, epochs=12, stream_chunks=16)

    rc_out: Dict[str, float] = {}
    tm_out: Dict[str, float] = {}
    splits = (
        "M1", "M2", "M3", "M4a_unseen_combo",
        "M4b_unseen_entity_M1", "M4b_unseen_entity_M2", "M4b_unseen_entity_M3",
    )
    for split in splits:
        rc_hits = 0
        tm_hits = 0
        for p, q, y in datasets[split]:
            seq = _flatten_example(p, q, y)[:-1].astype(np.int32)
            x_win, _ = model._rollout_circuit_window_cpu(seq[None, :], None)
            logits, hidden = model._batch_logits(x_win[0], return_hidden=True)
            rc_hits += int(int(np.argmax(logits[-1])) == int(y))

            # Current 1-hop symmetric TransitionMemory over the same RC hidden stream
            mem = TransitionMemory(RecallConfig(capacity=128, neighbors=8), model.hidden_dim)
            sh = logits - logits.max(axis=-1, keepdims=True)
            ex = np.exp(np.clip(sh, -30.0, 0.0))
            raw_p = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)
            pred_tm = raw_p[-1]
            for i, tok in enumerate(seq):
                pred_tm = mem.advance(int(tok), hidden[i], raw_p[i], valid_target=int(tok) > 0)
            tm_hits += int(int(np.argmax(pred_tm)) == int(y))
        n = max(len(datasets[split]), 1)
        rc_out[split] = round(rc_hits / n, 4)
        tm_out[split] = round(tm_hits / n, 4)
    return rc_out, tm_out


def _eval_suffix_and_copy_baselines(
    datasets: Dict[str, list],
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Current SuffixContextModel (n-gram) and ContextCopyHead baselines."""
    cfg = ContextFeatureConfig(orders=(1, 2, 3, 4, 6), alpha=0.2, boundary_ids=BOUNDARY_IDS)
    sfx = SuffixContextModel(len(VOCAB), cfg)
    for p, q, y in datasets["train"]:
        sfx.fit(_flatten_example(p, q, y))

    # Fit ContextCopyHead on top of SuffixContextModel base probabilities
    tr_streams = [_flatten_example(p, q, y) for p, q, y in datasets["train"]]
    tr_cat = np.concatenate(tr_streams[:600])
    va_cat = np.concatenate(tr_streams[600:900])
    base_tr = np.vstack([sfx.distribution(tr_cat, i) for i in range(len(tr_cat) - 1)])
    base_va = np.vstack([sfx.distribution(va_cat, i) for i in range(len(va_cat) - 1)])
    copy_head = ContextCopyHead(
        VOCAB,
        ContextCopyConfig(suffix_orders=(1, 2, 3, 4), max_window=64),
    )
    copy_head.fit_and_validate(tr_cat, base_tr, [(va_cat, base_va)])

    sfx_out: Dict[str, float] = {}
    cp_out: Dict[str, float] = {}
    for split in ("M1", "M2", "M3", "M4a_unseen_combo", "M4b_unseen_entity_M1", "M4b_unseen_entity_M2", "M4b_unseen_entity_M3"):
        s_hits = 0
        c_hits = 0
        for p, q, y in datasets[split]:
            seq = _flatten_example(p, q, y)
            prefix = seq[:-1]
            p_base = sfx.distribution(prefix, len(prefix) - 1)
            s_hits += int(int(np.argmax(p_base)) == int(y))
            p_copy = copy_head.apply_step_probs(prefix, p_base)
            c_hits += int(int(np.argmax(p_copy)) == int(y))
        n = max(len(datasets[split]), 1)
        sfx_out[split] = round(s_hits / n, 4)
        cp_out[split] = round(c_hits / n, 4)
    return sfx_out, cp_out


def _eval_memory_tree(
    datasets: Dict[str, list],
    cfg: MemoryTreeQKVConfig,
    *,
    epochs: int = 45,
    batch_size: int = 32,
) -> Tuple[MemoryTreeQKV, Dict[str, float], List[float]]:
    model = MemoryTreeQKV(len(VOCAB), config=cfg)
    hist = model.fit_examples(datasets["train"], epochs=epochs, batch_size=batch_size)
    scores: Dict[str, float] = {}
    for split in ("M1", "M2", "M3", "M4a_unseen_combo", "M4b_unseen_entity_M1", "M4b_unseen_entity_M2", "M4b_unseen_entity_M3"):
        ex = datasets[split]
        probs = model.predict_examples([(p, q) for p, q, _ in ex])
        preds = probs.argmax(axis=-1)
        targets = np.array([y for _, _, y in ex], dtype=np.int64)
        scores[split] = round(float(np.mean(preds == targets)), 4)
    return model, scores, hist


def main() -> None:
    t0 = time.perf_counter()
    datasets = build_datasets(seed=2026)
    print(
        f"Datasets built: train={len(datasets['train'])}, "
        f"M1={len(datasets['M1'])}, M2={len(datasets['M2'])}, M3={len(datasets['M3'])}, "
        f"M4a={len(datasets['M4a_unseen_combo'])}, M4b={len(datasets['M4b_unseen_entity_M1'])}x3",
        flush=True,
    )

    results: Dict[str, Dict[str, float]] = {}

    print("\n--- Baselines ---", flush=True)
    rc_res, tm_res = _eval_symbol_world_baseline(datasets)
    results["RC_SymbolWorldModel"] = rc_res
    results["RC_plus_TransitionMem"] = tm_res
    print("  RC_SymbolWorldModel :", rc_res, flush=True)
    print("  RC_plus_TransitionMem:", tm_res, flush=True)

    sfx_res, cp_res = _eval_suffix_and_copy_baselines(datasets)
    results["Suffix_Ngram"] = sfx_res
    results["ContextCopyHead"] = cp_res
    print("  Suffix_Ngram        :", sfx_res, flush=True)
    print("  ContextCopyHead     :", cp_res, flush=True)

    print("\n--- MemoryTreeQKV Ablations (Unified Model) ---", flush=True)
    arms = [
        ("Tree_1hop_Asym", MemoryTreeQKVConfig(
            dim=40, num_heads=4, num_hops=1, passage_mode="structured",
            symmetric_qk=False, enable_pointer=False, lr=0.004, weight_decay=1e-3, seed=7,
        )),
        ("Tree_3hop_SymQK", MemoryTreeQKVConfig(
            dim=40, num_heads=4, num_hops=3, passage_mode="structured",
            symmetric_qk=True, enable_pointer=False, lr=0.004, weight_decay=1e-3, seed=7,
        )),
        ("Tree_3hop_MeanPool", MemoryTreeQKVConfig(
            dim=40, num_heads=4, num_hops=3, passage_mode="mean",
            symmetric_qk=False, enable_pointer=False, lr=0.004, weight_decay=1e-3, seed=7,
        )),
        ("Tree_3hop_Asym", MemoryTreeQKVConfig(
            dim=40, num_heads=4, num_hops=3, passage_mode="structured",
            symmetric_qk=False, enable_pointer=False, lr=0.004, weight_decay=1e-3, seed=7,
        )),
        ("Tree_3hop_SymQK_JointPtr", MemoryTreeQKVConfig(
            dim=40, num_heads=4, num_hops=3, passage_mode="structured",
            symmetric_qk=True, enable_pointer=True, pointer_aux_weight=1.0,
            coarse_k=0, lr=0.004, weight_decay=1e-3, seed=7,
        )),
    ]

    trained_models: Dict[str, MemoryTreeQKV] = {}
    splits = (
        "M1", "M2", "M3", "M4a_unseen_combo",
        "M4b_unseen_entity_M1", "M4b_unseen_entity_M2", "M4b_unseen_entity_M3",
    )
    for name, cfg in arms:
        ta = time.perf_counter()
        model, scores, hist = _eval_memory_tree(datasets, cfg, epochs=50, batch_size=32)
        if name == "Tree_3hop_SymQK_JointPtr":
            # Evaluate 2-level hierarchical tree pointer readout (k=0 and coarse_k=3 tree pruning)
            for tag, ck in (("Tree_3hop_SymQK_Ptr_Full", 0), ("Tree_3hop_SymQK_Ptr_K3", 3)):
                sc_p = {}
                for sp in splits:
                    ex = datasets[sp]
                    preds = model.predict_examples(
                        [(p, q) for p, q, _ in ex], use_pointer_only=True, coarse_k=ck,
                    ).argmax(axis=-1)
                    sc_p[sp] = round(float(np.mean(preds == np.array([y for _, _, y in ex]))), 4)
                results[tag] = sc_p
                print(f"  {tag:24s} ({time.perf_counter()-ta:4.1f}s, loss={hist[-1]:.4f}): {sc_p}", flush=True)
            trained_models[name] = model
        else:
            results[name] = scores
            trained_models[name] = model
            print(
                f"  {name:24s} ({time.perf_counter()-ta:4.1f}s, loss={hist[-1]:.4f}): {scores}",
                flush=True,
            )

    # Hop-by-hop interpretability traces + materialized MemoryGraph check
    traces = {}
    ptr_model = trained_models["Tree_3hop_SymQK_JointPtr"]
    from dataclasses import replace
    ptr_model_eval = ptr_model
    orig_cfg = ptr_model_eval.config
    ptr_model_eval.config = replace(orig_cfg, pointer_only=True, coarse_k=3)
    try:
        for split in ("M2", "M3", "M4b_unseen_entity_M2", "M4b_unseen_entity_M3"):
            p_ids, q_ids, y_id = datasets[split][0]
            graph = ptr_model_eval.build_memory_graph(p_ids)
            tr = ptr_model_eval.trace_example(p_ids, q_ids)
            sent_strs = [decode_words(seg) for seg in p_ids]
            ptr_p_idx = tr["pointer"]["top_passage"] if tr["pointer"] is not None else -1
            traces[split] = {
                "passages": sent_strs,
                "query": decode_words(q_ids),
                "true": VOCAB[y_id],
                "pred": VOCAB[tr["pred"]],
                "graph_summary": graph.summary(),
                "hops": [
                    {
                        "hop": h["hop"],
                        "top_sentence": sent_strs[h["top_passage"]],
                        "top_weight": round(h["top_weight"], 4),
                        "all_weights": h["passage_weights"],
                    }
                    for h in tr["hops"]
                ],
                "pointer": {
                    "gate": tr["pointer"]["gate"],
                    "top_passage": sent_strs[ptr_p_idx] if ptr_p_idx >= 0 else "",
                    "top_passage_weight": tr["pointer"]["top_passage_weight"],
                    "top_leaf": VOCAB[tr["pointer"]["top_leaf_token"]],
                    "top_leaf_weight": tr["pointer"]["top_leaf_weight"],
                } if tr["pointer"] is not None else None,
            }
            print(f"\n[Trace {split}]", flush=True)
            for idx, s in enumerate(sent_strs):
                print(f"  P{idx}: {s}", flush=True)
            print(f"  Query: {traces[split]['query']}  | True={traces[split]['true']}  Pred={traces[split]['pred']}", flush=True)
            for h in traces[split]["hops"]:
                print(f"    Hop {h['hop']}: -> {h['top_sentence']} (w={h['top_weight']})", flush=True)
            if traces[split]["pointer"]:
                pt = traces[split]["pointer"]
                print(
                    f"    2-Level Tree Pointer: passage='{pt['top_passage']}' (w={pt['top_passage_weight']}) "
                    f"-> leaf='{pt['top_leaf']}' (w={pt['top_leaf_weight']})",
                    flush=True,
                )
    finally:
        ptr_model_eval.config = orig_cfg

    elapsed = round(time.perf_counter() - t0, 1)
    payload = {"results": results, "traces": traces, "elapsed_sec": elapsed}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to {OUT_JSON} ({elapsed}s)", flush=True)


if __name__ == "__main__":
    main()
