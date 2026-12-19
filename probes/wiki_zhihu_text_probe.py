"""Train and generate on real local wiki_zhihu Chinese text (A/B + open-loop output).

Uses a strictly disjoint slice of `C:\\workspace\\code\\data\\wiki_zhihu\\corpus_full.txt`
(Zhihu QA + Wiki prose):
  - Fits `SymbolWorldModel` + `ContextualSymbolModel`
  - Compares `base`, `shallow`, `legacy_discovery`, `new_p0_p1`, and `new_p0_p1 + shallow`
  - Audits unsupervised discovered Chinese symbol classes & structural anchors
  - Generates open-loop continuations on real held-out prompts
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

import numpy as np

from core.arch import (
    ContextCopyConfig,
    ContextCopyHead,
    ContextFeatureConfig,
    ContextFeatureLibrary,
    ContextualSymbolConfig,
    ContextualSymbolModel,
    FeatureContentGate,
    FeatureFactorConfig,
    FeatureProposalConfig,
    FeatureProposalEngine,
    FeatureProfiler,
    SparseFeatureFactorHead,
    VerifiedMemoryConfig,
    build_symbol_world,
    discover_anchor_tokens,
    discover_symbol_classes,
    joint_fit_factors,
)

DEFAULT_CORPUS = Path(r"C:\workspace\code\data\wiki_zhihu\corpus_full.txt")
OUT = Path("results/structured_text/wiki_zhihu_probe_2026_12_19.json")


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(np.clip(shifted, -30.0, 0.0))
    return (exp / np.maximum(exp.sum(axis=-1, keepdims=True), 1e-12)).astype(np.float32)


def _eval_probs(probs: np.ndarray, targets: np.ndarray) -> dict:
    valid = targets > 0
    if not np.any(valid):
        return {"tokens": 0, "nll": float("nan"), "ppl": float("nan"), "top1": 0.0, "top5": 0.0}
    p = probs[valid].astype(np.float64)
    t = targets[valid]
    rows = np.arange(len(t))
    nll = float(-np.mean(np.log(np.maximum(p[rows, t], 1e-12))))
    top1 = float(np.mean(p.argmax(axis=1) == t))
    k5 = min(5, p.shape[1])
    top5_idx = np.argpartition(-p, k5 - 1, axis=1)[:, :k5]
    top5 = float(np.mean(np.any(top5_idx == t[:, None], axis=1)))
    return {
        "tokens": int(len(t)),
        "nll": round(nll, 4),
        "ppl": round(float(np.exp(nll)), 2),
        "top1": round(top1, 4),
        "top5": round(top5, 4),
    }


def _run_discovery_arm(
    name: str,
    vocab: list[str],
    train: np.ndarray,
    disc: np.ndarray,
    val: np.ndarray,
    test: np.ndarray,
    base_train_logits: np.ndarray,
    base_disc_logits: np.ndarray,
    base_val_logits: np.ndarray,
    base_test_logits: np.ndarray,
    *,
    include_symbol_classes: bool = False,
    include_anchor_features: bool = False,
    residual_scan: bool = False,
    joint_refit: bool = False,
    max_primitives: int = 6,
    factor_epochs: int = 2,
    seed: int = 7,
    pre_content_gate: bool = False,
    dedup_nmi: float | None = None,
    support_shrinkage: float = 0.0,
):
    boundary_ids = tuple(i for i, ch in enumerate(vocab) if ch in ("\n", "。"))
    lib = ContextFeatureLibrary(
        max_nodes=64, promotion_gain=1e-4, promotion_relative_gain=1e-4,
        min_validations=2, vocab_size=len(vocab),
    )
    profiler = FeatureProfiler(lib, vocab, boundary_ids=boundary_ids)
    gate = FeatureContentGate()
    engine = FeatureProposalEngine(
        lib, profiler,
        config=FeatureProposalConfig(
            max_offset=16,
            max_primitive_proposals=max_primitives,
            windows=(8, 16, 32),
            max_compositions=2,
            max_bucket_count=1024,
            composition_mode="folded",
            max_composition_rounds=2,
            include_zero_offset=True,
            include_symbol_classes=include_symbol_classes,
            class_min_similarity=0.72,
            class_max_offset=3,
            include_anchor_features=include_anchor_features,
            max_anchors=4,
            anchor_max_distance=16,
            anchor_occurrences=(1, 2),
            anchor_slot_offsets=(-1, 1),
            pre_content_gate=gate if pre_content_gate else None,
            dedup_nmi=dedup_nmi,
        ),
    )
    train_targets = train[1:]
    val_targets = val[1:]
    val_folds = [f for f in np.array_split(np.arange(len(val_targets)), 2) if len(f)]

    cur_tr = base_train_logits.copy()
    cur_di = base_disc_logits.copy()
    cur_va = base_val_logits.copy()
    cur_va_p = _softmax(cur_va)
    accepted_nodes = []
    accepted_factors = []
    accepted_tr_b = []

    def try_proposal(prop):
        nonlocal cur_tr, cur_di, cur_va, cur_va_p
        node = prop.node
        if node is None:
            return
        b_tr = profiler.buckets(train, node)
        audit = profiler.audit(train, node)
        reason = gate.check(audit, None)
        if reason is not None:
            lib.record_rejection(node.feature_id, reason, version=node.version)
            return
        factor_cfg = FeatureFactorConfig(
            lr=0.015, weight_decay=1e-4, epochs=factor_epochs,
            batch_size=512, seed=seed, support_shrinkage=support_shrinkage,
        )
        factor = SparseFeatureFactorHead(len(vocab), profiler.bucket_count(node), factor_cfg)
        factor.fit(cur_tr, b_tr, train_targets)
        b_va = profiler.buckets(val, node)
        cand_va = cur_va + factor.W[b_va]
        cand_va_p = _softmax(cand_va)
        for fold in val_folds:
            ft = val_targets[fold]
            vm = ft > 0
            if not np.any(vm):
                continue
            rows = np.arange(int(np.count_nonzero(vm)))
            ftv = ft[vm]
            nb = float(-np.mean(np.log(np.maximum(cur_va_p[fold][vm][rows, ftv], 1e-12))))
            na = float(-np.mean(np.log(np.maximum(cand_va_p[fold][vm][rows, ftv], 1e-12))))
            lib.record_validation(node.feature_id, nb, na, int(len(ftv)), version=node.version)
        if node.status == "active":
            accepted_nodes.append(node)
            accepted_factors.append(factor)
            accepted_tr_b.append(b_tr)
            if joint_refit and len(accepted_factors) >= 2:
                joint_fit_factors(
                    base_train_logits, accepted_factors, accepted_tr_b, train_targets,
                    factor_cfg,
                )
                cur_tr = base_train_logits.copy()
                cur_di = base_disc_logits.copy()
                cur_va = base_val_logits.copy()
                for f, n, bt in zip(accepted_factors, accepted_nodes, accepted_tr_b):
                    cur_tr = cur_tr + f.W[bt]
                    cur_di = cur_di + f.W[profiler.buckets(disc, n)]
                    cur_va = cur_va + f.W[profiler.buckets(val, n)]
                cur_va_p = _softmax(cur_va)
            else:
                cur_tr = cur_tr + factor.W[b_tr]
                cur_di = cur_di + factor.W[profiler.buckets(disc, node)]
                cur_va = cand_va
                cur_va_p = cand_va_p

    if residual_scan:
        for _ in range(max_primitives):
            props = engine.propose_primitives(
                train, disc, base_train_logits=cur_tr, base_val_logits=cur_di, top_k=1,
            )
            sel = [p for p in props if p.selected]
            if not sel:
                break
            try_proposal(sel[0])
    else:
        props = engine.propose_primitives(train, disc)
        for p in props:
            if p.selected:
                try_proposal(p)

    for rd in range(1, 3):
        before_n = len(accepted_nodes)
        cprops = engine.propose_compositions(
            lib.active_nodes(), train, disc, round_index=rd,
            base_train_logits=cur_tr if residual_scan else None,
            base_val_logits=cur_di if residual_scan else None,
        )
        for p in cprops:
            if p.selected:
                try_proposal(p)
        if len(accepted_nodes) == before_n:
            break

    test_logits = base_test_logits.copy()
    for f, n in zip(accepted_factors, accepted_nodes):
        test_logits = test_logits + f.W[profiler.buckets(test, n)]
    val_metrics = _eval_probs(cur_va_p, val_targets)
    test_metrics = _eval_probs(_softmax(test_logits), test[1:])
    return {
        "name": name,
        "active": [n.feature_id for n in accepted_nodes],
        "val": val_metrics,
        "test": test_metrics,
        "profiler": profiler,
        "nodes": accepted_nodes,
        "factors": accepted_factors,
        "val_logits": cur_va,
        "test_logits": test_logits,
    }


def _generate_with_factors(
    wrapper: ContextualSymbolModel,
    vocab: list[str],
    prompt_text: str,
    *,
    profiler: FeatureProfiler | None = None,
    nodes: list | None = None,
    factors: list | None = None,
    copy_head: ContextCopyHead | None = None,
    shallow_weight: float = 0.0,
    length: int = 80,
    temperature: float = 0.7,
    top_k: int = 16,
    rep_penalty: float = 1.25,
    seed: int = 0,
) -> str:
    rng = np.random.default_rng(seed)
    ids = {ch: i for i, ch in enumerate(vocab)}
    seq = [ids.get(ch, 0) for ch in prompt_text]
    if not seq:
        return ""
    snap = None
    for tok in seq:
        snap = wrapper.model._step_snapshot(tok, snap)
    out = []
    for _ in range(length):
        feat = wrapper.model._model_snapshot(snap)[None]
        logits, _ = wrapper.model._batch_logits(feat, return_hidden=True)
        vec = logits[0].astype(np.float64).copy()
        if profiler is not None and nodes and factors:
            arr = np.asarray(seq + [0], dtype=np.int64)
            for node, factor in zip(nodes, factors):
                b = int(profiler.buckets(arr, node)[-1])
                vec += factor.W[b].astype(np.float64)
        probs = _softmax(vec).astype(np.float64)
        if shallow_weight > 0.0:
            c_probs = wrapper.context_features.distribution(
                np.asarray(seq, dtype=np.int64), len(seq) - 1,
            )
            probs = (1.0 - shallow_weight) * probs + shallow_weight * c_probs
        if copy_head is not None and copy_head.active_rules:
            probs = copy_head.apply_step_probs(seq, probs, from_logits=False)
        if len(probs) > 1:
            probs[0] = 0.0
            s = float(probs.sum())
            if s > 0.0:
                probs /= s
        kk = min(max(int(top_k), 1), len(probs))
        top_idx = np.argpartition(-probs, kk - 1)[:kk]
        top_idx = top_idx[np.argsort(-probs[top_idx])]
        recent12 = set(seq[-12:])
        recent_bg = {(seq[i], seq[i + 1]) for i in range(max(0, len(seq) - 36), len(seq) - 1)}
        last = seq[-1]
        adj = []
        for tok in top_idx:
            tok = int(tok)
            v = float(probs[tok])
            if (last, tok) in recent_bg:
                v /= max(rep_penalty, 1e-6) ** 2
            elif tok in recent12:
                v /= max(rep_penalty, 1e-6)
            adj.append(max(v, 1e-12))
        w = np.power(np.asarray(adj, dtype=np.float64), 1.0 / max(temperature, 1e-3))
        w /= max(float(w.sum()), 1e-12)
        nxt = int(rng.choice(top_idx, p=w))
        out.append(vocab[nxt])
        seq.append(nxt)
        snap = wrapper.model._step_snapshot(nxt, snap)
    return "".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--train-chars", type=int, default=200000)
    parser.add_argument("--eval-chars", type=int, default=25000)
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--hidden", type=int, default=192)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--factor-epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    t0 = time.perf_counter()
    total_need = args.train_chars + 3 * args.eval_chars
    with args.corpus.open("r", encoding="utf-8", errors="ignore") as f:
        raw_text = f.read(total_need)
    train_text = raw_text[:args.train_chars]
    disc_text = raw_text[args.train_chars:args.train_chars + args.eval_chars]
    val_text = raw_text[args.train_chars + args.eval_chars:args.train_chars + 2 * args.eval_chars]
    test_text = raw_text[args.train_chars + 2 * args.eval_chars:total_need]

    counts = Counter(train_text)
    vocab = ["<UNK>"] + [ch for ch, _ in counts.most_common(args.vocab_size - 1)]
    ids = {ch: i for i, ch in enumerate(vocab)}
    enc = lambda s: np.asarray([ids.get(ch, 0) for ch in s], dtype=np.int32)
    train, disc, val, test = enc(train_text), enc(disc_text), enc(val_text), enc(test_text)
    unk_train = float(np.mean(train == 0))
    unk_test = float(np.mean(test == 0))
    print(f"Loaded {args.corpus.name}: train={len(train)} disc/val/test={len(test)} vocab={len(vocab)} "
          f"unk_train={unk_train:.1%} unk_test={unk_test:.1%}", flush=True)

    # Audit unsupervised symbol classes & anchors on real Chinese text!
    cmap, num_classes = discover_symbol_classes(train, len(vocab), min_similarity=0.72, min_count=30)
    groups: dict[int, list[str]] = {}
    for tid, cid in enumerate(cmap):
        if tid > 0 and cid > 0:
            groups.setdefault(cid, []).append(vocab[tid])
    multi_groups = [g for g in groups.values() if len(g) >= 2]
    multi_groups.sort(key=lambda g: -len(g))
    anchors = discover_anchor_tokens(train, len(vocab), max_anchors=8, min_share=0.01)
    anchor_chars = [repr(vocab[a]) for a in anchors]
    print(f"Unsupervised clusters (>=2 chars): {len(multi_groups)} groups (top 8): {multi_groups[:8]}", flush=True)
    print(f"Unsupervised anchors (top 8): {anchor_chars}", flush=True)

    # Fit base SymbolWorldModel + ContextualSymbolModel
    t_fit = time.perf_counter()
    model = build_symbol_world(vocab, hidden_dim=args.hidden, batch_size=256, seed=args.seed, propagation="conditional")
    wrapper = ContextualSymbolModel(
        model,
        ContextualSymbolConfig(
            context=ContextFeatureConfig(orders=(2, 3, 4), boundary_ids=tuple(i for i, c in enumerate(vocab) if c in ("\n", "。"))),
            memory=VerifiedMemoryConfig(weight=0.0),
            context_weight=0.3,
        ),
    )
    wrapper.fit_stream(train, epochs=args.epochs, stream_chunks=32, window_steps=128)
    fit_sec = time.perf_counter() - t_fit
    print(f"Base SymbolWorldModel trained in {fit_sec:.1f}s", flush=True)

    tr_logits, _ = wrapper.sequence_logits_hidden(train)
    di_logits, _ = wrapper.sequence_logits_hidden(disc)
    va_logits, _ = wrapper.sequence_logits_hidden(val)
    te_logits, _ = wrapper.sequence_logits_hidden(test)

    base_test = _eval_probs(_softmax(te_logits), test[1:])
    # Shallow context blend (tune weight on val)
    va_ctx = wrapper.context_features.probabilities(val)
    te_ctx = wrapper.context_features.probabilities(test)
    base_va_p = _softmax(va_logits)
    base_te_p = _softmax(te_logits)
    best_w, best_nll = 0.0, 1e9
    for w in (0.0, 0.15, 0.25, 0.35, 0.45, 0.55):
        nll = _eval_probs((1.0 - w) * base_va_p + w * va_ctx, val[1:])["nll"]
        if nll < best_nll:
            best_w, best_nll = w, nll
    shallow_test = _eval_probs((1.0 - best_w) * base_te_p + best_w * te_ctx, test[1:])
    print(f"[base_symbol     ] test={base_test}", flush=True)
    print(f"[shallow (w={best_w:.2f})] test={shallow_test}", flush=True)

    # Arm 1: Legacy discovery vs Arm 2: New P0+P1 discovery
    legacy = _run_discovery_arm(
        "legacy_discovery", vocab, train, disc, val, test,
        tr_logits, di_logits, va_logits, te_logits,
        include_symbol_classes=False, include_anchor_features=False,
        residual_scan=False, joint_refit=False,
        max_primitives=6, factor_epochs=args.factor_epochs, seed=args.seed,
    )
    print(f"[legacy_discovery] test={legacy['test']} active={legacy['active']}", flush=True)

    new_arm = _run_discovery_arm(
        "new_p0_p1", vocab, train, disc, val, test,
        tr_logits, di_logits, va_logits, te_logits,
        include_symbol_classes=True, include_anchor_features=True,
        residual_scan=True, joint_refit=True,
        max_primitives=6, factor_epochs=args.factor_epochs, seed=args.seed,
    )
    print(f"[new_p0_p1       ] test={new_arm['test']} active={new_arm['active']}", flush=True)

    # Combine new_p0_p1 + shallow context (tune weight on val)
    new_va_p = _softmax(new_arm["val_logits"])
    new_te_p = _softmax(new_arm["test_logits"])
    best_w2, best_nll2 = 0.0, 1e9
    for w in (0.0, 0.15, 0.25, 0.35, 0.45, 0.55):
        nll = _eval_probs((1.0 - w) * new_va_p + w * va_ctx, val[1:])["nll"]
        if nll < best_nll2:
            best_w2, best_nll2 = w, nll
    combined_va_p = (1.0 - best_w2) * new_va_p + best_w2 * va_ctx
    combined_te_p = (1.0 - best_w2) * new_te_p + best_w2 * te_ctx
    combined_test = _eval_probs(combined_te_p, test[1:])
    print(f"[new_p0_p1+shal  ] (w={best_w2:.2f}) test={combined_test}", flush=True)

    # Fit content-agnostic ContextCopyHead (suffix-match + anchor-pointer copy)
    t_copy = time.perf_counter()
    base_copy = ContextCopyHead(
        vocab,
        ContextCopyConfig(suffix_orders=(1, 2, 3, 4), max_window=256, include_anchor_copy=True, max_anchors=4),
    )
    base_copy.fit_and_validate(train, tr_logits, [(val, va_logits)], validation_folds=2, from_logits=True)
    base_copy.freeze()
    base_copy_te_p = base_copy.apply_stream_probs(test, base_te_p, from_logits=False)
    base_copy_test = _eval_probs(base_copy_te_p, test[1:])
    print(
        f"[base+copy_head  ] ({time.perf_counter()-t_copy:.1f}s) test={base_copy_test} "
        f"active={[(r.rule_id, r.summary()['max_lambda']) for r in base_copy.active_rules]}",
        flush=True,
    )

    # Full stack: new_p0_p1 + shallow + ContextCopyHead
    new_tr_logits = tr_logits.copy()
    for f, n in zip(new_arm["factors"], new_arm["nodes"]):
        new_tr_logits = new_tr_logits + f.W[new_arm["profiler"].buckets(train, n)]
    tr_ctx = wrapper.context_features.probabilities(train)
    combined_tr_p = (1.0 - best_w2) * _softmax(new_tr_logits) + best_w2 * tr_ctx
    full_copy = ContextCopyHead(
        vocab,
        ContextCopyConfig(suffix_orders=(1, 2, 3, 4), max_window=256, include_anchor_copy=True, max_anchors=4),
    )
    full_copy_summaries = full_copy.fit_and_validate(
        train, combined_tr_p, [(val, combined_va_p)], validation_folds=2, from_logits=False,
    )
    full_copy.freeze()
    full_copy_te_p = full_copy.apply_stream_probs(test, combined_te_p, from_logits=False)
    full_copy_test = _eval_probs(full_copy_te_p, test[1:])
    print(
        f"[full+copy_head  ] test={full_copy_test} "
        f"active={[(r.rule_id, r.summary()['max_lambda']) for r in full_copy.active_rules]}",
        flush=True,
    )

    # Extract 5 real held-out prompts (longer 48-char prefix so live context has entities to copy!)
    test_lines = [ln.strip() for ln in test_text.splitlines() if len(ln.strip()) >= 60]
    prompts = [ln[:48] for ln in test_lines[:5]]
    generations = []
    print("\n=== Open-Loop Continuations on Held-Out Prompts (80 chars) ===", flush=True)
    for idx, prompt in enumerate(prompts):
        g_base = _generate_with_factors(wrapper, vocab, prompt, seed=100 + idx)
        g_copy = _generate_with_factors(
            wrapper, vocab, prompt,
            copy_head=base_copy, seed=100 + idx,
        )
        g_full = _generate_with_factors(
            wrapper, vocab, prompt,
            profiler=new_arm["profiler"], nodes=new_arm["nodes"], factors=new_arm["factors"],
            copy_head=full_copy, shallow_weight=best_w2, seed=100 + idx,
        )
        generations.append({
            "prompt": prompt,
            "ground_truth": test_lines[idx][48:128],
            "base_symbol": g_base,
            "base_plus_copy": g_copy,
            "full_plus_copy": g_full,
        })
        print(f"\n[Prompt {idx+1}] {prompt}", flush=True)
        print(f"  [真实原文 ] {test_lines[idx][48:108]}", flush=True)
        print(f"  [base    ] {g_base[:60]}", flush=True)
        print(f"  [+copy   ] {g_copy[:60]}", flush=True)
        print(f"  [full+cp ] {g_full[:60]}", flush=True)

    report = {
        "corpus": str(args.corpus),
        "train_chars": len(train),
        "eval_chars": len(test),
        "vocab_size": len(vocab),
        "hidden": args.hidden,
        "epochs": args.epochs,
        "unk_train": round(unk_train, 4),
        "unk_test": round(unk_test, 4),
        "fit_sec": round(fit_sec, 1),
        "total_sec": round(time.perf_counter() - t0, 1),
        "unsupervised_clusters_top10": multi_groups[:10],
        "unsupervised_anchors_top8": [vocab[a] for a in anchors],
        "metrics": {
            "base_symbol": base_test,
            "base_plus_copy_head": {
                "active": [r.summary() for r in base_copy.active_rules],
                **base_copy_test,
            },
            "shallow_context": {"weight": best_w, **shallow_test},
            "legacy_discovery": {"active": legacy["active"], **legacy["test"]},
            "new_p0_p1": {"active": new_arm["active"], **new_arm["test"]},
            "new_p0_p1_plus_shallow": {"weight": best_w2, **combined_test},
            "full_plus_copy_head": {
                "weight": best_w2,
                "active": [r.summary() for r in full_copy.active_rules],
                "all_copy_candidates": full_copy_summaries,
                **full_copy_test,
            },
        },
        "generations": generations,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to {args.out} ({report['total_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
