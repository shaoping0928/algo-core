"""Strict A/B audit of rule-proposal and support-shrinkage fixes on frozen real_zh_v1 checkpoints.

Read-only with respect to ``results/real_zh_v1/*/model.pkl`` and ``heads.pkl``.
Tests:
  Part A: Candidate selection, budget utilization, and two-fold promotion across
          short / simple / tatoeba / c3 / stories / crosswoz (14k and 56k).
  Part B: Exact held-out tail confirmation & flip breakdown (seen vs unseen pairs,
          vs_constant, vs_shuffled, and C3 concrete sentence trace) comparing
          raw SparseFeatureFactorHead (tau=0) vs support_shrinkage (tau=8, 16).
"""
from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
import pickle
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REAL_ZH = ROOT / "results" / "real_zh_v1"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(REAL_ZH) not in sys.path:
    sys.path.insert(0, str(REAL_ZH))

import core.arch.context_copy as cp  # noqa: E402
import core.arch.feature_proposal as fp  # noqa: E402
import probes.wiki_zhihu_text_probe as wiki  # noqa: E402
from fit_heads import Pack, load_task, take  # noqa: E402
from residual_controls import bkt, lossvec, paired, prep  # noqa: E402
from train_docs import documents  # noqa: E402

OUT = ROOT / "results" / "structured_text" / "real_zh_v1_rule_fix_audit.json"


def _run_selection_arm(task: str, train_budget: int, *, pre_gate: bool, dedup_nmi: float | None, tau: float) -> dict:
    out, vocab, w, rows, docs = load_task(task)
    tr = Pack(w, take(docs["train"], train_budget), False)
    di = Pack(w, take(docs["discovery"], 5000), False)
    va = Pack(w, take(docs["val"], 6000), False)
    packs = {p.stream.tobytes(): p for p in (tr, di, va)}

    def lookup(a):
        return packs[np.asarray(a, dtype="i").tobytes()]

    source = np.concatenate([np.r_[a, np.int32(0)] for a in tr.docs])
    orig_prof = wiki.FeatureProfiler

    class Prof(orig_prof):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.ordinary = orig_prof(*args, **kwargs)
            self.cache = {}

        def buckets(self, a, node):
            p = lookup(a)
            k = (id(p), node.key, repr(node.params))
            if k not in self.cache:
                self.cache[k] = np.concatenate([self.ordinary.buckets(d, node) for d in p.docs])
            return self.cache[k]

    cluster = fp.discover_symbol_classes
    anchor = fp.discover_anchor_tokens
    classes = {}

    def class_fn(a, v, **kw):
        key = repr(kw)
        if key not in classes:
            classes[key] = cluster(source, v, min_count=30, **kw)
        return classes[key]

    def anchor_fn(a, v, **kw):
        return anchor(source, v, **kw)

    fitted_ids = []
    orig_fit = wiki.SparseFeatureFactorHead.fit

    def tracking_fit(self_f, *args, **kwargs):
        fitted_ids.append(self_f.bucket_count)
        return orig_fit(self_f, *args, **kwargs)

    with ExitStack() as stack:
        for mod in (cp, fp):
            stack.enter_context(patch.object(mod, "discover_symbol_classes", class_fn))
            stack.enter_context(patch.object(mod, "discover_anchor_tokens", anchor_fn))
        stack.enter_context(patch.object(wiki, "FeatureProfiler", Prof))
        stack.enter_context(patch.object(wiki.SparseFeatureFactorHead, "fit", tracking_fit))
        arm = wiki._run_discovery_arm(
            "audit", vocab, tr.stream, di.stream, va.stream, va.stream,
            tr.logits, di.logits, va.logits, va.logits,
            include_symbol_classes=True, include_anchor_features=True,
            residual_scan=True, joint_refit=True,
            max_primitives=6, factor_epochs=2, seed=7,
            pre_content_gate=pre_gate, dedup_nmi=dedup_nmi, support_shrinkage=tau,
        )
    base_va_nll = wiki._eval_probs(wiki._softmax(va.logits), va.stream[1:])["nll"]
    val_gain = round(base_va_nll - arm["val"]["nll"], 5)
    atoms = [x for x in arm["active"] if not x.startswith("compose_")]
    comps = [x for x in arm["active"] if x.startswith("compose_")]
    return {
        "train_chars": int(len(tr.stream) - 1),
        "entered_fit": len(fitted_ids),
        "promoted_atoms": atoms,
        "promoted_comps": comps,
        "val_nll_gain": val_gain,
    }


def _run_confirm_ab(task: str, taus: tuple[float, ...] = (0.0, 8.0, 16.0)) -> dict:
    docs, w, vocab, good, prof = prep(task)
    tr = docs["train"]
    rows = documents(task)["val"]
    cutoff = len(take(docs["val"], 6000))
    cutoff += len(take(docs["val"][cutoff:], 20000))
    new = docs["val"][cutoff:]
    s = [r["text"] for r in rows[cutoff:]]
    content = np.array([c.isalnum() for line in s for c in line[1:]], bool)
    out = REAL_ZH / task
    with (out / "heads.pkl").open("rb") as f:
        h = pickle.load(f)
    for a in tr:
        w.context_features.fit(a)
    tail = Pack(w, new, True)

    def pipeline(logits):
        probs = (1 - h["ft"]) * wiki._softmax(logits) + h["ft"] * tail.ctx
        if h["fullcopy"].active_rules:
            start = 0
            for a in tail.docs:
                end = start + len(a) - 1
                probs[start:end] = h["fullcopy"].apply_stream_probs(a, probs[start:end])
                start = end
        return probs

    base = pipeline(tail.logits)
    y = tail.stream[1:]
    known = y > 0

    choice = json.loads((REAL_ZH / "rule_audit" / f"{task}.train4.json").read_text("utf8"))["chosen"]
    prop, node = next((p, n) for p, n in good if n.feature_id == choice)
    e = bkt(prof, node, tail)
    train_p = Pack(w, take(tr, 56000), False)
    bt = bkt(prof, node, train_p)
    support = np.bincount(
        bt * len(vocab) + train_p.stream[1:], minlength=prop["buckets"] * len(vocab),
    ).reshape(prop["buckets"], -1)
    seen = support[e, y] > 0

    def split_metrics(before, after, m):
        m = m & known
        b_ok = before[m].argmax(1) == y[m]
        a_ok = after[m].argmax(1) == y[m]
        wins = int(np.sum((~b_ok) & a_ok))
        losses = int(np.sum(b_ok & (~a_ok)))
        return {
            "n": int(m.sum()),
            "win": wins,
            "loss": losses,
            "net_hits": wins - losses,
            "gain": round(float((lossvec(before, y)[m] - lossvec(after, y)[m]).mean()), 5),
        }

    # Pre-locate C3 concrete sentences if present
    c3_probes = []
    if task == "c3":
        offset = 0
        for r, q in zip(rows[cutoff:], new):
            txt = r["text"]
            for target_sub in ("由于天气的原", "麻烦给我留个靠窗"):
                idx = txt.find(target_sub)
                if idx >= 0:
                    pos = idx + len(target_sub) - 1  # position in q[:-1] predicting next char
                    if 0 <= pos < len(q) - 1:
                        c3_probes.append((target_sub, offset + pos, txt[idx:idx + len(target_sub) + 1]))
            offset += len(q) - 1

    res_by_tau = {}
    for tau in taus:
        cfg = wiki.FeatureFactorConfig(
            lr=0.015, weight_decay=1e-4, epochs=2, batch_size=512, seed=7,
            support_shrinkage=tau,
        )
        factor = wiki.SparseFeatureFactorHead(len(vocab), prop["buckets"], cfg)
        factor.fit(train_p.logits, bt, train_p.stream[1:])
        newp = pipeline(tail.logits + factor.W[e])

        alt = wiki.SparseFeatureFactorHead(len(vocab), 1, cfg)
        alt.fit(train_p.logits, np.zeros(len(bt), "i"), train_p.stream[1:])
        bias = pipeline(tail.logits + alt.W[0])

        rng = np.random.default_rng(7)
        shuffle = pipeline(tail.logits + factor.W[rng.permutation(e)])

        overall = paired(tail, base, newp)
        vs_const = paired(tail, bias, newp)
        vs_shuf = paired(tail, shuffle, newp)

        probe_out = []
        for sub, gpos, full_snip in c3_probes:
            b_top = vocab[int(base[gpos].argmax())]
            a_top = vocab[int(newp[gpos].argmax())]
            t_ch = vocab[int(y[gpos])]
            probe_out.append({
                "prefix": sub,
                "actual": t_ch,
                "base_top": b_top,
                "new_top": a_top,
                "base_p": round(float(base[gpos, y[gpos]]), 4),
                "new_p": round(float(newp[gpos, y[gpos]]), 4),
                "w_actual": round(float(factor.W[e[gpos], y[gpos]]), 4),
            })

        res_by_tau[str(tau)] = {
            "gain": round(float(overall["gain"]), 5),
            "ci95": [round(float(x), 5) for x in overall["ci"]],
            "net_hits": int(overall["hit_change"]),
            "ci_top1": [round(float(x), 5) for x in overall["ci_top1"]],
            "content": split_metrics(base, newp, content),
            "content_seen": split_metrics(base, newp, content & seen),
            "content_unseen": split_metrics(base, newp, content & (~seen)),
            "other": split_metrics(base, newp, ~content),
            "vs_constant_gain": round(float(vs_const["gain"]), 5),
            "vs_constant_ci95": [round(float(x), 5) for x in vs_const["ci"]],
            "vs_shuffled_gain": round(float(vs_shuf["gain"]), 5),
            "c3_probes": probe_out,
        }
    return {"task": task, "rule": choice, "tail_docs": len(new), "by_tau": res_by_tau}


def main() -> None:
    t0 = time.perf_counter()
    only_b = "--part-b-only" in sys.argv
    report = {"part_a_selection": {}, "part_b_confirm_flips": {}}
    if only_b and OUT.exists():
        report = json.loads(OUT.read_text(encoding="utf-8"))

    if not only_b:
        print("=== Part A: Candidate Selection & Two-Fold Promotion (6 corpora) ===", flush=True)
        for task in ("short", "simple", "tatoeba", "c3", "stories", "crosswoz"):
            r14 = _run_selection_arm(task, 14000, pre_gate=True, dedup_nmi=0.95, tau=8.0)
            r56 = _run_selection_arm(task, 56000, pre_gate=True, dedup_nmi=0.95, tau=8.0)
            report["part_a_selection"][task] = {"fixed_14k": r14, "fixed_56k": r56}
            print(
                f"  {task:9s} | 14k: fit={r14['entered_fit']:2d} atoms={r14['promoted_atoms']} comps={r14['promoted_comps']} val_gain={r14['val_nll_gain']:+.5f}"
                f"\n            | 56k: fit={r56['entered_fit']:2d} atoms={r56['promoted_atoms']} comps={r56['promoted_comps']} val_gain={r56['val_nll_gain']:+.5f}",
                flush=True,
            )

    print("\n=== Part B: Unused Tail Confirmation & Seen/Unseen Flip Audit (tau=0 vs 4 vs 8 vs 16 vs 32) ===", flush=True)
    for task in ("simple", "tatoeba", "c3"):
        row = _run_confirm_ab(task, taus=(0.0, 4.0, 8.0, 16.0, 32.0))
        report["part_b_confirm_flips"][task] = row
        print(f"\n[{task}] rule={row['rule']} (tail_docs={row['tail_docs']})", flush=True)
        for tau_s, d in row["by_tau"].items():
            print(
                f"  tau={tau_s:4s} | nll_gain={d['gain']:+.5f} CI={d['ci95']} | net_hits={d['net_hits']:+4d} | "
                f"content={d['content']['net_hits']:+4d} (seen={d['content_seen']['net_hits']:+4d}, unseen={d['content_unseen']['net_hits']:+4d}) | "
                f"vs_const={d['vs_constant_gain']:+.5f} CI={d['vs_constant_ci95']}",
                flush=True,
            )
            for p in d["c3_probes"]:
                print(f"     probe '{p['prefix']}' -> actual='{p['actual']}' base='{p['base_top']}' new='{p['new_top']}' p:{p['base_p']}->{p['new_p']} W={p['w_actual']}", flush=True)

    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to {OUT} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
