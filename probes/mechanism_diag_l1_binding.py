"""Mechanism diagnosis L1: in-context variable binding, graded difficulty (synthetic, known answers).

Mechanisms under test (no new modules):
  A. ContextCopyHead (suffix-match + anchor-slot copy), content-agnostic
  B. FailureDrivenPointerRules (single-anchor relative pointers), records = facts of the current doc

Levels (entity E, attribute a, value V; facts are always "E a = V ;" unless stated):
  a  contiguous query:      "? E a ="            -> V
  b  reordered query:       "? a E ="            -> V
  c  anaphoric entity:      "introduce E ;" "? a =" -> V (entity only in previous sentence)
  d  header-style facts:    "E : a1 = V1 a2 = V2 ;"  query "? E a2 =" -> V2

Test sets: SEEN (entities/values from train pool) and UNSEEN (disjoint token pools).
Flat zero base logits so only the mechanism itself is measured.  Chance = 1/#value pool.
"""
import random
import sys
import time
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path(r"c:\workspace\code\algo_core")
sys.path.insert(0, str(ROOT))

from core.arch.context_copy import ContextCopyConfig, ContextCopyHead  # noqa: E402
from core.arch.reference_memory import FailureDrivenPointerRules  # noqa: E402

N_ENT, N_VAL = 8, 8
ATTRS = ["a0", "a1", "a2"]
vocab = ["<UNK>", ";", "?", "=", ":", "intro"] + ATTRS + [f"e{i}" for i in range(2 * N_ENT)] + [f"v{i}" for i in range(2 * N_VAL)]
ids = {t: i for i, t in enumerate(vocab)}
SEEN_E = [f"e{i}" for i in range(N_ENT)]
UNSEEN_E = [f"e{i}" for i in range(N_ENT, 2 * N_ENT)]
SEEN_V = [f"v{i}" for i in range(N_VAL)]
UNSEEN_V = [f"v{i}" for i in range(N_VAL, 2 * N_VAL)]


def make_doc(level, ents, vals, rng):
    """Return (tokens, answer_pos, query_start, fact_records, query_prefix_tokens)."""
    es = rng.sample(ents, 3)
    # each entity gets two distinct attributes with distinct values
    facts = []
    for e in es:
        ats = rng.sample(ATTRS, 2)
        vs = rng.sample(vals, 2)
        facts.append((e, list(zip(ats, vs))))
    seq, records = [], []
    for e, av in facts:
        if level == "d":
            rec = [ids[e], ids[":"]]
            for a, v in av:
                rec += [ids[a], ids["="], ids[v]]
            rec += [ids[";"]]
            records.append(rec)
            seq += rec
        else:
            for a, v in av:
                rec = [ids[e], ids[a], ids["="], ids[v], ids[";"]]
                records.append(rec)
                seq += rec
    qe, av = rng.choice(facts)
    qa, qv = rng.choice(av)
    if level == "a":
        q = [ids["?"], ids[qe], ids[qa], ids["="]]
    elif level == "b":
        q = [ids["?"], ids[qa], ids[qe], ids["="]]
    elif level == "c":
        seq += [ids["intro"], ids[qe], ids[";"]]
        q = [ids["?"], ids[qa], ids["="]]
    else:  # d
        q = [ids["?"], ids[qe], ids[qa], ids["="]]
    seq += q
    ans_pos = len(seq) - 1
    seq += [ids[qv], ids[";"]]
    return seq, ans_pos, len(seq) - 2 - len(q), records, q


def build(level, ents, vals, n_docs, seed):
    rng = random.Random(seed)
    stream, pos, meta = [], [], []
    for _ in range(n_docs):
        s, ap, qs, recs, q = make_doc(level, ents, vals, rng)
        off = len(stream)
        stream += s
        pos.append(off + ap)
        meta.append((recs, q, s[ap + 1]))
    return np.asarray(stream, dtype=np.int64), pos, meta


def eval_copy_head(level):
    tr, _, _ = build(level, SEEN_E, SEEN_V, 250, 1)
    va, _, _ = build(level, SEEN_E, SEEN_V, 60, 2)
    zt = lambda s: np.zeros((len(s) - 1, len(vocab)), dtype=np.float32)
    head = ContextCopyHead(vocab, ContextCopyConfig(suffix_orders=(1, 2, 3, 4), include_anchor_copy=True, max_anchors=4))
    head.fit_and_validate(tr, zt(tr), [(va, zt(va))], validation_folds=2, from_logits=True)
    out = {"rules": [r.rule_id for r in head.active_rules]}
    for name, ents, vals, seed in (("seen", SEEN_E, SEEN_V, 3), ("unseen", UNSEEN_E, UNSEEN_V, 4)):
        te, pos, meta = build(level, ents, vals, 150, seed)
        probs = head.apply_stream_probs(te, zt(te), from_logits=True)
        acc = sum(int(probs[p].argmax()) == int(te[p + 1]) for p in pos) / len(pos)
        out[name] = round(acc, 3)
    return out


def eval_pointer(level):
    rules = FailureDrivenPointerRules(window=8, max_rules=8)
    _, _, tr_meta = build(level, SEEN_E, SEEN_V, 250, 1)
    fails = 0
    for recs, q, ans in tr_meta:
        pred = rules.predict(tuple(q), [tuple(r) for r in recs])
        if pred != ans:
            fails += 1
            if pred is not None:
                # wrong rule fired: reject it, as ReferenceRuleController does
                _, rule = rules.select(tuple(q), [tuple(r) for r in recs])
                rules.reject(rule)
            rules.observe_failure(tuple(q), ans, [tuple(r) for r in recs])
    out = {"rules": [(r.query_offset, r.memory_offset) for r in rules.rules], "train_fail_rate": round(fails / len(tr_meta), 3)}
    for name, ents, vals, seed in (("seen", SEEN_E, SEEN_V, 3), ("unseen", UNSEEN_E, UNSEEN_V, 4)):
        _, _, meta = build(level, ents, vals, 150, seed)
        ok = ab = 0
        for recs, q, ans in meta:
            p = rules.predict(tuple(q), [tuple(r) for r in recs])
            if p is None:
                ab += 1
            elif p == ans:
                ok += 1
        out[name] = {"acc": round(ok / len(meta), 3), "abstain": round(ab / len(meta), 3)}
    return out


def eval_pointer_search(
    level,
    n_train=250,
    max_rules=32,
    min_conf=2,
    min_precision=0.0,
    reliability_arbitration=False,
    train_noise_rate=0.0,
):
    """PointerSearch (multi-hop + guards) through ReferenceRuleController; focus = this doc's fact records."""
    from core.arch.pointer_search import PointerSearchConfig
    from core.arch.reference_memory import ReferenceRuleController

    ctrl = ReferenceRuleController(
        path_search=PointerSearchConfig(
            max_hops=2,
            min_confirmations=min_conf,
            min_precision=min_precision,
            reliability_arbitration=reliability_arbitration,
        ),
        max_rules=max_rules,
    )

    def setup(recs):
        ctrl.begin_episode()
        leaves = [ctrl.remember_leaf(tuple(r)) for r in recs]
        root = ctrl.group(tuple(leaves))
        ctrl.focus(root)

    def run(ents, vals, n, seed, learn, noise_rate=0.0):
        rng_docs = build_with_intro(level, ents, vals, n, seed)
        nrng = random.Random(seed + 777)
        val_ids = [ids[v] for v in vals]
        ok = ab = 0
        for recs, ctx, ans in rng_docs:
            setup(recs)
            res = ctrl.forecast(ctx, baseline=None, learn=learn)
            if learn:
                obs_ans = ans
                if noise_rate > 0.0 and nrng.random() < noise_rate:
                    others = [v for v in val_ids if v != ans]
                    obs_ans = nrng.choice(others)
                ctrl.observe_result(ctx, obs_ans, prediction=res.value, rule=res.path)
            else:
                if res.value is None:
                    ab += 1
                elif res.value == ans:
                    ok += 1
        return ok, ab, len(rng_docs)

    run(SEEN_E, SEEN_V, n_train, 1, True, noise_rate=train_noise_rate)
    ev = ctrl.rules.evidence
    verified = [p for p in ev if ctrl.rules.verified(p)]
    out = {
        "candidates": len(ev),
        "verified_count": len(verified),
        "verified": [(p.query_offset, p.offsets, p.guards, ev[p].hits, ev[p].misses) for p in verified[:8]],
    }
    for name, ents, vals, seed in (("seen", SEEN_E, SEEN_V, 3), ("unseen", UNSEEN_E, UNSEEN_V, 4)):
        ok, ab, n = run(ents, vals, 150, seed, False, noise_rate=0.0)
        out[name] = {"acc": round(ok / n, 3), "abstain": round(ab / n, 3)}
    return out


def build_with_intro(level, ents, vals, n_docs, seed):
    """Per doc: (fact_records, full query context incl. intro sentence for level c, answer)."""
    rng = random.Random(seed)
    docs = []
    for _ in range(n_docs):
        s, ap, qs, recs, q = make_doc(level, ents, vals, rng)
        intro = []
        if level == "c":
            intro = s[ap - len(q) - 3:ap - len(q)]  # intro E ;
        docs.append((recs, tuple(intro) + tuple(q), s[ap + 1]))
    return docs


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "pointer_search":
    print("=== L1 Clean (a-d): Legacy vs Precision+Reliability PointerSearch ===")
    for level in "abcd":
        r_old = eval_pointer_search(level, n_train=250, max_rules=32, min_conf=2, min_precision=0.0, reliability_arbitration=False)
        r_new = eval_pointer_search(level, n_train=250, max_rules=32, min_conf=2, min_precision=0.75, reliability_arbitration=True)
        print(
            f"  L1-{level} | Legacy(v={r_old['verified_count']:2d}): seen={r_old['seen']['acc']:.3f} unseen={r_old['unseen']['acc']:.3f} (ab={r_old['unseen']['abstain']:.3f})"
            f" | Prec+Arb(v={r_new['verified_count']:2d}): seen={r_new['seen']['acc']:.3f} unseen={r_new['unseen']['acc']:.3f} (ab={r_new['unseen']['abstain']:.3f})",
            flush=True,
        )
    print("\n=== L3 Noisy Training Stream (15% & 25% corrupted labels -> Clean UNSEEN test) ===")
    for noise in (0.15, 0.25):
        for level in ("a", "c", "d"):
            r_old = eval_pointer_search(level, n_train=350, max_rules=48, min_conf=4, min_precision=0.0, reliability_arbitration=False, train_noise_rate=noise)
            r_new = eval_pointer_search(level, n_train=350, max_rules=48, min_conf=4, min_precision=0.65, reliability_arbitration=True, train_noise_rate=noise)
            print(
                f"  L3-{level} noise={int(noise*100):2d}% | Legacy(v={r_old['verified_count']:2d}): unseen={r_old['unseen']['acc']:.3f} (ab={r_old['unseen']['abstain']:.3f})"
                f" | Prec+Arb(v={r_new['verified_count']:2d}): unseen={r_new['unseen']['acc']:.3f} (ab={r_new['unseen']['abstain']:.3f})",
                flush=True,
            )
    sys.exit(0)

if __name__ == "__main__":
    t0 = time.time()
    report = {"chance": round(1 / N_VAL, 3)}
    for level in "abcd":
        report[level] = {"copy_head": eval_copy_head(level), "pointer_rules": eval_pointer(level)}
        print(level, json.dumps(report[level], ensure_ascii=False), flush=True)
    report["elapsed"] = round(time.time() - t0, 1)
    out = ROOT / "results" / "structured_text" / "mechanism_diag_l1_binding.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", out, "elapsed", report["elapsed"])
