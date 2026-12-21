"""Real CrossWOZ Bridge Test for Upgraded PointerSearch (Zero Hand-Coded Chinese Templates).

Tests whether the native ``ReferenceRuleController(path_search=PointerSearchConfig(...))``
with our new opt-in ``min_precision`` + ``reliability_arbitration`` discovers high-precision
guarded pointer rules purely from real Chinese dialogue prediction failures, using ONLY
previous turns of the same dialogue as the focused memory subtree.

Compare the original arms and the extended search against the same three-character
context baseline. Score noninitial characters of turns with at least one prior turn.
The rare bucket uses the observed target's frequency rank only after prediction.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch.pointer_search import PointerSearchConfig  # noqa: E402
from core.arch.reference_memory import ReferenceRuleController  # noqa: E402

DLG_DIR = ROOT / "results" / "real_zh_v1" / "dialogues"
OUT_JSON = ROOT / "results" / "structured_text" / "pointer_search_crosswoz_bridge.json"


def arm_configs():
    legacy = PointerSearchConfig(max_hops=1, beam=96, window=6, min_confirmations=4)
    reliable = replace(legacy, min_precision=0.70, reliability_arbitration=True)
    guarded = replace(reliable, max_guards_per_hop=3)
    balanced = replace(guarded, balanced_frontier=True, evidence_capacity=512)
    return {
        "legacy_default": legacy,
        "precision70_reliability": reliable,
        "precision80_reliability": replace(reliable, min_precision=0.80),
        "guards_only": guarded,
        "guards_balanced_history": balanced,
        "all_on": replace(balanced, context_priority=True),
    }


def build_ngram_baseline(train_texts):
    cnt = [defaultdict(Counter) for _ in range(4)]
    freq = Counter()
    for t in train_texts:
        for p, y in enumerate(t):
            freq[y] += 1
            for o in range(4):
                if p >= o:
                    cnt[o][t[p - o : p]][y] += 1
    rank = {c: i for i, (c, _) in enumerate(freq.most_common())}

    def pred(ctx: str):
        for o in (3, 2, 1, 0):
            if len(ctx) >= o:
                c = cnt[o].get(ctx[len(ctx) - o :] if o else "")
                if c:
                    return c.most_common(1)[0][0]
        return None

    return pred, rank


def paired_interval(dialogues):
    """Paired change in Top-1, in percentage points. Resample entire dialogues."""
    if len(dialogues) < 2:
        return None
    rows = np.asarray(dialogues, dtype=np.int64)
    if np.count_nonzero(rows[:, 0]) < 2:
        return None
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(40):
        sample = rng.integers(len(rows), size=(100, len(rows)))
        counts, net = rows[sample].sum(axis=1).T
        draws.extend(100 * net[counts > 0] / counts[counts > 0])
    return np.round(np.quantile(draws, [0.025, 0.975]), 5).tolist()


def _examples(ctrl, docs, base_pred):
    for doc, text in enumerate(docs):
        turns = [t for t in text.split("\n") if t]
        for i in range(1, len(turns)):
            ctrl.begin_episode()
            leaves = [ctrl.remember_leaf(tuple(t)) for t in turns[max(0, i - 6):i]]
            ctrl.focus(leaves[0] if len(leaves) == 1 else ctrl.group(tuple(leaves)))
            for p in range(1, len(turns[i])):
                prefix = turns[i][:p]
                yield doc, tuple(prefix), base_pred(prefix), turns[i][p]


def fit_arm(cfg: PointerSearchConfig, train_docs, base_pred, *, max_rules: int = 48):
    """Learn from training dialogues only. The resulting pool can be replayed."""
    ctrl = ReferenceRuleController(path_search=cfg, max_rules=max_rules)
    train_conflicts = 0
    for _, ctx, bp, y in _examples(ctrl, train_docs, base_pred):
        res = ctrl.forecast(ctx, baseline=bp, learn=True)
        train_conflicts += int(res.reason in ("conflict", "arbitrated"))
        ctrl.observe_result(ctx, y, prediction=res.value, rule=res.path)
    return ctrl, train_conflicts


def run_arm(name: str, cfg: PointerSearchConfig, train_docs, dev_docs, base_pred, rank, *, max_rules: int = 48):
    t0 = time.perf_counter()
    ctrl, conflicts = fit_arm(cfg, train_docs, base_pred, max_rules=max_rules)
    result = evaluate_arm(name, ctrl, conflicts, dev_docs, base_pred, rank)
    result["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    return result


def evaluate_arm(name, ctrl, train_conflicts, dev_docs, base_pred, rank):
    """Replay frozen knowledge. A conditional rule can have two usage scopes."""
    t0 = time.perf_counter()
    cfg = ctrl.rules.config
    review = ctrl.rules.usage_review()
    admitted = [p for (p, _), scope in review.items() if scope.admitted]

    ev = ctrl.rules.evidence
    verified = {
        p: {
            "query_offset": p.query_offset,
            "offsets": list(p.offsets),
            "guards": [list(g) for g in p.guards],
            "hits": ev[p].hits,
            "misses": ev[p].misses,
            "improvement": ev[p].improvement,
            "prec": round(ev[p].hits / max(ev[p].hits + ev[p].misses, 1), 3),
            "selected": 0,
            "net_when_selected": 0,
        }
        for p in ev
        if ctrl.rules.verified(p)
    }

    # Frozen evaluation strictly on held-out dev_docs
    stats = {"all": Counter(), "rare": Counter(), "common": Counter()}
    dev_docs = list(dev_docs)
    paired = {k: [[0, 0] for _ in dev_docs] for k in stats}
    for doc, ctx, bp, y in _examples(ctrl, dev_docs, base_pred):
        res = ctrl.forecast(ctx, baseline=bp, learn=False)
        base_ok, final_ok = bp == y, res.value == y
        delta = int(final_ok) - int(base_ok)
        if res.path is not None:
            # Representative of the winning vote, not causal credit.
            verified[res.path]["selected"] += 1
            verified[res.path]["net_when_selected"] += delta
        for bucket in ("all", "rare" if rank.get(y, 10**9) >= 150 else "common"):
            paired[bucket][doc][0] += 1
            paired[bucket][doc][1] += delta
            st = stats[bucket]
            st["positions"] += 1
            st["baseline_hits"] += int(base_ok)
            st["final_hits"] += int(final_ok)
            st["conflicts"] += int(res.reason in ("conflict", "arbitrated"))
            st["arbitrated"] += int(res.reason == "arbitrated")
            if res.path is not None:
                st["fires"] += 1
                st["changes"] += int(res.value != bp)
                st["hits"] += int(final_ok)
                st["rescued"] += int(final_ok and not base_ok)
                st["harmed"] += int((not final_ok) and base_ok)

    out = {
        "name": name,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "candidates": len(ev),
        "verified_count": len(verified),
        "usage_review_count": len(review),
        "usage_admitted_count": len(admitted),
        "admitted_rule_count": len(verified) if cfg.evaluation == "individual" else len(set(admitted)),
        "verified_rules": sorted(verified.values(), key=lambda x: (-x["prec"], -x["hits"]))[:10],
        "archived_count": len(ctrl.rules.evidence_archive),
        "train_arbitrations": train_conflicts if cfg.reliability_arbitration else 0,
        "eval_positions": stats["all"]["positions"],
        "eval_rare_positions": stats["rare"]["positions"],
    }
    for bucket, st in stats.items():
        f, n = st["fires"], st["positions"]
        assert st["final_hits"] - st["baseline_hits"] == st["rescued"] - st["harmed"]
        out[bucket] = {
            "positions": n,
            "baseline_hits": st["baseline_hits"],
            "final_hits": st["final_hits"],
            "baseline_top1": round(st["baseline_hits"] / n, 6) if n else None,
            "final_top1": round(st["final_hits"] / n, 6) if n else None,
            "conflicts": st["conflicts"],
            "arbitrations": st["conflicts"] if cfg.reliability_arbitration else 0,
            "arbitrated": st["arbitrated"],
            "fires": f,
            "changes": st["changes"],
            "precision": round(st["hits"] / max(f, 1), 4),
            "rescued": st["rescued"],
            "harmed": st["harmed"],
            "net": st["rescued"] - st["harmed"],
            "top1_delta_ci95_pp": paired_interval(paired[bucket]),
            "positions_net_by_dialogue": paired[bucket],
        }
    return out


def main(argv=None) -> None:
    arms = arm_configs()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=arms, action="append", help="Repeat for multiple arms. Default runs all.")
    parser.add_argument("--dev-start", type=int, default=0)
    parser.add_argument("--dev-count", type=int, default=100)
    parser.add_argument("--output", type=Path, default=OUT_JSON)
    args = parser.parse_args(argv)
    with (DLG_DIR / "crosswoz_train.jsonl").open(encoding="utf-8") as src:
        train_all = [json.loads(line)["text"] for line in src]
    with (DLG_DIR / "crosswoz_dev.jsonl").open(encoding="utf-8") as src:
        dev_all = [json.loads(line)["text"] for line in src]
    stop = args.dev_start + args.dev_count
    if not 0 <= args.dev_start < stop <= len(dev_all):
        parser.error(f"Expected a nonempty dev slice within {len(dev_all)} dialogues")

    base_pred, rank = build_ngram_baseline(train_all[:2500])
    # Train PointerSearch separately from the baseline. Never fit on the selected dev slice.
    tr_ptr = train_all[2500:2540]
    ev_ptr = dev_all[args.dev_start:stop]
    results = {}
    for name in args.arm or arms:
        res = run_arm(name, arms[name], tr_ptr, ev_ptr, base_pred, rank)
        res["dev_slice"] = [args.dev_start, stop]
        results[name] = res
        print(
            f"[{name:24s}] verified={res['verified_count']:2d} | "
            f"hits={res['all']['baseline_hits']}->{res['all']['final_hits']}/{res['eval_positions']} "
            f"changes={res['all']['changes']} arbitrations={res['all']['arbitrations']} | "
            f"ALL: fires={res['all']['fires']:5d} prec={res['all']['precision']:.3f} rescued={res['all']['rescued']:4d} harmed={res['all']['harmed']:4d} net={res['all']['net']:+5d} | "
            f"RARE: fires={res['rare']['fires']:4d} prec={res['rare']['precision']:.3f} rescued={res['rare']['rescued']:3d} harmed={res['rare']['harmed']:3d} net={res['rare']['net']:+4d} "
            f"({res['elapsed_sec']}s)",
            flush=True,
        )
        for vr in res["verified_rules"][:4]:
            print(f"    rule: q={vr['query_offset']} off={vr['offsets']} guards={vr['guards']} h/m={vr['hits']}/{vr['misses']} (prec={vr['prec']})", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
