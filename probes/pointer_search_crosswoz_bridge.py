"""Real CrossWOZ Bridge Test for Upgraded PointerSearch (Zero Hand-Coded Chinese Templates).

Tests whether the native ``ReferenceRuleController(path_search=PointerSearchConfig(...))``
with our new opt-in ``min_precision`` + ``reliability_arbitration`` discovers high-precision
guarded pointer rules purely from real Chinese dialogue prediction failures, using ONLY
previous turns of the same dialogue as the focused memory subtree.

Compares:
  - Legacy PointerSearch (``min_precision=0.0, reliability_arbitration=False``)
  - Upgraded PointerSearch (``min_precision=0.70, reliability_arbitration=True``)
against a char 3-gram baseline on held-out CrossWOZ dev dialogues (both all chars and
content/rare chars with frequency rank >= 150).
"""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch.pointer_search import PointerSearchConfig  # noqa: E402
from core.arch.reference_memory import ReferenceRuleController  # noqa: E402

DLG_DIR = ROOT / "results" / "real_zh_v1" / "dialogues"
OUT_JSON = ROOT / "results" / "structured_text" / "pointer_search_crosswoz_bridge.json"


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


def run_arm(name: str, cfg: PointerSearchConfig, train_docs, dev_docs, base_pred, rank, *, max_rules: int = 48):
    t0 = time.perf_counter()
    ctrl = ReferenceRuleController(path_search=cfg, max_rules=max_rules)

    def focus_recent(turns):
        ctrl.begin_episode()
        recent = turns[-6:]
        leaves = [ctrl.remember_leaf(tuple(t)) for t in recent if t]
        if not leaves:
            return False
        root = leaves[0] if len(leaves) == 1 else ctrl.group(tuple(leaves))
        ctrl.focus(root)
        return True

    # 1. Online learning strictly on train_docs (failure-driven vs n-gram baseline)
    for text in train_docs:
        turns = [t for t in text.split("\n") if t]
        hist = []
        for ti, turn in enumerate(turns):
            if ti >= 1 and focus_recent(hist):
                for p in range(1, len(turn)):
                    ctx = tuple(turn[:p])
                    y = turn[p]
                    bp = base_pred(turn[:p])
                    res = ctrl.forecast(ctx, baseline=bp, learn=True)
                    ctrl.observe_result(ctx, y, prediction=res.value, rule=res.path)
            hist.append(turn)

    ev = ctrl.rules.evidence
    verified = [
        {
            "query_offset": p.query_offset,
            "offsets": list(p.offsets),
            "guards": [list(g) for g in p.guards],
            "hits": ev[p].hits,
            "misses": ev[p].misses,
            "prec": round(ev[p].hits / max(ev[p].hits + ev[p].misses, 1), 3),
        }
        for p in ev
        if ctrl.rules.verified(p)
    ]

    # 2. Frozen evaluation strictly on held-out dev_docs
    stats = {"all": Counter(), "rare": Counter()}
    tot_pos = tot_rare = 0
    for text in dev_docs:
        turns = [t for t in text.split("\n") if t]
        hist = []
        for ti, turn in enumerate(turns):
            if ti >= 1 and focus_recent(hist):
                for p in range(1, len(turn)):
                    ctx = tuple(turn[:p])
                    y = turn[p]
                    bp = base_pred(turn[:p])
                    base_ok = (bp == y)
                    is_rare = rank.get(y, 10**9) >= 150
                    tot_pos += 1
                    tot_rare += int(is_rare)
                    res = ctrl.forecast(ctx, baseline=bp, learn=False)
                    if res.path is not None:
                        rule_ok = (res.value == y)
                        for bucket in ("all",) + (("rare",) if is_rare else ()):
                            st = stats[bucket]
                            st["fires"] += 1
                            st["hits"] += int(rule_ok)
                            st["rescued"] += int(rule_ok and not base_ok)
                            st["harmed"] += int((not rule_ok) and base_ok)
            hist.append(turn)

    out = {
        "name": name,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "candidates": len(ev),
        "verified_count": len(verified),
        "verified_rules": sorted(verified, key=lambda x: (-x["prec"], -x["hits"]))[:10],
        "eval_positions": tot_pos,
        "eval_rare_positions": tot_rare,
    }
    for bucket in ("all", "rare"):
        st = stats[bucket]
        f = st["fires"]
        out[bucket] = {
            "fires": f,
            "precision": round(st["hits"] / max(f, 1), 4),
            "rescued": st["rescued"],
            "harmed": st["harmed"],
            "net": st["rescued"] - st["harmed"],
        }
    return out


def main() -> None:
    train_all = [json.loads(l)["text"] for l in (DLG_DIR / "crosswoz_train.jsonl").open(encoding="utf-8")]
    dev_all = [json.loads(l)["text"] for l in (DLG_DIR / "crosswoz_dev.jsonl").open(encoding="utf-8")]

    base_pred, rank = build_ngram_baseline(train_all[:2500])
    # Train PointerSearch on disjoint train slice [2500:2540], evaluate frozen on dev[:100]
    tr_ptr = train_all[2500:2540]
    ev_ptr = dev_all[:100]

    arms = [
        (
            "legacy_default",
            PointerSearchConfig(max_hops=1, beam=96, window=6, min_confirmations=4, min_precision=0.0, reliability_arbitration=False),
        ),
        (
            "precision70_reliability",
            PointerSearchConfig(max_hops=1, beam=96, window=6, min_confirmations=4, min_precision=0.70, reliability_arbitration=True),
        ),
        (
            "precision80_reliability",
            PointerSearchConfig(max_hops=1, beam=96, window=6, min_confirmations=4, min_precision=0.80, reliability_arbitration=True),
        ),
    ]
    results = {}
    for name, cfg in arms:
        res = run_arm(name, cfg, tr_ptr, ev_ptr, base_pred, rank)
        results[name] = res
        print(
            f"[{name:24s}] verified={res['verified_count']:2d} | "
            f"ALL: fires={res['all']['fires']:5d} prec={res['all']['precision']:.3f} rescued={res['all']['rescued']:4d} harmed={res['all']['harmed']:4d} net={res['all']['net']:+5d} | "
            f"RARE: fires={res['rare']['fires']:4d} prec={res['rare']['precision']:.3f} rescued={res['rare']['rescued']:3d} harmed={res['rare']['harmed']:3d} net={res['rare']['net']:+4d} "
            f"({res['elapsed_sec']}s)",
            flush=True,
        )
        for vr in res["verified_rules"][:4]:
            print(f"    rule: q={vr['query_offset']} off={vr['offsets']} guards={vr['guards']} h/m={vr['hits']}/{vr['misses']} (prec={vr['prec']})", flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
