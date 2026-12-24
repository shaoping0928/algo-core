"""v3.2 Discrete Symbolic & Real CrossWOZ Multi-Guard Bridge Verification (ZERO Chinese templates!).

Tests ``SymbolicSelfGrowingRuntime`` (``core/self_growing/symbolic.py``) across 3 worlds:
  - **S1 (L1 a-d + L3 15% Noise Variable Binding on UNSEEN Entities/Values)**
  - **S2 (4-Phase Symbolic Lifecycle: Format a -> Format b -> Pure Noise -> Return to Format a)**
  - **S3 (Real Chinese CrossWOZ Dialogue Bridge, ZERO hand-coded Chinese templates!)**:
      Exact same train[2500:2540] / dev[:100] / 3-gram baseline as ``pointer_search_crosswoz_bridge.py``,
      directly testing whether multi-guard (up to 3 guards = 4-char joint patterns) + rarity-first
      anchor ordering breaks the 1-guard ceiling (ALL net=-86, prec=58.9%/68.7%)!
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.self_growing import SymbolicConfig, SymbolicSelfGrowingRuntime  # noqa: E402
from probes.mechanism_diag_l1_binding import SEEN_E, SEEN_V, UNSEEN_E, UNSEEN_V, build_with_intro, ids  # noqa: E402
from probes.pointer_search_crosswoz_bridge import DLG_DIR, build_ngram_baseline  # noqa: E402

OUT_JSON = ROOT / "results" / "self_growing" / "v3_2_symbolic_and_text_bridge.json"


def run_s1_level(level: str, *, noise_rate: float = 0.0) -> Dict[str, Any]:
    rt = SymbolicSelfGrowingRuntime(
        SymbolicConfig(window=8, max_guards=2, min_shadow_trials=3, min_precision=0.70, max_active_rules=12),
        stream=f"s1_{level}_{int(noise_rate*100)}",
    )
    tr_docs = build_with_intro(level, SEEN_E, SEEN_V, 200, 1)
    nrng = random.Random(777)
    val_ids = [ids[v] for v in SEEN_V]
    for recs, ctx, ans in tr_docs:
        obs_ans = nrng.choice([v for v in val_ids if v != ans]) if (noise_rate > 0 and nrng.random() < noise_rate) else ans
        f = rt.predict(ctx, recs, baseline=None, freeze=True)
        rt.settle(f, obs_ans)

    te_docs = build_with_intro(level, UNSEEN_E, UNSEEN_V, 150, 4)
    ok = ab = 0
    for recs, ctx, ans in te_docs:
        p = rt.predict(ctx, recs, baseline=None, freeze=False).formal_pred
        if p is None:
            ab += 1
        elif p == ans:
            ok += 1
    return {
        "level": level,
        "noise_rate": noise_rate,
        "unseen_acc": round(ok / len(te_docs), 3),
        "unseen_abstain": round(ab / len(te_docs), 3),
        "active_rules": [mr.rule.format() for mr in rt.active_rules().values()][:4],
    }


def run_s2_multiphase() -> Dict[str, Any]:
    """4-phase symbolic lifecycle: Format a -> Format b -> Pure Noise -> Return to Format a."""
    rt = SymbolicSelfGrowingRuntime(
        SymbolicConfig(
            window=8,
            max_guards=2,
            min_shadow_trials=3,
            min_precision=0.75,
            max_active_rules=2,
            stagnation_threshold=3,
            min_ctx_trials=3,
            wake_cooldown=4,
        ),
        stream="s2_multiphase",
    )
    rng = random.Random(55)
    phases = [
        ("P1_Format_a", build_with_intro("a", SEEN_E, SEEN_V, 60, 11)),
        ("P2_Format_b", build_with_intro("b", SEEN_E, SEEN_V, 60, 22)),
        ("P3_Noise", [(recs, ctx, rng.randint(9000, 9050)) for recs, ctx, _ in build_with_intro("a", SEEN_E, SEEN_V, 80, 33)]),
        ("P4_Return_a", build_with_intro("a", UNSEEN_E, UNSEEN_V, 50, 44)),
    ]
    out = []
    for pname, docs in phases:
        st0 = rt.total_studies
        wk0 = rt.total_wakes
        c0 = rt.total_cost_spent
        hits = []
        instrs: Dict[str, int] = {}
        for recs, ctx, ans in docs:
            f = rt.predict(ctx, recs, baseline=None, freeze=True)
            rep = rt.settle(f, ans)
            hits.append(int(rep["formal_ok"]))
            ins = rep["processor"]["instruction"]
            instrs[ins] = instrs.get(ins, 0) + 1
        out.append(
            {
                "phase": pname,
                "tail_acc": round(sum(hits[-20:]) / 20.0, 3),
                "studies": rt.total_studies - st0,
                "wakes": rt.total_wakes - wk0,
                "cost": round(rt.total_cost_spent - c0, 3),
                "instrs": instrs,
                "active_rules": [mr.rule.format() for mr in rt.active_rules().values()],
                "archived_count": len(rt.archived_rules()),
            }
        )
    return {"phases": out}


def run_s3_crosswoz(min_prec: float, max_guards: int) -> Dict[str, Any]:
    """Real Chinese CrossWOZ bridge (ZERO hand-coded Chinese templates!)."""
    t0 = time.perf_counter()
    train_all = [json.loads(l)["text"] for l in (DLG_DIR / "crosswoz_train.jsonl").open(encoding="utf-8")]
    dev_all = [json.loads(l)["text"] for l in (DLG_DIR / "crosswoz_dev.jsonl").open(encoding="utf-8")]
    base_pred, rank = build_ngram_baseline(train_all[:2500])

    rt = SymbolicSelfGrowingRuntime(
        SymbolicConfig(
            window=6,
            max_guards=max_guards,
            max_proposals_per_study=8,
            max_active_rules=24,
            max_shadow_rules=256,
            min_shadow_trials=12,
            min_precision=min_prec,
            enable_experience_dispatch=False,  # pure failure-driven induction on training slice
        ),
        stream=f"s3_cw_g{max_guards}_p{int(min_prec*100)}",
    )
    # 1. Online failure-driven learning on train[2500:2540] (exact same 40 dialogues as PointerSearch bridge!)
    for text in train_all[2500:2540]:
        turns = [t for t in text.split("\n") if t]
        hist = []
        for ti, turn in enumerate(turns):
            if ti >= 1:
                recs = tuple(tuple(t) for t in hist[-6:])
                for p in range(1, len(turn)):
                    ctx = tuple(turn[:p])
                    y = turn[p]
                    bp = base_pred(turn[:p])
                    f = rt.predict(ctx, recs, baseline=bp, freeze=True)
                    rt.settle(f, y)
            hist.append(turn)

    # 2. Frozen evaluation on held-out dev[:100] (exact same 100 dev dialogues!)
    stats = {"all": Counter(), "rare": Counter()}
    for text in dev_all[:100]:
        turns = [t for t in text.split("\n") if t]
        hist = []
        for ti, turn in enumerate(turns):
            if ti >= 1:
                recs = tuple(tuple(t) for t in hist[-6:])
                for p in range(1, len(turn)):
                    ctx = tuple(turn[:p])
                    y = turn[p]
                    bp = base_pred(turn[:p])
                    base_ok = (bp == y)
                    is_rare = rank.get(y, 10**9) >= 150
                    f = rt.predict(ctx, recs, baseline=bp, freeze=False)
                    if f.chosen_rule_id is not None:
                        rule_ok = (f.formal_pred == y)
                        for bucket in ("all",) + (("rare",) if is_rare else ()):
                            st = stats[bucket]
                            st["fires"] += 1
                            st["hits"] += int(rule_ok)
                            st["rescued"] += int(rule_ok and not base_ok)
                            st["harmed"] += int((not rule_ok) and base_ok)
            hist.append(turn)

    top_rules = sorted(rt.active_rules().values(), key=lambda r: (-r.smoothed_precision, -r.shadow_hits))[:6]
    return {
        "max_guards": max_guards,
        "min_precision": min_prec,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "active_rules_count": len(rt.active_rules()),
        "top_rules": [
            f"{mr.rule.format()} (h={mr.shadow_hits}/{mr.shadow_trials}, prec={mr.shadow_precision:.3f})"
            for mr in top_rules
        ],
        "all": {
            "fires": stats["all"]["fires"],
            "precision": round(stats["all"]["hits"] / max(stats["all"]["fires"], 1), 4),
            "rescued": stats["all"]["rescued"],
            "harmed": stats["all"]["harmed"],
            "net": stats["all"]["rescued"] - stats["all"]["harmed"],
        },
        "rare": {
            "fires": stats["rare"]["fires"],
            "precision": round(stats["rare"]["hits"] / max(stats["rare"]["fires"], 1), 4),
            "rescued": stats["rare"]["rescued"],
            "harmed": stats["rare"]["harmed"],
            "net": stats["rare"]["rescued"] - stats["rare"]["harmed"],
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [S1] Variable Binding L1 (a-d) + L3 (15% Noise) on Brand-New UNSEEN Entities ===", flush=True)
    s1 = []
    for lv in "abcd":
        r = run_s1_level(lv, noise_rate=0.0)
        s1.append(r)
        print(f"  L1-{lv} (clean):    unseen_acc={r['unseen_acc']:.3f} (ab={r['unseen_abstain']:.3f}) | rules={r['active_rules'][:2]}", flush=True)
    for lv in ("a", "c", "d"):
        r = run_s1_level(lv, noise_rate=0.15)
        s1.append(r)
        print(f"  L3-{lv} (15% noise): unseen_acc={r['unseen_acc']:.3f} (ab={r['unseen_abstain']:.3f}) | rules={r['active_rules'][:2]}", flush=True)

    print("\n=== [S2] 4-Phase Symbolic Lifecycle (Format a -> b -> Pure Noise -> Return to a via WAKE_ARCHIVE) ===", flush=True)
    s2 = run_s2_multiphase()
    for ph in s2["phases"]:
        print(
            f"  [{ph['phase']:11s}] tail_acc={ph['tail_acc']:.3f} | studies={ph['studies']:2d} wakes={ph['wakes']} "
            f"cost={ph['cost']:.3f} | instr={ph['instrs']} | active={ph['active_rules']}",
            flush=True,
        )

    print("\n=== [S3] Real Chinese CrossWOZ Dialogue Bridge (ZERO Hand-Coded Chinese Templates!) ===", flush=True)
    s3 = []
    for mg, mp in ((1, 0.72), (3, 0.72), (3, 0.80)):
        r = run_s3_crosswoz(min_prec=mp, max_guards=mg)
        s3.append(r)
        print(
            f"  [guards<={mg}, prec>={mp:.2f}] active={r['active_rules_count']:2d} | "
            f"ALL: fires={r['all']['fires']:5d} prec={r['all']['precision']:.3f} rescued={r['all']['rescued']:3d} harmed={r['all']['harmed']:3d} net={r['all']['net']:+4d} | "
            f"RARE: fires={r['rare']['fires']:4d} prec={r['rare']['precision']:.3f} rescued={r['rare']['rescued']:3d} harmed={r['rare']['harmed']:3d} net={r['rare']['net']:+4d} ({r['elapsed_sec']}s)",
            flush=True,
        )
        for tr in r["top_rules"][:3]:
            print(f"      {tr}", flush=True)

    summary = {"elapsed_sec": round(time.perf_counter() - t0, 1), "s1": s1, "s2": s2, "s3_crosswoz": s3}
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
