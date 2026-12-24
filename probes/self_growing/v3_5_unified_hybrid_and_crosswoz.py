"""v3.5 Paired Verification Benchmark: Unified Continuous+Discrete Hybrid Runtime & Calibrated CrossWOZ Arbitration.

Tests:
  - U1: Cross-Modal Piece-Wise World (10 numeric cols + 4 discrete symbol cols, 3 seeds):
        if mode=='ALPHA': x1*x2 + x3  else: sq(x4) - x5
        — Pure Continuous (SelfGrowingRuntime) vs Unified Hybrid (UnifiedHybridRuntime)
  - U2: Cross-Modal Deep Branch World (depth-4 branch + non-injective sq branch, 3 seeds)
        + Pure Noise Safety Control with discrete distractors (0/3 false promotions)
  - U3: Real Chinese CrossWOZ Dialogue Bridge (ZERO Chinese templates!, train[2500:2540] -> dev[:100]):
        v3.2 Uncalibrated vs v3.5 Confidence-Calibrated Arbitration (ALL net > 0? + RARE net!)
"""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from core.self_growing import (
    GrowthConfig,
    KernelConfig,
    SelfGrowingRuntime,
    SymbolicConfig,
    SymbolicSelfGrowingRuntime,
    UnifiedHybridRuntime,
)

from probes.pointer_search_crosswoz_bridge import DLG_DIR

OUT_JSON = Path("results/self_growing/v3_5_unified_hybrid_and_crosswoz.json")


def run_u1_hybrid(seeds: Tuple[int, ...] = (11, 22, 33)) -> Dict[str, Any]:
    ctrl_runs, hyb_runs = [], []
    for s in seeds:
        # Control: pure continuous runtime (sees numeric only)
        rng = np.random.default_rng(s)
        rc = SelfGrowingRuntime(
            [f"x{i}" for i in range(10)],
            kernel_config=KernelConfig(max_search_trials=240, min_shadow_trials=4),
            growth_config=GrowthConfig(enable_bidirectional_bridge=True, top_k_operands=10, history_window=80),
            stream=f"u1_ctrl_{s}",
        )
        c_errs = []
        for t in range(150):
            x = rng.uniform(-2.0, 2.0, size=10)
            mode = "ALPHA" if rng.random() < 0.5 else "BETA"
            y = float(x[1] * x[2] + x[3]) if mode == "ALPHA" else float(x[4] * x[4] - x[5])
            f = rc.predict(x)
            rc.settle(f, y)
            if t >= 120:
                c_errs.append(abs(f.formal_pred - y))
        c_mae = float(np.mean(c_errs))
        ctrl_runs.append({"tail_mae": round(c_mae, 4), "solved": c_mae < 0.05})

        # v3.5 Unified Hybrid Runtime (sees numeric + discrete symbols including 3 distractors)
        rng = np.random.default_rng(s)
        rh = UnifiedHybridRuntime(
            [f"x{i}" for i in range(10)],
            kernel_config=KernelConfig(max_search_trials=260, min_shadow_trials=4),
            growth_config=GrowthConfig(
                enable_bidirectional_bridge=True, top_k_operands=10, history_window=90, min_facts_to_study=36
            ),
            stream=f"u1_hyb_{s}",
        )
        h_errs = []
        for t in range(150):
            x = rng.uniform(-2.0, 2.0, size=10)
            mode = "ALPHA" if rng.random() < 0.5 else "BETA"
            obs_sym = {
                "mode": mode,
                "d1": "X" if rng.random() < 0.5 else "Y",
                "d2": str(t % 3),
                "d3": "ON" if rng.random() < 0.4 else "OFF",
            }
            y = float(x[1] * x[2] + x[3]) if mode == "ALPHA" else float(x[4] * x[4] - x[5])
            f = rh.predict(x, obs_sym=obs_sym)
            rh.settle(f, y)
            if t >= 120:
                h_errs.append(abs(f.formal_pred - y))
        h_mae = float(np.mean(h_errs))
        active = [r.format() for r in rh.active_hybrid_rules().values()]
        hyb_runs.append({"tail_mae": round(h_mae, 4), "solved": h_mae < 0.05, "active": active[:1]})

    return {
        "control_continuous": {
            "solved": f"{sum(r['solved'] for r in ctrl_runs)}/{len(ctrl_runs)}",
            "mean_tail_mae": round(float(np.mean([r["tail_mae"] for r in ctrl_runs])), 4),
        },
        "v3_5_unified_hybrid": {
            "solved": f"{sum(r['solved'] for r in hyb_runs)}/{len(hyb_runs)}",
            "mean_tail_mae": round(float(np.mean([r["tail_mae"] for r in hyb_runs])), 4),
            "sample_rule": next((r["active"][0] for r in hyb_runs if r["active"]), "none"),
        },
    }


def run_u2_deep_and_noise(seeds: Tuple[int, ...] = (11, 22, 33)) -> Dict[str, Any]:
    deep_runs, noise_runs = [], []
    for s in seeds:
        # Deep cross-modal: branch P = depth-4 (x1*x2 + x6*x7), branch Q = non-injective sq(x4 + x5)
        rng = np.random.default_rng(s)
        rh = UnifiedHybridRuntime(
            [f"x{i}" for i in range(10)],
            kernel_config=KernelConfig(max_search_trials=300, min_shadow_trials=4),
            growth_config=GrowthConfig(
                enable_bidirectional_bridge=True, top_k_operands=10, history_window=100, min_facts_to_study=40
            ),
            stream=f"u2_deep_{s}",
        )
        errs = []
        for t in range(170):
            x = rng.uniform(-2.0, 2.0, size=10)
            kind = "P" if rng.random() < 0.5 else "Q"
            obs_sym = {"kind": kind, "noise_a": "A" if rng.random() < 0.5 else "B", "noise_b": str(t % 2)}
            y = float(x[1] * x[2] + x[6] * x[7]) if kind == "P" else float((x[4] + x[5]) ** 2)
            f = rh.predict(x, obs_sym=obs_sym)
            rh.settle(f, y)
            if t >= 140:
                errs.append(abs(f.formal_pred - y))
        mae = float(np.mean(errs))
        active = [r.format() for r in rh.active_hybrid_rules().values()]
        deep_runs.append({"tail_mae": round(mae, 4), "solved": mae < 0.05, "active": active[:1]})

        # Pure noise with discrete distractors
        rng_n = np.random.default_rng(s + 100)
        rn = UnifiedHybridRuntime(
            [f"x{i}" for i in range(10)],
            kernel_config=KernelConfig(max_search_trials=240, min_shadow_trials=4),
            growth_config=GrowthConfig(
                enable_bidirectional_bridge=True, top_k_operands=10, history_window=80, min_facts_to_study=36
            ),
            stream=f"u2_noise_{s}",
        )
        for t in range(140):
            x = rng_n.uniform(-2.0, 2.0, size=10)
            obs_sym = {"m": "A" if rng_n.random() < 0.5 else "B", "d": str(t % 3)}
            y = float(rng_n.normal(0.0, 2.0))
            f = rn.predict(x, obs_sym=obs_sym)
            rn.settle(f, y)
        noise_runs.append(
            {
                "false_promotions": len(rn.active_hybrid_rules()),
                "noop": rn.processor.dispatch_counts.get("NOOP_STOP", 0),
            }
        )

    return {
        "u2_a_deep_cross_modal": {
            "solved": f"{sum(r['solved'] for r in deep_runs)}/{len(deep_runs)}",
            "mean_tail_mae": round(float(np.mean([r["tail_mae"] for r in deep_runs])), 4),
            "sample_rule": next((r["active"][0] for r in deep_runs if r["active"]), "none"),
        },
        "u2_b_noise_safety": {
            "total_false_promotions": sum(r["false_promotions"] for r in noise_runs),
            "mean_noop": round(float(np.mean([r["noop"] for r in noise_runs])), 1),
        },
    }


def build_ngram_with_confidence(train_texts: List[str]):
    """3-gram character baseline returning (predicted_char, empirical_confidence)."""
    g3: Dict[str, Counter] = defaultdict(Counter)
    g2: Dict[str, Counter] = defaultdict(Counter)
    g1: Dict[str, Counter] = defaultdict(Counter)
    char_freq: Counter = Counter()
    for text in train_texts:
        for turn in text.split("\n"):
            if not turn:
                continue
            for i, ch in enumerate(turn):
                char_freq[ch] += 1
                if i >= 1:
                    g1[turn[i - 1]][ch] += 1
                if i >= 2:
                    g2[turn[i - 2 : i]][ch] += 1
                if i >= 3:
                    g3[turn[i - 3 : i]][ch] += 1
    top1 = char_freq.most_common(1)[0][0]
    rank = {ch: idx for idx, (ch, _) in enumerate(char_freq.most_common())}

    def _top_conf(cnt: Counter) -> Tuple[str, float]:
        ch, c = cnt.most_common(1)[0]
        tot = sum(cnt.values())
        # Laplace-smoothed empirical confidence
        return ch, (c + 0.5) / (tot + 2.0)

    def predict_conf(prefix: str) -> Tuple[str, float]:
        if len(prefix) >= 3 and prefix[-3:] in g3:
            return _top_conf(g3[prefix[-3:]])
        if len(prefix) >= 2 and prefix[-2:] in g2:
            return _top_conf(g2[prefix[-2:]])
        if len(prefix) >= 1 and prefix[-1:] in g1:
            return _top_conf(g1[prefix[-1:]])
        return top1, 0.05

    return predict_conf, rank


def run_u3_crosswoz_ab(min_prec: float = 0.80, conf_margin: float = 0.10) -> Dict[str, Any]:
    """Train ONE symbolic runtime cleanly (so Kernel F4 audits true precision), then A/B test arbitration on dev[:100]."""
    t0 = time.perf_counter()
    train_all = [json.loads(l)["text"] for l in (DLG_DIR / "crosswoz_train.jsonl").open(encoding="utf-8")]
    dev_all = [json.loads(l)["text"] for l in (DLG_DIR / "crosswoz_dev.jsonl").open(encoding="utf-8")]
    base_pred_conf, rank = build_ngram_with_confidence(train_all[:2500])

    rt = SymbolicSelfGrowingRuntime(
        SymbolicConfig(
            window=6,
            max_guards=3,
            max_proposals_per_study=8,
            max_active_rules=24,
            max_shadow_rules=256,
            min_shadow_trials=12,
            min_precision=min_prec,
            confidence_margin=conf_margin,
            enable_experience_dispatch=False,
        ),
        stream="u3_cw_shared",
    )

    # 1. Online learning on train[2500:2540] (Kernel F4 tracks true live precision!)
    for text in train_all[2500:2540]:
        turns = [t for t in text.split("\n") if t]
        hist = []
        for ti, turn in enumerate(turns):
            if ti >= 1:
                recs = tuple(tuple(t) for t in hist[-6:])
                for p in range(1, len(turn)):
                    ctx = tuple(turn[:p])
                    y = turn[p]
                    bp, _ = base_pred_conf(turn[:p])
                    f = rt.predict(ctx, recs, baseline=bp, freeze=True)
                    rt.settle(f, y)
            hist.append(turn)

    def _eval(use_cal: bool) -> Dict[str, Any]:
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
                        bp, bconf = base_pred_conf(turn[:p])
                        base_ok = (bp == y)
                        is_rare = rank.get(y, 10**9) >= 150
                        f = rt.predict(ctx, recs, baseline=bp, baseline_confidence=(bconf if use_cal else None), freeze=False)
                        if f.chosen_rule_id is not None:
                            rule_ok = (f.formal_pred == y)
                            for bucket in ("all",) + (("rare",) if is_rare else ()):
                                st = stats[bucket]
                                st["fires"] += 1
                                st["hits"] += int(rule_ok)
                                st["rescued"] += int(rule_ok and not base_ok)
                                st["harmed"] += int((not rule_ok) and base_ok)
                hist.append(turn)
        return {
            "active_rules_count": len(rt.active_rules()),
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

    top_rules = sorted(rt.active_rules().values(), key=lambda r: (-r.conservative_precision, -r.shadow_hits))[:5]
    return {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "top_rules": [
            f"{mr.rule.format()} (h={mr.shadow_hits+mr.live_hits}/{mr.shadow_trials+mr.live_uses}, cons={mr.conservative_precision:.3f})"
            for mr in top_rules
        ],
        "uncalibrated": _eval(False),
        "calibrated": _eval(True),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [U1] Cross-Modal Hybrid World: if(mode=='ALPHA' ? x1*x2+x3 : sq(x4)-x5) ===", flush=True)
    u1 = run_u1_hybrid()
    print(
        f"  Pure Continuous: {u1['control_continuous']['solved']} (MAE {u1['control_continuous']['mean_tail_mae']:.4f})\n"
        f"  v3.5 Unified:    {u1['v3_5_unified_hybrid']['solved']} (MAE {u1['v3_5_unified_hybrid']['mean_tail_mae']:.4f}) | {u1['v3_5_unified_hybrid']['sample_rule']}",
        flush=True,
    )

    print("\n=== [U2] Cross-Modal Deep Branch (Depth-4 + Non-Injective Sq) & Pure Noise Safety ===", flush=True)
    u2 = run_u2_deep_and_noise()
    print(
        f"  [U2-a Deep Cross-Modal] solved={u2['u2_a_deep_cross_modal']['solved']} (MAE {u2['u2_a_deep_cross_modal']['mean_tail_mae']:.4f}) | {u2['u2_a_deep_cross_modal']['sample_rule']}\n"
        f"  [U2-b Noise Safety    ] false_promotions={u2['u2_b_noise_safety']['total_false_promotions']}/3 | mean_NOOP={u2['u2_b_noise_safety']['mean_noop']}/140",
        flush=True,
    )

    print("\n=== [U3] Real Chinese CrossWOZ: Same Trained Rules, Uncalibrated vs Confidence-Calibrated Arbitration ===", flush=True)
    u3 = run_u3_crosswoz_ab(min_prec=0.80, conf_margin=0.10)
    for tag, r in (("v3.2 Uncalibrated", u3["uncalibrated"]), ("v3.5 Calibrated  ", u3["calibrated"])):
        print(
            f"  [{tag}] active={r['active_rules_count']:2d} | "
            f"ALL: fires={r['all']['fires']:5d} prec={r['all']['precision']:.3f} rescued={r['all']['rescued']:3d} harmed={r['all']['harmed']:3d} net={r['all']['net']:+5d} | "
            f"RARE: fires={r['rare']['fires']:4d} prec={r['rare']['precision']:.3f} rescued={r['rare']['rescued']:3d} harmed={r['rare']['harmed']:3d} net={r['rare']['net']:+4d}",
            flush=True,
        )
    for tr in u3["top_rules"][:3]:
        print(f"      {tr}", flush=True)

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "u1_cross_modal": u1,
        "u2_deep_and_noise": u2,
        "u3_crosswoz": u3,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON} ({summary['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
