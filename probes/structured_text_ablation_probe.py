"""Paired ablation benchmark for structured text discovery (T0-T6 + T6b).

Compares four arms at the standard curriculum scale
(train=8000, discovery=2000, val=2000, val_combo=2000, test=2000):
  1. baseline       : legacy fixed offsets + marginal scan + greedy fit
  2. p0_classes     : + unsupervised symbol_class_offset (P0-1)
  3. p0_anchors     : + unsupervised anchor_distance / anchor_slot (P0-1 + P0-2)
  4. full_p0_p1     : + conditional residual scan + joint refit + NMI dedup (P0 + P1)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from core.arch import discover_anchor_tokens, discover_symbol_classes
from probes.sentence_curriculum_probe import (
    _tier_vocab,
    build_tiers,
    generate_tier_splits,
    run_tier,
)

OUT = Path("results/structured_text/curriculum_ablation_2026_12_19.json")

ARMS = (
    ("baseline", dict()),
    ("p0_classes", dict(include_symbol_classes=True)),
    ("p0_anchors", dict(include_symbol_classes=True, include_anchor_features=True)),
    ("full_p0_p1", dict(
        include_symbol_classes=True,
        include_anchor_features=True,
        residual_scan=True,
        joint_refit=True,
        dedup_nmi=0.95,
    )),
)


def _audit_unsupervised(tier, seed: int, train_chars: int) -> dict:
    splits = generate_tier_splits(tier, seed=seed, train_chars=train_chars,
                                  discovery_chars=200, val_chars=200, test_chars=200)
    vocab = ["<UNK>"] + _tier_vocab(tier)
    ids = {ch: i for i, ch in enumerate(vocab)}
    train = np.asarray([ids.get(ch, 0) for ch in splits["train"]["text"]], dtype=np.int64)
    cmap, num_classes = discover_symbol_classes(train, len(vocab))
    groups: dict[int, list[str]] = {}
    for tok_id, cid in enumerate(cmap):
        if tok_id > 0 and cid > 0:
            groups.setdefault(cid, []).append(vocab[tok_id])
    anchors = discover_anchor_tokens(train, len(vocab))
    return {
        "num_classes": num_classes,
        "class_groups": [groups[k] for k in sorted(groups)],
        "anchors": [vocab[a] for a in anchors],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--train-chars", type=int, default=8000)
    parser.add_argument("--eval-chars", type=int, default=2000)
    parser.add_argument("--max-primitives", type=int, default=6)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    t0 = time.perf_counter()
    tiers = build_tiers(seed=args.seed, include_variable_shared=True)
    report = {"seed": args.seed, "train_chars": args.train_chars, "tiers": []}

    for tier in tiers:
        name = tier["name"]
        audit = _audit_unsupervised(tier, args.seed, args.train_chars)
        tier_row = {"name": name, "unsupervised_audit": audit, "arms": {}}
        print(f"\n=== {name} === classes={audit['class_groups']} anchors={audit['anchors']}", flush=True)
        for arm_name, flags in ARMS:
            res = run_tier(
                tier,
                seed=args.seed,
                train_chars=args.train_chars,
                discovery_chars=args.eval_chars,
                val_chars=args.eval_chars,
                test_chars=args.eval_chars,
                max_offset=24,
                max_primitive_proposals=args.max_primitives,
                max_compositions=3,
                composition_rounds=3,
                factor_epochs=4,
                **flags,
            )
            ft = res["frozen_test"]
            iid = ft["test_iid"]["deep"]
            cmb = ft["test_combo"]["deep"]
            gap = res["combo_gaps"]["deep"]
            comps = [fid for fid in res["accepted_ids"] if fid.startswith("compose_")]
            prims = [fid for fid in res["accepted_ids"] if not fid.startswith("compose_")]
            tier_row["arms"][arm_name] = {
                "iid_nll": round(iid["nll"], 4),
                "iid_top1": round(iid["top1"], 4),
                "combo_nll": round(cmb["nll"], 4),
                "combo_top1": round(cmb["top1"], 4),
                "combo_gap": round(gap, 4),
                "shallow_iid_nll": round(ft["test_iid"]["shallow"]["nll"], 4),
                "shallow_combo_nll": round(ft["test_combo"]["shallow"]["nll"], 4),
                "active_primitives": prims,
                "active_compositions": comps,
            }
            print(
                f"  {arm_name:11s} | IID nll={iid['nll']:.4f} top1={iid['top1']:.3f} | "
                f"COMBO nll={cmb['nll']:.4f} top1={cmb['top1']:.3f} gap={gap:+.2%} | "
                f"prims={prims} comps={comps}",
                flush=True,
            )
        report["tiers"].append(tier_row)

    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved to {args.out} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
