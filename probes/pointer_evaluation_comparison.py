"""Compare rule evaluation policies with identical CrossWOZ search budgets.

Each arm's net is relative to the shared n-gram. Between-arm deltas subtract
those nets within each dialogue before bootstrapping whole dialogues.
With --fixed, fit conditional once and change only the frozen review policy.
The evidence is identical, but individual still requires lifetime improvement
for verification. It has no usage review, so every verified rule can vote.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict, replace
from itertools import islice
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from probes import pointer_search_crosswoz_bridge as bridge  # noqa: E402

NGRAM_COUNT = 2500
ONLINE_COUNT = 40
MAX_RULES = 48
OUT_JSON = ROOT / "results" / "structured_text" / "pointer_evaluation_comparison.json"


def paired_delta(candidate, reference):
    """Compute candidate minus reference for aligned, frozen forecasts."""
    result = {}
    for bucket in ("all", "rare", "common"):
        new, old = candidate[bucket], reference[bucket]
        if new["baseline_hits"] != old["baseline_hits"]:
            raise ValueError(f"Different n-gram baselines in {bucket}")
        rows = []
        for (n, a), (m, b) in zip(new["positions_net_by_dialogue"],
                                   old["positions_net_by_dialogue"], strict=True):
            if n != m:
                raise ValueError(f"Unaligned dialogue positions in {bucket}")
            rows.append((n, a - b))
        count = sum(n for n, _ in rows)
        net = sum(d for _, d in rows)
        if (count != new["positions"] or count != old["positions"]
                or net != new["final_hits"] - old["final_hits"]):
            raise ValueError(f"Inconsistent paired totals in {bucket}")
        result[bucket] = {
            "positions": count,
            "net": net,
            "top1_delta_pp": round(100 * net / count, 5) if count else None,
            "top1_delta_ci95_pp": bridge.paired_interval(rows),
        }
    return result


def _read(split, start, stop):
    with (bridge.DLG_DIR / f"crosswoz_{split}.jsonl").open(encoding="utf-8") as stream:
        docs = [json.loads(line)["text"] for line in islice(stream, start, stop)]
    if len(docs) != stop - start:
        raise ValueError(f"Incomplete {split} slice [{start}, {stop})")
    return docs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-start", type=int, default=NGRAM_COUNT)
    parser.add_argument("--dev-start", type=int, default=0)
    parser.add_argument("--dev-count", type=int, default=300)
    parser.add_argument("--eval-split", choices=("dev", "train"), default="dev",
                        help="For an additional disjoint check, slice train after the online block")
    parser.add_argument("--fixed", action="store_true", help="Replay four reviews of one conditional pool")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = OUT_JSON.with_stem(OUT_JSON.stem + "_fixed") if args.fixed else OUT_JSON
    if args.train_start < NGRAM_COUNT:
        parser.error("Online training must follow the n-gram training slice")
    if args.dev_start < 0 or args.dev_count <= 0:
        parser.error("Expected a nonempty dev slice starting at a nonnegative index")
    tr = [args.train_start, args.train_start + ONLINE_COUNT]
    dev = [args.dev_start, args.dev_start + args.dev_count]
    if args.eval_split == "train" and dev[0] < tr[1]:
        parser.error("Training-split evaluation must follow both fitted blocks")
    try:
        train_docs = _read("train", *tr)
        dev_docs = _read(args.eval_split, *dev)
        base_docs = _read("train", 0, NGRAM_COUNT)
        if args.eval_split == "train" and set(dev_docs).intersection(base_docs + train_docs):
            parser.error("Additional check contains a fitted dialogue")
        base_pred, rank = bridge.build_ngram_baseline(base_docs)
    except ValueError as err:
        parser.error(str(err))

    base = bridge.arm_configs()["all_on"]
    arms = {}
    modes = ("individual", "incremental", "conditional")
    if args.fixed:
        modes = ("individual", "paired", "incremental", "conditional")
        start = time.perf_counter()
        fitted, conflicts = bridge.fit_arm(replace(base, evaluation="conditional"), train_docs,
                                           base_pred, max_rules=MAX_RULES)
        fit_sec = round(time.perf_counter() - start, 1)
        print(f"Fixed conditional pool fitted in {fit_sec}s", flush=True)

    for mode in modes:
        cfg = replace(base, evaluation=mode)
        if args.fixed:
            ctrl = deepcopy(fitted)
            ctrl.rules.config = cfg
            arm = bridge.evaluate_arm(mode, ctrl, conflicts, dev_docs, base_pred, rank)
            if (ctrl.rules.evidence != fitted.rules.evidence
                    or ctrl.rules.evidence_archive != fitted.rules.evidence_archive):
                raise RuntimeError(f"Frozen replay changed rule evidence in {mode}")
        else:
            arm = bridge.run_arm(mode, cfg, train_docs, dev_docs, base_pred, rank, max_rules=MAX_RULES)
        arms[mode] = arm
        print(f"[{mode}] verified={arm['verified_count']} admitted_rules={arm['admitted_rule_count']} "
              f"vs_ngram={arm['all']['net']:+d} elapsed={arm['elapsed_sec']}s", flush=True)

    vs_individual = {mode: paired_delta(arms[mode], arms["individual"]) for mode in modes[1:]}
    for mode, delta in vs_individual.items():
        print(f"[{mode}] vs_individual={delta['all']['net']:+d} "
              f"CI95_pp={delta['all']['top1_delta_ci95_pp']}", flush=True)
    report = {
        "ngram_train_slice": [0, NGRAM_COUNT],
        "train_slice": tr,
        "dev_slice": dev,
        "eval_split": args.eval_split,
        "max_rules": MAX_RULES,
        "all_on_config": asdict(base),
        "fixed_pool": args.fixed,
        "arm_reference": "ngram",
        "vs_individual": vs_individual,
        "conditional_vs_incremental": paired_delta(arms["conditional"], arms["incremental"]),
        "arms": arms,
    }
    if args.fixed:
        report["fit_evaluation"] = "conditional"
        report["fit_elapsed_sec"] = fit_sec
        report["vs_paired"] = {mode: paired_delta(arms[mode], arms["paired"])
                               for mode in ("incremental", "conditional")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
