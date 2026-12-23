"""Audit pointer discovery with the same CrossWOZ training and dev budgets.

python -m probes.pointer_birth_comparison --train-start 2500 --dev-count 500

Rule identities are structural paths. A proposal may be pruned immediately.
Only trials frozen before the observation count as subsequent real evidence.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from probes import pointer_search_crosswoz_bridge as bridge  # noqa: E402
from probes.pointer_lifecycle import PointerLifecycle  # noqa: E402
from probes.pointer_evaluation_comparison import (  # noqa: E402
    MAX_RULES, NGRAM_COUNT, ONLINE_COUNT, _read, paired_delta,
)

OUT_JSON = ROOT / "results" / "structured_text" / "pointer_birth_comparison.json"


def arm_configs(*, ablate=False):
    from core.arch.rule_discovery import DiscoveryConfig

    base = replace(bridge.arm_configs()["all_on"], evaluation="incremental")
    configs = {
        "incremental": base,
        "search_only": replace(base, discovery=DiscoveryConfig(history=0, reserve=0)),
        "discovery": replace(base, discovery=DiscoveryConfig()),
    }
    if ablate:
        configs["search_history"] = replace(base, discovery=DiscoveryConfig(reserve=0))
        configs["search_reserve"] = replace(base, discovery=DiscoveryConfig(history=0))
    return configs


def fit_with_births(cfg, docs, base_pred, *, audit=False, max_rules=None):
    ctrl = bridge.ReferenceRuleController(
        path_search=cfg, max_rules=MAX_RULES if max_rules is None else max_rules)
    rules = ctrl.rules
    lifecycle = PointerLifecycle() if audit else None
    first_entry, first_trial, first_verified = {}, {}, {}
    resident, resident_trials, reserve_trials = set(), set(), set()
    counts = Counter(positions=0, conflicts=0, errors=0, visible_errors=0, proposed_steps=0,
                     proposals=0, entered_steps=0, entries=0, trial_steps=0, trials=0,
                     reserve_trials=0)
    for step, (_, ctx, baseline, actual) in enumerate(bridge._examples(ctrl, docs, base_pred), 1):
        if lifecycle is not None:
            result, snapshot, trials = lifecycle.learn(ctrl, ctx, baseline, actual)
        else:
            result = ctrl.forecast(ctx, baseline=baseline, learn=True)
            snapshot, _, _, trials = rules.pending
            ctrl.observe_result(ctx, actual, prediction=result.value, rule=result.path)
        frozen = set(trials)
        recalled = frozen.intersection(getattr(snapshot, "recalled", ()))
        counts["positions"] += 1
        counts["conflicts"] += result.reason in ("conflict", "arbitrated")
        if actual != result.value:
            counts["errors"] += 1
            counts["visible_errors"] += actual in snapshot.index
        counts["proposed_steps"] += snapshot.proposal_count > 0
        counts["proposals"] += snapshot.proposal_count
        # Re-entry from reserve need not be a new proposal. Track the actual
        # post-prune pool, and deduplicate by path across the whole stream.
        current = set(rules.evidence)
        entered = current - resident
        counts["entered_steps"] += bool(entered)
        counts["entries"] += len(entered)
        resident = current
        counts["trial_steps"] += bool(frozen)
        counts["trials"] += len(frozen)
        counts["reserve_trials"] += len(recalled)
        reserve_trials.update(recalled)
        resident_trials.update(frozen - recalled)
        for path in frozen:
            first_trial.setdefault(path, step)
        for path in entered:
            first_entry.setdefault(path, step)
        for path in rules.evidence:
            if path not in first_verified and rules.verified(path):
                first_verified[path] = step

    admitted = {path for (path, _), review in rules.usage_review().items() if review.admitted}
    counts.update(unique_entered=len(first_entry), unique_trialled=len(first_trial),
                  unique_verified=len(first_verified), admitted_rule_count=len(admitted),
                  ever_reserved_verified=len(reserve_trials.intersection(first_verified)),
                  ever_reserved_admitted=len(reserve_trials & admitted),
                  reentries=counts["entries"] - len(first_entry),
                  unique_resident_trialled=len(resident_trials),
                  unique_reserve_trialled=len(reserve_trials),
                  unique_reserve_only_trialled=len(reserve_trials - resident_trials))
    training = dict(counts)
    if lifecycle is not None:
        training["lifecycle"] = lifecycle.report()
    training["discovery_stats"] = dict(getattr(rules, "discovery_stats", {}))
    training["admitted_paths"] = [
        dict(path=asdict(path), entered=first_entry[path], trialled=first_trial[path],
             verified=first_verified[path])
        for path in rules.evidence if path in admitted
    ]
    return ctrl, training


def run_arm(name, cfg, train_docs, dev_docs, base_pred, rank, *, audit=False):
    start = time.perf_counter()
    ctrl, train = fit_with_births(cfg, train_docs, base_pred, audit=audit)
    arm = bridge.evaluate_arm(name, ctrl, train["conflicts"], dev_docs, base_pred, rank)
    arm["train"] = train
    arm["config"] = asdict(cfg)
    arm["elapsed_sec"] = round(time.perf_counter() - start, 2)
    return arm


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-start", type=int, default=NGRAM_COUNT)
    parser.add_argument("--dev-start", type=int, default=0)
    parser.add_argument("--dev-count", type=int, default=500)
    parser.add_argument("--output", type=Path, default=OUT_JSON)
    parser.add_argument("--audit", action="store_true",
                        help="Follow rejected proposals and replay frozen ballots without each rule")
    parser.add_argument("--ablate", action="store_true",
                        help="Separate the effects of historical screening and reserve trials")
    args = parser.parse_args(argv)
    if args.train_start < NGRAM_COUNT:
        parser.error("Online training must follow the n-gram training slice")
    if args.dev_start < 0 or args.dev_count <= 0:
        parser.error("Expected a nonempty dev slice starting at a nonnegative index")
    train_slice = [args.train_start, args.train_start + ONLINE_COUNT]
    dev_slice = [args.dev_start, args.dev_start + args.dev_count]
    try:
        train_docs = _read("train", *train_slice)
        dev_docs = _read("dev", *dev_slice)
        base_pred, rank = bridge.build_ngram_baseline(_read("train", 0, NGRAM_COUNT))
    except ValueError as error:
        parser.error(str(error))

    arms = {}
    for name, cfg in arm_configs(ablate=args.ablate).items():
        arm = run_arm(name, cfg, train_docs, dev_docs, base_pred, rank, audit=args.audit)
        arms[name] = arm
        train, dev = arm["train"], arm["all"]
        print(f"[{name}] errors={train['errors']} visible={train['visible_errors']} "
              f"proposed_steps={train['proposed_steps']} unique_entered={train['unique_entered']} "
              f"trialled={train['unique_trialled']} verified={train['unique_verified']} "
              f"admitted={arm['admitted_rule_count']} rescued={dev['rescued']} harmed={dev['harmed']} "
              f"net={dev['net']:+d} CI95_pp={dev['top1_delta_ci95_pp']} "
              f"elapsed={arm['elapsed_sec']}s", flush=True)

    report = dict(
        ngram_train_slice=[0, NGRAM_COUNT], train_slice=train_slice,
        eval_split="dev", dev_slice=dev_slice, max_rules=MAX_RULES,
        arm_reference="ngram", arms=arms,
        vs_incremental={name: paired_delta(arms[name], arms["incremental"])
                        for name in arms if name != "incremental"},
        discovery_vs_search_only=paired_delta(arms["discovery"], arms["search_only"]),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
