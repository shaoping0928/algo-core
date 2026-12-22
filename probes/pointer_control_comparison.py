"""Compare internal operation policies on one causal CrossWOZ stream.

python -m probes.pointer_control_comparison --train-start 2500 --steps 1500 --dev-count 500

Omit --steps to fit all 40 online dialogues. The training checkpoints below
only control logging. Replays swap the policy on independent, unsettled copies
and are excluded from all learning, accuracy and operation totals.
Add --fixed to measure the effect of executing feasible operations in their
offered order, subject to the same prefilter and budget.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict, replace
from itertools import islice
import json
from pathlib import Path
import pickle
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch import pointer_search as ps
from core.arch.internal_control import InternalControl, InternalControlConfig
from probes import pointer_birth_comparison as birth
from probes.pointer_evaluation_comparison import MAX_RULES, NGRAM_COUNT, ONLINE_COUNT, _read, paired_delta

TRACE_STEPS = (265, 306, 562, 816, 825, 829, 913)
OUT_JSON = ROOT / "results" / "structured_text" / "pointer_control_comparison.json"


def arm_configs(*, fixed=False, priced=None, separate=False):
    base = birth.arm_configs()["discovery"]
    arms = {
        "discovery": base,
        "immediate": replace(base, discovery=replace(
            base.discovery, control=InternalControlConfig(delayed=False))),
        "control": replace(base, discovery=replace(
            base.discovery, control=InternalControlConfig())),
    }
    if fixed:
        arms["fixed"] = arms["immediate"]
    if priced is not None:
        arms["priced"] = replace(base, discovery=replace(
            base.discovery, control=InternalControlConfig(cost=priced)))
    if separate:
        arms["separate"] = replace(base, discovery=replace(
            base.discovery, control=InternalControlConfig(separate_read_value=True)))
    return arms


def _fixed_estimate(self, action, context, learning, prior=None):
    # Equal positive scores preserve offered order and only suppress voluntary stops.
    return 0., 1.


class _Reads:
    """Count actual calls on the issuing path, excluding post-outcome search."""

    def __init__(self):
        self.rules = None
        self.focus = self.resident = self.reserve = 0

    def report(self):
        return dict(focus_reads=self.focus, resident_attempts=self.resident,
                    reserve_attempts=self.reserve, attempts=self.resident + self.reserve)


@contextmanager
def _meter(tree):
    # These one-hop arms have no nested formula operands. Reject anything
    # outside the two pools rather than misreporting it as reserve work.
    counts = _Reads()
    original, focused = ps._Snapshot.resolve, tree.focused_record

    def resolve(view, path):
        if counts.rules is not None:
            if path in counts.rules.evidence:
                counts.resident += 1
            elif path in counts.rules.discovery_state.waiting:
                counts.reserve += 1
            else:
                raise RuntimeError("Unexpected resolution outside resident and reserve pools")
        return original(view, path)

    def focus():
        if counts.rules is not None:
            counts.focus += 1
        return focused()

    with patch.object(ps._Snapshot, "resolve", resolve), patch.object(tree, "focused_record", focus):
        yield counts


def _issue(rules, tree, meter, ctx, baseline, *, detail=False):
    before = meter.report() if detail else None
    meter.rules = rules
    try:
        result = rules.forecast(tree, ctx, baseline=baseline, learn=True)
    finally:
        meter.rules = None
    if not detail:
        return result, None
    view, _, _, trials = rules.pending
    plan = view.plan
    reads = {k: v - before[k] for k, v in meter.report().items()}
    return result, dict(value=result.value, reason=result.reason, reads=reads,
                        path=asdict(result.path) if result.path else None,
                        events=[asdict(e) for e in plan.events] if plan is not None else [],
                        trials=len(trials), reserve_trials=len(view.recalled))


def _policy_replay(frozen, tree, context, baseline, policy):
    """Hold pre-feedback evidence, focus and prefix fixed. Never give feedback."""
    branch = deepcopy(frozen)
    branch.internal_control = deepcopy(policy)
    with _meter(tree) as meter:
        _, detail = _issue(branch, tree, meter, context, baseline, detail=True)
    return detail


def _credit_veto(policy, events):
    """Remove only earlier delayed credit from a rejected single operation.

    The initial read also earns immediate feedback. Do not erase that or
    label a cost/budget refusal as a decision caused by delayed credit.
    """
    if not events:
        return None
    event = events[-1]
    if event.action != "stop" or event.reason != "yield" or len(event.scores) != 2:
        return None
    action, score = event.scores[0]
    if action == "recall":
        return None
    prior = policy.effects.get((action, event.context))
    if prior is None or prior.gain >= 0:
        return None
    _, neutral = replace(prior, gain=0.).estimate(policy.config, policy.clock, True, None)
    if neutral <= 0:
        return None
    return dict(offered=action, context=event.context, previous=asdict(prior),
                score=score, without_credit=neutral)


def run_arm(name, cfg, train_docs, dev_docs, pred, rank, *, steps=None):
    override = (patch.object(InternalControl, "estimate", _fixed_estimate)
                if name == "fixed" else nullcontext())
    with override:
        return _run_arm(name, cfg, train_docs, dev_docs, pred, rank, steps=steps)


def _run_arm(name, cfg, train_docs, dev_docs, pred, rank, *, steps):
    ctrl = birth.bridge.ReferenceRuleController(path_search=cfg, max_rules=MAX_RULES)
    rules = ctrl.rules
    cold = deepcopy(rules.internal_control)
    counts = Counter(positions=0, changes=0, rescued=0, harmed=0, final_hits=0,
                     baseline_hits=0, trials=0, reserve_trials=0, conflicts=0)
    gains = {}
    traces = {}
    vetoes = []
    replay_sec = 0.
    start = time.perf_counter()
    with _meter(ctrl.tree) as meter:
        rows = birth.bridge._examples(ctrl, train_docs, pred)
        for step, (doc, ctx, base, actual) in enumerate(islice(rows, steps), 1):
            watch = step in TRACE_STEPS
            if watch and cold is not None:
                stamp = time.perf_counter()
                frozen = deepcopy(rules)
                replay_sec += time.perf_counter() - stamp
            result, detail = _issue(rules, ctrl.tree, meter, ctx, base, detail=watch)
            view, _, _, trials = rules.pending
            counts["trials"] += len(trials)
            counts["reserve_trials"] += len(view.recalled)
            counts["positions"] += 1
            counts["conflicts"] += result.reason in ("conflict", "arbitrated")
            counts["changes"] += result.value != base
            counts["baseline_hits"] += base == actual
            counts["final_hits"] += result.value == actual
            gain = int(result.value == actual) - int(base == actual)
            if gain:
                counts["rescued" if gain > 0 else "harmed"] += 1
                gains[step] = gain
            prior = rules.internal_control
            ctrl.observe_result(ctx, actual, prediction=result.value, rule=result.path)
            if prior and prior.config.delayed:
                veto = _credit_veto(prior, rules.internal_control.last)
                if veto:
                    vetoes.append(dict(step=step, dialogue_offset=doc, query="".join(ctx[-cfg.window:]),
                                       baseline=base, actual=actual, **veto))
            if watch:
                stamp = time.perf_counter()
                trace = dict(dialogue_offset=doc, query="".join(ctx[-cfg.window:]),
                             baseline=base, actual=actual, issued=detail,
                             gain=gain, proposals=view.proposal_count)
                if cold is not None:
                    control = rules.internal_control
                    trace["events"] = [asdict(e) for e in control.last]
                    trace["credits"] = [asdict(c) for c in control.credits]
                    trace["cold_policy"] = _policy_replay(frozen, ctrl.tree, ctx, base, cold)
                    trace["updated_policy"] = _policy_replay(frozen, ctrl.tree, ctx, base, control)
                traces[step] = trace
                replay_sec += time.perf_counter() - stamp
    if steps is not None and counts["positions"] != steps:
        raise ValueError("Requested more scored positions than the online block contains")
    counts["net"] = counts["rescued"] - counts["harmed"]
    train = dict(counts, **meter.report(), gain_by_step=gains,
                 elapsed_sec=round(time.perf_counter() - start - replay_sec, 3))
    train["internal_stats"] = dict(rules.internal_control.stats) if cold is not None else {}
    if cold is not None:
        train["read_outcomes"] = [dict(context=ctx, **asdict(effect))
                                  for (op, ctx), effect in rules.internal_control.effects.items()
                                  if op == "recall"]
        if sum(row["prediction_gain"] for row in train["read_outcomes"]) != counts["net"]:
            raise RuntimeError("Read gains do not match the actual online decisions")
    train["discovery_stats"] = dict(rules.discovery_stats)
    train["credit_veto_count"] = len(vetoes)
    train["first_credit_veto"] = vetoes[0] if vetoes else None
    snapshot = pickle.dumps(rules)
    with _meter(ctrl.tree) as meter:
        meter.rules = rules
        start = time.perf_counter()
        report = birth.bridge.evaluate_arm(name, ctrl, counts["conflicts"], dev_docs, pred, rank)
        elapsed = time.perf_counter() - start
    if pickle.dumps(rules) != snapshot:
        raise RuntimeError(f"Frozen evaluation changed {name} learner state")
    report.update(config=asdict(cfg), train=train, trace=traces,
                  dev_reads=meter.report(), frozen=True, elapsed_sec=round(elapsed, 3))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-start", type=int, default=NGRAM_COUNT)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--dev-start", type=int, default=0)
    parser.add_argument("--dev-count", type=int, default=500)
    parser.add_argument("--fixed", action="store_true",
                        help="Also execute every feasible operation allowed by the budget")
    parser.add_argument("--priced", type=float, help="Also test a nonzero per-operation cost")
    parser.add_argument("--separate", action="store_true",
                        help="Also score recall by unallocated prediction gain")
    parser.add_argument("--output", type=Path, default=OUT_JSON)
    args = parser.parse_args(argv)
    if args.train_start < NGRAM_COUNT or (args.steps is not None and args.steps < 1):
        parser.error("Online training must follow the n-gram slice and contain at least one step")
    if args.dev_start < 0 or args.dev_count < 1:
        parser.error("Expected a nonempty dev slice starting at a nonnegative index")
    online = [args.train_start, args.train_start + ONLINE_COUNT]
    dev = [args.dev_start, args.dev_start + args.dev_count]
    train_docs, dev_docs = _read("train", *online), _read("dev", *dev)
    pred, rank = birth.bridge.build_ngram_baseline(_read("train", 0, NGRAM_COUNT))
    arms = {}
    for name, cfg in arm_configs(fixed=args.fixed, priced=args.priced, separate=args.separate).items():
        arm = run_arm(name, cfg, train_docs, dev_docs, pred, rank, steps=args.steps)
        arms[name] = arm
        tr, ev = arm["train"], arm["all"]
        print(f"[{name}] train net={tr['net']:+d} focus={tr['focus_reads']} attempts={tr['attempts']} "
              f"dev rescued={ev['rescued']} harmed={ev['harmed']} net={ev['net']:+d} "
              f"focus={arm['dev_reads']['focus_reads']} attempts={arm['dev_reads']['attempts']} "
              f"train={tr['elapsed_sec']}s dev={arm['elapsed_sec']}s", flush=True)
    report = dict(ngram_train_slice=[0, NGRAM_COUNT], train_slice=online, steps=args.steps,
                  dev_slice=dev, max_rules=MAX_RULES, arms=arms,
                  vs_discovery={k: paired_delta(v, arms["discovery"])
                                for k, v in arms.items() if k != "discovery"},
                  control_vs_immediate=paired_delta(arms["control"], arms["immediate"]))
    if args.fixed:
        report["control_vs_fixed"] = paired_delta(arms["control"], arms["fixed"])
        report["immediate_vs_fixed"] = paired_delta(arms["immediate"], arms["fixed"])
    if args.priced is not None:
        report["priced_vs_control"] = paired_delta(arms["priced"], arms["control"])
    if args.separate:
        report["separate_vs_control"] = paired_delta(arms["separate"], arms["control"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                           encoding="utf-8")


if __name__ == "__main__":
    main()
