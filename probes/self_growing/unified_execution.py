"""Run discovered programs and automatically learned expressions through one runtime.

Only settled history goes to the external code search. Its cost is reported
separately. Promotion, execution, writeback and transition learning all belong
to SelfGrowingRuntime. Two offline controls replay the same test-entry image
with writes frozen or continued regardless of retirement. Use --raw for traces.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from math import fsum

from core.self_growing import GrowthConfig, KernelConfig, SelfGrowingRuntime
from core.self_growing.program import RuleProgram
from .code_growth import A, B, FACT, OUT, PORTS, discover, stream


TASKS = ("inputs", "drift", "stable", "product")
PREFIX, SHADOW, TEST = 24, 24, 96
BINDINGS = ((PORTS[0], A), (PORTS[1], B), ("feedback.actual", FACT))


def _propose(rt, limit):
    history = [(tuple(f.node_map[k] for k in PORTS), f.actual_y) for f in rt.store.short_term]
    candidate, search = discover(history, limit=limit)
    search["priced_cost"] = search["cost"] * rt.kernel.config.eval_cost / 2
    if candidate is None:
        return None, None, search
    # Preserve the private state already reached by the end of replay.
    program = RuleProgram(candidate, BINDINGS, OUT, split=1, limit=2)
    return rt.propose_program(program), candidate, search


def _visible(receipt, previous):
    if not previous:
        return {}
    last = previous[-1]
    expected = {"vm.executed." + last["action"]: 1., "vm.error": last["error"]}
    for name in ("pc", "target", "before", "after"):
        expected["vm.context." + name] = last["context"][name]
    actual = {k: receipt.node_map.get(k) for k in expected}
    if actual != expected:
        raise RuntimeError(f"missing committed transition at fact {receipt.fact_index}")
    return actual


def _offline_mae(image, rows, *, writeback):
    if image is None:
        return None
    program = RuleProgram(image, BINDINGS, OUT, split=1, limit=2)
    errors = []
    for obs, y in rows:
        nodes = dict(zip(PORTS, obs, strict=True))
        forecast = program.run(nodes, image=image, trace=False)
        if forecast.status != "end":
            return None
        errors.append(abs(forecast.image.cells[OUT] - y))
        if writeback:
            nodes["feedback.actual"] = y
            update = program.run(nodes, image=forecast.image, feedback=True, trace=False)
            if update.status != "end":
                return None
            image = update.image
    return fsum(errors) / len(rows)


def audit(task, seed=13, *, raw=False, limit=20736):
    """Use identical observations and a fixed evaluation suffix, including failures."""
    length = PREFIX + SHADOW + TEST
    auto = task == "product"
    rows = list(stream(seed, length, "stable" if auto else task))
    if auto:
        rows = [(x, x[0] * x[1]) for x, _ in rows]
    # Isolate the proposed program from other search in the three replay arms.
    rt = SelfGrowingRuntime(
        PORTS, stream="unified_" + task,
        kernel_config=KernelConfig(min_shadow_trials=SHADOW),
        growth_config=GrowthConfig() if auto else GrowthConfig(min_facts_to_study=length + 1))
    events = []
    previous = ()
    eid = image = search = frozen = None
    for i, (obs, y) in enumerate(rows):
        if not auto and i == PREFIX:
            eid, image, search = _propose(rt, limit)
        if i == PREFIX + SHADOW and image is not None and rt.bound_exprs[eid].status != "archived":
            frozen = image
        receipt = rt.predict(obs)
        vm = _visible(receipt, previous)
        before = image.word(0) if image else None
        report = rt.settle(receipt, y)
        execution = report["execution"]
        previous = execution["transitions"]
        if previous and receipt.chosen_expr_id is None:
            raise RuntimeError("shadow execution changed the shared transition learner")
        if eid is not None:
            image = rt.bound_exprs[eid].image or image
        after = image.word(0) if image else None
        evidence = {key: dict(status=be.status, trials=be.shadow_trials,
                              shadow_gain=be.mean_shadow_gain, error_ema=be.recent_err_ema)
                    for key, be in rt.bound_exprs.items() if key in receipt.shadow_preds}
        events.append(dict(
            index=i, inputs=obs, actual=y, baseline=receipt.baseline_pred,
            output=receipt.formal_pred, source=receipt.chosen_source,
            live=receipt.chosen_expr_id is not None, predictions=dict(receipt.shadow_preds),
            evidence=evidence, promoted=report["promoted"], demoted=report["demoted"],
            woken=report["processor"].get("woken", []), replay_cost=report.get("replay_cost", 0.),
            failed=dict(execution["failed"]), before=before, after=after,
            vm=vm, transitions=[{k: step[k] for k in ("action", "context", "error", "corrected")}
                                for step in previous]))

    tested = events[-TEST:]
    steps = [step for e in events for step in e["transitions"]]
    ledger = rt.kernel.ledger.records.values()
    live = [e for e in events if e["live"]]
    changed = [e for e in live if e["before"] != e["after"]]
    sample = next(iter(changed or live), None)
    examples = {e["index"] for e in events if e["promoted"] or e["demoted"] or e["woken"]}
    if sample:
        examples.update((sample["index"], sample["index"] + 1))
    if not examples:
        examples.add(PREFIX + SHADOW - 1)
    rules = {key: dict(rule=be.format_calibrated(), status=be.status, shadow_trials=be.shadow_trials,
                       live_uses=be.live_uses, origin=be.origin_ref.fact.index)
             for key, be in rt.bound_exprs.items()}
    return dict(
        task=task, seed=seed, test_start=PREFIX + SHADOW, test_size=TEST,
        search=search, rules=rules, studies=rt.total_studies,
        promoted_at=[e["index"] for e in events if e["promoted"]],
        demoted_at=[e["index"] for e in events if e["demoted"]],
        woken_at=[e["index"] for e in events if e["woken"]],
        failed_at=[e["index"] for e in events if e["failed"]],
        first_live=live[0]["index"] if live else None, live_facts=len(live),
        test_live_facts=sum(e["live"] for e in tested),
        shadow_changes=sum(e["before"] != e["after"] and not e["live"] for e in events),
        live_changes=len(changed),
        mae=fsum(abs(e["output"] - e["actual"]) for e in tested) / TEST,
        baseline_mae=fsum(abs(e["baseline"] - e["actual"]) for e in tested) / TEST,
        frozen_mae=_offline_mae(frozen, rows[-TEST:], writeback=False),
        continuous_mae=_offline_mae(frozen, rows[-TEST:], writeback=True),
        transitions=len(steps), actions=dict(Counter(s["action"] for s in steps)),
        corrected_edges=sum(s["corrected"] for s in steps), visible_next=sum(bool(e["vm"]) for e in events),
        runtime_cost=rt.kernel.total_cost_spent, ledger_cost=fsum(r.cost for r in ledger),
        ledger=dict(Counter(r.kind for r in ledger)),
        steps_by_phase=dict(Counter(f"{r.status}.{r.phase}" for r in ledger if r.kind == "step")),
        events=events if raw else [e for e in events if e["index"] in examples])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--limit", type=int, default=20736, help="external candidate search bound")
    parser.add_argument("--raw", action="store_true")
    args = parser.parse_args()
    tasks = (args.task,) if args.task else TASKS
    print(json.dumps([audit(t, args.seed, raw=args.raw, limit=args.limit) for t in tasks],
                     allow_nan=False))
