"""Follow one offered slot or operand pair through the actual runtime.

Run python -m probes.attention_audit, optionally with --control. A passive
audit must match the uninstrumented twin. The feedback arm can learn from
additional inputs and is evaluated separately.
"""
import argparse
from copy import deepcopy
import json
from math import comb
import pickle
from random import Random

from core.arch import (AdaptiveRuntime, AttentionConfig, FunctionTransition,
                       RuntimeBinding, TransitionResult, TransitionSpec, TransitionState)


def _twins(seed, budget):
    config = dict(seed=seed, budget=budget, cost=.03, exploration=.15)
    return AdaptiveRuntime(**config, attention=AttentionConfig()), AdaptiveRuntime(**config)


def _compare(left, right):
    if left.trace != right.trace or left.output != right.output:
        raise AssertionError("attention tracing changed a decision")


def _checkpoint(left, right):
    if left.expressions != right.expressions or left.conditions != right.conditions:
        raise AssertionError("attention tracing changed the learned rules")


def _query(model, pair, q, learn, *, scratch=None):
    opened = []

    def provide(view):
        for i in (0, 1):
            def read(state, slot=i):
                opened.append(slot)
                return TransitionResult(True, state.with_values({"output": pair[slot]}))
            op = FunctionTransition(TransitionSpec("read", outputs=("output",)), read)
            yield RuntimeBinding(op, (i,), initial=i == 0)

    run = model.issue(TransitionState({"q": q, "output": -1}), bindings=provide,
                      learn=learn, scratch=scratch)
    action = run.trace.steps[0].action
    expected = [action.objects[-1]] if action.kind == "call" else []
    if opened != expected or run.output != (pair[opened[0]] if opened else -1):
        raise AssertionError("only the chosen slot may supply an answer")
    return run


def slots(seed=101, *, train=256, test=64):
    """Resample both slots per training request, revealing only binary correctness.

    Each test pair is queried twice. The chosen option can lack a rule even
    if a competing option's rule changed the greedy choice.
    """
    model, plain = _twins(seed, 1)
    active = AdaptiveRuntime(seed=seed, budget=1, cost=.03, exploration=.15,
                             attention=AttentionConfig(feedback=True))
    queries = [dict(q=q, target=i ^ (seed % 2), offered=[0, 0], reads=[0, 0],
                    policy_used_q=0, changed_greedy_choice=0,
                    correct=0, feedback=0, no_conditions=0, stopped=0)
               for i, q in enumerate((-7, 11))]
    rng = Random(seed + 1_000_000)
    for _ in range(train):
        pair = rng.sample(range(2, 70), 2)
        row = queries[rng.randrange(2)]
        run, control = (_query(m, pair, row["q"], True) for m in (model, plain))
        _compare(run, control)
        reward = float(run.output == pair[row["target"]])
        plain.settle(control, reward)
        other = _query(active, pair, row["q"], True)
        active.settle(other, float(other.output == pair[row["target"]]))
        event = model.settle(run, reward)[0].state.info["attention"]
        step = run.trace.steps[0]
        options = step.options
        selected = options[event["choice"]]
        if (selected.kind, selected.objects) != (step.action.kind, step.action.objects):
            raise AssertionError("recorded choice does not match executed operation")
        for j, option in enumerate(options):
            if option.kind == "call":
                slot = option.objects[-1]
                row["offered"][slot] += 1
                row["reads"][slot] += int(j == event["choice"])
        row["policy_used_q"] += int("q" in event["policy_reads"])
        if event["baseline_choice"] is not None:
            row["changed_greedy_choice"] += int(event["choice"] != event["baseline_choice"])
    _checkpoint(model, plain)

    ablated = deepcopy(model)
    ablated.conditions.clear()
    arms = model, plain, ablated, active
    before = pickle.dumps(arms)
    rng = Random(seed + 2_000_000)
    for _ in range(test):
        pair = rng.sample(range(102, 170), 2)
        for row in queries:
            run, control, other, enabled = (_query(m, pair, row["q"], False) for m in arms)
            _compare(run, control)
            row["correct"] += int(run.output == pair[row["target"]])
            row["feedback"] += int(enabled.output == pair[row["target"]])
            row["no_conditions"] += int(other.output == pair[row["target"]])
            row["stopped"] += int(run.trace.steps[0].action.kind == "stop")
    if pickle.dumps(arms) != before:
        raise AssertionError("frozen evaluation changed a checkpoint")
    return dict(seed=seed, train=train, test_per_query=test, queries=queries)


def motion(seed=101, *, train=256, test=32):
    """The required slot depends on whether the visible bit just changed.

    Compare identical current inputs with both possible preceding bits.
    No previous bit or answer enters the policy as an explicit task label.
    """
    config = dict(seed=seed, budget=1, cost=.03, exploration=.15)
    shadow, active = (AdaptiveRuntime(**config, attention=AttentionConfig(feedback=enabled))
                      for enabled in (False, True))
    previous = 0
    rng = Random(1_000_000 + seed)
    for _ in range(train):
        bit = rng.randrange(2)
        pair = rng.sample(range(2, 70), 2)
        for model in (shadow, active):
            run = _query(model, pair, bit, True)
            model.settle(run, float(run.output == pair[int(bit != previous)]))
        previous = bit

    ablated = deepcopy(active)
    ablated.conditions.clear()
    models = dict(shadow=shadow, active=active, no_conditions=ablated)
    result = dict.fromkeys(models, 0)
    used = 0
    before = pickle.dumps(models)
    rng = Random(2_000_000 + seed)
    for _ in range(test):
        pair = rng.sample(range(102, 170), 2)
        for previous in (0, 1):
            for bit in (0, 1):
                for name, model in models.items():
                    scratch = deepcopy(model.signals)
                    scratch.observe({"q": previous, "output": -1}, start=True)
                    run = _query(model, pair, bit, False, scratch=scratch)
                    result[name] += int(run.output == pair[int(bit != previous)])
                    if name == "active":
                        used += int("runtime.attention.change" in run.attention[0]["policy_reads"])
    if before != pickle.dumps(models):
        raise AssertionError("evaluation leaked a test prefix into learning")
    return dict(seed=seed, test=4*test, selected_change=used, **result)


def addition(width=24, *, seed=101, train=48):
    """Count distinct direct additions per study, including the initial output column.

    Inspect actual reads after issue. Native nominations never gate eligibility.
    """
    if type(width) is not int or not 2 <= width <= 68:
        raise ValueError("expected between 2 and 68 distinct operands")
    model, plain = _twins(seed, 3)
    rng = Random(seed + 1_000_000)
    studies, first_use, outside, hits = [], None, None, 0
    overlap = [0, 0, 0]  # Applications with zero, one or both operands in native nominations.
    for i in range(train):
        x = rng.sample(range(2, 70), width)
        state = TransitionState(dict(output=0, **{f"x{j}": v for j, v in enumerate(x)}))
        run, control = (m.issue(state) for m in (model, plain))
        _compare(run, control)
        target = x[0] + x[1]
        correct = run.output == target
        hits += int(correct)
        plain.settle(control, float(correct), observation=target)
        rows = model.settle(run, float(correct), observation=target)
        for row, step in zip(rows, run.trace.steps):
            event = row.state.info["attention"]
            if step.action.kind == "learn" and step.action.objects == ("output",):
                study = event["induction"]
                pairs = {frozenset((t[1][1], t[2][1])) for t in study["attempts"]
                         if t[0] == "add" and t[1][0] == t[2][0] == "node" and t[1] != t[2]}
                studies.append(dict(index=i, admitted=study["admitted"],
                                    possible_pairs=comb(study["admitted"], 2),
                                    adds=len(pairs), together={"x0", "x1"} <= set(study["columns"]),
                                    tried=frozenset(("x0", "x1")) in pairs, status=study["status"],
                                    installed=step.result[0], winner=study["winner"], gain=study["gain"]))
            if (step.action.kind == "apply" and step.result[0]
                    and step.action.objects[0] == ("add", ("node", "x0"), ("node", "x1"))):
                native = [c["name"] for c in rows[0].state.info["attention"]["native"]]
                common = len(set(event["applied_reads"]).intersection(native))
                overlap[common] += 1
                example = dict(index=i, reads=event["applied_reads"], native=native,
                               values=x[:2], final_output=run.output, target=target)
                if first_use is None:
                    first_use = example
                if common == 0 and outside is None:
                    outside = example
    _checkpoint(model, plain)
    return dict(width=width, train=train, correct=hits, studies=studies, first_use=first_use,
                native_overlap=overlap, first_outside_native=outside)


def control(name, seed=22101, worlds=3):
    """Use the existing adaptive control setup. Compare identical factual trajectories."""
    from probes.adaptive_runtime_control import FACTORIES, _collect, _frozen
    from probes.decision_runtime_control import _model, _same

    results = {}
    for mode, config in (("off", None), ("shadow", AttentionConfig()),
                         ("feedback", AttentionConfig(feedback=True))):
        system = _model(FACTORIES[name], seed, "adaptive")
        runtime = AdaptiveRuntime(seed=0, attention=config)
        system.enable_action_decisions(runtime)
        rows = []
        for _ in range(system.config.rounds):
            system.begin_training_round()
            rows.extend(_collect(system))
            system.fit(rows)
        frozen = _frozen(system, worlds, 10_000_000 + seed + worlds)
        if mode == "off":
            reference, baseline = rows, frozen
        same = _same(reference, rows)
        if mode == "shadow" and not (same and baseline == frozen):
            raise AssertionError("passive tracing changed the host trajectory or evaluation")
        summaries = [r.info["action_decision"].get("attention", {}) for r in rows]
        log = system.experience_tree.provenance
        audit = [op.details["attention"] for row in rows for op in log.events(row.info["fact_ref"].index)
                 if op.ref.lane == "runtime" and "attention" in op.details]
        used = [event for event in audit
                if any(k.startswith("runtime.attention.") for k in event["policy_reads"])]
        results[mode] = dict(steps=len(rows), same=same, frozen=frozen, conditions=len(runtime.conditions),
                             surprise_observed=sum("surprise" in s for s in summaries) if audit else None,
                             selected_attention=len(used) if audit else None,
                             policy_reads=sum(s["policy_reads"] for s in summaries) if audit else None)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", action="store_true")
    args = parser.parse_args()
    runs = [slots(101 + 10007*i) for i in range(6)]
    totals = {k: sum(q[k] for r in runs for q in r["queries"])
              for k in ("correct", "feedback", "no_conditions")}
    totals["test"] = sum(2*r["test_per_query"] for r in runs)
    result = dict(slots=runs, totals=totals, motion=[motion(r["seed"]) for r in runs],
                  addition=[addition(w) for w in (24, 48)])
    if args.control:
        result["control"] = {name: control(name) for name in ("Flappy", "MountainCar")}
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
