"""Terminal feedback only. One online learner across an unannounced reversal."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core.self_growing.operators import ExprNode, default_atomic_seed
from core.self_growing.program import RuleProgram
from core.self_growing.reaction import ReactionField
from core.self_growing.v4 import PassiveConfig, UnifiedSelfGrowingAgent, edits
from core.self_growing.v4.branch_routing import screen_partitions


RAW = ("x0", "x3", "x5")
SWITCH = 128
END = 320
SCREENS = ("conditional", "conditional_hidden", "permuted", "passive_screen")
PASSIVE = ("passive", "passive_hidden", "passive_only", "passive_screen")
ADOPTED = ("adopted", "adopted_hidden", "raw_adopted", "passive", "passive_hidden")
ARMS = ("raw", "taps", "pool", "hidden", *SCREENS, *ADOPTED, "passive_only")


def features(arm, seed):
    """The short list is a diagnostic ceiling. The pool has no privileged operands."""
    x, d, f = variables = tuple(ExprNode("var", n) for n in RAW)
    if arm in ("raw", "raw_adopted") or arm in PASSIVE:
        return {}
    if arm in ("taps", "hidden"):
        exprs = [ExprNode("call", op, args) for op, args in
                 (("add", (x, d)), ("sub", (x, d)), ("mul", (x, f)))]
    elif arm == "pool" or arm in SCREENS or arm in ADOPTED:
        exprs = []
        for op in default_atomic_seed().values():
            for i, a in enumerate(variables):
                if op.arity == 1:
                    exprs.append(ExprNode("call", op.name, (a,)))
                elif op.arity == 2:
                    for j, b in enumerate(variables):
                        if i != j and (not op.commutative or i < j):
                            exprs.append(ExprNode("call", op.name, (a, b)))
    else:
        raise ValueError(arm)
    np.random.default_rng(6000 + seed).shuffle(exprs)
    return {f"u{i}": e for i, e in enumerate(exprs)}


def target(row, reverse):
    x, d, f = row
    return float(x + d if (x * f < 0) ^ reverse else x - d)


def permuted_screen(shuffle):
    """Break only the fit-time pairing between gate signals and leaf losses."""
    def screen(signals, forecasts, targets, min_side):
        order = shuffle.permutation(len(targets))
        return screen_partitions({n: v[order] for n, v in signals.items()}, forecasts, targets, min_side)
    return screen


def stream(seed, hidden, start_reverse):
    rng = np.random.default_rng(seed)
    world = rng.uniform(-2., 2., (END, 3))
    visible = world.copy()
    if hidden:
        visible[:, 2] = rng.uniform(-2., 2., END)
    for i, (seen, real) in enumerate(zip(visible, world)):
        yield seen, target(real, start_reverse ^ (i >= SWITCH))


def inline(node, graph, exprs):
    """Use only the actual active program and its dependencies. No test-time fitting."""
    def expand(e):
        if e.kind == "var":
            if e.value in exprs:
                return exprs[e.value]
            if e.value in graph.nodes:
                return inline(graph.nodes[e.value], graph, exprs)
            return e
        return ExprNode(e.kind, e.value, tuple(expand(c) for c in e.args))
    if node.stateful or node.expr_tree is None:
        raise ValueError("No stateless export")
    result = expand(node.expr_tree)
    if node.scale != 1.:
        result = ExprNode("call", "mul", (result, ExprNode("const", node.scale)))
    if node.bias != 0.:
        result = ExprNode("call", "add", (result, ExprNode("const", node.bias)))
    return result


def holdout(agent, exprs, sensor, seed, reverse, hidden):
    """Eight writes on fresh starts, with no targets supplied to ReactionField."""
    before = agent.kernel.step_clock
    rng = np.random.default_rng(9000 + seed)
    starts = rng.uniform(-1., 1., (32, 3))
    distractors = rng.uniform(-1., 1., len(starts))
    predictions, successes = [], 0
    max_errors, sample = [], []
    programs = {}
    for i, (x, d, f) in enumerate(starts):
        obs = dict(zip(RAW, (x, d, distractors[i] if hidden else f)))
        sensor.run(obs, waves=1)
        frozen = agent.preview(sensor.values)
        nid = frozen.chosen_nodes["y"]
        pred = frozen.formal_preds["y"]
        predictions.append(pred)
        if nid is None:
            continue
        if nid not in programs:
            tree = inline(agent.graph.nodes[nid], agent.graph, exprs)
            programs[nid] = (tree.format(), RuleProgram.compile(tree))
        field = ReactionField({"x0": programs[nid][1]})
        events = field.run(obs, waves=1) + field.run(waves=7)
        assert events and events[0].value is not None and np.isclose(events[0].value, pred)
        expected = []
        for _ in range(8):
            x = target((x, d, f), reverse)
            expected.append(x)
        if len(events) == 8 and all(e.value is not None for e in events):
            values = [e.value for e in events]
            deviation = float(np.max(np.abs(np.asarray(values) - expected)))
            max_errors.append(deviation)
            successes += int(deviation <= 1e-8)
            if not sample:
                sample = dict(initial=obs, predicted=values, expected=expected)
    assert agent.kernel.step_clock == before
    truth = np.array([target(row, reverse) for row in starts])
    alt = np.array([target(row, not reverse) for row in starts])
    errors = np.abs(np.asarray(predictions) - truth)
    return dict(mae=float(errors.mean()), exact=int((errors < 1e-8).sum()),
                nearest=int((errors < np.abs(np.asarray(predictions) - alt)).sum()),
                eight=successes, programs={n: desc for n, (desc, _) in programs.items()},
                max_errors=max_errors, sample=sample)


def evaluate(job):
    seed, arm = job
    exprs = features(arm, seed)
    circuits = {name: RuleProgram.compile(e) for name, e in exprs.items()}
    field = ReactionField(circuits)
    learner = UnifiedSelfGrowingAgent((*RAW, *exprs), seed=seed, memory_max_slots=0,
                                      passive_config=PassiveConfig() if arm in PASSIVE else None)
    learner.editor.non_temporal_ports.add("y")
    cue = next((n for n, e in exprs.items() if e.format() == "mul(x0, x5)"), None)
    changes, errors, snapshots = [], [], {}
    if arm not in ADOPTED:
        learner.editor.conditional_gates = arm in SCREENS
        learner.editor.reuse_branches = False
    control = nullcontext()
    if arm == "permuted":
        control = patch.object(edits, "screen_partitions", permuted_screen(np.random.default_rng(12000 + seed)))

    start_reverse = bool(seed % 2)
    hidden = arm in ("hidden", "conditional_hidden", "adopted_hidden", "passive_hidden")
    previous = None
    with control:
        for step, (row, y) in enumerate(stream(seed, hidden, start_reverse), 1):
            field.run(dict(zip(RAW, row)), waves=1)
            receipt = learner.predict(field.values)
            pred, nid = receipt.formal_preds["y"], receipt.chosen_nodes["y"]
            if nid != previous:
                rule = learner.graph.nodes[nid].display() if nid else None
                changes.append(dict(step=step, node=nid, rule=rule))
                previous = nid
            errors.append(abs(pred - y))
            learner.settle(receipt, y)
            if step in (SWITCH, END):
                snapshots[step] = holdout(learner, exprs, ReactionField(circuits), seed,
                                          start_reverse ^ (step > SWITCH), hidden)
    assert learner.graph.port_count == {"y": END}
    ledger = learner.kernel.ledger
    gates = [(r.ref.fact.index, r.details["priority_gates"]) for r in ledger.records.values()
             if r.kind == "branch" and "priority_gates" in r.details]
    rebound = [dict(node=r.target, parent=r.details["rebound_from"], step=r.ref.fact.index)
               for r in ledger.records.values() if r.kind == "propose_branch" and "rebound_from" in r.details]
    responses = [dict(node=r.target, rule=r.details["expr"], step=r.ref.fact.index)
                 for r in ledger.records.values() if r.kind == "propose_branch" and r.details.get("response_branch")]
    return dict(seed=seed, arm=arm, start_reverse=start_reverse,
                formulas={k: v.format() for k, v in exprs.items()}, cue=cue,
                branch_calls=len(gates), cue_ranked=sum(cue in names for _, names in gates),
                before=snapshots[SWITCH], after=snapshots[END],
                blocks=[float(np.mean(errors[i:i+32])) for i in range(0, END, 32)],
                changes=changes, gate_trace=gates, rebound=rebound, responses=responses, field_cost=field.cost,
                learner_cost=learner.kernel.total_cost_spent)


def summarize(rows):
    stats = {}
    for arm in dict.fromkeys(r["arm"] for r in rows):
        group = [r for r in rows if r["arm"] == arm]
        stats[arm] = summary = dict(starts=len(group)*32,
            blocks=np.mean([r["blocks"] for r in group], axis=0).round(5).tolist(),
            branch_calls=sum(r["branch_calls"] for r in group),
            cue_ranked=sum(r["cue_ranked"] for r in group),
            mean_cost=float(np.mean([r["learner_cost"] for r in group])))
        for source in ("responses", "rebound"):
            summary[source + "_used_seeds"] = sum(
                any(change["node"] in {item["node"] for item in r[source]} for change in r["changes"])
                for r in group)
        for phase in ("before", "after"):
            summary[phase] = {k: sum(r[phase][k] for r in group) for k in ("nearest", "exact", "eight")}
            summary[phase]["mae"] = float(np.mean([r[phase]["mae"] for r in group]))
            # Secondary diagnostics only. Missing exports and faults never pass.
            errors = [e for r in group for e in r[phase]["max_errors"]]
            summary[phase]["complete"] = len(errors)
            summary[phase]["eight_1e-3"] = sum(e <= 1e-3 for e in errors)
        # Nonzero random inputs make these three expressions equivalent as sign tests.
        signs = {"mul(x0, x5)", "div(x5, x0)", "div(x0, x5)"}
        for phase, lo, hi in (("before", 0, SWITCH), ("after", SWITCH, END)):
            relevant = [any(r["formulas"].get(n) in signs for n in names)
                        for r in group for step, names in r["gate_trace"] if lo < step <= hi]
            summary[phase]["rankings"] = len(relevant)
            summary[phase]["sign_in_shortlist"] = sum(relevant)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(20, 30)))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("results/self_growing/reaction_terminal.json"))
    args = parser.parse_args()
    jobs = [(seed, arm) for seed in args.seeds for arm in args.arms]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(evaluate, jobs))
    summary = summarize(rows)
    print(json.dumps(summary, indent=2))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(summary=summary, rows=rows), indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
