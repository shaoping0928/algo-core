"""Trace V3 structural revision and V4 conditional growth without residual inputs.

All experiments use raw, anonymous observations and scalar targets. Compile
V3 rules independently of their training runtime. Check the V4 deployment
against its stateless dependency graph on the exact-rule example.
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from core.self_growing import GrowthConfig, KernelConfig, RuleProgram, SelfGrowingRuntime
from core.self_growing.v4 import UnifiedKernelConfig, UnifiedSelfGrowingAgent

OUT = Path("results/self_interface/revision_trace.json")
NAMES = tuple(f"x{i}" for i in range(10))
SEEDS = (0, 1, 2, 3, 4, 5, 6, 7, 19)
TASKS = ("extend", "conditional", "independent", "unchanged")


def targets(x, kind, seed, pre=False):
    if kind == "conditional":
        return np.where(pre | (x[:, 0] < 0), x[:, 1] ** 2, x[:, 2] ** 2)
    product = x[:, 0] * x[:, 1]
    if pre or kind == "unchanged":
        return product
    if kind == "independent":
        return product + np.random.default_rng(seed + 1000).uniform(-2., 2., len(x))
    return product + x[:, 2]


def measure(pred, y):
    error = np.abs(np.asarray(pred) - y)
    return dict(mae=float(error.mean()), exact=int((error < 1e-10).sum()))


def compile_clean(rt, be):
    tape = RuleProgram.compile(be.expr, lifted_ops=rt.store.op_pool.operators, scale=be.scale, bias=be.bias)
    assert {name for name, _ in tape.inputs} <= set(NAMES)
    assert tape.split == tape.tape.size

    def predict(obs):
        run = tape.run(obs, trace=False)
        assert run.status == "end"
        return run.image.cells[tape.output]
    return predict


def simulate(kind, seed, revise):
    rt = SelfGrowingRuntime(
        NAMES, kernel_config=KernelConfig(max_search_trials=200, min_shadow_trials=4),
        growth_config=GrowthConfig(
            enable_local_revision=revise, enable_conditional_gating=True,
            enable_internal_operands=False, enable_stateful_growth=False,
            enable_memory_study_gate=False, revision_budget=36, top_k_operands=8, history_window=56,
        ),
    )
    train = np.random.default_rng(seed).uniform(-2., 2., (160, 10))
    truth = np.r_[targets(train[:70], kind, seed, pre=True), targets(train[70:], kind, seed)]
    events = []
    old = None
    for i, (obs, y) in enumerate(zip(train, truth, strict=True)):
        rec = rt.predict(obs)
        pre = {eid: [-be.recent_err_ema + .05 * be.mean_shadow_gain, be.recent_err_ema]
               for eid, be in rt.store.active_exprs().items()}
        report = rt.settle(rec, float(y))
        proc = report["processor"]
        if i == 69:
            old = rt.store.bound_exprs.get(rec.chosen_expr_id)
            first_trials = rt.total_search_trials
        if (i in (69, 70, 71, 159) or report["promoted"] or report["demoted"] or
                proc["instruction"] in ("REVISE", "STUDY") or 84 <= i <= 92):
            events.append(dict(
                frame=i, chosen=rec.chosen_source, pred=rec.formal_pred, y=float(y),
                signed=float(y - rec.formal_pred), shadow=dict(rec.shadow_preds),
                score_and_ema_before=pre,
                ema_after={k: v.recent_err_ema for k, v in rt.store.active_exprs().items()},
                promoted=report["promoted"], demoted=report["demoted"], instruction=proc,
            ))
    held_x = np.random.default_rng(seed + 10000).uniform(-2., 2., (256, 10))
    held_y = targets(held_x, kind, seed + 10000)
    hold = [dict(zip(NAMES, row, strict=True)) for row in held_x]
    rules = {}
    for eid, be in rt.store.bound_exprs.items():
        rules[eid] = dict(
            expr=be.format_calibrated(), status=be.status, live=be.live_uses,
            verified=be.shadow_verified, trials=be.shadow_trials,
            frozen=measure(list(map(compile_clean(rt, be), hold)), held_y),
        )
    # Check the current executor against its compiled expression
    # run with entirely fresh images. The ridge fallback is fitted on raw observations.
    active = rt.store.active_exprs()
    if active:
        winner = max(active, key=lambda k: -active[k].recent_err_ema + .05 * active[k].mean_shadow_gain)
        pred = list(map(compile_clean(rt, active[winner]), hold))
        np.testing.assert_allclose(pred, list(map(rt.executor.preview, hold)), atol=1e-12, rtol=0.)
    else:
        winner = "v2_ridge"
        assert rt.kernel._v2_fitted
        pred = list(map(rt.kernel.predict_v2_baseline, held_x))
    assert rt.kernel.fact_clock == 160
    return dict(
        task=kind, seed=seed, revise=revise, old=old.expr_id if old else None,
        rules=rules, final=winner, frozen=measure(pred, held_y),
        total_trials=rt.total_search_trials, post_trials=rt.total_search_trials - first_trials, events=events,
    )


def _branch(x, harder):
    if harder:
        return x[1] if x[0] < 0 else x[1] + x[4] * x[3]
    return x[1] ** 2 if x[0] < 0 else -abs(x[1])


def branch_trial(seed, split, harder=False):
    names = [f"x{i}" for i in range(6)]
    agent = UnifiedSelfGrowingAgent(names, seed=seed, memory_max_slots=0,
                                    kernel_config=UnifiedKernelConfig(enable_residual_split=split))
    test = np.random.default_rng(seed + 1100).uniform(-2, 2, (128, 6))
    target = np.asarray([_branch(x, harder) for x in test])

    def run_node(key, obs):
        node = agent.graph.nodes[key]
        assert not node.stateful
        values = {d: run_node(d, obs) if d in agent.graph.nodes else obs[d] for d in node.deps}
        return agent.graph.evaluate_node_forward(node, values)[0]

    def detached(key):
        return [run_node(key, dict(zip(names, x, strict=True))) for x in test]

    def held():
        frames = [agent.preview(x) for x in test]
        assert all(f.chosen_memory_hits["y"] is None and f.formal_preds["y"] == f.rule_preds["y"]
                   for f in frames)
        return np.asarray([f.formal_preds["y"] for f in frames]), {f.chosen_nodes["y"] for f in frames}

    events, candidates = [], {}
    train = np.random.default_rng(seed + 300).uniform(-2, 2, (214, 6))
    for i, x in enumerate(train):
        frame = agent.predict(x)
        assert frame.chosen_memory_hits["y"] is None and frame.formal_preds["y"] == frame.rule_preds["y"]
        if harder and i >= 64:
            for key in frame.shadow_preds["y"]:
                if key not in candidates:
                    # Independent diagnostic only. This score never goes to settle().
                    node = agent.graph.nodes[key]
                    candidates[key] = dict(rule=node.expr_tree.format(), edit=node.edit_kind,
                                           first=i, held=measure(detached(key), target))
        y = float(x[1] if i < 64 else _branch(x, harder))
        report = agent.settle(frame, y)
        for key in report["rejected"]:
            if key in candidates:
                candidates[key]["rejected"] = i
        if i == 63:
            initial = measure(held()[0], target)
        if i == 64 or report["promoted"] or report["consolidated"]:
            events.append(dict(frame=i, source=frame.chosen_nodes["y"], predicted=frame.formal_preds["y"],
                               actual=y, promoted=report["promoted"], consolidated=report["consolidated"]))
    pred, chosen = held()
    agent.graph.history.clear()
    np.testing.assert_array_equal(pred, held()[0])
    if len(chosen) == 1 and None not in chosen:
        np.testing.assert_allclose(pred, detached(next(iter(chosen))), atol=1e-12, rtol=0)
    rules = {key: node.expr_tree.format() for key, node in agent.graph.active_nodes("y").items()}
    return dict(seed=seed, split=split, harder=harder, initial=initial, frozen=measure(pred, target),
                rules=rules, events=events, candidates=candidates)


def main():
    with ProcessPoolExecutor(max_workers=5) as pool:
        trials = [pool.submit(simulate, task, seed, flag)
                  for task in TASKS for flag in (True, False) for seed in SEEDS]
        branches = [pool.submit(branch_trial, seed, flag) for seed in range(6) for flag in (True, False)]
        branches.append(pool.submit(branch_trial, 3, True, True))
        rows = [future.result() for future in trials]
        v4 = [future.result() for future in branches]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(v3=rows, v4=v4), allow_nan=False, indent=2), encoding="utf8")
    for task in TASKS:
        for flag in (True, False):
            group = [r for r in rows if r["task"] == task and r["revise"] == flag]
            print("v3", task, "revise", flag, "solved", sum(r["frozen"]["exact"] == 256 for r in group),
                  "mae", np.mean([r["frozen"]["mae"] for r in group]),
                  "trials after change", sum(r["post_trials"] for r in group))
    for row in v4:
        print("v4", row["seed"], row["split"], row["harder"], row["frozen"])


if __name__ == "__main__":
    main()
