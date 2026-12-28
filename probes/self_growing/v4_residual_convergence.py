"""Paired V4 residual trends on the mixed R2 stream.

python -m probes.self_growing.v4_residual_convergence --workers 16
Defaults to full versus the archived 560-step baseline. Include base in
--modes to train the current defaults too, or to use new seeds without the archive.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

import numpy as np

from probes.self_growing import v4_foundations_comparison as bench
from probes.self_growing import v4_rule_experience as experience


_STEPS = (0, 35, 70, 140, 210, 280, 350, 420, 490, 560)
_ARMS = ("cold", "base_core_passive")
_FLAGS = ("enable_path_credit", "enable_local_evidence", "enable_resource_feedback")
_MODES = {name: {flag: j < i for j, flag in enumerate(_FLAGS)}
          for i, name in enumerate(("base", "path", "local", "full"))}
_REFERENCE = bench._OUT / "v4_residual_trend_check.json"


def _inputs(seed):
    with patch.dict(bench.prior._TRAIN_STEPS, mixed=_STEPS[-1]):
        train, test = bench._inputs(seed)
    if (len(train) != _STEPS[-1] or len(test) != 36
            or {tuple(x) for x, _ in train} & {tuple(x) for x, _ in test}):
        raise RuntimeError("Unexpected sample counts or overlapping inputs")
    return train, test


def _digest(rows):
    data = [[x.tolist(), y] for x, y in rows]
    return hashlib.sha256(json.dumps(data, allow_nan=False).encode()).hexdigest()


def _point(agent, test, step, rolling, seen):
    k = agent.kernel
    cost, history = k.total_cost_spent, len(agent.graph.history)
    counts = agent.graph.experience.counts.copy()
    # Each query is independent. Labels enter only the external scoring below.
    frames = [agent.preview(x) for x, _ in test]
    if (k.step_clock != step or cost != k.total_cost_spent or len(agent.graph.history) != history
            or agent.graph.experience.counts != counts):
        raise RuntimeError("Evaluation advanced the training state")
    predictions = [f.formal_preds["y"] for f in frames]
    chosen = [f.chosen_nodes["y"] or "default" for f in frames]
    errors = [abs(pred - y) for pred, (_, y) in zip(predictions, test)]
    active = {}
    for nid, node in agent.graph.active_nodes("y").items():
        losses = [abs(f.active_preds["y"][nid] - y)
                  for f, (_, y) in zip(frames, test) if nid in f.active_preds["y"]]
        active[nid] = dict(expr=node.display(), n=len(losses), mae=mean(losses) if losses else None,
                           risk=k.selection_risk(node), created=node.created_step, stateful=node.stateful)
    return dict(mae=mean(errors), median=median(errors), exact=sum(e <= .1 for e in errors),
                base=mean(abs(f.baseline_preds["y"] - y) for f, (_, y) in zip(frames, test)),
                errors=errors, used=Counter(chosen), active=active, cost=cost, seen=seen,
                rolling_mae=mean(rolling) if rolling else None, chosen=chosen, predictions=predictions)


def _run(seed, arm, mode, snapshot):
    train, test = _inputs(seed)
    tasks = bench.tasks
    core = None if arm == "cold" else tasks.LearningCore.from_dict(json.loads(snapshot)).clone(seed_offset=seed)
    cfg = replace(bench._config("all"), enable_split_recombination=True,
                  enable_rule_experience=True, **_MODES[mode])
    agent = tasks.UnifiedSelfGrowingAgent(
        ["a", "b", "op_0", "op_1", "op_2", "op_3"], ("y",),
        max_history=200, seed=seed, learning_core=core, stream=f"r2_mix_{arm}_{seed}",
        passive_config=tasks.PassiveConfig() if arm == "base_core_passive" else None,
        plasticity_config=tasks.SelfPlasticityConfig(seed=seed), kernel_config=cfg,
        **bench.prior._COMMON, **bench.prior._MODES["2"])
    points = {0: _point(agent, test, 0, (), 0)}
    events, rolling, seen = [], [], set()
    edits, audit = Counter(), Counter()
    for step, (x, y) in enumerate(train, 1):
        frozen = agent.predict(x)
        rolling.append(abs(y - frozen.formal_preds["y"]))
        report = agent.settle(frozen, y)
        if agent.kernel.contribution is not None:
            claims = agent.kernel.contribution.last
            facts = agent.graph.history[-1].rules
            upstream = {fact.run.node for fact in facts if fact.consumers}
            if claims:
                audit["settled"] += 1
                audit["negative"] += int(claims[0].reference_loss < claims[0].loss)
                if abs(sum(r.share for r in claims) - 1.) > 1e-10:
                    raise RuntimeError("Shared credit is not conserved")
            for claim in claims:
                if claim.role == "upstream":
                    audit["upstream"] += 1
                    audit["unreached"] += int(claim.node not in upstream)
            if audit["unreached"]:
                raise RuntimeError("Inactive edge received credit")
        seen.add(tuple(x))
        edits.update(report["edits"].values())
        changes = {name: report[name] for name in ("promoted", "demoted", "woken", "consolidated")
                   if report[name]}
        if changes:
            events.append(dict(t=step, events=changes, gain=report["validation_gains"]))
        if step in _STEPS:
            points[step] = _point(agent, test, step, rolling, len(seen))
            rolling.clear()
    row = dict(points=points, events=events, n_test=len(test), n_train=len(train), edits=edits, audit=audit,
               input_sha256=[_digest(train), _digest(test)])
    for name, owner in (("resources", agent.scheduler), ("contribution", agent.kernel)):
        component = getattr(owner, name, None)
        if component is not None:
            row[name] = component.summary()
    return row


def _paired(deltas, indices):
    # Draw whole seeds together, keeping all starts and checkpoints paired.
    d = np.asarray(deltas, dtype=float)
    boot = d.mean(axis=1)[indices].mean(axis=1)
    return dict(delta=float(d.mean()), ci=np.quantile(boot, [.025, .975]).tolist(),
                better=int((d < 0).sum()), equal=int((d == 0).sum()), worse=int((d > 0).sum()))


def _summary(runs, modes):
    result = {}
    indices = np.random.default_rng(302).integers(len(runs), size=(20000, len(runs)))
    for group in (*_ARMS, "both"):
        arms = _ARMS if group == "both" else (group,)
        stats = result[group] = {}
        for mode in modes:
            rows = [[seed[a][mode]["points"] for a in arms] for seed in runs.values()]
            totals = {}
            for t in _STEPS:
                pts = [p[t] for seed in rows for p in seed]
                totals[t] = {k: mean(p[k] for p in pts) for k in ("mae", "median", "exact", "seen", "base", "cost")}
                totals[t]["exact_rate"] = sum(p["exact"] for p in pts) / sum(len(p["errors"]) for p in pts)
            trends = {f"{i}_to_{j}": _paired([[p[j]["mae"] - p[i]["mae"] for p in seed]
                                              for seed in rows], indices)
                      for i, j in ((70, 280), (280, 560), (70, 560))}
            comparisons = {}
            for ref in modes:
                if modes.index(ref) >= modes.index(mode):
                    continue
                comparisons[ref] = {t: _paired([[s[a][mode]["points"][t]["mae"] - s[a][ref]["points"][t]["mae"]
                                                for a in arms] for s in runs.values()], indices) for t in _STEPS}
            stats[mode] = dict(metrics=totals, trend=trends, mae_minus=comparisons)
    return result


def _sources():
    path = Path(__file__).resolve()
    return {**experience._sources(), path.relative_to(bench.tasks.ROOT).as_posix():
            hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 25), default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(30, 40)))
    parser.add_argument("--modes", choices=_MODES, nargs="+", default=["full"])
    parser.add_argument("--output", type=Path, default=bench._OUT / "v4_residual_convergence.json")
    args = parser.parse_args()
    if any(len(set(v)) != len(v) for v in (args.seeds, args.modes)):
        parser.error("Duplicate seeds or modes")
    if args.output.resolve() == _REFERENCE.resolve():
        parser.error("Cannot overwrite the archived baseline")
    os.environ.update(PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    snapshot = bench.tasks._core_snapshot(bench.tasks._load_base_core())
    core_hash = hashlib.sha256(snapshot).hexdigest()
    data_hash = hashlib.sha256(bench.tasks.MATH_OP_PATH.read_bytes()).hexdigest()
    sources = _sources()
    archive = _REFERENCE.read_bytes() if _REFERENCE.exists() else None
    ref = json.loads(archive) if archive else None
    if ref and (core_hash, data_hash) != (ref["core_sha256"], ref["data_sha256"]):
        raise RuntimeError("Learned core or corpus differs from archive")
    input_source = Path(bench.__file__).resolve().relative_to(bench.tasks.ROOT).as_posix()
    matched = bool(ref and sources[input_source] == ref["source_sha256"][input_source]
                   and all(str(s) in ref["runs"] for s in args.seeds))
    if not matched and "base" not in args.modes:
        parser.error("No matching archive. Include --modes base full")
    modes = (["archived"] if matched else []) + [m for m in _MODES if m in args.modes]
    runs = {s: {a: dict.fromkeys(modes) for a in _ARMS} for s in args.seeds}
    inputs = {s: [_digest(r) for r in _inputs(s)] for s in args.seeds}
    for s in args.seeds:
        for a in _ARMS:
            if matched:
                r = ref["runs"][str(s)][a]
                r["points"] = {int(k): v for k, v in r["points"].items()}
                if (r["n_train"], r["n_test"]) != (_STEPS[-1], 36):
                    raise RuntimeError("Changed baseline sample counts")
                runs[s][a]["archived"] = r
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(_run, s, a, m, snapshot): (s, a, m)
                for s in args.seeds for a in _ARMS for m in args.modes}
        for i, job in enumerate(as_completed(jobs), 1):
            s, a, m = jobs[job]
            row = runs[s][a][m] = job.result()
            if row["input_sha256"] != inputs[s]:
                raise RuntimeError("Input order changed")
            print(f"{i}/{len(jobs)} {s} {a} {m}", *(round(row["points"][t]["mae"], 3)
                                                 for t in (280, 560)), flush=True)
    if sources != _sources() or hashlib.sha256(bench.tasks.MATH_OP_PATH.read_bytes()).hexdigest() != data_hash:
        raise RuntimeError("Source or corpus changed during comparison")
    summary = _summary(runs, modes)
    report = dict(core_sha256=core_hash, data_sha256=data_hash, source_sha256=sources,
                  archive_sha256=hashlib.sha256(archive).hexdigest() if archive else None,
                  archived_rows=len(args.seeds)*len(_ARMS) if matched else 0,
                  trained=args.modes, switches={m: _MODES[m] for m in args.modes},
                  seeds=args.seeds, input_sha256=inputs, summary=summary, runs=runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    for mode, row in summary["both"].items():
        print(mode, row["metrics"][560]["mae"], row["trend"]["280_to_560"],
              row["mae_minus"].get(modes[0], {}).get(560))


if __name__ == "__main__":
    main()
