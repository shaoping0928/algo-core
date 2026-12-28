"""Small paired experiment in the transfer of a V4 LearningCore across instances.

Run with python -m probes.self_growing.v4_lineage_transfer --workers 4
For matched interventions add --epochs 16 --enable capsules capacity_shadow long_credit
--reference results/self_growing/v4_lineage_transfer16.json.
Each instance has new columns, coefficients, input draws and an empty local
graph. A third arm masks motifs inherited at that boundary only. Nothing
learned by either control arm can enter the lineage.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np

from core.self_growing.v4 import (
    LearningCore, LiftedMotifBank, SelfPlasticityConfig, UnifiedKernelConfig, UnifiedSelfGrowingAgent,
)


OUT = Path(__file__).resolve().parents[2] / "results/self_growing/v4_lineage_transfer.json"
ARMS = ("reset", "inherited", "no_past_motifs")
MECHANISMS = ("capsules", "capacity_shadow", "long_credit")
TRAIN = 96
TEST = 64


def instance(seed, epoch):
    """Task parameters belong only to the generator, never to the learning API."""
    rng = np.random.default_rng([seed, epoch, 1501])
    x = rng.uniform(-1.3, 1.3, size=(TRAIN + TEST, 6))
    i, j, k = rng.permutation(x.shape[1])[:3]
    a, b = rng.uniform(.8, 1.8, size=2) * rng.choice([-1, 1], size=2)
    u = x[:, i] * x[:, j] if epoch % 2 == 0 else np.abs(x[:, i] - x[:, j])
    y = a * u + b * x[:, k]
    return x, y, dict(cols=[int(i), int(j), int(k)], weights=[float(a), float(b)],
                      family="product" if epoch % 2 == 0 else "distance",
                      inputs=sha256(x.tobytes()).hexdigest(), labels=sha256(y.tobytes()).hexdigest())


def snapshot(core):
    return dict(meta_steps=core.meta.meta_agent.kernel.step_clock,
                strategy_pulls=core.strategy.total_pulls(),
                motifs={k: [m.body.format(), m.status, m.harvest_count, m.uses, m.wins]
                        for k, m in core.motifs.motifs.items()})


def owner(f):
    hit = f.chosen_memory_hits["y"]
    return f.chosen_nodes["y"] if hit is None or hit.payload_kind == "residual" else None


def _activity(agent, mechanisms):
    """Observe real interventions on the local learner, separately from task scores."""
    counts = {}
    if "capsules" in mechanisms or "capacity_shadow" in mechanisms:
        counts["capacity"] = agent.kernel.capacity_review.summary()
    if "long_credit" in mechanisms:
        counts["credit"] = agent.long_credit.summary()
    return counts


def _sources():
    root = Path(__file__).resolve().parents[2]
    paths = [Path(__file__).resolve(), *(root / "core/self_growing/v4").glob("*.py")]
    return {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest() for p in paths}


def train(core, seed, x, y, *, mechanisms=(), learning_curve=False):
    start = snapshot(core)
    old = start["motifs"]
    agent = UnifiedSelfGrowingAgent(
        [f"x{i}" for i in range(x.shape[1])], ("y",), seed=seed, stream=f"lineage_{seed}",
        learning_core=core, enable_self_meta=True,
        plasticity_config=SelfPlasticityConfig(seed=seed),
        kernel_config=UnifiedKernelConfig(**{f"enable_{k}": True for k in mechanisms}),
    )
    if agent.graph.nodes or agent.graph.history or agent.kernel.step_clock:
        raise RuntimeError("Expected fresh local knowledge")
    errors, borrowed, checkpoints = [], {}, {}
    times = {}
    editor = agent.editor
    for step, (obs, actual) in enumerate(zip(x[:TRAIN], y[:TRAIN]), start=1):
        f = agent.predict(obs)
        errors.append(abs(f.formal_preds["y"] - actual))
        if owner(f) in borrowed:
            borrowed[owner(f)]["train_direct"] += 1
        rep = agent.settle(f, float(actual))
        if learning_curve:
            if agent.edit_history:
                times.setdefault("first_edit", step)
            if rep["promoted"]:
                times.setdefault("first_promotion", step)
            if f.chosen_nodes["y"] is not None or f.chosen_memory_hits["y"] is not None:
                times.setdefault("first_use", step)
        for status in ("promoted", "rejected"):
            for nid in rep[status]:
                if nid in borrowed:
                    borrowed[nid].update(result=status, validation=rep["validation_gains"].get(nid))
        # Accept only editor provenance. Structural resemblance alone is not reuse.
        for nid in editor.pending_motifs.keys() | editor.pending_chunk_motifs.keys():
            if nid in borrowed:
                continue
            mids = (editor.pending_motifs.get(nid), *editor.pending_chunk_motifs.get(nid, ()))
            inherited = sorted({m for m in mids if m in old})
            if inherited:
                borrowed[nid] = dict(
                    issued=step, motifs=inherited, expr=agent.graph.nodes[nid].display(),
                    before_rediscovery=any(
                        m in core.motifs.motifs and core.motifs.motifs[m].harvest_count == old[m][2]
                        for m in inherited),
                    result="unsettled", train_direct=0, test_direct=0)
        if step in (32, 64, TRAIN) or (learning_curve and step in (16, 48, 80)):
            state = (agent.kernel.step_clock, agent.kernel.total_cost_spent, snapshot(core),
                     _activity(agent, mechanisms))
            forecasts = [agent.preview(z) for z in x[TRAIN:]]
            if state != (agent.kernel.step_clock, agent.kernel.total_cost_spent, snapshot(core),
                         _activity(agent, mechanisms)):
                raise RuntimeError("Evaluation altered the learner")
            if step == TRAIN:
                for f in forecasts:
                    if owner(f) in borrowed:
                        borrowed[owner(f)]["test_direct"] += 1
            loss = np.abs([f.formal_preds["y"] - z for f, z in zip(forecasts, y[TRAIN:])])
            checkpoints[step] = dict(mae=float(loss.mean()), hits=int((loss <= .1).sum()))
            if learning_curve:
                checkpoints[step].update(online=mean(errors), cost=agent.kernel.total_cost_spent,
                                         borrowed=sum(owner(f) in borrowed for f in forecasts))
    core.tasks_trained += 1
    result = dict(start=start, end=snapshot(core), borrowed=borrowed, checkpoints=checkpoints,
                  final=checkpoints[TRAIN]["mae"], online=mean(errors), cost=agent.kernel.total_cost_spent,
                  transfer_attempts=len(borrowed),
                  verified=sum(r["result"] == "promoted" for r in borrowed.values()),
                  direct=sum(r["test_direct"] for r in borrowed.values()))
    if mechanisms:
        result["activity"] = _activity(agent, mechanisms)
    if learning_curve:
        result["timing"] = times
    return result


def lineage(job, *, mechanisms=(), sources=None):
    seed, epochs = job
    if sources is not None and sources != _sources():
        raise RuntimeError("Source changed while launching paired jobs")
    initial = LearningCore().clone(seed_offset=seed)
    parent = initial
    rows = []
    seen = set()
    for epoch in range(epochs):
        x, y, spec = instance(seed, epoch)
        keys = set(map(tuple, x))
        if len(keys) != TRAIN + TEST or not keys.isdisjoint(seen):
            raise RuntimeError("Inputs repeated across train or evaluation")
        seen |= keys
        row = dict(epoch=epoch + 1, task=spec)
        for arm in ARMS:
            child = (initial if arm == "reset" else parent).clone()
            if arm == "no_past_motifs":
                child.motifs = LiftedMotifBank(max_motifs=parent.motifs.max_motifs)
            row[arm] = train(child, 100 * seed + epoch, x, y, mechanisms=mechanisms)
            if arm == "inherited":
                successor = child
        if epoch == 0 and not row["reset"] == row["inherited"] == row["no_past_motifs"]:
            raise RuntimeError("Unequal initial treatment")
        rows.append(row)
        parent = successor
        print(seed, epoch+1, *(round(row[a]["final"], 4) for a in ARMS),
              row["inherited"]["verified"], row["inherited"]["direct"], flush=True)
    return seed, rows


def summarize(rows):
    d = [r["inherited"]["final"] - r["reset"]["final"] for r in rows]
    return dict(n=len(d), better=sum(v < -1e-9 for v in d), worse=sum(v > 1e-9 for v in d),
                arms={a: dict(
                    **{k: mean(r[a][k] for r in rows) for k in ("final", "online", "cost")},
                    **{f"at{t}": mean(r[a]["checkpoints"][t]["mae"] for r in rows) for t in (32, 64)},
                    **{k: sum(r[a][k] for r in rows) for k in ("transfer_attempts", "verified", "direct")}
                ) for a in ARMS})


def _paired(control, new):
    """Use paired seeds as the independent units. All epochs in a lineage stay together."""
    if (control["train"], control["test"]) != (TRAIN, TEST):
        raise ValueError("Incompatible sample counts")
    base = {str(s): rows for s, rows in control["runs"].items()}
    current = {str(s): rows for s, rows in new["runs"].items()}
    if base.keys() != current.keys():
        raise ValueError("Mismatched seeds")
    seeds = sorted(current)
    rounds = len(current[seeds[0]])
    for seed in seeds:
        if (len(base[seed]) != rounds or len(current[seed]) != rounds or
                any(a["epoch"] != b["epoch"] or a["task"] != b["task"]
                    for a, b in zip(base[seed], current[seed]))):
            raise ValueError(f"Misaligned task or data digest at seed {seed}")
    n = len(seeds)
    ids = (np.indices((n,) * n).reshape(n, -1).T if n <= 4
           else np.random.default_rng(302).integers(n, size=(20000, n)))

    def contrast(arm, start):
        rows = [row[arm]["activity"] for s in seeds for row in current[s][start:]]
        activity = {}
        for name in rows[0]:
            counts = {}
            for row in rows:
                for k, v in row[name].items():
                    if isinstance(v, (float, int)):
                        counts[k] = counts.get(k, 0) + v
            activity[name] = counts
        answer = {"n": len(rows), "activity": activity}

        def values(runs, key):
            def value(data):
                if not key.startswith("at"):
                    return data[key]
                checkpoints = data["checkpoints"]
                t = key[2:]
                return checkpoints[t if t in checkpoints else int(t)]["mae"]
            return np.asarray([[value(row[arm]) for row in runs[s][start:]] for s in seeds])

        for key in ("at32", "at64", "final", "online", "cost"):
            old, updated = values(base, key), values(current, key)
            d = updated - old
            by_seed = d.mean(axis=1)
            answer[key] = dict(old=float(old.mean()), new=float(updated.mean()), delta=float(d.mean()),
                               by_seed=dict(zip(seeds, by_seed.tolist())),
                               better=int((d < -1e-9).sum()), worse=int((d > 1e-9).sum()),
                               ci=np.quantile(by_seed[ids].mean(axis=1), [.025, .975]).tolist())
        return answer

    return {period: {a: contrast(a, start) for a in ARMS}
            for period, start in (("after_first", 1), ("latter_half", rounds//2))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    p.add_argument("--seeds", type=int, nargs="+", default=[81, 82, 83, 84])
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--enable", nargs="+", choices=MECHANISMS, default=[])
    p.add_argument("--reference", type=Path, help="Paired baseline from the same seeds and epochs")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.epochs < 2 or len(set(args.seeds)) != len(args.seeds):
        p.error("Use at least two rounds and unique seeds")
    if args.reference and not args.enable:
        p.error("Paired comparison requires an intervention")
    if args.output is None:
        args.output = (OUT.parent / "v4_evolution_pair" /
                       f"lineage{args.epochs}_{'_'.join(args.enable)}.json" if args.enable else OUT)
    if args.reference and args.output.resolve() == args.reference.resolve():
        p.error("Cannot overwrite paired baseline")
    if args.enable:
        UnifiedKernelConfig(**{f"enable_{k}": True for k in args.enable})
    sources = _sources() if args.enable else None
    reference = args.reference.read_bytes() if args.reference else None
    os.environ.update(PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        runner = partial(lineage, mechanisms=tuple(args.enable), sources=sources)
        runs = dict(pool.map(runner, [(s, args.epochs) for s in args.seeds]))
    summary = dict(after_first=summarize([r for rows in runs.values() for r in rows[1:]]),
                   latter_half=summarize([r for rows in runs.values() for r in rows[args.epochs//2:]]),
                   by_epoch=[summarize([rows[i] for rows in runs.values()]) for i in range(args.epochs)])
    out = dict(summary=summary, runs=runs, train=TRAIN, test=TEST)
    if args.enable:
        out["enabled"] = args.enable
        out["sources"] = sources
    if reference is not None:
        out["reference_sha256"] = sha256(reference).hexdigest()
        out["paired"] = _paired(json.loads(reference), out)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(out, allow_nan=False, indent=2), encoding="utf8")
    print(summary["after_first"], summary["latter_half"])


if __name__ == "__main__":
    main()
