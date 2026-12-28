"""Continue the exact short R2 streams through multiple full experience windows.

Run with python -m probes.self_growing.v4_long_evolution. No test-time
settlement, checkpoint selection, or change to the learning policy.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import argparse
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from probes.self_growing import v4_residual_convergence as short

ARMS = short._ARMS
MODES = ("base", "full")
MECHANISMS = ("capsules", "capacity_shadow", "long_credit")
UNIT = 560
OUT = short.bench._OUT / "v4_long_evolution"


def _write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf8")
    temp.replace(path)


def _run(seed, arm, mode, snapshot, *, steps, output, reference, enable=()):
    name = f"{seed}_{arm}_{mode}"
    initial = monotonic()
    point = short._point
    partial_rows = {}
    decisions = Counter()
    events = []
    original = short.bench.tasks.UnifiedSelfGrowingAgent.settle
    def track(agent, *args, **kwargs):
        result = original(agent, *args, **kwargs)
        if agent.kernel.ledger.stream == f"r2_mix_{arm}_{seed}":
            decisions.update(result["edits"].values())
            if enable:
                k = agent.kernel
                if (len(agent.graph.active_nodes()) > k.config.max_active_nodes
                        or len(agent.graph.active_nodes("y")) > k.config.max_active_per_port
                        or len(agent.graph.shadow_nodes("y")) + len(agent.graph.memory.shadow_policies("y"))
                        > k.config.max_shadow_per_port):
                    raise RuntimeError("Capacity overflow")
                record = {field: result[field] for field in ("packed", "long_credit_records") if result.get(field)}
                if record:
                    events.append(dict(step=k.step_clock, **record))
        return result
    baseline = json.loads(reference.read_bytes())["runs"][str(seed)][arm][mode] if reference else None
    flags = {**short._MODES[mode], **{"enable_" + key: True for key in enable}}
    with patch.object(short, "_STEPS", steps), patch.dict(short._MODES, {mode: flags}):
        train, test = short._inputs(seed)
        prefix = [short._digest(train[:UNIT]), short._digest(test)]
        if baseline and prefix != baseline["input_sha256"]:
            raise RuntimeError(f"Changed data or holdout in {name}")

        def measure(agent, test, step, rolling, seen):
            row = point(agent, test, step, rolling, seen)
            if baseline and step <= UNIT:
                old = baseline["points"][str(step)]
                if any(row[k] != old[k] for k in ("predictions", "chosen", "errors", "seen", "cost", "rolling_mae")):
                    raise RuntimeError(f"Changed short training prefix at {name} step {step}")
            graph = agent.graph
            row.update(status=Counter(n.status for n in graph.nodes.values()),
                       issued=len(agent.edit_history), history=len(graph.history),
                       ledger=len(agent.kernel.ledger.ordered_refs), decisions=dict(decisions),
                       interval=len(rolling), elapsed=monotonic() - initial,
                       internal=dict(agent.kernel.regulation.counts))
            for nid, values in row["active"].items():
                node = graph.nodes[nid]
                values.update(deps=node.deps, status=node.status, uses=node.live_uses,
                              gain=node.live_gain_sum, royalty=node.royalty_gain, wakes=node.wake_count,
                              losses=len(node.selection_losses), canon=node.canonical_key)
            if agent.kernel.contribution is not None:
                row["contribution"] = agent.kernel.contribution.summary()
                row["resources"] = agent.scheduler.resources.summary()
            if agent.kernel.capacity_review is not None:
                row["capacity"] = agent.kernel.capacity_review.summary()
            if agent.long_credit is not None:
                row["long_credit"] = agent.long_credit.summary()
            partial_rows[step] = row
            if step >= UNIT and step % UNIT == 0:
                _write(output / (name + ".progress.json"), partial_rows)
                print(name, step, round(row["mae"], 3), row["issued"], round(row["elapsed"], 1), flush=True)
            return row

        with patch.object(short, "_point", measure), patch.object(short.bench.tasks.UnifiedSelfGrowingAgent, "settle", track):
            run = short._run(seed, arm, mode, snapshot)
        if run["input_sha256"] != [short._digest(train), short._digest(test)]:
            raise RuntimeError("Unexpected stream")
    run.update(checked_prefix=bool(reference), prefix_sha256=prefix, seed=seed, arm=arm, mode=mode)
    if enable:
        run.update(enabled=enable, interventions=events)
    _write(output / (name + ".json"), run)
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 25), default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(30, 35)))
    parser.add_argument("--blocks", type=int, default=8)
    parser.add_argument("--enable", nargs="+", choices=MECHANISMS, default=[])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--reference", type=Path, default=short.bench._OUT / "v4_residual_final.json")
    args = parser.parse_args()
    if (len(set(args.seeds)) != len(args.seeds) or len(set(args.modes)) != len(args.modes)
            or args.blocks < 2):
        parser.error("Need distinct seeds and at least two blocks")
    if args.enable and args.output.resolve() == OUT.resolve():
        parser.error("Use a separate --output directory for interventions")
    os.environ.update(PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = short.bench.tasks
    snapshot = tasks._core_snapshot(tasks._load_base_core())
    steps = (*short._STEPS, *range(840, UNIT * args.blocks + 1, 280))
    jobs = [(s, a, m) for s in args.seeds for a in ARMS for m in args.modes]
    reference = args.reference if not args.enable and args.reference.is_file() else None
    ref_bytes = reference.read_bytes() if reference else None
    if reference:
        ref = json.loads(ref_bytes)
        if not all(str(s) in ref["runs"] for s in args.seeds):
            reference = None
    spec = dict(steps=steps, seeds=args.seeds, arms=ARMS, modes=args.modes, sources=short._sources(),
                enabled=args.enable,
                core_sha256=hashlib.sha256(snapshot).hexdigest(),
                data_sha256=hashlib.sha256(tasks.MATH_OP_PATH.read_bytes()).hexdigest(),
                probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                reference_sha256=hashlib.sha256(ref_bytes).hexdigest() if reference else None)
    if reference and any(spec[k] != ref[k] for k in ("core_sha256", "data_sha256")):
        raise RuntimeError("Reference corpus or learning core changed")
    _write(args.output / "manifest.json", spec)
    runner = partial(_run, steps=steps, output=args.output, reference=reference, enable=args.enable)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        submitted = [pool.submit(runner, *job, snapshot) for job in jobs]
        for future in as_completed(submitted):
            print("completed", future.result(), flush=True)
    if spec["sources"] != short._sources() or spec["data_sha256"] != hashlib.sha256(tasks.MATH_OP_PATH.read_bytes()).hexdigest():
        raise RuntimeError("Changed sources or data")
    _write(args.output / "completed.json", spec)


if __name__ == "__main__":
    main()
