"""Replay R2 parent substitutions with a read-only observer on the outer learner.

Run python -m probes.self_growing.v4_readout_diagnosis. By default replay all
streams with formal substitutions and verify the rest against the archive.
Use --all-streams to recompute even those without a changed output.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from math import isclose
import multiprocessing
import os
from pathlib import Path
from statistics import mean, median
from unittest.mock import patch

from core.self_growing.v4.kernel import _lcb_and_winrate
from core.self_growing.v4.paired_readout import PairedReadout
from probes.self_growing import v4_foundations_comparison as prior
from probes.self_growing.v4_split_contests import controls


def _operator(fr):
    # A stratum for diagnosis only. Never supplied back to the learner.
    return next(k for k, v in fr.node_values.items() if k.startswith("op_") and v == 1.)


def _program(kernel, nid, eligible, forecasts):
    nd = kernel.graph.nodes[nid]
    return dict(node=nid, expression=nd.display(), deps=nd.deps, edit=nd.edit_kind,
                created=nd.created_step, status=nd.status, live_uses=nd.live_uses,
                selection_support=len(nd.selection_losses), risk=kernel.selection_risk(nd),
                score=eligible[nid], prediction=forecasts[nid][0], cost=forecasts[nid][1])


def _history(kernel, port, child, parent, row, facts):
    # Recover the exact window of paired forecasts, including the shadow period.
    samples = []
    for fr, y in reversed(facts):
        if parent not in fr.active_preds[port]:
            continue
        active = child in fr.active_preds[port]
        if not active and child not in fr.shadow_preds[port]:
            continue
        a = (fr.active_preds if active else fr.shadow_preds)[port][child]
        b = fr.active_preds[port][parent]
        cost = (fr.active_costs if active else fr.shadow_costs)[port][child] - fr.active_costs[port][parent]
        gain = abs(a - y) - abs(b - y)
        samples.append(dict(step=fr.step, operator=_operator(fr), inputs=[fr.node_values[k] for k in ("a", "b")],
                            active=active, child=a, parent=b,
                            actual=y, gain=gain, utility=gain + kernel.config.cost_weight * cost))
        if len(samples) == len(row.gains):
            break
    samples.reverse()
    if [s["utility"] for s in samples] != row.gains or [
            max(abs(s["child"] - s["parent"]), abs(s["actual"] - s["parent"]))
            for s in samples] != row.spans:
        raise RuntimeError("Cannot match the paired window to past frozen receipts")
    return samples


def _snapshot(readout, kernel, port, eligible, winner, chosen, forecasts, facts):
    # Select has completed, but neither the current target nor its errors exist yet.
    targets = [fr.targets[port] for fr in kernel.graph.history if port in fr.targets]
    bounds = (min(targets), max(targets)) if targets else ()
    path = []
    cur = winner
    while cur != chosen:
        child = kernel.graph.nodes[cur]
        parents = {}
        for pid in child.deps:
            row = readout._pairs.get((cur, pid))
            if pid not in eligible or not row or not row.supported:
                continue
            parent = kernel.graph.nodes[pid]
            if not row.matches(child, parent):
                continue
            a, b = forecasts[cur][0], forecasts[pid][0]
            if abs(a - b) <= max(row.spans):
                if row.blocked:
                    parents[pid] = "paired"
            elif (child.status == "provisional" and parent.status == "consolidated"
                  and len(parent.selection_losses) > len(row.gains)
                  and bounds and bounds[0] <= b <= bounds[1]
                  and all(abs(b - t) < abs(a - t) for t in bounds)):
                parents[pid] = "extrapolation"
        if not parents or len(path) >= len(eligible):
            raise RuntimeError("Unable to explain the observed choice with its direct edges")
        pid = max(parents, key=eligible.get)
        row = readout._pairs[cur, pid]
        samples = _history(kernel, port, cur, pid, row, facts)
        path.append(dict(reason=parents[pid], candidates=parents,
                         child=_program(kernel, cur, eligible, forecasts),
                         parent=_program(kernel, pid, eligible, forecasts),
                         samples=samples, n=len(samples), mean=row.mean, lcb=row.lcb, ucb=2 * row.mean - row.lcb,
                         min_trials=kernel.config.min_shadow_trials, z=kernel.config.lcb_z,
                         max_span=max(row.spans), max_gap=max(abs(s["child"] - s["parent"]) for s in samples),
                         max_needed=max(abs(s["actual"] - s["parent"]) for s in samples)))
        cur = pid
    return dict(port=port, original=winner, chosen=chosen, target_range=bounds, path=path)


def _outcome(event, fr, y):
    port = event["port"]
    a, b = (fr.active_preds[port][event[k]] for k in ("original", "chosen"))
    if fr.formal_preds[port] != b or fr.chosen_nodes[port] != event["chosen"]:
        raise RuntimeError("Rule substitution was not the formal prediction")
    op = _operator(fr)
    lo, hi = event["target_range"]
    event.update(step=fr.step, operator=op, inputs=[fr.node_values[k] for k in ("a", "b")],
                 outside_prior_targets=not lo <= y <= hi,
                 child=a, parent=b, actual=y, gain=abs(a - y) - abs(b - y),
                 reason="+".join(edge["reason"] for edge in event["path"]))
    for edge in event["path"]:
        x, p = edge["child"]["prediction"], edge["parent"]["prediction"]
        same = [s for s in edge["samples"] if s["operator"] == op]
        same_util = [s["utility"] for s in same]
        gap = x - p
        edge.update(signed_gap=gap, novel_gap=abs(gap) > edge["max_gap"],
                    distinct_inputs=len({(s["operator"], *s["inputs"]) for s in edge["samples"]}),
                    same_operator=len(same), same_operator_mean=mean(same_util) if same else None,
                    same_operator_lcb=_lcb_and_winrate(same_util, edge["z"])[1] if len(same) > 1 else None,
                    directional_support=sum((s["child"] - s["parent"]) * gap > 0 for s in edge["samples"]),
                    gain=abs(x - y) - abs(p - y))


def _replay(seed, arm, snapshot):
    select = PairedReadout.select
    pending, facts, events = {}, [], []
    outer = None

    def observe(readout, kernel, port, eligible, winner, forecasts=None):
        chosen = select(readout, kernel, port, eligible, winner, forecasts)
        if kernel is outer and chosen != winner:
            pending[port, winner, chosen] = _snapshot(
                readout, kernel, port, eligible, winner, chosen, forecasts, facts)
        return chosen

    class Trace(prior._Trace):
        def __init__(self, agent):
            nonlocal outer
            super().__init__(agent)
            outer = agent.kernel

        def settle(self, fr, y):
            result = super().settle(fr, y)
            if set(fr.readout_changes) != set(pending):
                raise RuntimeError("Trace and frozen decision disagree")
            for key in fr.readout_changes:
                event = pending.pop(key)
                if fr.chosen_memory_hits[key[0]] is None:
                    _outcome(event, fr, y)
                    events.append(dict(seed=seed, arm=arm, **event))
            facts.append((fr, y))
            return result

        def preview(self, obs):
            fr = super().preview(obs)
            pending.clear()
            return fr

    with controls(formal=False, authority=False), patch.object(PairedReadout, "select", observe), \
            patch.object(prior, "_Trace", Trace):
        row = prior._run(seed, arm, "all", snapshot)
    audit = row["paired_readout"]
    if (len(events) != audit["changes"] or not isclose(sum(e["gain"] for e in events), audit["change_gain"])
            or row["readout_changes"].get("eval_changes")):
        raise RuntimeError("Changed outcome count differs from the training-only audit")
    return row, events


def _summarize(events):
    g = [e["gain"] for e in events]
    return dict(n=len(g), gain=sum(g), wins=sum(x > 0 for x in g), ties=g.count(0),
                losses=sum(x < 0 for x in g), median=median(g) if g else None)


def _group(events, key):
    groups = defaultdict(list)
    for e in events:
        groups[str(key(e))].append(e)
    return {k: _summarize(v) for k, v in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-streams", action="store_true")
    args = parser.parse_args()
    snapshot = prior.tasks._core_snapshot(prior.tasks._load_base_core())
    core_hash = hashlib.sha256(snapshot).hexdigest()
    data_hash = hashlib.sha256(prior.tasks.MATH_OP_PATH.read_bytes()).hexdigest()
    hashes = prior._hashes()
    streams, archives = {}, {}
    for suffix in ("", "_check"):
        path = prior._OUT / ("v4_foundations_comparison" + suffix + ".json")
        raw = path.read_bytes()
        ref = json.loads(raw)
        if (ref["core_sha256"] != core_hash or ref["data_sha256"] != data_hash
                or set(ref["modes"]["all"]) != set(prior._SWITCHES)):
            raise RuntimeError(f"Unmatched settings or data in {path}")
        # A newer implementation can replay the older pair of controls, but
        # must then verify the entire archive, including all zero-change rows.
        if ref["source_sha256"] != hashes:
            args.all_streams = True
        archives[path.name] = hashlib.sha256(raw).hexdigest()
        for seed, arms in ref["runs"].items():
            for arm, modes in arms.items():
                key = int(seed), arm
                if key in streams:
                    raise RuntimeError("Overlapping archives")
                baseline, row = modes["baseline"], modes["all"]
                if (any(row[k] != baseline[k] for k in ("limits", "n_train", "n_eval"))
                        or any(row["trace_sha256"][k] != baseline["trace_sha256"][k]
                               for k in ("train_inputs", "eval_inputs"))
                        or row["readout_changes"].get("eval_changes")
                        or row["paired_readout"]["changes"] != row["readout_changes"].get("train_changes", 0)):
                    raise RuntimeError(f"Inconsistent archive for {key}")
                streams[key] = row
    events = []
    os.environ.update(PYTHONHASHSEED="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(_replay, *key, snapshot): key for key, row in streams.items()
                if args.all_streams or row["paired_readout"]["changes"]}
        for job in as_completed(jobs):
            key = jobs[job]
            actual, records = job.result()
            ref = streams[key]
            mismatches = [k for k, v in json.loads(json.dumps(actual)).items() if ref[k] != v]
            if mismatches:
                raise RuntimeError(f"Replay mismatch {key} {mismatches}")
            events.extend(records)
            print(key, _summarize(records), flush=True)
    if hashes != prior._hashes():
        raise RuntimeError("Sources changed during replay")
    events.sort(key=lambda e: (e["seed"], e["arm"], e["step"]))
    summary = dict(total=_summarize(events), by_reason=_group(events, lambda e: e["reason"]),
                   by_novel_gap=_group(events, lambda e: e["path"][0]["novel_gap"]),
                   by_parent_ucb_negative=_group(events, lambda e: e["path"][0]["ucb"] < 0.),
                   by_prior_operator_lcb=_group(events, lambda e:
                       "positive" if (e["path"][0]["same_operator_lcb"] or 0) > 0 else "other"),
                   by_stream=_group(events, lambda e: f"{e['seed']}/{e['arm']}"))
    report = dict(archives=archives, core_sha256=core_hash, data_sha256=data_hash, source_sha256=hashes,
                  observer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  streams_checked=len(streams), streams_replayed=len(jobs), summary=summary, events=events)
    output = prior._OUT / "v4_readout_diagnosis.json"
    output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    print(summary)


if __name__ == "__main__":
    main()
