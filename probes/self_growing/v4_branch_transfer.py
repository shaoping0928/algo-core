"""Pair split recombination with the prior all-on system on three non-R2 tasks.

Run with python -m probes.self_growing.v4_branch_transfer --workers 12.
Use the original task runners, including their frozen evaluation protocols.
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
from statistics import mean
from unittest.mock import patch

from probes.self_growing import v4_foundations_growth as growth
from probes.self_growing import v4_foundations_transfer as transfer


_FLAG = "enable_split_recombination"
_MODES = {name: {**transfer._MODES["all"], _FLAG: enabled}
          for name, enabled in (("control", False), ("recombine", True))}
_METRICS = {"retrieval": "mrr_10", "calibration": "brier", "anonymous": "test_mae"}
_ROOT = transfer.prior.tasks.ROOT


def _sources():
    paths = (Path(__file__).resolve(), Path(growth.__file__).resolve())
    return {**transfer._sources(), **{p.relative_to(_ROOT).as_posix():
            hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}


class _Trace(transfer._Trace):
    """Count only the public editor. An attempt on the ledger need not be registered."""

    def __init__(self, *args):
        super().__init__(*args)
        self.grown = {}
        self.counts = Counter()

    def edit(self, port, **kwargs):
        action, node = super().edit(port, **kwargs)
        if action == "branch" and node is not None:
            detail = self.agent.kernel.ledger.records[node.origin_ref].details
            if detail.get("recombination_selected"):
                self.grown[node.node_id] = node.display()
                self.counts["registered"] += 1
        return action, node

    def _inputs(self, phase, fr, label):
        super()._inputs(phase, fr, label)
        # The inherited prediction hash also fingerprints selected rule IDs.
        self._record(phase + "_output", dict(fr.formal_preds))
        for port, nid in fr.chosen_nodes.items():
            if nid in self.grown and fr.chosen_memory_hits[port] is None:
                self.counts[phase + "_readouts"] += 1

    def settle(self, fr, y):
        result = super().settle(fr, y)
        self.counts["promoted"] += sum(nid in self.grown for nid in result["promoted"])
        if self.n_train == self.train_steps:
            kernel = self.agent.kernel
            self.training["train_cost"] = kernel.total_cost_spent
            for record in kernel.ledger.records.values():
                if record.kind != "branch":
                    continue
                d = record.details
                self.counts["branch_trials"] += d.get("trials", 0)
                self.counts["hinted"] += int("residual_gate" in d)
                self.counts["compared"] += int(bool(d.get("recombination_compared")))
                self.counts["selected"] += int(bool(d.get("recombination_selected")))
                saved, spent = d.get("recombination_saved", 0), d.get("recombination_trials", 0)
                if not 0 <= spent <= saved:
                    raise RuntimeError("Recombination used more than this edit saved")
                self.counts["saved"] += saved
                self.counts["spent"] += spent
                if d.get("recombination_compared"):
                    self.counts.update("side_" + side for side in d["recombination_sides"])
        return result

    def export(self, entry):
        row = super().export(entry)
        row["expressions"] = self.grown
        row["branch"] = dict(self.counts)
        return row


def _anonymous(seed, mode):
    rows = {}
    for swap in (False, True):
        stream = list(growth._stream(seed, swap))
        traces = []

        def make(*args, **kwargs):
            kwargs["kernel_config"] = replace(kwargs["kernel_config"], **_MODES[mode])
            agent = original(*args, **kwargs)
            traces.append(_Trace(agent, "2", "anonymous"))
            return agent

        original = growth.UnifiedSelfGrowingAgent
        with patch.dict(transfer.prior._TRAIN_STEPS, anonymous=growth._TRAIN), \
                patch.object(growth, "UnifiedSelfGrowingAgent", make):
            result = growth._run(stream, seed, True)
        trace, = traces
        if result.pop("train_cost") != trace.training["train_cost"]:
            raise RuntimeError("Preview changed the anonymous training cost")
        trace._record("eval_labels", [y for _, y in stream[growth._TRAIN:]])
        rows["swapped" if swap else "direct"] = trace.export(result)
    return rows


def _run(task, seed, mode, snapshot):
    if task == "anonymous":
        return _anonymous(seed, mode)
    with patch.dict(transfer._MODES, _MODES), patch.object(transfer, "_Trace", _Trace):
        return transfer._run(task, seed, mode, snapshot)


def _summary(task, seeds):
    fields = ["train_inputs", "eval_inputs"]
    if task == "retrieval":
        fields.append("eval_query_labels")
    elif task == "anonymous":
        fields.append("eval_labels")
    pairs = []
    for seed, modes in seeds.items():
        expected = {"direct", "swapped"} if task == "anonymous" else {"cold", "base_core", "base_core_passive"}
        if any(set(rows) != expected for rows in modes.values()):
            raise RuntimeError(f"Missing arm for {task}/{seed}")
        for arm in sorted(expected):
            a, b = (modes[m][arm] for m in _MODES)
            if (any(a[k] != b[k] for k in ("limits", "n_train", "n_eval"))
                    or any(a["trace_sha256"][k] != b["trace_sha256"][k] for k in fields)
                    or any(a["config"][k] != v for k, v in _MODES["control"].items())
                    or b["config"] != {**a["config"], _FLAG: True}):
                raise RuntimeError(f"Unmatched data, configuration or budget for {task}/{seed}/{arm}")
            pairs.append((a, b))
    metrics = [_METRICS[task], "train_cost"]
    if task == "anonymous":
        metrics.append("shifted_mae")
    values = {}
    for k in metrics:
        values[k] = {m: mean(pair[i][k] for pair in pairs) for i, m in enumerate(_MODES)}
        values[k]["delta"] = mean(b[k] - a[k] for a, b in pairs)
    equal = {k: sum(a["trace_sha256"][k] == b["trace_sha256"][k] for a, b in pairs)
             for k in ("train_output", "eval_output", "eval_predictions", "train_edits")}
    counts = {}
    for i, mode in enumerate(_MODES):
        totals = Counter()
        for pair in pairs:
            totals.update(pair[i]["branch"])
        counts[mode] = dict(totals)
    return dict(paired_streams=len(pairs), identical=equal, metrics=values, public_branch=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=12)
    parser.add_argument("--output", type=Path, default=_ROOT / "results/self_growing/v4_branch_transfer.json")
    args = parser.parse_args()
    os.environ.update(PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    tasks = transfer.prior.tasks
    snapshot = tasks._core_snapshot(tasks._load_base_core())
    hashes = _sources()
    runs = {task: {s: {} for s in range(10, 14 if task == "anonymous" else 12)}
            for task in ("calibration", "retrieval", "anonymous")}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(_run, task, seed, mode, snapshot): (task, seed, mode)
                for task in runs for seed in runs[task] for mode in _MODES}
        for job in as_completed(jobs):
            task, seed, mode = jobs[job]
            runs[task][seed][mode] = job.result()
            print(task, seed, mode, flush=True)
    if hashes != _sources():
        raise RuntimeError("Source changed during comparison")
    summary = {task: _summary(task, seeds) for task, seeds in runs.items()}
    report = dict(modes=_MODES, source_sha256=hashes, core_sha256=hashlib.sha256(snapshot).hexdigest(),
                  summary=summary, runs=runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    print(summary)


if __name__ == "__main__":
    main()
