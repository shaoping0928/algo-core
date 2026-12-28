"""Replay 20 archived non-R2 recombination streams with rule experience enabled.

python -m probes.self_growing.v4_rule_experience_transfer --workers 12
The original task runners control training and holdout access. This probe adds
no labels or policy interventions, including during calibration's advance().
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from unittest.mock import patch

from probes.self_growing import v4_branch_transfer as branch


_OUT = branch._ROOT / "results/self_growing"
_MODE = {**branch._MODES["recombine"], "enable_rule_experience": True}
_CHECKS = ("trace_sha256", "train_cost", "limits", "n_train", "n_eval", "branch", "expressions")
_EXTRA = {"retrieval": ("cost", "hit_1", "recall_1", "ndcg_5", "auroc", "constant_query_frac"),
          "calibration": ("cost", "eval_cost", "ece_10", "auroc", "cal_acc", "rule_only_brier"),
          "anonymous": ("initial_mae", "shifted_mae", "test_calls", "test_readout_changes")}


class _Trace(branch._Trace):
    """Count only the public graph's real training facts and actual edit attempts."""

    def __init__(self, *args):
        super().__init__(*args)
        self.roles = Counter()
        self.paths = Counter()
        self.edits = Counter()

    def settle(self, fr, y):
        result = super().settle(fr, y)
        frame = self.agent.graph.history[-1]
        if frame.step != fr.step or tuple(f.run for f in frame.rules) != fr.rule_runs:
            raise RuntimeError("Training history differs from the frozen single-port forecasts")
        self.edits.update(result["edits"].values())
        for fact in frame.rules:
            self.roles[fact.role] += 1
            path = fact.run.path
            if path is None:
                self.paths["unknown"] += 1
            elif path:
                self.paths["left" if path[0] == 0 else "right"] += 1
                if len(path) > 1:
                    self.paths["nested"] += 1
            else:
                self.paths["straight"] += 1
        if self.n_train == self.train_steps:
            research = self.agent.kernel.research.summary()
            if research["forecast"]["overall"]["n"] != research["observed"] + research["empty"]:
                raise RuntimeError("Research forecasts and settled outcomes differ")
            self.training.update(research=research, roles=dict(self.roles),
                                 paths=dict(self.paths), edits=dict(self.edits))
        return result

    def export(self, entry):
        row = super().export(entry)
        if row["research"] != self.agent.kernel.research.summary():
            raise RuntimeError("Held-out evaluation changed research evidence")
        return row


def _run(task, seed, snapshot):
    with patch.dict(branch._MODES, recombine=_MODE), patch.object(branch, "_Trace", _Trace):
        return branch._run(task, seed, "recombine", snapshot)


def _verify(task, seed, rows, refs):
    if set(rows) != set(refs):
        raise RuntimeError(f"Unexpected arms for {task}/{seed}")
    checked = (*_CHECKS, branch._METRICS[task], *_EXTRA[task])
    result = {}
    for arm, row in rows.items():
        ref = refs[arm]
        changed = [k for k in checked if row[k] != ref[k]]
        # JSON round-trip converts the config's tuple fields to archived lists.
        if json.loads(json.dumps(row["config"])) != {**ref["config"], "enable_rule_experience": True}:
            changed.append("config")
        if changed:
            raise RuntimeError(f"Archived replay mismatch at {task}/{seed}/{arm}: {changed}")
        result[arm] = {k: row[k] for k in (*checked, "research", "roles", "paths", "edits")}
    return result


def _sources():
    here = Path(__file__).resolve()
    return {**branch._sources(), here.relative_to(branch._ROOT).as_posix():
            hashlib.sha256(here.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=12)
    parser.add_argument("--output", type=Path, default=_OUT / "v4_rule_experience_transfer.json")
    args = parser.parse_args()
    source = _OUT / "v4_branch_transfer.json"
    if args.output.resolve() == source.resolve():
        parser.error("Cannot overwrite the reference")
    os.environ.update(PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    archive = source.read_bytes()
    prior = json.loads(archive)
    tasks = branch.transfer.prior.tasks
    snapshot = tasks._core_snapshot(tasks._load_base_core())
    core_hash = hashlib.sha256(snapshot).hexdigest()
    if prior["core_sha256"] != core_hash or prior["modes"]["recombine"] != branch._MODES["recombine"]:
        raise RuntimeError("Changed reference configuration or learned core")
    hashes = _sources()
    runs = {task: {s: None for s in range(10, 14 if task == "anonymous" else 12)}
            for task in ("calibration", "retrieval", "anonymous")}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(_run, task, seed, snapshot): (task, seed) for task in runs for seed in runs[task]}
        for job in as_completed(jobs):
            task, seed = jobs[job]
            refs = prior["runs"][task][str(seed)]["recombine"]
            runs[task][seed] = _verify(task, seed, job.result(), refs)
            print(task, seed, len(refs), "streams matched", flush=True)
    if hashes != _sources():
        raise RuntimeError("Source changed during replay")
    matched = {task: sum(map(len, rows.values())) for task, rows in runs.items()}
    if matched != {"calibration": 6, "retrieval": 6, "anonymous": 8}:
        raise RuntimeError(f"Incomplete comparison: {matched}")
    verified = dict(matched=sum(matched.values()), by_task=matched, fields=_CHECKS,
                    metrics=branch._METRICS, extra_fields=_EXTRA, reference=source.name, mode="recombine",
                    reference_sha256=hashlib.sha256(archive).hexdigest())
    report = dict(config=_MODE, core_sha256=core_hash, source_sha256=hashes, verification=verified, runs=runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    print(verified)


if __name__ == "__main__":
    main()
