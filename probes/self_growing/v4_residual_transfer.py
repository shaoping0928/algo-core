"""Compare full residual feedback to the archived 20 rule-experience streams.

python -m probes.self_growing.v4_residual_transfer --workers 4
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from probes.self_growing import v4_rule_experience_transfer as prior


_CONFIG = dict(**prior._MODE, enable_path_credit=True, enable_local_evidence=True,
               enable_resource_feedback=True)
_ARCHIVE = prior._OUT / "v4_rule_experience_transfer.json"
_OUTPUT = prior._OUT / "v4_residual_transfer.json"


class _Trace(prior._Trace):
    def _state(self):
        k = self.agent.kernel
        return (k.contribution.summary(), k.contribution.last, k.research.export(),
                self.agent.scheduler.resources.export(), k.graph.experience.counts.copy())

    def settle(self, fr, y):
        report = super().settle(fr, y)
        if self.n_train == self.train_steps:
            self.end_state = self._state()
            self.training.update(contribution=self.agent.kernel.contribution.summary(),
                                 resources=self.agent.scheduler.resources.summary())
        return report

    def export(self, entry):
        row = super().export(entry)
        if self.end_state != self._state():
            raise RuntimeError("Evaluation updated research, contribution or resource evidence")
        return row


def _run(task, seed, snapshot):
    with patch.object(prior, "_Trace", _Trace), patch.object(prior, "_MODE", _CONFIG):
        return prior._run(task, seed, snapshot)


def _check(task, seed, arms, refs):
    fields = ["train_inputs", "eval_inputs"]
    if task != "calibration":
        fields.append("eval_labels" if task == "anonymous" else "eval_query_labels")
    if set(arms) != set(refs):
        raise RuntimeError(f"Unexpected arms at {task}/{seed}")
    for arm, row in arms.items():
        ref = refs[arm]
        if (any(row["config"][k] != v for k, v in _CONFIG.items())
                or any(row[k] != ref[k] for k in ("n_train", "n_eval", "limits"))
                or any(row["trace_sha256"][k] != ref["trace_sha256"][k] for k in fields)):
            raise RuntimeError(f"Unmatched configuration, budget or inputs at {task}/{seed}/{arm}")
        row["base"] = {k: ref[k] for k in ("train_cost", prior.branch._METRICS[task], *prior._EXTRA[task])}
        row["same_output"] = row["trace_sha256"]["eval_output"] == ref["trace_sha256"]["eval_output"]
    return arms


def _summary(task, rows):
    pairs = [r for arms in rows.values() for r in arms.values()]
    metric = prior.branch._METRICS[task]
    fields = [metric, "train_cost", *prior._EXTRA[task]]
    metrics = {}
    for key in fields:
        if not isinstance(pairs[0][key], (int, float)):
            continue
        base, full = (mean(r["base"][key] for r in pairs), mean(r[key] for r in pairs))
        metrics[key] = dict(base=base, full=full, delta=full - base)
    gains = [(r[metric] - r["base"][metric]) * (1 if task == "retrieval" else -1) for r in pairs]
    return dict(n=len(pairs), metrics=metrics, same_output=sum(r["same_output"] for r in pairs),
                better=sum(g > 0 for g in gains), equal=gains.count(0.), worse=sum(g < 0 for g in gains))


def _sources():
    path = Path(__file__).resolve()
    return {**prior._sources(), path.relative_to(prior.branch._ROOT).as_posix():
            hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 17))
    args = parser.parse_args()
    os.environ.update(PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    tasks = prior.branch.transfer.prior.tasks
    snapshot = tasks._core_snapshot(tasks._load_base_core())
    archive = _ARCHIVE.read_bytes()
    ref = json.loads(archive)
    core_hash = hashlib.sha256(snapshot).hexdigest()
    if core_hash != ref["core_sha256"] or prior._MODE != ref["config"]:
        raise RuntimeError("Changed starting core or reference config")
    hashes = _sources()
    runs = {t: dict.fromkeys(seeds) for t, seeds in ref["runs"].items()}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(_run, t, int(s), snapshot): (t, s) for t in runs for s in runs[t]}
        for job in as_completed(jobs):
            t, s = jobs[job]
            runs[t][s] = _check(t, s, job.result(), ref["runs"][t][s])
            print(t, s, "matched", flush=True)
    summary = {t: _summary(t, rows) for t, rows in runs.items()}
    if {t: row["n"] for t, row in summary.items()} != {"anonymous": 8, "retrieval": 6, "calibration": 6}:
        raise RuntimeError("Incomplete transfer evaluation")
    if _sources() != hashes:
        raise RuntimeError("Source changed during transfer evaluation")
    report = dict(config=_CONFIG, source_sha256=hashes, core_sha256=core_hash, reference=_ARCHIVE.name,
                  reference_sha256=hashlib.sha256(archive).hexdigest(), verified_frozen_streams=20,
                  summary=summary, runs=runs)
    _OUTPUT.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    print(summary)


if __name__ == "__main__":
    main()
