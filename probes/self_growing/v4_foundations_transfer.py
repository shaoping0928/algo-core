"""Paired real-task transfer check against retention mode 2, both arms freshly trained."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from probes.self_growing import v4_retention_comparison as prior


_FLAGS = ("enable_fair_review", "enable_paired_readout", "enable_residual_split")
_MODES = {name: dict.fromkeys(_FLAGS, enabled) for name, enabled in
          (("baseline", False), ("all", True))}


def _sources():
    path = Path(__file__).resolve()
    return {**prior._sources(), path.relative_to(prior.tasks.ROOT).as_posix():
            hashlib.sha256(path.read_bytes()).hexdigest()}


class _Trace(prior._Trace):
    def settle(self, fr, y):
        result = super().settle(fr, y)
        if self.n_train == self.train_steps:
            k = self.agent.kernel
            splits = [r for r in k.ledger.records.values() if r.kind == "residual_split"]
            self.training.update(
                config=asdict(k.config),
                fair_review=k.fair_review.summary() if k.fair_review is not None else None,
                paired_readout=k.paired_readout.summary() if k.paired_readout is not None else None,
                residual_split=dict(calls=len(splits), trials=sum(r.details["trials"] for r in splits),
                                    hints=sum("parent" in r.details for r in splits),
                                    selected=sum(r.details["selected"] for r in splits),
                                    cost=sum(r.cost for r in splits)))
        return result


def _run(task, seed, mode, snapshot):
    make = prior.tasks.UnifiedSelfGrowingAgent
    rank = prior.tasks._eval_ranking_metrics
    labels = set()

    def configure(*args, **kwargs):
        kwargs["kernel_config"] = replace(kwargs["kernel_config"], **_MODES[mode])
        return make(*args, **kwargs)

    def score(queries):
        # Retrieval previews omit labels. Check the corresponding query boundaries too.
        grouped = [[int(y) for _, y in query] for query in queries]
        labels.add(hashlib.sha256(json.dumps(grouped).encode()).hexdigest())
        return rank(queries)

    with patch.object(prior.tasks, "UnifiedSelfGrowingAgent", configure), \
            patch.object(prior.tasks, "_eval_ranking_metrics", score), \
            patch.object(prior, "_Trace", _Trace):
        rows = prior._run(task, seed, "2", snapshot)
    if task == "retrieval":
        if len(labels) != 1:
            raise RuntimeError("Unmatched query labels across initializations")
        for row in rows.values():
            row["trace_sha256"]["eval_query_labels"] = next(iter(labels))
    return rows


def _verify(runs):
    n = 0
    for name, seeds in runs.items():
        for seed, modes in seeds.items():
            for arm in ("cold", "base_core", "base_core_passive"):
                a, b = (modes[mode][arm] for mode in _MODES)
                fields = ["train_inputs", "eval_inputs"]
                if name == "retrieval":
                    fields.append("eval_query_labels")
                if (any(a[key] != b[key] for key in ("n_train", "n_eval", "limits"))
                        or any(a["trace_sha256"][key] != b["trace_sha256"][key] for key in fields)
                        or any(a["config"][key] for key in _FLAGS)
                        or b["config"] != {**a["config"], **_MODES["all"]}):
                    raise RuntimeError(f"Unpaired streams at {name}/{seed}/{arm}")
                n += 1
    return n


def _compare(seeds, arm, metric):
    means = {mode: mean(batch[mode][arm][metric] for batch in seeds.values()) for mode in _MODES}
    return {**means, "delta": means["all"] - means["baseline"]}


def main():
    snapshot = prior.tasks._core_snapshot(prior.tasks._load_base_core())
    hashes = _sources()
    seeds = (10, 11)
    runs = {task: {seed: {} for seed in seeds} for task in ("calibration", "retrieval")}
    os.environ.update(PYTHONHASHSEED="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(_run, task, seed, mode, snapshot): (task, seed, mode)
                for task in runs for seed in seeds for mode in _MODES}
        for job in as_completed(jobs):
            task, seed, mode = jobs[job]
            runs[task][seed][mode] = job.result()
            print(task, seed, mode, flush=True)
    verification = dict(paired_streams=_verify(runs), sources_unchanged=hashes == _sources())
    summary = {name: {arm: {field: _compare(batch, arm, field)
                            for field in (prior._TASKS[name][2], "cost")}
                      for arm in batch[seeds[0]]["baseline"]} for name, batch in runs.items()}
    report = dict(seeds=seeds, **prior._COMMON, **prior._MODES["2"], modes=_MODES,
                  source_sha256=hashes, core_sha256=hashlib.sha256(snapshot).hexdigest(),
                  verification=verification, summary=summary, runs=runs)
    path = prior.tasks.ROOT / "results/self_growing/v4_foundations_transfer.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(summary, verification)
    if not verification["sources_unchanged"]:
        raise SystemExit("Sources changed during transfer run. Recheck before drawing conclusions.")


if __name__ == "__main__":
    main()
