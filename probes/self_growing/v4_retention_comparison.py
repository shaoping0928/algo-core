"""R1/R2/R3 ablation with paired research always on and identical trial limits.

Run via python -m probes.self_growing.v4_retention_comparison. Mode 0 keeps
paired research alone, 1 reviews candidates, 2 also records origin credit.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from probes.self_growing import v4_real_tasks_validation as tasks
from probes.self_growing.v4_study_comparison import _TASKS, _hashes


_MODES = {
    "0": dict(enable_candidate_review=False, enable_origin_credit=False),
    "1": dict(enable_candidate_review=True, enable_origin_credit=False),
    "2": dict(enable_candidate_review=True, enable_origin_credit=True),
}
_COMMON = dict(enable_self_meta=True, enable_regulation=True, enable_paired_study=True)
_TRAIN_STEPS = {"retrieval": 360, "mixed": 280, "calibration": 480}


def _sources():
    here = Path(__file__).resolve()
    return {**_hashes(), here.relative_to(tasks.ROOT).as_posix(): hashlib.sha256(here.read_bytes()).hexdigest()}


class _Trace:
    """Hash ordered, unrounded observations without writing a per-step log."""

    def __init__(self, agent, mode, task):
        self.agent = agent
        self.train_steps = _TRAIN_STEPS[task]
        self.study = agent.kernel.regulation.study
        self.credit = agent.kernel.origin_credit
        if (self.study.retention is not None) != _MODES[mode]["enable_candidate_review"]:
            raise RuntimeError("Wrong candidate-review mode")
        if (self.credit is not None) != _MODES[mode]["enable_origin_credit"]:
            raise RuntimeError("Wrong origin-credit mode")
        self.limits = dict(trial_budget=agent.activity.config.trial_budget,
                           max_shadow_per_port=agent.kernel.config.max_shadow_per_port,
                           min_shadow_trials=agent.kernel.config.min_shadow_trials)
        self.digests = {}
        self.n_train = self.n_eval = 0
        self.training = None
        self._edit = agent.editor.maybe_edit_port
        self._settle, self._preview, self._advance = agent.settle, agent.preview, agent.advance
        agent.editor.maybe_edit_port = self.edit
        agent.settle, agent.preview, agent.advance = self.settle, self.preview, self.advance

    def _record(self, key, *values):
        if key not in self.digests:
            self.digests[key] = hashlib.sha256()
        data = json.dumps(values, sort_keys=True, allow_nan=False, separators=(",", ":"))
        self.digests[key].update((data + "\n").encode())

    def _inputs(self, phase, fr, label):
        self._record(phase + "_inputs", fr.step,
                     [fr.node_values[k] for k in self.agent.graph.input_names], label)
        self._record(phase + "_predictions", fr.step, dict(fr.formal_preds), dict(fr.rule_preds),
                     dict(fr.chosen_nodes), {k: (v.policy_id, v.case_id) if v else None
                                             for k, v in fr.chosen_memory_hits.items()})

    def edit(self, port, **kwargs):
        action, proposal = self._edit(port, **kwargs)
        payload = None
        if proposal is not None:
            if hasattr(proposal, "program"):
                payload = (proposal.node_id, proposal.canonical_key, repr(proposal.program),
                           repr(proposal.image), proposal.deps, proposal.scale, proposal.bias)
            else:
                payload = (proposal.policy_id, proposal.canonical_key, proposal.key_names,
                           proposal.key_scale.tolist(), proposal.gate_threshold, proposal.match_radius)
        self._record("train_edits", self.n_train, port, action, payload)
        return action, proposal

    def settle(self, fr, y):
        if self.training is not None:
            raise RuntimeError("Training after evaluation is not part of the paired protocol")
        self._inputs("train", fr, float(y))
        result = self._settle(fr, y)
        self._record("train_edits", fr.step, result["edits"], result["edit_outcome_records"],
                     result["promoted"], result["consolidated"], result["woken"],
                     result["rejected"], result["demoted"])
        self._record("train_cost", fr.step, fr.eval_cost_spent, result["eval_cost"],
                     self.agent.kernel.total_cost_spent)
        self._record("train_results", fr.step, result["formal_errs"], result["residuals"],
                     result["validation_gains"])
        self.n_train += 1
        # Snapshot before even the first held-out forecast can charge a cost.
        if self.n_train == self.train_steps:
            retention = self.study.retention
            study = self.study.summary()
            study.pop("retention", None)  # Report once, alongside origin credit.
            self.training = deepcopy(dict(
                study=study,
                retention=retention.summary() if retention is not None else None,
                origin_credit=self.credit.summary() if self.credit is not None else None,
            ))
        return result

    def _eval(self, fr, y=None):
        # R1/R2 use read-only previews. R3 advances temporary state without fitting.
        if self.training is None:
            raise RuntimeError("Unexpected training length before evaluation")
        self._inputs("eval", fr, y)
        self.n_eval += 1

    def preview(self, obs):
        fr = self._preview(obs)
        self._eval(fr)
        self._record("eval_cost", fr.eval_cost_spent)
        return fr

    def advance(self, fr, y):
        self._eval(fr, float(y))
        result = self._advance(fr, y)
        self._record("eval_cost", result["eval_cost"], result["total_cost"])
        return result

    def export(self, entry):
        if not self.n_train or not self.n_eval:
            raise RuntimeError("Expected both training and evaluation events")
        metrics = {k: v for k, v in entry.items() if k not in ("rules", "chosen", "memory_hits")}
        return dict(**metrics, **self.training, n_train=self.n_train, n_eval=self.n_eval,
                    limits=self.limits, trace_sha256={k: h.hexdigest() for k, h in self.digests.items()})


def _run(name, seed, mode, snapshot):
    run, prefix, _ = _TASKS[name]
    make = tasks.UnifiedSelfGrowingAgent
    traces = {}

    def capture(*args, **kwargs):
        if kwargs.get("enable_self_meta") is not True or kwargs.get("enable_regulation") is not True:
            raise RuntimeError("All arms require self-meta and regulation")
        agent = make(*args, **kwargs, enable_paired_study=True, **_MODES[mode])
        stream = kwargs["stream"]
        if stream.startswith(prefix + "_"):
            traces[stream] = _Trace(agent, mode, name)
        return agent

    core = tasks.LearningCore.from_dict(json.loads(snapshot))
    with patch.object(tasks, "UnifiedSelfGrowingAgent", capture):
        result = run(core, seeds=(seed,), enable_regulation=True)
    if name == "mixed":
        result = result["mixed_4op"]
    return {arm: traces[f"{prefix}_{arm}_{seed}"].export(entry)
            for arm, (entry,) in result["per_seed"].items()}


def _check(runs):
    failures = {}
    n = 0
    for name, seeds in runs.items():
        for seed, modes in seeds.items():
            for arm, first in modes["0"].items():
                n += 1
                label = f"{name}/{seed}/{arm}"
                for mode in ("1", "2"):
                    row = modes[mode][arm]
                    if (any(first[k] != row[k] for k in ("limits", "n_train", "n_eval"))
                            or any(first["trace_sha256"][k] != row["trace_sha256"][k]
                                   for k in ("train_inputs", "eval_inputs"))):
                        raise RuntimeError(f"Unpaired limits or inputs on {label}, mode {mode}")
                a, b = modes["1"][arm], modes["2"][arm]
                diffs = [k for k, v in a["trace_sha256"].items() if b["trace_sha256"][k] != v]
                diffs += [k for k in a if k not in ("origin_credit", "trace_sha256") and a[k] != b[k]]
                if diffs:
                    failures[label] = diffs
    return dict(paired_streams=n, origin_unchanged=n - len(failures), differences=failures)


def _compare(seeds, arm, field):
    rows = {m: [r[m][arm][field] for r in seeds.values()] for m in _MODES}
    return {**{m: mean(values) for m, values in rows.items()},
            "1_minus_0": mean(b - a for a, b in zip(rows["0"], rows["1"])),
            "2_minus_1": mean(b - a for a, b in zip(rows["1"], rows["2"]))}


def _totals(seeds, mode):
    # Sum only within a task. Numeric gains use the task's own loss units.
    result = dict(cost=0., streams=0, retention=Counter(), origin_credit=Counter())
    for modes in seeds.values():
        for row in modes[mode].values():
            result["cost"] += row["cost"]
            result["streams"] += 1
            for field in ("retention", "origin_credit"):
                result[field].update({k: v for k, v in (row[field] or {}).items()
                                      if isinstance(v, (int, float))})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seeds", nargs="+", type=int, default=[10, 11])
    parser.add_argument("--tasks", nargs="+", choices=_TASKS, default=list(_TASKS))
    parser.add_argument("--output", type=Path,
                        default=tasks.ROOT / "results/self_growing/v4_retention_comparison.json")
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.seeds)) != len(args.seeds) or len(set(args.tasks)) != len(args.tasks):
        parser.error("Use at least one worker and distinct seeds and tasks")
    snapshot = tasks._core_snapshot(tasks._load_base_core())
    hashes = _sources()
    runs = {name: {seed: {} for seed in args.seeds} for name in args.tasks}
    os.environ["PYTHONHASHSEED"] = "0"
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        # Start the longest (5,000-step calibration) jobs first.
        jobs = {pool.submit(_run, name, seed, mode, snapshot): (name, seed, mode)
                for name in sorted(runs, key=_TRAIN_STEPS.get, reverse=True)
                for seed in args.seeds for mode in _MODES}
        for job in as_completed(jobs):
            name, seed, mode = jobs[job]
            runs[name][seed][mode] = job.result()
            print(name, seed, mode, flush=True)
    if hashes != _sources():
        raise RuntimeError("Source changed during comparison. Rerun with a fixed revision.")
    verification = _check(runs)
    summary = {
        name: {
            arm: {field: _compare(seeds, arm, field) for field in (_TASKS[name][2], "cost")}
            for arm in next(iter(seeds.values()))["0"]
        } for name, seeds in runs.items()
    }
    totals = {name: {m: _totals(seeds, m) for m in _MODES} for name, seeds in runs.items()}
    report = dict(seeds=args.seeds, **_COMMON, modes=_MODES, source_sha256=hashes,
                  core_sha256=hashlib.sha256(snapshot).hexdigest(), runs=runs, summary=summary,
                  verification=verification, totals=totals)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(summary)
    print(verification)
    if verification["differences"]:
        raise SystemExit("Origin credit changed an observed trajectory. See verification in the report.")


if __name__ == "__main__":
    main()
