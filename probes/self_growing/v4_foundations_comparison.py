"""Paired ablation of V4 foundations on the mixed R2 stream only.

Run with python -m probes.self_growing.v4_foundations_comparison --workers 16.
Each job uses the same inputs and the same core snapshot as retention mode 2.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
from statistics import mean, median
import sys

from probes.self_growing import v4_retention_comparison as prior

tasks = prior.tasks
np = tasks.np
_OUT = tasks.ROOT / "results/self_growing"
_ARMS = ("cold", "base_core", "base_core_passive")
_SWITCHES = dict(fair="enable_fair_review", split="enable_residual_split",
                 readout="enable_paired_readout")
_MODES = {"baseline": (), **{k: (k,) for k in _SWITCHES}, "all": tuple(_SWITCHES)}


def _inputs(seed):
    """Mirror run_r2_math_op_induction, skipping its independent single-op learners."""
    groups = defaultdict(list)
    with tasks.MATH_OP_PATH.open(encoding="utf8") as f:
        for line in f:
            record = json.loads(line)
            match = re.search(r"expression:\s*(.+)$", record["messages"][0]["content"])
            pair = match and re.fullmatch(r"(\d+)\s*([@&^$])\s*(\d+)", match[1].strip())
            if pair:
                groups[pair[2]].append((float(pair[1]), float(pair[3]), float(record["response"])))
    train, test = [], []
    for j, (op, pairs) in enumerate(sorted(groups.items())):
        order = np.random.default_rng(100 + ord(op)).permutation(len(pairs))
        cut = max(16, int(.70 * len(pairs)))
        seen = set()
        for i, idx in enumerate(order):
            a, b, y = pairs[idx]
            if i >= cut and (a, b) in seen:
                continue
            seen.add((a, b))
            row = np.asarray([a, b, *(int(j == k) for k in range(4))], dtype=np.float64)
            (train if i < cut else test).append((row, y))
    rng = np.random.default_rng(900 + seed)
    return [train[int(rng.integers(len(train)))] for _ in range(prior._TRAIN_STEPS["mixed"])], test


def _config(mode):
    return tasks.UnifiedKernelConfig(**{v: k in _MODES[mode] for k, v in _SWITCHES.items()})


class _Trace(prior._Trace):
    """Keep verified hints separate from the actual conditions in emitted programs."""

    def __init__(self, agent):
        super().__init__(agent, "2", "mixed")
        self.matched = set()
        self.corrections = set()

    def edit(self, port, **kwargs):
        action, proposal = super().edit(port, **kwargs)
        if action == "branch" and proposal is not None:
            details = self.agent.kernel.ledger.records[proposal.origin_ref].details
            tree = proposal.expr_tree
            if "residual_gate" in details and tree is not None and tree.value == "select":
                cond = tree.args[0]
                if (cond.value == "lt" and cond.args[0].value == details["residual_gate"]
                        and abs(cond.args[1].value - details["residual_threshold"]) < 1e-5):
                    self.matched.add(proposal.node_id)
            if details.get("residual_selected"):
                self.corrections.add(proposal.node_id)
        return action, proposal


def _run(seed, arm, mode, snapshot):
    train, test = _inputs(seed)
    core = None if arm == "cold" else tasks.LearningCore.from_dict(json.loads(snapshot)).clone(seed_offset=seed)
    agent = tasks.UnifiedSelfGrowingAgent(
        ["a", "b", "op_0", "op_1", "op_2", "op_3"], ("y",),
        max_history=200, seed=seed, learning_core=core, stream=f"r2_mix_{arm}_{seed}",
        passive_config=tasks.PassiveConfig() if arm == "base_core_passive" else None,
        plasticity_config=tasks.SelfPlasticityConfig(seed=seed), kernel_config=_config(mode),
        **prior._COMMON, **prior._MODES["2"])
    trace = _Trace(agent)
    readout_changes, actions = Counter(), Counter()
    trained_with_correction = 0
    for x, y in train:
        fr = agent.predict(x)
        if fr.chosen_memory_hits["y"] is None and fr.chosen_nodes["y"] in trace.corrections:
            trained_with_correction += 1
        _track_readout(readout_changes, "train", fr, y)
        event = agent.settle(fr, y)
        actions.update(event["edits"].values())
    fair = getattr(agent.kernel, "fair_review", None)
    readout = getattr(agent.kernel, "paired_readout", None)
    if ((fair is not None) != ("fair" in _MODES[mode])
            or (readout is not None) != ("readout" in _MODES[mode])):
        raise RuntimeError("Requested review or readout control not attached")
    fair_stats = fair.summary() if fair is not None else None
    readout_stats = readout.summary() if readout is not None else None
    split_stats = _split_stats(agent.kernel, trace.matched, trace.corrections)
    split_stats["residual_train_chosen"] = trained_with_correction
    split_stats["residual_eval_chosen"] = 0
    errors, selected = [], Counter()
    for x, y in test:
        fr = agent.preview(x)
        if fr.chosen_memory_hits["y"] is None and fr.chosen_nodes["y"] in trace.corrections:
            split_stats["residual_eval_chosen"] += 1
        _track_readout(readout_changes, "eval", fr, y)
        errors.append(abs(fr.formal_preds["y"] - y))
        selected[fr.chosen_nodes["y"] or "baseline"] += 1
    return trace.export(dict(
        test_mae=round(mean(errors), 4), exact_rate=round(mean(e <= .1 for e in errors), 4),
        cost=round(agent.kernel.total_cost_spent, 3), cost_full=agent.kernel.total_cost_spent,
        mae_full=mean(errors), exact_full=mean(e <= .1 for e in errors),
        max_error=max(errors), median_error=median(errors),
        fair_review=fair_stats, paired_readout=readout_stats, residual_split=split_stats,
        readout_changes=dict(readout_changes), actions=dict(actions), selected=dict(selected)))


def _references():
    refs = {}
    for stem in ("v4_retention_comparison", "v4_retention_mixed_extra"):
        path = _OUT / (stem + ".json")
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf8"))
            for seed, modes in data["runs"]["mixed"].items():
                refs[int(seed)] = modes["2"]
    return refs


def _split_stats(kernel, matched, corrections):
    ledger = kernel.ledger
    counts = Counter(residual_selected=0, residual_issued=0, residual_promoted=0)
    issued = set()
    examples = []
    for ref in ledger.ordered_refs:
        item = ledger.records[ref]
        if item.kind == "residual_split":
            counts["screened"] += 1
            counts["trials"] += item.details.get("trials", 0)
            counts["cost"] += item.cost
            counts["verified"] += int("gate" in item.details)
            if "gate" in item.details and item.details.get("selected"):
                counts["selected"] += 1
                if len(examples) < 3:
                    examples.append(dict(clock=ref.fact.index, **item.details))
        # A fitted winner may fail holdout and never be issued. A coincident
        # gate match does not mean that the actual residual correction won.
        if item.kind == "branch" and "residual_gate" in item.details:
            counts["residual_compared"] += 1
            counts["residual_selected"] += int(item.details.get("residual_selected", False))
        if item.kind == "propose_branch" and "residual_gate" in item.details:
            counts["issued"] += 1
            counts["residual_issued"] += int(item.details.get("residual_selected", False))
            issued.add(item.target)
        if item.kind == "promote" and item.target in issued:
            counts["promoted"] += 1
            counts["matched_promoted"] += int(item.target in matched)
            counts["residual_promoted"] += int(item.target in corrections)
    counts["matched"] = len(matched)
    counts["residual_registered"] = len(corrections)
    return dict(counts, examples=examples)


def _track_readout(stats, phase, fr, y):
    """A memory override can hide the effect of a changed rule readout."""
    for port, old, new in fr.readout_changes:
        if fr.chosen_memory_hits[port] is None:
            active = fr.active_preds[port]
            stats[phase + "_changes"] += 1
            stats[phase + "_gain"] += abs(active[old] - y) - abs(active[new] - y)


def _summary(rows):
    counts = {}
    for name in ("fair_review", "paired_readout", "readout_changes", "residual_split", "retention"):
        counter = Counter()
        for row in rows:
            counter.update({key: val for key, val in (row[name] or {}).items() if type(val) in (int, float)})
        counts[name] = dict(counter)
    delta = [r["delta_mae"] for r in rows if "delta_mae" in r]
    paired = (dict(paired=len(delta), mean_delta=mean(delta), median_delta=median(delta),
                   better=sum(x < 0 for x in delta), worse=sum(x > 0 for x in delta),
                   ties=sum(x == 0 for x in delta)) if delta else {})
    return dict(streams=len(rows), test_mae=mean(r["mae_full"] for r in rows),
                exact_rate=mean(r["exact_full"] for r in rows), cost=mean(r["cost_full"] for r in rows),
                **paired, counts=counts)


def _verify(runs, refs):
    matched = 0
    differences = []
    for seed, configs in runs.items():
        for arm, rows in configs.items():
            archived = refs.get(seed, {}).get(arm)
            base = rows.get("baseline")
            if archived and base:
                fields = [k for k in ("limits", "n_train", "n_eval", "trace_sha256", "test_mae", "cost", "exact_rate")
                          if archived[k] != base[k]]
                if fields:
                    differences.append(dict(seed=seed, arm=arm, fields=fields))
                else:
                    matched += 1
            first = base or archived or next(iter(rows.values()))
            for mode, row in rows.items():
                if (any(row[k] != first[k] for k in ("limits", "n_train", "n_eval"))
                        or any(row["trace_sha256"][k] != first["trace_sha256"][k]
                               for k in ("train_inputs", "eval_inputs"))):
                    raise RuntimeError(f"Unpaired inputs or budget in {seed}/{arm}/{mode}")
                if base:
                    row["delta_mae"] = row["mae_full"] - base["mae_full"]
                elif archived:
                    # Older runs retained only the rounded MAE.
                    row["delta_mae"] = row["test_mae"] - first["test_mae"]
    return dict(baseline_matched=matched, baseline_differences=differences)


def _hashes():
    path = Path(__file__).resolve()
    return {**prior._sources(), path.relative_to(tasks.ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()}


def _study_run(seed, arm, mode, snapshot, historical_readout):
    if not historical_readout:
        return _run(seed, arm, mode, snapshot)
    # Regenerate the section 8 reference even in a checkout without results/.
    from unittest.mock import patch
    from core.self_growing.v4.paired_readout import _Pair
    with patch.object(_Pair, "favors_child", False):
        return _run(seed, arm, mode, snapshot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10, 16)))
    parser.add_argument("--arms", nargs="+", choices=_ARMS, default=list(_ARMS))
    parser.add_argument("--modes", nargs="+", choices=_MODES, default=list(_MODES))
    parser.add_argument("--workers", type=int, default=16, choices=range(1, 17))
    parser.add_argument("--require-historical-match", action="store_true",
                        help="Fail if a known baseline differs from its archived retention run.")
    parser.add_argument("--historical-readout", action="store_true",
                        help="Use the pre-section-9 extrapolation veto for reference runs.")
    parser.add_argument("--output", type=Path, default=_OUT / "v4_foundations_comparison.json")
    args = parser.parse_args()
    if any(len(set(v)) != len(v) for v in (args.seeds, args.arms, args.modes)):
        parser.error("Specify distinct seeds, arms and modes.")
    os.environ["PYTHONHASHSEED"] = "0"
    snapshot = tasks._core_snapshot(tasks._load_base_core())
    hashes = _hashes()
    refs = _references()
    runs = {seed: {arm: {} for arm in args.arms} for seed in args.seeds}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(_study_run, seed, arm, mode, snapshot, args.historical_readout): (seed, arm, mode)
                for seed in reversed(args.seeds) for arm in args.arms for mode in args.modes}
        for job in as_completed(jobs):
            seed, arm, mode = jobs[job]
            row = runs[seed][arm][mode] = job.result()
            print(seed, arm, mode, row["test_mae"], flush=True)
    if hashes != _hashes():
        raise RuntimeError("Source changed during the comparison. Rerun from one revision.")
    verification = _verify(runs, refs)
    summary = {mode: {name: _summary([rows[mode] for sets in runs.values() for arm, rows in sets.items()
                                      if name == "overall" or arm == name])
                      for name in ("overall", *args.arms)} for mode in args.modes}
    report = dict(seeds=args.seeds, arms=args.arms, modes={m: _MODES[m] for m in args.modes},
                  **prior._COMMON, **prior._MODES["2"], source_sha256=hashes,
                  core_sha256=hashlib.sha256(snapshot).hexdigest(),
                  data_sha256=hashlib.sha256(tasks.MATH_OP_PATH.read_bytes()).hexdigest(),
                  historical_readout=args.historical_readout, runs=runs, summary=summary, verification=verification)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    for mode, values in summary.items():
        print(mode, {k: v for k, v in values["overall"].items() if k != "counts"})
    print(verification)
    if verification["baseline_differences"]:
        message = "Archived baseline changed. Inspect verification.baseline_differences in the report."
        if args.require_historical_match:
            raise SystemExit(message)
        print("Warning:", message, file=sys.stderr)


if __name__ == "__main__":
    main()
