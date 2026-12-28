"""Cost sensitivity on streams with a changed MAE in v4_branch_comparison.

Only a post-hoc diagnosis. Replay the identical training inputs and allow
choices to evolve. Vary whether recombined leaves may compete, and whether
the trial savings affect the price seen by the agent, including private forks.
No changes to the optimizer, observed labels, evaluation or live configuration.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from unittest.mock import patch

from core.self_growing.v4 import edits
from probes.self_growing import v4_branch_comparison as comparison


_MODES = {
    "baseline": (False, False),
    "expression_only": (True, False),
    "price_only": (False, True),
    "recombine": (True, True),
}


class _Trace(comparison._Trace):
    """Keep step observations outside the agent. No additional forecasts."""

    def __init__(self, agent):
        super().__init__(agent)
        self.timeline = []
        self.candidate = None

    def edit(self, port, **kwargs):
        action, proposal = super().edit(port, **kwargs)
        if proposal is not None:
            self.candidate = dict(entity=proposal.node_id if hasattr(proposal, "node_id") else proposal.policy_id,
                                  key=proposal.canonical_key)
        return action, proposal

    def settle(self, fr, y):
        self.candidate = None
        event = super().settle(fr, y)
        self.timeline.append(dict(
            step=fr.step, prediction=fr.formal_preds["y"], readout=fr.chosen_nodes["y"],
            action=event["edits"].get("y"), candidate=self.candidate, promoted=event["promoted"],
            cost=self.agent.kernel.total_cost_spent))
        return event

    def export(self, entry):
        return dict(super().export(entry), timeline=self.timeline)


def _replay(seed, arm, mode, snapshot):
    compete, savings = _MODES[mode]
    original = edits.AtomicGraphEditor._recombine_split
    improves = edits._improves_split
    changes = []

    def examine(editor, port, work, hint, proposal, *args, **kwargs):
        # Always search, assemble, and score the very same programs. Only
        # the subsequent full-program contest may be forced to stand down.
        with patch.object(edits, "_improves_split", improves):
            candidate, used = original(editor, port, work, hint, proposal, *args, **kwargs)
        # The caller charges a final score for every emitted combination.
        extra = int(candidate is not proposal)
        actual = used + extra
        if not 0 <= actual <= work.saved:
            raise RuntimeError("Invalid edit-local trial count")
        price = actual if savings else work.saved
        if work.saved != actual:
            changes.append(dict(step=editor.kernel.step_clock, saved=work.saved, used=actual,
                                old_minus_new=(work.saved - actual) * editor.kernel.config.trial_cost))
        return candidate, price - extra

    with (patch.object(edits.AtomicGraphEditor, "_recombine_split", examine),
          patch.object(edits, "_improves_split", improves if compete else lambda *_: False),
          patch.object(comparison, "_Trace", _Trace)):
        raw = comparison._run(seed, arm, "recombine", snapshot)
    fields = ("mae_full", "cost_full", "exact_full", "trace_sha256", "actions", "selected",
              "n_train", "n_eval", "limits", "timeline")
    return dict({k: raw[k] for k in fields}, changes=len(changes),
                first_price_difference=changes[:2], recombination=raw["recombination"]["counts"])


def _compare(rows, reference):
    # Both endpoints must replay all eight fingerprints, including costs.
    for mode in ("baseline", "recombine"):
        for key in ("trace_sha256", "mae_full", "cost_full", "exact_full"):
            if rows[mode][key] != reference[mode][key]:
                raise RuntimeError(f"Endpoint mismatch {mode}/{key}")
    base = rows["baseline"]
    timeline = base["timeline"]
    for mode, row in rows.items():
        if (any(row[k] != base[k] for k in ("n_train", "n_eval", "limits"))
                or any(row["trace_sha256"][k] != base["trace_sha256"][k]
                       for k in ("train_inputs", "eval_inputs"))):
            raise RuntimeError(f"Unpaired stream {mode}")
        row["first_differences"] = {
            field: next((dict(step=a["step"], baseline=a[field], observed=b[field])
                         for a, b in zip(timeline, row["timeline"], strict=True)
                         if a[field] != b[field]), None)
            for field in ("cost", "action", "candidate", "promoted", "readout", "prediction")}
        row["identical_to"] = [control for control in ("baseline", "recombine")
                               if row["trace_sha256"] == reference[control]["trace_sha256"]]
        del row["timeline"]
    mae = {m: r["mae_full"] for m, r in rows.items()}
    return dict(mae=mae, interaction=(mae["recombine"] - mae["price_only"]
                                      - mae["expression_only"] + mae["baseline"]),
                modes=rows)


def _sources():
    path = Path(__file__).resolve()
    return {**comparison._sources(), path.name: hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=16)
    args = parser.parse_args()
    bench = comparison.bench
    os.environ.update(PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    snapshot = bench.tasks._core_snapshot(bench.tasks._load_base_core())
    raw = (bench._OUT / "v4_branch_comparison.json").read_bytes()
    study = json.loads(raw)
    hashes = _sources()
    if (study["core_sha256"] != hashlib.sha256(snapshot).hexdigest()
            or study["data_sha256"] != hashlib.sha256(bench.tasks.MATH_OP_PATH.read_bytes()).hexdigest()
            or study["source_sha256"] != comparison._sources()):
        raise RuntimeError("Different sources, initialization or task data from the primary comparison")
    selected = {(int(seed), arm): modes for seed, arms in study["runs"].items() for arm, modes in arms.items()
                if modes["baseline"]["mae_full"] != modes["recombine"]["mae_full"]}
    rows = {key: {} for key in selected}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(_replay, *key, mode, snapshot): (key, mode) for key in selected for mode in _MODES}
        for i, job in enumerate(as_completed(jobs), 1):
            key, mode = jobs[job]
            rows[key][mode] = job.result()
            print(f"{i}/{len(jobs)} {key} {mode} {rows[key][mode]['mae_full']}", flush=True)
    if hashes != _sources():
        raise RuntimeError("Sources changed during comparison")
    cases = [dict(seed=s, arm=a, **_compare(rows[s, a], ref)) for (s, a), ref in selected.items()]
    report = dict(primary_sha256=hashlib.sha256(raw).hexdigest(), source_sha256=hashes,
                  selection="changed test MAE only", verified_endpoint_pairs=len(cases),
                  axes=["allow_recombined_program", "charge_discounted_trials"], modes=_MODES, cases=cases)
    (bench._OUT / "v4_branch_fees.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    for case in cases:
        print(case["seed"], case["arm"], case["mae"], case["interaction"])


if __name__ == "__main__":
    main()
