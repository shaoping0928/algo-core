"""Replay archived V4 public split contests and score losing programs off the live graph.

The counterfactual output is a forecast on the *observed* input stream. It is
never an intervention, a new editor draw, or a source of training feedback.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from core.self_growing.operators import ExprNode
from core.self_growing.program import RuleProgram
from core.self_growing.v4.edits import _eval_expr_batch, _rank_sources
from core.self_growing.v4.origin_credit import _version
from core.self_growing.v4.paired_readout import _Pair
from core.self_growing.v4.split_evidence import propose_split
from probes.self_growing import v4_foundations_comparison as bench


@contextmanager
def controls(*, formal, authority):
    """Override the nomination or readout for ablation without modifying stored state."""
    with ExitStack() as stack:
        if formal:
            stack.enter_context(patch("core.self_growing.v4.edits.propose_split",
                                      partial(propose_split, compare_formal=True)))
        if not authority:
            stack.enter_context(patch.object(_Pair, "favors_child", False))
        yield


def _offset(parent, value):
    return ExprNode("call", "add", (parent, ExprNode("const", float(value))))


def _variants(editor, hint, fit, y):
    """Use the ordinary editor's exact fit rows, including its tail weighting."""
    parent = ExprNode("var", hint.parent)
    gate = ExprNode("call", "lt", (ExprNode("var", hint.gate), ExprNode("const", hint.threshold)))
    left = fit[hint.gate] < hint.threshold
    residual = y - fit[hint.parent]
    variants = dict(parent=parent, global_bias=_offset(parent, np.median(residual)),
                    residual=ExprNode("call", "select", (gate, _offset(parent, hint.left_offset),
                                                        _offset(parent, hint.right_offset))))
    if min(left.sum(), (~left).sum()) >= 5:
        offsets, leaves = [], []
        active = [key for key in editor.graph.readable_neural_order() if key in fit]
        for mask in (left, ~left):
            offsets.append(_offset(parent, np.median(residual[mask])))
            subset = {name: col[mask] for name, col in fit.items()}
            ranked = _rank_sources(subset, y[mask], y[mask], active, editor.scheduler.node_salience, top_k=4)
            expr, _, _ = editor._fit_branch_leaf(subset, y[mask], ranked)
            leaves.append(expr)
        variants["refit"] = ExprNode("call", "select", (gate, *offsets))
        variants["free_leaves"] = ExprNode("call", "select", (gate, *leaves))
    return variants, int(left.sum())


def _predict(program, versions, graph, values):
    for name, version in versions.items():
        node = graph.nodes.get(name)
        if node is None or version != _version(node):
            return None
    if any(k not in values for k, _ in program.inputs):
        return None
    run = program.run(values, trace=False)
    if run.status != "end":
        return None
    value = float(run.image.cells[program.output])
    return (value, run.cost) if math.isfinite(value) and abs(value) <= 1e9 else None


class _ContestTrace(bench._Trace):
    """Attach to the public editor only. Private and meta editors run unchanged."""

    def __init__(self, agent):
        super().__init__(agent)
        self.cases, self.pending, self.hint = [], [], None
        self.editor = agent.editor
        self.branch = self.editor._edit_branch
        self.register = self.editor._register_stateless_candidate
        self.editor._edit_branch = self._branch
        self.editor._register_stateless_candidate = self._register
        self.predict = agent.predict
        agent.predict = self._predict
        self.frozen = []

    def _branch(self, port, **options):
        self.hint = options.get("split_hint")
        try:
            return self.branch(port, **options)
        finally:
            self.hint = None

    def _register(self, port, kind, expr, scale, bias, fit, y, check, truth, **kw):
        registered = self.register(port, kind, expr, scale, bias, fit, y, check, truth, **kw)
        routing = kw.get("routing") or {}
        if kind != "branch" or "residual_gate" not in routing:
            return registered
        # This probe is for the archived zero-win cohort. Do not label a
        # winning correction as the ordinary expression on another snapshot.
        if routing.get("residual_selected"):
            raise RuntimeError("Expected a losing residual in this archive")
        editor, hint = self.editor, self.hint
        if editor.gate_only_inputs(port) or self.agent.kernel.config.output_bounds:
            raise ValueError("This diagnostic expects the unrestricted scalar benchmark")
        variants, nleft = _variants(editor, hint, fit, y)
        variants["ordinary"] = expr
        reference = editor._current_va_ref_mae(port, check, truth, y)
        entry = dict(step=editor.kernel.step_clock, port=port, hint=asdict(hint),
                     n_fit=len(y), n_left=nleft, n_check=len(truth), reference=reference,
                     registered=registered.node_id if registered else None, models={}, future=[])
        programs = {}
        for name, tree in variants.items():
            a, b = (scale, bias) if name == "ordinary" else (1., 0.)
            pred, va = _eval_expr_batch(tree, fit), _eval_expr_batch(tree, check)
            if pred is None or va is None or not editor._allowed_expr(port, tree):
                continue
            train_err = float(np.mean(abs(pred * a + b - y)))
            va_err = float(np.mean(abs(va * a + b - truth)))
            program = RuleProgram.compile(tree, scale=a, bias=b, limit=128)
            versions = {key: _version(editor.graph.nodes[key]) for key, _ in program.inputs
                        if key in editor.graph.nodes}
            programs[name] = program, versions
            entry["models"][name] = dict(expr=tree.format(), scale=a, bias=b, fit=train_err, check=va_err,
                passes_error=(va_err <= (1. - editor.min_rel_val_gain) * reference
                              and reference - va_err >= 1e-3))
        if entry["models"]["ordinary"]["fit"] > entry["models"]["residual"]["fit"]:
            raise AssertionError("Not the recorded choice")
        self.pending.append((entry, programs))
        self.cases.append(entry)
        return registered

    def _predict(self, x):
        fr = self.predict(x)
        for entry, programs in self.pending:
            runs = {key: _predict(prog, versions, self.editor.graph, fr.node_values)
                    for key, (prog, versions) in programs.items()}
            predictions = {key: val[0] if val is not None else None for key, val in runs.items()}
            cfg = self.editor.kernel.config
            costs = {key: val[1] * cfg.tape_step_cost for key, val in runs.items() if val is not None}
            port = entry["port"]
            nid = entry["registered"]
            live = fr.shadow_preds[port].get(nid, fr.active_preds[port].get(nid))
            if live is not None and predictions["ordinary"] != live:
                raise AssertionError("Read-only program differs from public Tape")
            predictions["formal"] = fr.formal_preds[port]
            predictions["rule"] = fr.rule_preds[port]
            costs["formal"] = fr.chosen_costs[port]
            self.frozen.append((entry, dict(step=fr.step, forecasts=predictions, costs=costs)))
        return fr

    def settle(self, fr, y):
        out = super().settle(fr, y)
        for entry, row in self.frozen:
            if row["step"] != entry["step"] + len(entry["future"]):
                raise AssertionError("Nonconsecutive forecast")
            entry["future"].append(dict(row, actual=float(y)))
        self.frozen.clear()
        self.pending = [(e, p) for e, p in self.pending if len(e["future"]) < 2 * self.limits["min_shadow_trials"]]
        return out

    def export(self, entry):
        result = super().export(entry)
        result["contests"] = self.cases
        return result


def _run(job):
    seed, arm, snapshot, ref = job
    with controls(formal=False, authority=False), patch.object(bench, "_Trace", _ContestTrace):
        result = bench._run(seed, arm, "all", snapshot)
    for k in ("trace_sha256", "limits", "mae_full", "cost_full", "n_train", "n_eval"):
        if result[k] != ref[k]:
            raise AssertionError((seed, arm, k))
    if len(result["contests"]) != ref["residual_split"].get("residual_compared", 0):
        raise AssertionError("Incomplete public proposals")
    return dict(seed=seed, arm=arm, hashes=result["trace_sha256"], contests=result["contests"])


def _report(rows):
    cases = [c for r in rows for c in r["contests"]]
    out = dict(proposals=len(cases), registered=sum(c["registered"] is not None for c in cases),
               complete_clock=sum(len(c["future"]) >= 9 for c in cases))
    for name in ("residual", "refit", "free_leaves", "parent", "global_bias", "ordinary"):
        selected = [c for c in cases if name in c["models"]]
        data = dict(available=len(selected), passes=sum(c["models"][name]["passes_error"] for c in selected))
        for phase in ("fit", "check", "next9", "next18"):
            losses = []
            for c in selected:
                if phase in ("fit", "check"):
                    losses.append([c["models"][k][phase] for k in (name, "ordinary", "parent")]
                                  + [c["reference"] if phase == "check" else 0.])
                else:
                    n = int(phase[4:])
                    keys = (name, "ordinary", "parent", "formal")
                    future = c["future"][:n]
                    if len(future) == n and all(r["forecasts"][k] is not None for k in keys for r in future):
                        losses.append([mean(abs(r["forecasts"][k] - r["actual"]) for r in future)
                                       for k in keys])
            if losses:
                diff = np.array(losses)[:, 1:] - np.array(losses)[:, :1]
                data[phase] = dict(n=len(losses), mae=mean(v[0] for v in losses),
                                   beats_ordinary=int(sum(diff[:, 0] > 1e-9)),
                                   gain_vs_ordinary=float(np.mean(diff[:, 0])),
                                   median_vs_ordinary=float(np.median(diff[:, 0])),
                                   gain_vs_parent=float(np.mean(diff[:, 1])))
                if phase.startswith("next"):
                    data[phase].update(gain_vs_formal=float(np.mean(diff[:, 2])),
                                       beats_both=int(sum((diff[:, 0] > 1e-9) & (diff[:, 2] > 1e-9))))
        out[name] = data
    return out


def _sources():
    path = Path(__file__).resolve()
    return {**bench._hashes(), path.relative_to(bench.tasks.ROOT).as_posix():
            hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    snapshot = bench.tasks._core_snapshot(bench.tasks._load_base_core())
    hashes = _sources()
    jobs = []
    for suffix in ("", "_check"):
        report = json.loads((bench._OUT / ("v4_foundations_comparison" + suffix + ".json")).read_text("utf8"))
        if report.get("historical_readout") is False:
            raise RuntimeError("Regenerate the reference with --historical-readout")
        for seed, arms in report["runs"].items():
            jobs.extend((int(seed), a, snapshot, m["all"]) for a, m in arms.items())
    expected = {(s, a) for s in range(10, 22) for a in bench._ARMS}
    if len(jobs) != len(expected) or {(s, a) for s, a, *_ in jobs} != expected:
        raise RuntimeError("Expected the 36 distinct section 8 reference streams")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONHASHSEED="0")
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(_run, jobs):
            rows.append(row)
            print(row["seed"], row["arm"], len(row["contests"]), flush=True)
    if hashes != _sources():
        raise RuntimeError("Source changed during replay")
    result = dict(summary=_report(rows), runs=rows, source_sha256=hashes)
    (bench._OUT / "v4_split_contests.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    print(result["summary"]["residual"])


if __name__ == "__main__":
    main()
