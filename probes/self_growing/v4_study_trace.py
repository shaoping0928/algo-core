"""Trace the real V4 study decisions without proposing edits or re-evaluating them."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core.self_growing.v4.edits import _eval_expr_batch
from core.self_growing.v4.regulation import _SWITCHES
from probes.self_growing.v4_internal_control import _TASKS, tasks

KNOBS = (*_SWITCHES, "budget")


def _plan(frame):
    return tuple(float(frame.node_values[k]) for k in KNOBS)


class StudyTrace:
    def __init__(self, agent):
        self.agent = agent
        self.policy = agent.kernel.regulation
        self.model = self.policy.model
        self.comparisons = []
        self.labels = []
        self.checks = []
        self.by_id = {}
        self.views = []
        self._instrument()

    def _instrument(self):
        editor = self.agent.editor
        model = self.model
        original_view = model.preview
        original_control = editor.control_provider
        original_proposal = editor.on_proposal
        original_feedback = self.policy.feedback
        original_settle = model.settle
        original_register = model.editor._register_stateless_candidate
        original_edit = editor.maybe_edit_port

        def view(row):
            fr = original_view(row)
            if "budget" in row:
                self.views.append(fr)
            return fr

        def compare(port):
            self.views.clear()
            before = self.policy.counts.get("learned_plan", 0)
            selected = original_control(port)
            a, b = self.views
            self.views.clear()
            key = b.chosen_nodes["study"]
            nd = model.graph.nodes.get(key)
            self.comparisons.append(dict(
                tick=self.agent.kernel.step_clock, n_labels=len(self.labels),
                current=_plan(a), variant=_plan(b), a=a.formal_preds["study"],
                b=b.formal_preds["study"], rule=key, state=nd.status if nd else None,
                switched=self.policy.counts.get("learned_plan", 0) > before,
            ))
            return selected

        def edit(*args, **kwargs):
            start = len(self.comparisons)
            result = original_edit(*args, **kwargs)
            if len(self.comparisons) > start:
                self.comparisons[-1]["edit"] = result[0]
            return result

        def issued(port, entity):
            original_proposal(port, entity)
            index = len(self.comparisons) - 1
            if entity in self.policy.pending:
                self.comparisons[index]["entity"] = entity
                self.by_id[entity] = index

        def feedback(report, **kwargs):
            self.queue = []
            for entity, _, _, _ in report["edit_outcome_records"]:
                if entity in self.policy.pending and entity in report["validation_gains"]:
                    self.queue.append((entity, report["validation_gains"][entity],
                                       self.policy.pending[entity][2]))
            result = original_feedback(report, **kwargs)
            assert not self.queue
            return result

        def register(port, edit_kind, expr, scale, bias, mat_tr, y_tr, mat_va, y_va, **kw):
            node = original_register(port, edit_kind, expr, scale, bias,
                                     mat_tr, y_tr, mat_va, y_va, **kw)
            if port == "study":
                pred = _eval_expr_batch(expr, mat_va)
                ref = model.editor._current_va_ref_mae(port, mat_va, y_va, y_tr)
                mae = None if pred is None else float(np.mean(np.abs(scale * pred + bias - y_va)))
                self.checks.append(dict(label=len(self.labels)+1, kind=edit_kind, expr=expr.format(),
                                        scale=scale, bias=bias, va_mae=mae, ref=ref,
                                        shadow=node.node_id if node else None))
            return node

        def settle(fr, targets, **kwargs):
            if "study" not in targets:
                return original_settle(fr, targets, **kwargs)
            entity, measured, cost = self.queue.pop(0)
            index = self.by_id[entity]
            pair = self.comparisons[index]
            assert _plan(fr) == pair["variant" if pair["switched"] else "current"]
            assert np.isclose(targets["study"], measured - self.agent.kernel.config.cost_weight * cost)
            shadow = model.graph.shadow_nodes("study")
            rep = original_settle(fr, targets, **kwargs)
            self.labels.append(dict(
                tick=self.agent.kernel.step_clock, issue=index, measured=measured, cost=cost,
                gain=targets["study"], edit=rep["edits"].get("study"),
                choice=fr.chosen_nodes["study"], predicted=fr.formal_preds["study"],
                tested=list(fr.shadow_preds["study"]),
                rejected={k: dict(trials=n.shadow_trials, mean_gain=n.mean_shadow_util_gain)
                          for k, n in shadow.items() if k in rep["rejected"]},
                promoted=[k for k in rep["promoted"] if k in shadow],
                nodes={k: [n.status, n.shadow_trials, n.live_uses]
                       for k, n in model.graph.nodes.items()
                       if n.target_port == "study" and n.status != "archived"},
            ))
            return rep

        editor.control_provider = compare
        editor.on_proposal = issued
        editor.maybe_edit_port = edit
        self.policy.feedback = feedback
        model.preview = view
        model.settle = settle
        model.editor._register_stateless_candidate = register

    def export(self):
        pairs, labels = self.comparisons, self.labels
        assert len(labels) == self.policy.counts.get("settled_plan", 0)
        assert len(set(row["issue"] for row in labels)) == len(labels)
        counts = dict(
            comparisons=len(pairs), distinct=sum(c["current"] != c["variant"] for c in pairs),
            issued=len(self.by_id), pending=len(self.policy.pending), labels=len(labels),
            positive=sum(r["gain"] > 0 for r in labels),
            checked=len(self.checks), registered=sum(row["shadow"] is not None for row in self.checks),
            promoted=sum(len(r["promoted"]) for r in labels),
            chosen=sum(c["rule"] is not None for c in pairs),
            trusted=sum(c["state"] == "consolidated" for c in pairs),
            different=sum(abs(c["a"]-c["b"]) > 1e-10 for c in pairs),
            switched=sum(c["switched"] for c in pairs),
        )
        return dict(counts=counts, checks=self.checks, labels=labels, comparisons=pairs,
                    pending=list(self.policy.pending), issued_edits=Counter(
                        pairs[row["issue"]]["edit"] for row in labels))


def _run(job):
    task, seed, snapshot = job
    traces = {}
    factory = tasks.UnifiedSelfGrowingAgent

    def observed(*args, **kwargs):
        agent = factory(*args, **kwargs, enable_paired_study=False)
        name = kwargs["stream"]
        if task != "mixed" or name.startswith("r2_mix_"):
            arm = "cold" if "cold" in name else "base_core_passive" if "passive" in name else "base_core"
            traces[arm] = StudyTrace(agent)
        return agent

    run, metric = _TASKS[task]
    with patch.object(tasks, "UnifiedSelfGrowingAgent", observed):
        result = run(tasks.LearningCore.from_dict(json.loads(snapshot)), seeds=(seed,), enable_regulation=True)
    rows = (result["mixed_4op"] if task == "mixed" else result)["per_seed"]
    return task, seed, {arm: dict(traces[arm].export(),
                                 observed={k: values[0][k] for k in (metric, "internal", "cost")})
                        for arm, values in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    root = tasks.ROOT / "results/self_growing"
    parser.add_argument("--reference", type=Path, default=root / "v4_internal_control_paired.json")
    parser.add_argument("--output", type=Path, default=root / "v4_study_trace.json")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf8"))
    snapshot = tasks._core_snapshot(tasks._load_base_core())
    assert hashlib.sha256(snapshot).hexdigest() == reference["core_sha256"]
    for source, digest in reference["source_sha256"].items():
        assert hashlib.sha256((tasks.ROOT / source).read_bytes()).hexdigest() == digest, source
    jobs = [(name, seed, snapshot) for name in _TASKS for seed in reference["seeds"]]
    runs, total = {}, Counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, seed, arms in pool.map(_run, jobs):
            for arm, record in arms.items():
                assert record["observed"] == reference["runs"][name][str(seed)]["on"][arm]
                runs[f"{name}/{seed}/{arm}"] = record
                total.update(record["counts"])
                print(name, seed, arm, record["counts"], flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(totals=total, knobs=KNOBS, runs=runs,
                                           core_sha256=reference["core_sha256"]), indent=1,
                                      allow_nan=False), encoding="utf8")
    print(total)


if __name__ == "__main__":
    main()
