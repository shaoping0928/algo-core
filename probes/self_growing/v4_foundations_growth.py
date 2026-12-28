"""Cold growth under a regime change with anonymous, permuted inputs.

Run with python -m probes.self_growing.v4_foundations_growth --workers 8.
All event times count observations already settled, starting at one.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from core.self_growing.v4 import UnifiedKernelConfig, UnifiedSelfGrowingAgent
from core.self_growing.v4.edits import AtomicGraphEditor


_OUT = Path(__file__).resolve().parents[2] / "results/self_growing/v4_foundations_growth.json"
_CHANGE, _TRAIN, _TEST = 100, 300, 128


def _stream(seed, swap):
    rng = np.random.default_rng(seed)
    for i in range(_TRAIN + _TEST):
        x, g = rng.normal(size=2)
        yield (g, x) if swap else (x, g), float(x if i < _CHANGE else x + (6 if g > 0 else -6))


def _run(rows, seed, enabled):
    cfg = (UnifiedKernelConfig(enable_fair_review=True, enable_paired_readout=True,
                               enable_residual_split=True) if enabled else UnifiedKernelConfig())
    ag = UnifiedSelfGrowingAgent(["u", "v"], ["out"], seed=seed, kernel_config=cfg,
                                 enable_candidate_review=True, enable_origin_credit=True,
                                 enable_self_meta=True, memory_max_slots=0)
    k = ag.kernel
    study = k.regulation.study
    rules, forks = {}, {}
    branches, train_calls, test_calls = Counter(), Counter(), Counter()
    train_errors, test_errors = [], []
    original = AtomicGraphEditor._register_stateless_candidate

    def observe_registration(editor, port, edit_kind, *args, **kwargs):
        # Capture the private receipt before the isolated editor is discarded.
        # A gate hint alone does not imply that the residual template won.
        node = original(editor, port, edit_kind, *args, **kwargs)
        private = editor.kernel.ledger.stream == k.ledger.stream + "/edit_fork"
        if port == "out" and edit_kind == "branch" and (editor is ag.editor or private):
            detail = kwargs.get("routing") or {}
            kind = "residual" if detail.get("residual_selected") else "ordinary"
            origin = "private" if private else "live"
            branches[f"{origin}_{kind}_fitted"] += 1
            if node is not None:
                branches[f"{origin}_{kind}_registered"] += 1
                if private:
                    # PairedStudy increments its serial after fork_edit returns.
                    fid = study.stats.get("forks", 0)
                    forks[fid] = dict(step=k.step_clock, expression=node.display(), source=kind,
                                      routing=dict(editor.kernel.ledger.records[node.origin_ref].details))
        return node

    with patch.object(AtomicGraphEditor, "_register_stateless_candidate", observe_registration):
        for t, (obs, y) in enumerate(rows[:_TRAIN], 1):
            fr = ag.predict(obs)
            chosen = fr.chosen_nodes["out"]
            train_calls[chosen or "baseline"] += 1
            if chosen is not None:
                rules[chosen].setdefault("first_call", t)
            train_errors.append(abs(fr.formal_preds["out"] - y))
            report = ag.settle(fr, y)
            for nid, nd in ag.graph.nodes.items():
                if nid in rules:
                    continue
                details = k.ledger.records[nd.origin_ref].details
                row = rules[nid] = dict(born=t, expression=nd.display(), edit=nd.edit_kind,
                                        lane=nd.origin_ref.lane, parents=[d for d in nd.deps if d in ag.graph.nodes],
                                        inputs=[d for d in nd.deps if d in ag.graph.input_names], events=[])
                if nd.origin_ref.lane == "review":
                    row["fork"] = details["fork_id"]
                    if nd.edit_kind == "branch":
                        fork = forks[row["fork"]]
                        assert fork["expression"] == nd.display()
                        fork["public_id"] = nid
                        details = fork["routing"]
                if nd.edit_kind == "branch":
                    row["source"] = "residual" if details.get("residual_selected") else "ordinary"
                    for field in ("residual_parent", "residual_gate", "residual_threshold", "rebound_from"):
                        if field in details:
                            row[field] = details[field]
            if k.fair_review:
                for nid, info in k.fair_review.pending.items():
                    if info["issued"] == t:
                        rules[nid]["events"].append([t, "reopened", info["first_gain"]])
            for name in ("promoted", "consolidated", "rejected", "demoted", "woken"):
                for nid in report[name]:
                    rules[nid]["events"].append([t, name, report["validation_gains"].get(nid)])

    # A preview is independent. No held-out observation or label advances the graph.
    active_errors = defaultdict(list)
    changes = Counter()
    for obs, y in rows[_TRAIN:]:
        fr = ag.preview(obs)
        test_calls[fr.chosen_nodes["out"] or "baseline"] += 1
        test_errors.append(abs(fr.formal_preds["out"] - y))
        for nid, pred in fr.active_preds["out"].items():
            active_errors[nid].append(abs(pred - y))
        for port, old, new in fr.readout_changes:
            if port == "out":
                changes[f"{old}->{new}"] += 1
    assert k.step_clock == _TRAIN and len(test_errors) == _TEST
    for nid, row in rules.items():
        row.update(status=ag.graph.nodes[nid].status if nid in ag.graph.nodes else "removed",
                   train_calls=train_calls[nid], test_calls=test_calls[nid])
        if nid in active_errors:
            row.update(test_available=len(active_errors[nid]), test_mae=mean(active_errors[nid]))
    for fork in forks.values():
        del fork["routing"]
    return dict(initial_mae=mean(train_errors[:_CHANGE]), shifted_mae=mean(train_errors[_CHANGE:]),
                test_mae=mean(test_errors), test_calls=dict(test_calls), test_readout_changes=dict(changes),
                train_cost=k.total_cost_spent, branches=dict(branches), rules=rules, private_branches=forks)


def _pair(job):
    seed, swap = job
    rows = list(_stream(seed, swap))
    baseline = _run(rows, seed, False)
    full = _run(rows, seed, True)
    return dict(seed=seed, swapped=swap, baseline=baseline, full=full,
                delta_mae=full["test_mae"] - baseline["test_mae"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=_OUT)
    args = parser.parse_args()
    jobs = [(seed, swap) for seed in range(10, 14) for swap in (False, True)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pairs = list(pool.map(_pair, jobs))
    summary = dict(baseline_mae=mean(p["baseline"]["test_mae"] for p in pairs),
                   full_mae=mean(p["full"]["test_mae"] for p in pairs),
                   delta_mae=mean(p["delta_mae"] for p in pairs),
                   improved=sum(p["delta_mae"] < 0 for p in pairs))
    result = dict(initial_steps=_CHANGE, train_steps=_TRAIN, preview_steps=_TEST, summary=summary, pairs=pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    for p in pairs:
        print(p["seed"], "swapped" if p["swapped"] else "direct",
              *(f'{p[arm]["test_mae"]:.5f} {p[arm]["test_calls"]}' for arm in ("baseline", "full")))
    print(summary)


if __name__ == "__main__":
    main()
