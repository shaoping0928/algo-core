"""Compare censored and frozen MC targets against later complete episodes.

Run python -m probes.mc_cutoff_check. No artificial cut enters training.
"""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from core.arch.targets import contiguous_spans
from probes.architecture_flow_audit import ROOT, build


TASKS = ("Flappy", "DelayedCartPole", "RegimePointMass", "PointMassGoal")


def compare(view, rows):
    """Mask every possible nonterminal tail and verify a full prefix per episode."""
    field, provider = view.value.field, view.value.feature_provider
    builder = view.value.target_builder
    encoded = view.encode_transitions(rows, observe_regions=False, observe_edges=False)
    spans = list(contiguous_spans(encoded))
    complete = [s for s in spans if s[0].step == 0 and s[-1].signal.done and len(s) >= 2]
    # Frozen predictions see each recorded arrival once, without its successor.
    prior = field.frozen_tails(([row] for span in complete for row in span[:-1]), provider)
    summaries, errors = [], []
    for span in complete:
        truth = builder.build(span)
        offset = len(errors)
        for i, row in enumerate(span[:-1]):
            value = truth.values[i]
            finite = row.signal.dopamine
            tail = prior[offset+i] if prior is not None else np.nan
            errors.append((finite - value, tail - value))
        # Exercise both the actual target update and its propagation backward
        # at one mid-episode cutoff. The withheld suffix is never a prior.
        n = len(span) // 2
        prefix = span[:n]
        cut = builder.build(prefix)
        finite = cut.values.copy()
        prediction = field.frozen_tails([prefix], provider)
        report = cut.bootstrap_open_mc(field.value_gamma, prediction)
        if report["frozen"]:
            np.testing.assert_allclose(cut.values[-1], prior[offset+n-1], atol=1e-8)
        summaries.append(dict(episode=span[0].episode, length=len(span), kept=n,
                              frozen=report["frozen"], actual=truth.values[n-1],
                              finite=finite[-1], predicted=cut.values[-1],
                              prefix_mae_finite=np.mean(abs(finite - truth.values[:n])),
                              prefix_mae_frozen=np.mean(abs(cut.values - truth.values[:n]))))
    return errors, dict(episodes=len(spans), complete=len(complete), midpoints=summaries)


def summary(errors):
    data = np.array(errors, dtype=float).reshape(-1, 2)
    valid = data[np.isfinite(data).all(axis=1)]
    scores = dict(cuts=len(data), covered=len(valid))
    if len(valid):
        for col, method in enumerate(("finite", "frozen")):
            e = valid[:, col]
            scores[method] = dict(mae=np.mean(abs(e)), rmse=np.mean(e*e)**.5, bias=e.mean())
        scores["lower_error"] = int((abs(valid[:, 1]) < abs(valid[:, 0])).sum())
    return scores


def run(task):
    system = build(task, 18701, "current")
    cfg = system.config
    data, checks, errors, mid = [], [], [], []
    for i in range(3):
        system.begin_training_round()
        if i:
            system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
            view = system._stage_review_view()
        rows = system.collect_round()
        if i:
            pairs, info = compare(view, rows)
            errors.extend(pairs)
            checks.append(dict(round=i+1, **info, **summary(pairs)))
            for row in info["midpoints"]:
                mid.append((row["finite"] - row["actual"],
                            row["predicted"] - row["actual"] if row["frozen"] else np.nan))
        data.extend(rows)
        system.fit(data)
    return dict(task=task, seed=18701, gamma=system.value.field.value_gamma,
                all_cuts=summary(errors), midpoint=summary(mid), rounds=checks)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        runs = list(pool.map(run, TASKS))
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "mc_cutoff_check.json").write_text(
        json.dumps(runs, indent=2, allow_nan=False, default=lambda x: x.item()), encoding="utf8")
    for run_data in runs:
        print(run_data["task"], run_data["all_cuts"], run_data["midpoint"])
