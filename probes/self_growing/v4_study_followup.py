"""Continue R2's alternate-only candidates on a second, disjoint window.

Never replay training frames or change the real program, receipts or RNG.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import os
from statistics import mean
from unittest.mock import patch

from core.self_growing.v4.paired_study import _feedback, _forecast
from probes.self_growing import v4_real_tasks_validation as tasks


def _attach(ag):
    study = ag.kernel.regulation.study
    settle_pair, predict, settle = study._settle, ag.predict, ag.settle
    pending, frozen, rows = [], [], []
    k = ag.kernel
    horizon = k.config.min_shadow_trials

    def observe_pair(t):
        if t.live is None and t.n == horizon:
            row = dict(step=k.step_clock, axis=t.axis, expression=study._describe(t.other),
                       first=t.delta/t.n, later=None, observations=0, unavailable=False)
            rows.append(row)
            pending.append((deepcopy(t.other), row, []))
        return settle_pair(t)

    def before(*args, **kwargs):
        fr = predict(*args, **kwargs)
        assert not frozen
        for obj, row, gains in pending:
            v, _ = _forecast(k, obj, fr.node_values, fr.formal_preds["y"], fr.rule_preds["y"])
            frozen.append((obj, row, gains, v))
        return fr

    def after(fr, y, **options):
        pending.clear()
        for obj, row, gains, v in frozen:
            if v is None:
                row["unavailable"] = True
                continue
            gains.append(k._selection_loss("y", y, fr.formal_preds["y"]) - k._selection_loss("y", y, v))
            _feedback(k, obj, fr, y, fr.rule_preds["y"])
            row["observations"] = len(gains)
            if len(gains) == horizon:
                row["later"] = mean(gains)
            else:
                pending.append((obj, row, gains))
        frozen.clear()
        return settle(fr, y, **options)

    study._settle, ag.predict, ag.settle = observe_pair, before, after
    return rows


def _run(seed):
    result = {}
    make = tasks.UnifiedSelfGrowingAgent

    def capture(*args, **kwargs):
        agent = make(*args, **kwargs, enable_paired_study=True)
        if kwargs["stream"].startswith("r2_mix_"):
            tag = kwargs["stream"].removeprefix("r2_mix_").removesuffix("_" + str(seed))
            result[tag] = dict(rows=_attach(agent))
        return agent

    with patch.object(tasks, "UnifiedSelfGrowingAgent", capture):
        observed = tasks.run_r2_math_op_induction(tasks._load_base_core(), (seed,), enable_regulation=True)
    for arm, samples in observed["mixed_4op"]["per_seed"].items():
        result[arm]["test_mae"] = samples[0]["test_mae"]
        result[arm]["cost"] = samples[0]["cost"]
    return result


def main():
    os.environ["PYTHONHASHSEED"] = "0"
    seeds = (10, 11)
    with ProcessPoolExecutor(max_workers=2) as pool:
        runs = dict(zip(seeds, pool.map(_run, seeds)))
    all_rows = [row for group in runs.values() for record in group.values() for row in record["rows"]]
    wins = [r for r in all_rows if r["first"] > 0.]
    later = [r for r in wins if r["later"] is not None]
    counts = dict(alternate_only=len(all_rows), first_won=len(wins), first_won_rechecked=len(later),
                  both_won=sum(r["later"] > 0. for r in later))
    path = tasks.ROOT / "results/self_growing/v4_study_followup.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(dict(counts=counts, runs=runs), indent=2, allow_nan=False), encoding="utf8")
    print(counts)


if __name__ == "__main__":
    main()
