"""Audit actual V3 dispatch choices and isolate the V4 retain vote.

V3 probes the same legal list with separate selectors, never executing their
suggestions. V4 compares two independent online learners on identical labels.
"""
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np

from core.self_growing import GrowthConfig, KernelConfig, SelfGrowingRuntime
from core.self_growing.runtime import ExperienceProcessor, INSTR_NOOP, INSTR_REVISE, INSTR_WAKE
from core.self_growing.v4 import UnifiedSelfGrowingAgent
from probes.self_growing_revision_trace import NAMES, SEEDS, TASKS, targets


class DispatchObserver(ExperienceProcessor):
    """Inspect the internal menu after eligibility checks and before scoring."""

    last = None

    def choose(self, ctx_key, legal_instructions):
        counts = dict(self.ctx_counts.get(ctx_key, {}))
        scores = dict(self.ctx_value.get(ctx_key, {}))
        first_trial = next((a for a in legal_instructions
                            if a != INSTR_NOOP and counts.get(a, 0) < self.min_ctx_trials), None)
        if list(legal_instructions) == [INSTR_NOOP]:
            mode = "only_stop"
        else:
            mode = "trial" if first_trial is not None else "value"
        neutral = ExperienceProcessor(min_ctx_trials=self.min_ctx_trials)
        neutral.ctx_counts[ctx_key].update(counts)
        cold = ExperienceProcessor(min_ctx_trials=self.min_ctx_trials)
        action = super().choose(ctx_key, legal_instructions)
        if first_trial is not None and action != first_trial:
            raise AssertionError("Dispatch trial order changed, review the audit categories")
        self.last = dict(mode=mode, menu=list(legal_instructions), counts=counts, values=scores,
                         zero_value=neutral.choose(ctx_key, legal_instructions),
                         cold=cold.choose(ctx_key, legal_instructions))
        return action


def dispatch(task, seed):
    cfg = GrowthConfig(enable_local_revision=True, enable_conditional_gating=True,
                       enable_internal_operands=False, history_window=56)
    rt = SelfGrowingRuntime(NAMES, growth_config=cfg,
                            kernel_config=KernelConfig(max_search_trials=200, min_shadow_trials=4))
    rt.processor = DispatchObserver(min_ctx_trials=cfg.min_ctx_trials)
    x = np.random.default_rng(seed).uniform(-2., 2., (160, len(NAMES)))
    y = np.r_[targets(x[:70], task, seed, pre=True), targets(x[70:], task, seed)]
    counts, actions, prior_runs, events = Counter(), Counter(), Counter(), []
    for i, (obs, actual) in enumerate(zip(x, y, strict=True)):
        rt.processor.last = None
        receipt = rt.predict(obs)
        report = rt.settle(receipt, float(actual))
        result = report["processor"]
        action = result["instruction"]
        key = (tuple(result["ctx"]), action)
        trace = rt.processor.last
        if trace is None:
            # A forced wake bypasses choose() entirely.
            assert action == INSTR_WAKE
            trace = dict(mode="heartbeat")
        else:
            trace["prior_runs"] = prior_runs[key]
            counts["different_zero"] += action != trace["zero_value"]
            counts["different_cold"] += action != trace["cold"]
            if trace["mode"] == "trial" and prior_runs[key] >= cfg.min_ctx_trials:
                counts["trial_after_previous_quota"] += 1
            if trace["mode"] == "value":
                counts["value_stop"] += action == INSTR_NOOP
        if action == INSTR_REVISE and result.get("ran"):
            trace["revision"] = dict(rt.revision_monitor.transitions.latest)
        if result.get("ran"):
            prior_runs[key] += 1
        if result.get("woken"):
            counts["wake_succeeded"] += 1
        counts[trace["mode"]] += 1
        actions[action] += 1
        if trace["mode"] != "only_stop" or report["demoted"]:
            events.append(dict(frame=i, source=receipt.chosen_source, decision=result,
                               demoted=report["demoted"], promoted=report["promoted"],
                               predicted=receipt.formal_pred, actual=float(actual), **trace))
    origins = Counter()
    rewarded = Counter()
    for stats in rt.kernel.ledger.growth_stats.values():
        origins[stats.growth_kind] += 1
        if stats.credit_events:
            rewarded[stats.growth_kind] += 1
    return dict(task=task, seed=seed, counts=counts, actions=actions, events=events,
                origins=origins, rewarded=rewarded, trials=rt.total_search_trials)


def retain(mask):
    agent = UnifiedSelfGrowingAgent(["x"], enable_self_meta=True)
    policy = agent.kernel.regulation
    if mask:
        review = policy.review

        def masked(*args, **kwargs):
            trial, cost, failed = review(*args, **kwargs)
            if trial is not None and trial.operation == "retain":
                trial = replace(trial, vote=None)
            return trial, cost, failed

        policy.review = masked
    rows = []
    for i in range(180):
        x = math.sin(.8 * i)
        forecast = agent.predict([x])
        y = (2 if i < 120 else -2) * x
        agent.settle(forecast, y)
        rows.append(dict(frame=i, chosen=forecast.chosen_nodes["y"],
                         prediction=forecast.formal_preds["y"],
                         error=abs(forecast.formal_preds["y"] - y),
                         review=policy.last["y"].copy() if forecast.review is not None else None,
                         status={k: v.status for k, v in agent.graph.nodes.items()}))
    return rows


def main():
    results = [dispatch(task, seed) for task in TASKS for seed in SEEDS]
    summary = {name: sum((r[name] for r in results), Counter())
               for name in ("counts", "actions", "origins", "rewarded")}
    summary["menus"] = Counter(
        f"{e['mode']} {' / '.join(e['menu'])} -> {e['decision']['instruction']}"
        for row in results for e in row["events"] if e["mode"] in ("trial", "value")
    )
    live, masked = retain(False), retain(True)
    changes = [a["frame"] for a, b in zip(live, masked, strict=True)
               if any(a[k] != b[k] for k in ("status", "chosen", "prediction"))]
    summary["first_difference"] = changes[0] if changes else None
    summary["after_shift_mae"] = [float(np.mean([r["error"] for r in rows[120:]]))
                                  for rows in (live, masked)]
    out = Path("results/self_interface/decision_audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(summary=summary, v3=results, live=live, masked=masked),
                              allow_nan=False, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
