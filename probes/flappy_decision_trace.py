"""Trace the fourth training round of one existing Flappy concept audit arm."""
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from core.arch import sequence_planner as planner_module
from probes import property_concept_audit as audit


def capture(system, trace, out):
    planner = system.policy.planner
    prune, predict = planner._prune_indices, planner_module._predict_batch_states
    act = system.behavior.act
    decisions, calls, completed, states = [], [], {}, []
    original_plan = type(planner).plan

    def record_plan(instance, *args, **kwargs):
        calls.append([])
        plan = original_plan(instance, *args, **kwargs)
        completed.setdefault(id(plan), calls.pop())
        return plan

    def predict_layer(*args, **kwargs):
        result = predict(*args, **kwargs)
        states.append(result[:, :6].copy())
        return result

    def observe_pruning(cost, first_action, actions, **kwargs):
        keep = prune(cost, first_action, actions, **kwargs)
        if len(states) != 1:
            raise AssertionError("expected one world prediction per layer")
        obs = states.pop()
        a, b = [first_action == v for v in (0, 1)]
        calls[-1].append(dict(gap=float(cost[b].min() - cost[a].min()),
                           separation=float(np.max(abs(obs[a].mean(0) - obs[b].mean(0))))))
        return keep

    def choose(*args, **kwargs):
        completed.clear()
        states.clear()
        action = act(*args, **kwargs)
        plan = system.policy.last_plan
        fact = dict(action=int(action), planned=plan is not None)
        if plan is not None:
            layers = completed[id(plan)]
            assert len(layers) == 6 and plan.first_action == action, (len(layers),plan.first_action,action)
            fact.update(gaps=[v["gap"] for v in layers],
                        separation=[v["separation"] for v in layers],
                        local=plan.components["local_action"],
                        max_pain=plan.components["max_pain"],
                        stage_bonus=plan.components["stage_bonus"])
        decisions.append(fact)
        return action

    with (patch.object(type(planner), "plan", record_plan),
          patch.object(planner, "_prune_indices", observe_pruning),
          patch.object(planner_module, "_predict_batch_states", predict_layer),
          patch.object(system.behavior, "act", choose)):
        rows, log = trace(system)
    for fact, r in zip(decisions, rows, strict=True):
        assert fact["action"] == r.action
        fact.update(episode=r.episode, step=r.step, executed=int(r.history[2]) if r.step >= 3 else 0,
                    before=r.obs.tolist(), after=r.next_obs.tolist(), terminal=r.signal.done)
    planned = [f for f in decisions if f["planned"]]
    out.update(epsilon=system.behavior.epsilon, steps=len(rows), searched=len(planned),
               search_actions=Counter(f["action"] for f in planned),
               exploration_actions=Counter(f["action"] for f in decisions if not f["planned"]),
               stage_changed=sum(f["local"] != f["action"] for f in planned),
               score_ties=[sum(f["gaps"][i] == 0 for f in planned) for i in range(6)],
               separate=[sum(f["separation"][i] > 1e-6 for f in planned) for i in range(6)],
               decisions=decisions)
    return rows, log


def run():
    trace, config = audit.trace_round, audit.SystemConfig
    out = dict(seed=12101, cap=240, history=5, horizon=6, round=4)
    rounds = []

    def configure(**kwargs):
        return config(**dict(kwargs, max_episode_steps=out["cap"], max_history=out["history"],
                             horizon=out["horizon"]))

    def inspect(system):
        rounds.append(system.behavior.epsilon)
        if len(rounds) < out["round"]:
            return trace(system)
        return capture(system, trace, out)

    with patch.object(audit, "SystemConfig", configure), patch.object(audit, "trace_round", inspect):
        report = audit.run(("Flappy", out["seed"], out["round"], None))
    root = Path("results/feedback_integrity/rule_context")
    models = json.loads((root / "flappy_concept_trace.json").read_text(encoding="utf8"))
    model, = [row for row in models if all(row[k] == out[k] for k in ("seed", "cap", "history", "horizon"))]
    assert model["counts"] == report["counts"]
    print({k: v for k, v in out.items() if k != "decisions"})
    (root / "flappy_decision_trace.json").write_text(
        json.dumps(out, allow_nan=False, indent=2, default=lambda x: x.item()), encoding="utf8")


if __name__ == "__main__":
    run()
