"""Replay the two proposals from the same pre-validation checkpoint on the R2 stream."""
from __future__ import annotations

from copy import deepcopy
import json
from statistics import mean

from core.self_growing.v4.checkpoint import _dec_streaming_agent, _enc_streaming_agent
from probes.self_growing.v4_foundations_comparison import _inputs, _OUT, prior, tasks


def replay(checkpoint, train, enable):
    data = deepcopy(checkpoint)
    data["kernel"]["config"]["enable_fair_review"] = enable
    ag = _dec_streaming_agent(data)
    study = ag.kernel.regulation.study
    live = "n16"
    fork = 64
    alternate = next(t.other for t in study.pending.values() if (t.source or {}).get("fork_id") == fork)
    expressions = dict(live=ag.graph.nodes[live].display(), alternate=alternate.display())
    private = None
    windows = []
    start = ag.kernel.step_clock
    n = ag.kernel.config.min_shadow_trials
    for w in range(2):
        rows = []
        for i in range(start + w*n, start + (w+1)*n):
            x, y = train[i]
            fr = ag.predict(x)
            shadow = fr.shadow_preds["y"]
            other = (shadow.get(private) if w else next(
                b for key, _, _, b, *_ in fr.study_forecasts
                if (study.pending[key].source or {}).get("fork_id") == fork))
            row = dict(step=i, actual=y, incumbent=fr.formal_preds["y"], live=shadow.get(live),
                       alternate=other, chosen=fr.chosen_nodes["y"])
            outcome = ag.settle(fr, y)
            row.update(promoted=outcome["promoted"], rejected=outcome["rejected"])
            rows.append(row)
        if not w:
            private = next(k for k, v in ag.kernel.retention.pending.items() if v["fork_id"] == fork)
        summary = {}
        for k, nid in (("incumbent", None), ("live", live), ("alternate", private)):
            valid = [r for r in rows if r[k] is not None]
            nd = ag.graph.nodes.get(nid)
            summary[k] = dict(n=len(valid),
                              mae=mean(abs(r[k] - r["actual"]) for r in valid) if valid else None,
                              wins=sum(abs(r[k]-r["actual"]) < abs(r["incumbent"]-r["actual"]) for r in valid),
                              entity=nid, status=nd.status if nd else None,
                              shadow_trials=nd.shadow_trials if nd else None)
        windows.append(dict(summary=summary, rows=rows))
    return dict(expressions=expressions, windows=windows)


def main():
    seed = 10
    train, _ = _inputs(seed)
    agent = tasks.UnifiedSelfGrowingAgent(
        ["a", "b", "op_0", "op_1", "op_2", "op_3"], ("y",),
        max_history=200, seed=seed, stream=f"r2_mix_cold_{seed}",
        plasticity_config=tasks.SelfPlasticityConfig(seed=seed), **prior._COMMON, **prior._MODES["2"])
    for x, y in train[:91]:
        agent.settle(agent.predict(x), y)
    checkpoint = _enc_streaming_agent(agent)
    runs = {name: replay(checkpoint, train, enabled) for name, enabled in (("baseline", False), ("fair", True))}
    before, after = (runs[k]["windows"][0]["rows"] for k in ("baseline", "fair"))
    assert all(a[k] == b[k] for a, b in zip(before, after) for k in ("live", "alternate", "incumbent", "actual"))
    _OUT.mkdir(parents=True, exist_ok=True)
    (_OUT / "v4_foundations_trace.json").write_text(json.dumps(
        dict(seed=seed, first_step=91, common_first_window=True, runs=runs),
        indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    for name, result in runs.items():
        for w in result["windows"]:
            print(name, w["summary"])


if __name__ == "__main__":
    main()
