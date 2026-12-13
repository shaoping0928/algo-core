"""Reproduce and decompose the first actual training fork, without alternative actions."""
import argparse
import json
from pathlib import Path

from probes.architecture_learning_trace import trace_system, expression
from probes.report_stage_entry import first_fork


def replay(root, seed):
    def read(mode):
        return json.loads((root / mode / str(seed) / "report.json").read_bytes())
    reference = read("explore")
    fork = first_fork(read("adaptive"), reference)
    output = root / "explore" / str(seed) / "first_fork.json"
    if "index" not in fork:
        report = dict(fork=fork, identical_actions=True)
        output.write_text(json.dumps(report, indent=2), encoding="utf8")
        print(json.dumps(report))
        return
    index = fork["index"]
    system = trace_system(reference["task"], seed, joint=True, entry_mode="explore")
    advisor, cfg = system.entry_advisor, system.config
    original = advisor.record
    report = dict(fork=fork)

    def record(rank, update, actions, best, *, blocked=None):
        original(rank, update, actions, best, blocked=blocked)
        if len(system.experience_tree.frames) != index:
            return
        bonus = advisor._exploration
        plain, credit = rank + update, rank + bonus
        chosen = [int(v.argmin()) for v in (plain, credit, rank)]
        report["actions"] = [int(actions[j]) for j in chosen]
        report["paths"] = [dict(slot=j, first=int(actions[j]), initial=float(plain[j]),
                                prediction=float(update[j]-bonus[j]), exploration=float(bonus[j]),
                                adjusted=float(rank[j])) for j in dict.fromkeys(chosen)]
        report["sources"] = {}
        for src, (model, values) in advisor.rules.items():
            trial = advisor.trial
            block, col = divmod(model.expanded.column - 4*trial.detector._obs_dim, len(trial.graph.roots))
            state = advisor.book.rules[src]
            report["sources"][src] = dict(credit=state.weight, visits=state.visits,
                                           term=expression(trial.graph, trial.graph.roots[col]),
                                           previous=bool(block), labels=model.labels, values=values.tolist())

    advisor.record = record
    rows = []
    for i, ref in enumerate(reference["rounds"]):
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        n = min(cfg.steps_per_round, index + 1 - len(system.experience_tree.frames))
        batch = system.collect_round(n)
        assert [int(r.action) for r in batch] == ref["actions"][:n]
        if len(system.experience_tree.frames) == index+1:
            break
        rows = (rows + batch)[-cfg.replay_size:]
        system.fit(rows)
    assert report["actions"][-1] == fork["actions"][1]
    output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("seed", type=int)
    args = p.parse_args()
    replay(args.root, args.seed)
