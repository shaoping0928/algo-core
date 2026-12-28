"""Replay real R2 training choices in private editors. Never award a fork credit."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from unittest.mock import patch

from core.self_growing.v4.edit_fork import fork_edit
from probes.self_growing.v4_study_trace import KNOBS, tasks

ROOT = tasks.ROOT / "results/self_growing"


def _result(pair):
    kind, node = pair
    if node is None:
        return kind, None
    return kind, (node.display() if hasattr(node, "display") else node.format())


def _attach(agent, recorded):
    editor = agent.editor
    real_compare = editor.control_provider
    real_edit = editor.maybe_edit_port
    real_settle = agent.settle
    out = []
    kwargs = {}
    waiting = []
    horizon = agent.kernel.config.min_shadow_trials

    def settle(fr, target, **options):
        # Issued in earlier edits only. Reuse the factual pre-outcome inputs,
        # including already computed upstream nodes, without advancing either fork.
        unfinished = []
        for node, errors in waiting:
            if node is None:
                y_hat = fr.formal_preds["y"]
            elif agent.graph.all_deps_available(node, fr.node_values):
                y_hat, _ = agent.graph.evaluate_node_forward(node, fr.node_values)
            else:
                y_hat = None
            errors.append(None if y_hat is None else abs(float(target) - y_hat))
            if len(errors) < horizon:
                unfinished.append((node, errors))
        waiting[:] = unfinished
        return real_settle(fr, target, **options)

    def compare(port):
        plan = real_compare(port)
        row = recorded[len(out)]
        assert row["tick"] == agent.kernel.step_clock
        ceiling = editor.activity.config.trial_budget

        def to_controls(values):
            switches = {k: int(x) for k, x in zip(KNOBS[:-1], values)}
            return dict(switches, trial_budget=round(ceiling * values[-1]))

        assert plan == to_controls(row["variant" if row["switched"] else "current"])

        def fork(values):
            action, node, cost = fork_edit(editor, port, values, kwargs)
            record = dict(result=_result((action, node)), cost=cost)
            if node is None or getattr(node, "stateful", True):
                # A missing proposal keeps the live forecast. Do not substitute
                # it for an unmeasured memory policy or stateful program.
                return record
            errors = []
            waiting.append((node, errors))
            record.update(errors=errors, raw_only=set(node.deps) <= set(agent.graph.input_names))
            return record

        alt = to_controls(row["current" if row["switched"] else "variant"])
        out.append(dict(tick=row["tick"], changed=[k for k in plan if plan[k] != alt[k]],
                        incumbent=fork(plan), variant=fork(alt)))
        waiting.append((None, out[-1].setdefault("live_errors", [])))
        return plan

    def edit(port, **kw):
        nonlocal kwargs
        kwargs = kw
        index = len(out)
        result = real_edit(port, **kw)
        if len(out) > index:
            assert _result(result) == out[-1]["incumbent"]["result"]
        return result

    editor.control_provider, editor.maybe_edit_port, agent.settle = compare, edit, settle
    return out


def _run(seed):
    trace = json.loads((ROOT / "v4_study_trace.json").read_text(encoding="utf8"))
    factory = tasks.UnifiedSelfGrowingAgent
    rows = {}

    def observed(*args, **kwargs):
        ag = factory(*args, **kwargs, enable_paired_study=False)
        if kwargs["stream"].startswith("r2_mix_"):
            arm = kwargs["stream"].removeprefix("r2_mix_").removesuffix("_" + str(seed))
            key = f"mixed/{seed}/{arm}"
            rows[key] = _attach(ag, trace["runs"][key]["comparisons"])
        return ag

    with patch.object(tasks, "UnifiedSelfGrowingAgent", observed):
        results = tasks.run_r2_math_op_induction(tasks._load_base_core(), (seed,), enable_regulation=True)
    for key, values in rows.items():
        record = trace["runs"][key]
        assert len(values) == len(record["comparisons"])
        metrics = results["mixed_4op"]["per_seed"][key.split("/")[-1]][0]
        for k in ("cost", "test_mae","internal"):
            assert metrics[k] == record["observed"][k]
    return rows


def summarize(rows):
    stats = Counter()
    for row in rows:
        a, b = row["incumbent"], row["variant"]
        x, y = a["result"][1], b["result"][1]
        stats["tried"] += 1
        stats["distinct"] += int(bool(row["changed"]))
        stats["changed_edit"] += int(a["result"][0] != b["result"][0])
        stats["changed_cost"] += int(abs(a["cost"] - b["cost"]) > 1e-9)
        stats["changed_proposal"] += int(x != y)
        stats["new"] += int(x is None and y is not None)
        stats["lost"] += int(x is not None and y is None)
        stats["both_empty"] += int(x is None and y is None)
        if x != y:
            left = a.get("errors", []) if x is not None else row["live_errors"]
            right = b.get("errors", []) if y is not None else row["live_errors"]
            if len(left) == len(right) == tasks.UnifiedKernelConfig().min_shadow_trials and (
                    None not in left and None not in right):
                group = "new" if x is None else ("lost" if y is None else "different")
                stats[group + "_evaluated"] += 1
                stats[group + "_variant_wins"] += int(sum(right) < sum(left))
                stats[group + "_ties"] += int(sum(right) == sum(left))
    return dict(stats)


if __name__ == "__main__":
    runs = {}
    with ProcessPoolExecutor(2) as pool:
        for result in pool.map(_run, (10, 11)):
            runs.update(result)
    stats = {k: summarize(rows) for k, rows in runs.items()}
    stats["total"] = summarize(r for rows in runs.values() for r in rows)
    print(stats)
    (ROOT / "v4_study_forks.json").write_text(json.dumps(dict(stats=stats, runs=runs), indent=1),
                                              encoding="utf8")
