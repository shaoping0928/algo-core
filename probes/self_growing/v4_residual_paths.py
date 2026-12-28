"""Independently check default F3 payments against expression inputs in four old cases.

Run with python -m probes.self_growing.v4_residual_paths. This probes the
accounting mechanism, not generalization. The four examples were selected
because each originally promoted a recombined branch.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import os
from unittest.mock import patch

from core.self_growing.operators import default_atomic_seed
from probes.self_growing import v4_foundations_comparison as bench

_SELECT = default_atomic_seed()["select"].fn


def inputs(expr, values):
    if expr.kind == "var":
        yield expr.value
    elif expr.kind == "call":
        args = expr.args
        if expr.value == "select":
            gate = args[0].eval_dict(values)
            if gate is None:
                raise ValueError("unresolved gate")
            args = (args[0], args[int(_SELECT(gate, 1., 2.))])
        for child in args:
            yield from inputs(child, values)


def reached(nodes, root, values):
    """Separate interpreter, without reading the Tape's output path receipt."""
    todo, seen = [root], set()
    while todo:
        nid = todo.pop()
        if nid in seen or nid not in nodes:
            continue
        node = nodes[nid]
        if node.stateful or not node.expr_tree:
            return None
        seen.add(nid)
        try:
            todo.extend(inputs(node.expr_tree, values))
        except ValueError:
            return None
    return seen


class Trace(bench._Trace):
    def __init__(self, agent):
        super().__init__(agent)
        self.rows = []
        self.unknown = 0

    def settle(self, fr, y):
        nodes = dict(self.agent.graph.nodes)
        before = {k: n.royalty_gain for k, n in nodes.items()}
        result = super().settle(fr, y)
        paid = {k: n.royalty_gain - before[k] for k, n in nodes.items() if n.royalty_gain > before[k]}
        if not paid or fr.chosen_memory_hits["y"] is not None:
            return result
        nid = fr.chosen_nodes["y"]
        active = reached(nodes, nid, fr.node_values)
        if active is None:
            self.unknown += 1
        else:
            self.rows.append(dict(step=fr.step, chosen=nid, expr=nodes[nid].display(),
                                  y=y, formal=fr.formal_preds["y"], reached=sorted(active),
                                  paid=paid, unreached=sorted(set(paid) - active)))
        return result

    def export(self, entry):
        return dict(**super().export(entry), audit=self.rows, unknown=self.unknown)


def run(case):
    s, a = case
    snapshot = bench.tasks._core_snapshot(bench.tasks._load_base_core())
    cfg = replace(bench._config("all"), enable_split_recombination=True, enable_rule_experience=True)
    with patch.object(bench, "_Trace", Trace), patch.object(bench, "_config", lambda _: cfg):
        out = bench._run(s, a, "all", snapshot)
    rows = out["audit"]
    return dict(seed=s, arm=a, n=len(rows), unknown=out["unknown"],
                unreached=sum(bool(r["unreached"]) for r in rows), rows=rows)


if __name__ == "__main__":
    os.environ.update(PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with ProcessPoolExecutor(max_workers=4) as pool:
        reports = list(pool.map(run, [(11, "base_core"), (12, "cold"),
                                      (22, "base_core_passive"), (24, "base_core")]))
    dest = bench._OUT / "v4_residual_paths.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(reports, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    for row in reports:
        print(row["seed"], row["n"], row["unknown"], row["unreached"])
    if any(r["unreached"] or not r["n"] for r in reports):
        raise RuntimeError("Unwitnessed credit or no checkable events")
