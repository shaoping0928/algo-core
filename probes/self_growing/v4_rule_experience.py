"""Replay the archived R2 recombination arm with rule experience in shadow.

python -m probes.self_growing.v4_rule_experience --workers 16
Use --seeds 12 22 --arms cold base_core_passive for a subset. Path evidence
is training-only. Held-out previews contribute only the public direct calls.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import hashlib
import json
from math import isclose
import multiprocessing
import os
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from core.self_growing.v4.research_forecast import ResearchForecast
from core.self_growing.v4.rule_experience import PathStats
from probes.self_growing import v4_branch_comparison as branch
from probes.self_growing import v4_foundations_comparison as bench


_CHECKS = ("trace_sha256", "mae_full", "exact_full", "cost_full", "limits", "n_train", "n_eval")


def _verify_window(graph):
    """Compare the tree's disjoint cover with the same raw single-port window."""
    raw = PathStats.combine(PathStats.of(f) for frame in graph.history for f in frame.rules)
    tree = {row.key: row for row in graph.experience.rule_window("y")}
    if set(tree) != {r.key for r in raw}:
        raise RuntimeError("Tree dropped or invented a rule version, path or shadow status")
    for r in raw:
        other = tree[r.key]
        if (any(getattr(r, k) != getattr(other, k)
                for k in ("n", "direct", "assisted", "upstream", "historical_only"))
                or any(not isclose(getattr(r, k), getattr(other, k), abs_tol=1e-9, rel_tol=1e-12)
                       for k in ("residual_sum", "loss_sum", "formal_sum", "baseline_sum"))):
            raise RuntimeError(f"Tree differs from raw window at {r.key}")
    return dict(frames=len(graph.history), groups=len(tree), facts=sum(r.n for r in raw))


def _paths(groups):
    rows = []
    for (role, path), facts in groups.items():
        first = facts[0]
        rows.append(dict(role=role, path=path, n=len(facts),
                         mae=mean(f.loss for f in facts), residual=mean(f.residual for f in facts),
                         formal_mae=mean(f.formal_loss for f in facts),
                         baseline_mae=mean(f.baseline_loss for f in facts),
                         consumers=Counter(n for f in facts for n in f.consumers),
                         example=dict(step=first.run.step, deps=first.run.deps,
                                      prediction=first.run.prediction, residual=first.residual)))
    return rows


class _ForecastCheck:
    """Probe only. Can we separate proposal incidence from subsequent quality?

    Freeze every competitor before search. An immediate label applies to
    incidence only. Even a pending rule was issued. Its quality stays unknown.
    """
    def __init__(self, memory):
        self.heads = {name: ResearchForecast(memory.forecast.capacity)
                      for name in ("issued", "pooled_no_path", "quality", "quality_no_path")}
        self.pending = {}
        self.sums = Counter()
        self._prepare, self._bind, self._finish = memory.prepare, memory.bind, memory._finish
        self.memory = memory
        memory.prepare, memory.bind, memory._finish = self.prepare, self.bind, self.finish

    def prepare(self, graph, port, actions, step, context):
        tickets = self._prepare(graph, port, actions, step, context)
        self.current = {}
        for kind, ticket in tickets.items():
            full = ticket["context"]
            # The final five scalars come from the last realized path.
            self.current[kind] = {
                name: head.issue(port, kind, full[:-5] if name.endswith("_no_path") else full, step)
                for name, head in self.heads.items()}
        return tickets

    def bind(self, ticket, node, cost):
        offers = self.current[ticket["kind"]]
        self.heads["issued"].settle(offers["issued"], float(node is not None))
        self.pending[None if node is None else node.node_id] = offers
        self._bind(ticket, node, cost)

    def finish(self, row, outcome, step):
        self._finish(row, outcome, step)
        value = self.memory.recent[-1]["actual"]
        offers = self.pending.pop(row["node"])
        self.heads["pooled_no_path"].settle(offers["pooled_no_path"], value)
        if outcome == "observed":
            for name in ("quality", "quality_no_path"):
                self.heads[name].settle(offers[name], value)
            self.sums["abs"] += abs(value)
            self.sums["square"] += value ** 2
            self.sums["positive"] += int(value > 0)
            self.sums["negative"] += int(value < 0)

    def report(self):
        scores = {k: head.summary()["overall"] for k, head in self.heads.items()}
        ref = self.memory.summary()
        if (scores["issued"]["n"] != ref["observed"] + ref["empty"] + ref["pending"] + ref["censored"]
                or scores["quality"]["n"] != ref["observed"]
                or scores["pooled_no_path"]["n"] != ref["observed"] + ref["empty"]):
            raise RuntimeError("Inconsistent research outcomes")
        return dict(**scores, sums=dict(self.sums))


class _Trace(branch._Trace):
    def __init__(self, agent):
        super().__init__(agent)
        self.roles = Counter()
        self.paths = defaultdict(lambda: defaultdict(list))
        self.receipts = {}
        self.snapshot = None
        self.check = _ForecastCheck(agent.kernel.research)

    def settle(self, fr, y):
        result = super().settle(fr, y)
        frame = self.agent.graph.history[-1]
        if frame.step != fr.step or len(frame.rules) != len(fr.rule_runs):
            raise RuntimeError("Missing or duplicated single-port rule history")
        for f in frame.rules:
            self.roles[f.role] += 1
            if f.run.node in self.rules:
                self.paths[f.run.node][f.role, f.run.path].append(f)
        research = self.agent.kernel.research
        if self.rules:
            for record in research.recent:
                if record["node"] in self.rules:
                    self.receipts[record["node"]] = dict(record)
        if self.n_train == self.train_steps:
            self.snapshot = research.summary(), _verify_window(self.agent.graph)
        return result

    def export(self, entry):
        result = super().export(entry)
        if self.snapshot != (self.agent.kernel.research.summary(), _verify_window(self.agent.graph)):
            raise RuntimeError("Held-out preview changed rule experience")
        research, window = self.snapshot
        rules = {}
        for nid, data in self.rules.items():
            paths = _paths(self.paths[nid])
            for role in ("direct", "assisted"):
                count = sum(p["n"] for p in paths if p["role"] == role)
                if count != data["calls"]["train_" + role]:
                    raise RuntimeError(f"Formal use mismatch at {nid}/{role}")
            # The old upstream count includes unchosen arms of a select.
            # Only the path observations below track actual data flow.
            rules[nid] = dict(step=data["step"], expr=data["expr"], sides=data["sides"],
                              events=data["events"], paths=paths, research=self.receipts.get(nid),
                              eval_direct=data["calls"]["eval_direct"],
                              eval_assisted=data["calls"]["eval_assisted"])
        return dict({k: result[k] for k in _CHECKS}, roles=self.roles, window=window,
                    research=research, rules=rules, diagnostics=self.check.report())


def _run(seed, arm, snapshot):
    cfg = replace(bench._config("all"), enable_split_recombination=True, enable_rule_experience=True)
    with patch.object(bench, "_Trace", _Trace), patch.object(bench, "_config", lambda _: cfg):
        return bench._run(seed, arm, "all", snapshot)


def _sources():
    here = Path(__file__).resolve()
    return {**branch._sources(), here.relative_to(bench.tasks.ROOT).as_posix():
            hashlib.sha256(here.read_bytes()).hexdigest()}


def _summary(runs):
    """Pool by attempt. Resample training seeds with all their arms together."""
    np = bench.np
    samples = np.random.default_rng(32).integers(0, len(runs), size=(20000, len(runs)))
    rows = [row for arms in runs.values() for row in arms.values()]
    totals = {k: sum(row["research"][k] for row in rows) for k in ("observed", "empty", "pending", "censored")}
    totals["roles"] = sum((Counter(r["roles"]) for r in rows), Counter())
    totals["mae_full"] = mean(r["mae_full"] for r in rows)
    def scores(r):
        return dict(overall=r["research"]["forecast"]["overall"], **r["research"]["outcomes"],
                    **{k: v for k, v in r["diagnostics"].items() if k != "sums"})
    by_seed = [[scores(row) for row in arms.values()] for arms in runs.values()]
    stats = {}
    def paired(left, right, metric, ref):
        d = np.array([[sum((r[left][metric] - r[right][ref]) * r[left]["n"] for r in group),
                       sum(r[left]["n"] for r in group)] for group in by_seed])
        totals = d[samples].sum(axis=1)
        keep = totals[:, 1] > 0
        if not keep.any():
            return None
        ci = np.quantile(totals[keep, 0] / totals[keep, 1], [.025, .975]).tolist()
        return dict(delta=float(d[:, 0].sum() / d[:, 1].sum()), interval=ci)
    for name in scores(rows[0]):
        values = [s[name] for arm in by_seed for s in arm]
        n = sum(s["n"] for s in values)
        stats[name] = dict(n=n, covered=sum(s["covered"] for s in values))
        for metric in ("mae", "mse"):
            for key in (metric, "kind_" + metric, "mean_" + metric):
                stats[name][key] = sum(s[key] * s["n"] for s in values) / n if n else None
            stats[name][metric + "_minus_kind"] = paired(name, name, metric, "kind_" + metric)
    changes = {a + "_minus_" + b: {m: paired(a, b, m, m) for m in ("mae", "mse")}
               for a, b in (("quality", "observed"), ("overall", "pooled_no_path"),
                             ("quality", "quality_no_path"))}
    totals["effects"] = sum((Counter(r["diagnostics"]["sums"]) for r in rows), Counter())
    return dict(totals=totals, scores=stats, paired=changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(branch._GROUPS["combined"]))
    parser.add_argument("--arms", nargs="+", choices=bench._ARMS, default=list(bench._ARMS))
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=16)
    parser.add_argument("--output", type=Path, default=bench._OUT / "v4_rule_experience.json")
    args = parser.parse_args()
    if any(len(set(v)) != len(v) for v in (args.seeds, args.arms)):
        parser.error("Use distinct seeds and arms")
    os.environ.update(PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    source = bench._OUT / "v4_branch_comparison.json"
    if args.output.resolve() == source.resolve():
        parser.error("Cannot overwrite the reference")
    archive = source.read_bytes()
    prior = json.loads(archive)
    if any(str(s) not in prior["runs"] for s in args.seeds):
        parser.error("Seeds must occur in the archived comparison")
    snapshot = bench.tasks._core_snapshot(bench.tasks._load_base_core())
    core_hash = hashlib.sha256(snapshot).hexdigest()
    data_hash = hashlib.sha256(bench.tasks.MATH_OP_PATH.read_bytes()).hexdigest()
    if (core_hash, data_hash) != (prior["core_sha256"], prior["data_sha256"]):
        raise RuntimeError("Changed learned core or input data")
    hashes = _sources()
    runs = {s: {a: None for a in args.arms} for s in args.seeds}
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {pool.submit(_run, s, a, snapshot): (s, a) for s in args.seeds for a in args.arms}
        for i, job in enumerate(as_completed(jobs), 1):
            seed, arm = jobs[job]
            row = runs[seed][arm] = job.result()
            ref = prior["runs"][str(seed)][arm]["recombine"]
            changed = [k for k in _CHECKS if row[k] != ref[k]]
            if set(row["rules"]) != set(ref["recombination"]["rules"]):
                changed.append("recombined_rules")
            if changed:
                raise RuntimeError(f"Archived replay mismatch at {seed}/{arm}: {changed}")
            print(f"{i}/{len(jobs)} {seed} {arm} matched, {len(row['rules'])} recombinations", flush=True)
    if _sources() != hashes:
        raise RuntimeError("Source changed during replay")
    verified = dict(matched=len(jobs), fields=_CHECKS, reference=source.name, mode="recombine",
                    reference_sha256=hashlib.sha256(archive).hexdigest())
    report = dict(seeds=args.seeds, arms=args.arms, enable_split_recombination=True, enable_rule_experience=True,
                  core_sha256=core_hash, data_sha256=data_hash, source_sha256=hashes,
                  verification=verified, summary=_summary(runs), runs=runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf8")
    print(verified)


if __name__ == "__main__":
    main()
