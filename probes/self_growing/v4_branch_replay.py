"""Compare split variants on identical recorded inputs, never feeding back shadow answers."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from core.self_growing.v4.edit_fork import _fork
from probes.self_growing import v4_split_contests as contests
from probes.self_growing.v4_contest_outcomes import paired_cases

bench = contests.bench


class _Replay(contests._ContestTrace):
    def _branch(self, port, **options):
        if options.get("split_hint") is None:
            return super()._branch(port, **options)
        # Re-run a single edit with the same history, proposals, RNG and scheduler.
        # The fork has no decision authority, rollout state or credit on the stream.
        other = _fork(self.editor, port)
        other.kernel.config = replace(other.kernel.config, enable_split_recombination=True)
        recombine = other._recombine_split
        variants = contests._variants
        programs = {}

        def observe(*args, **kwargs):
            expr, spent = recombine(*args, **kwargs)
            programs["recombined"] = expr
            return expr, spent

        def include(*args, **kwargs):
            models, n = variants(*args, **kwargs)
            models.update(programs)
            return models, n

        other._recombine_split = observe
        other._edit_branch(port, **options)
        start = len(self.cases)
        with patch.object(contests, "_variants", include):
            result = super()._branch(port, **options)
        if len(self.cases) == start:
            return result
        row = self.cases[-1]
        facts = []
        for editor in (self.editor, other):
            ledger = editor.kernel.ledger
            facts.append(next(ledger.records[k].details for k in reversed(ledger.ordered_refs)
                              if ledger.records[k].kind == "branch"))
        old, new = facts
        saved, used = new.get("recombination_saved", 0), new.get("recombination_trials", 0)
        if not (0 <= used <= saved and old["trials"] - saved + used == new["trials"]):
            raise AssertionError((row["step"], old, new))
        row["audit"] = dict(old=old["trials"], new=new["trials"], saved=saved, used=used,
                            sides=new.get("recombination_sides"), cached=new.get("recombination_cached"),
                            selected=bool(new.get("recombination_selected")))
        return result


def _run(args):
    seed, arm, snapshot, ref = args
    with patch.object(bench, "_Trace", _Replay):
        result = bench._run(seed, arm, "all", snapshot)
    for k in ("trace_sha256", "limits", "mae_full", "cost_full", "n_train", "n_eval"):
        if result[k] != ref[k]:
            raise AssertionError((seed, arm, k))
    if len(result["contests"]) != ref["residual_split"].get("residual_compared", 0):
        raise AssertionError("Missing public contest")
    return dict(seed=seed, arm=arm, contests=result["contests"])


def _summary(runs, disjoint=False):
    keys = ("parent", "residual", "free_leaves", "recombined", "ordinary", "formal")
    horizon = bench.tasks.UnifiedKernelConfig().min_shadow_trials
    count = 2 * horizon
    # Filter before choosing disjoint intervals so a missing program cannot
    # displace a complete one. No labels participate in this selection.
    available = [dict(r, contests=[c for c in r["contests"]
                    if all(row["forecasts"].get("recombined") is not None for row in c["future"][:count])])
                 for r in runs]
    rows = list(paired_cases(available, horizon=horizon, disjoint=disjoint))
    errors = [{k: [mean(abs(r["forecasts"][k] - r["actual"]) for r in window)
                   for window in (f[:horizon], f[horizon:])] for k in keys}
              for _, _, f in rows]
    if not rows:
        return dict(n=0)
    wins = {}
    for key in ("residual", "free_leaves", "recombined"):
        both = [i for i, e in enumerate(errors)
                if all(e[key][t] < min(e[k][t] for k in ("parent", "ordinary", "formal"))
                       for t in (0, 1))]
        wins[key] = dict(both=len(both), also_passed=[rows[i][0] for i in both
                          if rows[i][1][key]["passes_error"]])
    return dict(n=len(rows), mae={k: mean(mean(e[k]) for e in errors) for k in keys}, wins=wins)


def _sources():
    return {**contests._sources(), **{p.relative_to(bench.tasks.ROOT).as_posix():
            hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__).resolve(), Path(__file__).with_name("v4_contest_outcomes.py").resolve())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    os.environ.update(PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    snapshot = bench.tasks._core_snapshot(bench.tasks._load_base_core())
    refs = json.loads((bench._OUT / "v4_evidence_adopted.json").read_text("utf8"))
    hashes = _sources()
    jobs = [(s, a, snapshot, refs["runs"][str(s)][a]["all"])
            for s in range(10, 26) for a in bench._ARMS]
    runs = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r in pool.map(_run, jobs):
            runs.append(r)
            print(len(runs), r["seed"], r["arm"], flush=True)
    if hashes != _sources():
        raise RuntimeError("Sources changed during replay")
    audits = [c["audit"] for r in runs for c in r["contests"]]
    summary = dict(competitions=len(audits), trials={k: sum(a[k] for a in audits)
                   for k in ("old", "new", "saved", "used", "selected")},
                   common=_summary(runs), disjoint=_summary(runs, True))
    print(summary)
    (bench._OUT / "v4_branch_replay.json").write_text(json.dumps(
        dict(summary=summary, runs=runs, source_sha256=hashes), allow_nan=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
