"""Replay identity-encoded observations with and without historical re-segmentation.

Run with python -m probes.audit_duration_reuse. Only completed successors
enter the paired error comparison. No simulated actions or value labels.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

from core.arch.experience_tree import ExperienceTree
from core.arch.stage_bridge import StageBridge
from core.arch.types import Signal, Transition


def audit(frames, batch_size=500, window=2000):
    bridge = StageBridge()
    original, indexed = ExperienceTree(duration_probe=True), ExperienceTree(duration_probe=True)
    recent = []
    evidence = []
    for offset in range(0, len(frames), batch_size):
        schema = bridge.cut_schema()
        for f in frames[offset:offset + batch_size]:
            if not f["step"]:
                original.truncate()
                indexed.truncate()
                bridge.begin_episode()
            row = Transition(np.asarray(f["before"]), f["action"], np.asarray(f["after"]),
                             Signal(done=f["done"]), f["episode"], f["step"])
            hits = bridge.observe_step(row.obs, row.next_obs, row.signal, f["done"],
                                       action=row.action)
            for tree in (original, indexed):
                tree.append(row, schema=schema, cut=hits[0] if hits else None)
            if hits and not f["done"]:
                p = indexed.passages[-1]
                support = len(indexed.duration_spans.get(p.source, {}).get(p.target, ()))
                evidence.append((p, original.passages[-1], support))
            recent.append(row)
        recent = recent[-window:]
        bridge.fit(recent)
        if bridge.memory is not None and len(recent) >= 8:
            indexed.index_duration_spans(bridge.cut_schema(), bridge.memory.segments, recent)
    original.truncate()
    indexed.truncate()
    assert original.transitions == indexed.transitions
    assert original.outcomes == indexed.outcomes
    traces = []
    for p, prior, support in evidence:
        if prior.duration_forecast is not None:
            assert p.duration_forecast == prior.duration_forecast
        traces.append(dict(frame=p.stop, source=p.source, target=p.target, replay_pool=support,
                           added=prior.duration_forecast is None and p.duration_forecast is not None,
                           forecast=p.duration_forecast))
    added = [r["forecast"] for r in traces if r["added"]]
    settled = [r for r in added if "observed" in r]
    return dict(cuts=Counter(r["target"] for r in traces),
                original=sum(p.duration_forecast is not None for p in original.passages),
                added=len(added), scored=len(settled),
                mae=mean(abs(r["error"]) for r in settled) if settled else None,
                mean_only_mae=mean(abs(r["observed"] - r["baseline"]) for r in settled)
                if settled else None, traces=traces)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/learning_trace_feedback"))
    parser.add_argument("--out", type=Path, default=Path("results/role_audit/reindex"))
    args = parser.parse_args()
    paths = sorted(args.root.glob("*/memory.json"))
    if not paths:
        parser.error(f"no saved traces under {args.root}")
    args.out.mkdir(parents=True, exist_ok=True)
    for path in paths:
        result = audit(json.loads(path.read_text(encoding="utf8"))["frames"])
        dest = args.out / (path.parent.name + "_paired.json")
        dest.write_text(json.dumps(result, indent=2), encoding="utf8")
        print(path.parent.name, {k: v for k, v in result.items() if k != "traces"})
