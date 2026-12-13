"""Score the same frozen partitions at different lags on the recorded path.

Only the target spans multiple frames. The action and stage are known at
the start, and the later actions are whatever actually happened. This
does not estimate the consequences of unchosen actions.
"""
import argparse
from collections import Counter, defaultdict
from copy import copy
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from core.arch import Signal, StageBridge, Transition
from core.arch.stage_partition import StagePartitionMemory, samples
from probes.stage_demand_lifetime import fit


def complete(rows, after=None):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row.episode].append(row)
    return samples(grouped, after)


def targets(rows, lag):
    # samples() has already removed terminal transitions and gapped starts.
    return [replace(start, next_obs=end.next_obs)
            for start, end in zip(rows, rows[lag-1:])
            if start.episode == end.episode]


class SourceLabels:
    """Freeze on immediate observations before changing target offsets."""
    def __init__(self, detector, bridge, *batches):
        self.keys = {}
        for rows in batches:
            for row, key in zip(rows, detector.labels(bridge, rows)):
                index = row.episode, row.step
                assert index not in self.keys
                self.keys[index] = key

    def labels(self, bridge, rows):
        return [self.keys[r.episode, r.step] for r in rows]


def crossings(bridge, partition, rows, sources):
    """Count real cuts even when the next segment has the same source."""
    detector = copy(bridge)
    partition.install(detector)
    counts, after, patterns = Counter(), Counter(), Counter()
    episode = None
    for row, (_, source) in zip(rows, sources.labels(bridge, rows)):
        if episode != row.episode:
            episode, last = row.episode, None
        tags = detector._detect_signals(row.obs, row.next_obs, row.signal)
        hits = detector._gate_cut_signals(tags, row.step, last)
        if hits:
            last = row.step
            counts["cuts"] += 1
            counts["same_source"] += int(source == hits[0])
            counts["simultaneous"] += int(len(hits) > 1)
            after[hits[0]] += 1
            patterns[",".join(hits)] += 1
        counts["rows"] += 1
        counts["initial_label"] += int(source == "start")
    return dict(counts=counts, destinations=after, patterns=patterns)


def audit(path, replay_current=False):
    trace = json.loads(path.read_bytes())
    memory = json.loads(path.with_name("memory.json").read_bytes())
    options = dict(reward_mode="first", action_contrast=True,
                   partition_memory=True, rule_memory="rule_memory" in trace["rounds"][0])
    if replay_current:
        # Rebuild reference decisions on an older archive without overwriting it.
        reference_bridge = StageBridge(**options)
        for i, block in enumerate(trace["rounds"], 1):
            fit(memory, i*500, 2000, reference_bridge)
            block["partition_memory"] = reference_bridge.partition_memory.report.copy()
    bridge = StageBridge(**options)
    decisions = []
    checks = {}
    for i, current in enumerate(trace["rounds"][:-1], 1):
        stop = i * 500
        _, rows = fit(memory, stop, 2000, bridge)
        pm = bridge.partition_memory
        assert pm.report == current["partition_memory"]
        if pm.candidate is None:
            continue
        reference = trace["rounds"][i]["partition_memory"]
        assert pm.candidate.schema == reference["tested"]
        train = complete(rows)
        # Same next collection as online comparison, with no subsequent refit.
        fresh = complete([Transition(np.array(f["before"]), f["action"], np.array(f["after"]),
                                     Signal(done=f["done"]), f["episode"], f["step"])
                          for f in memory["frames"][stop:stop+500]], pm.last_episode)
        left, right = (SourceLabels(p, bridge, train, fresh) for p in (pm.live, pm.candidate))
        scores = {}
        # The one-step trial controls when all horizons start a new comparison.
        # Reuse the original fits and accumulated episode statistics while pending.
        if pm.report["status"] != "insufficient":
            checks.clear()
        for lag in (1, 4, 8, 16, 32):
            check = checks.setdefault(lag, StagePartitionMemory())
            check.report = {}
            check.live, check.candidate = left, right
            if pm.report["status"] != "insufficient":
                check.forecasts = check._train(bridge, targets(train, lag))
            outcome = check._compare(bridge, targets(fresh, lag))
            scores[lag] = dict(status=outcome, **check.report)
            if lag == 1:
                for key, value in scores[lag].items():
                    assert reference[key] == value, (path, i, key, reference[key], value)
        decisions.append(dict(task=trace["task"], seed=trace["seed"], tested_at=i+1,
                              live=sorted(pm.live.admitted), candidate=sorted(pm.candidate.admitted),
                              live_crossings=crossings(bridge, pm.live, fresh, left),
                              candidate_crossings=crossings(bridge, pm.candidate, fresh, right),
                              scores=scores))
    return decisions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--replay-current", action="store_true",
                        help="Recompute online decisions from archived training frames")
    args = parser.parse_args()
    cases = [d for path in sorted(args.root.glob("*/*/trace.json"))
             for d in audit(path, args.replay_current)]
    if not cases:
        raise ValueError("No partition trials found")
    filename = "partition_horizon_current.json" if args.replay_current else "partition_horizon.json"
    (args.root / filename).write_text(json.dumps(cases, indent=2), encoding="utf8")
    print(len(cases), "partition trials verified")
