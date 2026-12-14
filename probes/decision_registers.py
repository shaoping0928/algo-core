"""Train on real episodes, then evaluate frozen two-slot write/read policies.

Run e.g. python probes/decision_registers.py --seed 7 --delay 7 --moving.
The evaluator alone knows the hidden cue, its location and its meaning.
"""
from dataclasses import asdict, replace
from pathlib import Path
import argparse
from collections import Counter, defaultdict
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.arch import RegisterConfig, SystemConfig
from core.arch.factory import build_reference_q_system
from core.arch.toy import CueDelayWalk, MultiCueWalk


class MovingCue(CueDelayWalk):
    """The cue can arrive at any pre-decision frame except the very last."""

    def reset(self):
        self.start = int(np.random.default_rng(self.seed + 500).integers(self.delay - 1))
        return super().reset()

    def obs(self):
        v = super().obs()
        v[:2] = 0.
        if self.phase == self.start:
            v[self.cue] = 1.
        return v


def run(seed, delay, moving, worlds=256, train=384, adapt=128, seed_base=50000,
        train_placement="learned", permuted=False, scope="node", test_delay=None):
    env = MovingCue if moving else CueDelayWalk
    if moving and (delay < 2 or (test_delay is not None and test_delay < 2)):
        raise ValueError("moving cues require delay >= 2")
    if seed + train + adapt > seed_base:
        raise ValueError("use held-out world seeds after training")
    if permuted:
        parent = env

        class Permuted(parent):
            def obs(self):
                return super().obs()[[3, 1, 0, 2]]
        env = Permuted

    def factory(i):
        return env(i, delay)

    config = SystemConfig(seed=seed, epsilon=1., experience_tree=True,
                          max_episode_steps=delay+1)
    model = build_reference_q_system(factory, config,
                                     registers=RegisterConfig(placement=train_placement, scope=scope))
    rows = model.collect_round(train*(delay+1))
    model.fit(rows)
    model.behavior.epsilon = .2
    extra = model.collect_round(adapt*(delay+1))
    rows.extend(extra)
    model.fit(rows)
    assert len(model.experience_tree.frames) == len(rows)
    stats = dict(seed=seed, train_delay=delay, moving=moving, train=train, adapt=adapt,
                 train_placement=train_placement, permuted=permuted, scope=scope,
                 worlds=worlds, seed_base=seed_base, frames=len(rows),
                 adaptive_steps=sum(not t.info["register_step"].exploring for t in extra))
    if test_delay is not None:
        # The environment closure sees the new delay only after the last fit.
        delay = test_delay
        model.config.max_episode_steps = delay+1
    stats["delay"] = delay
    mapping = model.value.state_map
    original = mapping.config
    # Every variant gets the same external Q weights, input order and seeds.
    checks = {"fifo": replace(original, placement="fifo"),
              "first": replace(original, placement="first"),
              "learned": replace(original, placement="learned"),
              "exact": replace(original, placement="learned", backoff=False),
              "off": replace(original, budget=0)}
    outcomes = {}
    starts = [factory(seed_base+i).start if moving else 0 for i in range(worlds)]
    try:
        for name, setting in checks.items():
            mapping.config = setting
            trace = []
            metrics = model.evaluate(worlds, seed_base, details=True, register_trace=trace.append)
            assert len(trace) == worlds * (delay+1)
            assert all(not t.exploring for t in trace)
            results = np.asarray(metrics["world_returns"])
            outcomes[name] = results
            end = trace[delay::delay+1]
            retained = [start in t.retained for t, start in zip(trace[delay-1::delay+1], starts)]
            used = [t.source == start for t, start in zip(end, starts)]
            stats[name] = dict(wins=int(results.sum()), retained=sum(retained),
                               used=sum(used), reads=sum(t.source is not None for t in trace),
                               writes=sum(t.written for t in trace),
                               lost_cue_wins=int(results[~np.asarray(retained)].sum()),
                               missed_read_failures=int(np.sum(
                                   np.asarray(retained) & ~np.asarray(used) & (results == 0))),
                               read_failures=int(np.sum(np.asarray(used) & (results == 0))))
            if name == "learned":
                # One trace for each position, selected by position only.
                examples = []
                for start in sorted(set(starts)):
                    i = starts.index(start)
                    path = trace[i*(delay+1):(i+1)*(delay+1)]
                    examples.append(dict(world=seed_base+i, cue_step=start,
                                         reward=float(results[i]), steps=list(map(asdict, path))))
                stats["examples"] = examples
    finally:
        mapping.config = original
    for other in ("fifo", "first", "off", "exact"):
        delta = outcomes["learned"] - outcomes[other]
        stats[other]["corrected"] = int((delta > 0).sum())
        stats[other]["lost"] = int((delta < 0).sum())
    return stats


def multi_cue(seed, seed_base):
    """Independent stress test. Ground truth is only used after evaluation."""
    model = build_reference_q_system(
        MultiCueWalk, SystemConfig(seed=seed, epsilon=1., max_episode_steps=4,
                                   experience_tree=True), registers=RegisterConfig())
    rows = model.collect_round(384 * 4)
    model.fit(rows)
    model.behavior.epsilon = .2
    rows.extend(model.collect_round(128 * 4))
    model.fit(rows)
    results = {}
    for mode in ("learned", "fifo", "first", "off"):
        model.value.state_map.config = RegisterConfig(
            placement=mode if mode != "off" else "learned", budget=0 if mode == "off" else 2)
        trace = []
        metrics = model.evaluate(256, seed_base, details=True, register_trace=trace.append)
        # The Q readout gets exactly the last observation and the one read.
        # Count conflicting targets conditional on those inputs, offline only.
        groups = defaultdict(Counter)
        both = defaultdict(Counter)
        prefix = defaultdict(Counter)
        for index, step in enumerate(trace[3::4]):
            target = int(np.sum(MultiCueWalk(seed_base + index).cue) >= 2)
            groups[step.query, step.read][target] += 1
            past = trace[4*index:4*index+3]
            # Inspect the two old slots before the decision's write. Address
            # order and record numbers cannot serve as additional features.
            content = tuple(sorted(past[i].query for i in past[-1].retained))
            both[step.query, content][target] += 1
            prefix[step.query, tuple(t.query for t in past)][target] += 1
        results[mode] = dict(
            wins=int(sum(metrics["world_returns"])),
            reads=sum(t.source is not None for t in trace),
            writes=sum(t.written for t in trace),
            groups=len(groups), mixed=sum(len(counts) > 1 for counts in groups.values()),
            empirical_ceiling=sum(max(counts.values()) for counts in groups.values()),
            both_ceiling=sum(max(counts.values()) for counts in both.values()),
            prefix_ceiling=sum(max(counts.values()) for counts in prefix.values()),
            counts=[dict(source=key[1], targets=dict(counts)) for key, counts in groups.items()])
    return dict(seed=seed, seed_base=seed_base, results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--delay", type=int, default=7)
    p.add_argument("--test-delay", type=int, default=None)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--moving", action="store_true")
    p.add_argument("--seed-base", type=int, default=50000)
    p.add_argument("--train-placement", choices=("learned", "fifo", "first"), default="learned")
    p.add_argument("--permuted", action="store_true")
    p.add_argument("--scope", choices=("node", "record"), default="node")
    p.add_argument("--multi-cue", action="store_true", help="fixed three-cue stress test")
    options = vars(p.parse_args())
    if options.pop("multi_cue"):
        result = multi_cue(options["seed"], options["seed_base"])
    else:
        result = run(**options)
    print(json.dumps(result, indent=2))
