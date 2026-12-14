"""Matched two-operation ablations on independent worlds, with frozen Q."""
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.arch import RegisterConfig, State, SystemConfig
from core.arch.factory import build_reference_q_system
from core.arch.toy import MultiCueWalk
from probes.decision_registers import MovingCue


def run(seed, seed_base, moving=False, permuted=False, worlds=256):
    if seed + 512 > seed_base:
        raise ValueError("expected disjoint held-out worlds")
    length = 8 if moving else 4
    parent = MovingCue if moving else MultiCueWalk

    class Task(parent):
        def obs(self):
            x = super().obs()
            return x[::-1].copy() if permuted else x

    def factory(i):
        return Task(i, 7) if moving else Task(i)

    cfg = RegisterConfig(second="adaptive")
    model = build_reference_q_system(
        factory, SystemConfig(seed=seed, epsilon=1., max_episode_steps=length,
                              experience_tree=True), registers=cfg)
    rows = model.collect_round(384 * length)
    model.fit(rows)
    model.behavior.epsilon = .2
    rows.extend(model.collect_round(128 * length))
    model.fit(rows)
    mapping = model.value.state_map
    result = dict(seed=seed, seed_base=seed_base, moving=moving, permuted=permuted,
                  worlds=worlds, train_frames=len(rows),
                  train_pairs=sum(bool(t.info["register_step"].second_read) for t in rows))
    outcomes = {}
    variants = dict(single=replace(cfg, second="disabled"),
                    spare=replace(cfg, second="spare"),
                    fixed=replace(cfg, second="always"), adaptive=cfg)
    for name, option in variants.items():
        mapping.config = option
        trace = []
        metrics = model.evaluate(worlds, seed_base, details=True, register_trace=trace.append)
        assert len(trace) == worlds * length
        assert all(not t.exploring and t.operations <= cfg.budget for t in trace)
        assert len(model.experience_tree.frames) == len(rows)
        wins = np.asarray(metrics["world_returns"], dtype=int)
        outcomes[name] = wins
        groups, available = defaultdict(Counter), defaultdict(Counter)
        examples = {}
        corrected = lost = 0
        for i in range(worlds):
            path = trace[length*i:length*(i+1)]
            last = path[-1]
            env = factory(seed_base+i)
            target = int(env.cue) if moving else int(np.sum(env.cue) >= 2)
            inputs = tuple(sorted((last.read, last.second_read)))
            groups[last.query, inputs][target] += 1
            old = tuple(sorted(path[j].query for j in path[-2].retained))
            available[last.query, old][target] += 1
            # These probes have only observed coordinates, in node order.
            # Mask the last second read offline without changing any writes.
            state = State([x for _, _, x in last.query],
                          info={"register_read": last.read})
            before = model.value.q_values(state)
            state.info["register_second_read"] = last.second_read
            after = model.value.q_values(state)
            assert int(after.argmax() == target) == wins[i]
            delta = int(wins[i]) - int(before.argmax() == target)
            corrected += int(delta > 0)
            lost += int(delta < 0)
            key = str(int(env.cue)) if moving else "".join(map(str, env.cue))
            if key not in examples:
                examples[key] = dict(world=seed_base+i, target=target, before=before.tolist(),
                                     after=after.tolist(), steps=[asdict(t) for t in path])
        result[name] = dict(
            wins=int(wins.sum()), corrected=corrected, lost=lost,
            first_reads=sum(bool(t.read) for t in trace),
            second_by_step=[sum(bool(t.second_read) for t in trace[k::length])
                            for k in range(length)],
            writes=sum(t.written for t in trace), operations=sum(t.operations for t in trace),
            ceiling=sum(max(c.values()) for c in groups.values()),
            available=sum(max(c.values()) for c in available.values()), examples=examples)
    mapping.config = cfg
    for name in ("single", "fixed", "spare"):
        delta = outcomes["adaptive"] - outcomes[name]
        result[name]["adaptive_wins"] = int((delta > 0).sum())
        result[name]["adaptive_losses"] = int((delta < 0).sum())
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=8101)
    p.add_argument("--seed-base", type=int, default=98201)
    p.add_argument("--moving", action="store_true")
    p.add_argument("--permuted", action="store_true")
    print(json.dumps(run(**vars(p.parse_args())), indent=2))
