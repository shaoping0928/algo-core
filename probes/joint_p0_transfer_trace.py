"""Replay the R6 refits to distinguish newly observed attempts from imputed credit."""
import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json

from probes.joint_p0_review import OUT
from probes.joint_switch_diagnosis import system


def replay(task, seed):
    expected = json.loads((OUT / f"{task}_{seed}_full.json").read_text(encoding="utf8"))
    s = system(task, seed, "full")
    b = s.stage_bridge
    data, events = [], []
    h = sha256()
    original = b._revalidate_credit

    def inspect(trajs):
        previous = b.passage_credit.copy()
        count = original(trajs)
        if not count:
            return count
        episodes = sorted({r.episode for r in data})
        assert len(episodes) == len(trajs)
        for key, new in b.passage_credit.items():
            if previous.get(key) == new:
                continue
            counts = Counter()
            for edge in b._entry_edges(key.source, None):
                if b._route(edge.src_stage, edge.dst_stage, edge.factor_id, edge.above,
                            edge.magnitude, edge.threshold, edge.pre_exit, edge.condition) != key:
                    continue
                terms = edge.condition.terms if edge.condition else (
                    (edge.factor_id, edge.above, edge.magnitude, edge.threshold),)
                for segment in b.memory.segments:
                    if segment.source != key.source:
                        continue
                    ep = episodes[segment.trajectory_index]
                    part = "fresh" if ep in fresh else "earlier"
                    if b._segment_hit(segment, trajs, terms, pre_exit=edge.pre_exit):
                        counts[part+"_hit"] += 1
                        if segment.reached and segment.key_signal == key.target:
                            counts[part+"_arrival"] += 1
                        if edge not in b._entry_edges(key.source, starts[ep,segment.start]):
                            counts[part+"_already_met"] += 1
                break
            events.append(dict(round=i+1, route=key._asdict(), counts=counts,
                               before=asdict(previous[key]) if key in previous else None,
                               after=asdict(new),
                               old=[dict(route=k._asdict(), credit=asdict(v))
                                    for k,v in previous.items() if k.source == key.source
                                    and k.target == key.target and k != key]))
        return count

    b._revalidate_credit = inspect
    for i in range(6):
        s.begin_training_round()
        cfg = s.config
        s.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        batch = s.collect_round()
        fresh = {r.episode for r in batch}
        assert not fresh.intersection(r.episode for r in data)
        data.extend(batch)
        starts = {(r.episode, r.step): r.obs for r in data}
        for r in batch:
            h.update(repr((r.episode, r.step, tuple(r.obs), r.action, tuple(r.next_obs), r.signal)).encode())
        assert h.hexdigest() == expected["train"][i]["digest"], (task, seed, i+1)
        s.fit(data)
        print(task, seed, i+1, b.credit_revalidations, flush=True)
    assert b.credit_revalidations == expected["risk_and_credit"][-1]["revalidations"]
    path = OUT / f"{task}_{seed}_transfers.json"
    path.write_text(json.dumps(events, indent=2, allow_nan=False), encoding="utf8")
    print(events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    replay(args.task, args.seed)
