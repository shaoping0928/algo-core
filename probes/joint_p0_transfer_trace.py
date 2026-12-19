"""Replay R6 refits and verify that observational matches cannot write action credit."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json

from probes.joint_p0_review import OUT
from probes.joint_switch_diagnosis import system


def replay(task, seed):
    # Require the frozen comparison before starting another six training rounds.
    expected = json.loads((OUT / f"{task}_{seed}_full.json").read_text(encoding="utf8"))
    s = system(task, seed, "full")
    b = s.stage_bridge
    data, events = [], []
    h = sha256()
    for i in range(6):
        s.begin_training_round()
        cfg = s.config
        s.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        batch = s.collect_round()
        data.extend(batch)
        for r in batch:
            h.update(repr((r.episode, r.step, tuple(r.obs), r.action, tuple(r.next_obs), r.signal)).encode())
        assert h.hexdigest() == expected["train"][i]["digest"], (task, seed, i+1)
        before = b.passage_credit.copy()
        s.fit(data)
        assert b.passage_credit == before
        trials = b._credit_review.trials
        events.append(dict(
            round=i+1, digest=h.hexdigest(), revalidations=b.credit_revalidations,
            trials=len(trials), hints=len(b.credit_hints),
            credit=[dict(route=k._asdict(), **asdict(c), current=k.schema == b.cut_schema())
                    for k, c in b.passage_credit.items()],
            matched=[dict(source=src, target=dst, **asdict(price))
                     for (src, dst), price in (b._matched_arrivals or {}).items()],
        ))
    assert len(events) == len(expected["train"])
    assert b.credit_revalidations == expected["risk_and_credit"][-1]["revalidations"]
    path = OUT / f"{task}_{seed}_transfers.json"
    path.write_text(json.dumps(events, indent=2, allow_nan=False), encoding="utf8")
    print(path.name, len(events[-1]["credit"]), events[-1]["matched"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task")
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=min(8, len(args.seeds))) as pool:
        list(pool.map(replay, [args.task] * len(args.seeds), args.seeds))
