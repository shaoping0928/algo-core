"""Offline attribution of the two-read MultiCueWalk probe. No policy updates
after the original two fits. Labels are used only to verify the frozen run.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.arch import RegisterConfig, State, SystemConfig
from core.arch.factory import build_reference_q_system
from core.arch.toy import MultiCueWalk
from probes.decision_registers import MovingCue


def key(step):
    return step.query, tuple(sorted((step.read, step.second_read)))


def evidence():
    return [[0, 0], [0, 0]]  # [successes, attempts] per observed action


def preference(counts):
    (s0, n0), (s1, n1) = counts
    if not n0 or not n1:
        return "unsupported"
    if s1 * n0 == s0 * n1:
        return "tie"
    return int(s1 * n0 > s0 * n1)


def status(counts, target):
    action = preference(counts)
    if isinstance(action, str):
        return action
    return "correct" if action == target else "wrong"


def train(seed, moving=False):
    length = 8 if moving else 4
    m = build_reference_q_system(
        (lambda i: MovingCue(i, 7)) if moving else MultiCueWalk,
        SystemConfig(seed=seed, epsilon=1., max_episode_steps=length, experience_tree=True),
        registers=RegisterConfig(second="adaptive"))
    rows = m.collect_round(384 * length)
    m.fit(rows)
    m.behavior.epsilon = .2
    rows.extend(m.collect_round(128 * length))
    encoded = m.fit(rows)
    return m, rows, encoded


def audit(seed):
    base = 90100 + seed
    model, rows, encoded = train(seed)
    mapping = model.value.state_map
    frozen = []
    score = model.evaluate(256, base, details=True, register_trace=frozen.append)
    # These histories are independent of actions before the final choice.
    # Re-encode only the observed inputs, never issue new external actions.
    tables = {name: defaultdict(evidence) for name in
              ("actual", "cold", "later", "remapped", "all_slots", "cold_all_slots")}
    histories = defaultdict(Counter)
    branches = defaultdict(dict)
    changed = Counter()
    for i in range(512):
        session = mapping.episode(i)
        replay = [session.decide(r.state)[1] for r in encoded[4*i:4*i+4]]
        last = rows[4*i+3]
        actual = last.info["register_step"]
        prefix = "".join(str(int(rows[4*i+j].obs[j])) for j in range(3))
        histories[key(actual)][prefix] += 1
        assert last.signal.done and actual.before == (i, 3)
        pair = tuple(sorted(replay[j].query for j in replay[-2].retained))
        assert len(pair) == 2
        changed["cold" if i < 384 else "later"] += int(key(actual) != key(replay[-1]))
        for name, k in (("actual", key(actual)), ("cold" if i < 384 else "later", key(actual)),
                        ("remapped", key(replay[-1])), ("all_slots", (actual.query, pair))):
            counts = tables[name][k][last.action]
            counts[0] += int(last.signal.dopamine)
            counts[1] += 1
        if i < 384:
            counts = tables["cold_all_slots"][actual.query, pair][last.action]
            counts[0] += int(last.signal.dopamine)
            counts[1] += 1
        if actual.second_read:
            for first, other in ((actual.read, actual.second_read),
                                 (actual.second_read, actual.read)):
                d = branches[actual.query, first]
                q = model.value.q_values(encoded[4*i+3].state)
                if other not in d:
                    d[other] = dict(count=0, q=q.tolist())
                d[other]["count"] += 1

    def predict(step, a=(), b=()):
        state = State([x for _, _, x in step.query],
                      info={"register_read": a, "register_second_read": b})
        return model.value.q_values(state)

    summary = Counter()
    slices = defaultdict(Counter)
    examples = {}
    targets = defaultdict(Counter)
    available = defaultdict(Counter)
    for i, reward in enumerate(score["world_returns"]):
        path = frozen[i*4:i*4+4]
        step = path[-1]
        old = tuple(sorted(path[j].query for j in path[-2].retained))
        assert len(old) == 2 and step.read in old
        other = old[1] if step.read == old[0] else old[0]
        q = predict(step, step.read, step.second_read)
        pair_q = predict(step, *old)
        single_q = predict(step, step.read)
        other_q = predict(step, other)
        cue = MultiCueWalk(base+i).cue
        label = int(cue.sum() >= 2)
        ok = int(q.argmax()) == label
        assert int(ok) == reward
        targets[key(step)][label] += 1
        available[step.query, old][label] += 1
        support = branches[step.query, step.read]
        choices = {int(np.argmax(v["q"])) for v in support.values()}
        if step.second_read:
            gate = "double"
        elif len(support) < 2:
            gate = "insufficient"
        elif len(choices) == 1:
            gate = "same_best"
        elif step.second_effect <= mapping.config.min_effect:
            gate = "small_gain"
        else:
            gate = "write_priority"
        counts = {name: table.get((step.query, old) if name.endswith("all_slots")
                                  else key(step), evidence()) for name, table in tables.items()}
        verdict = {name: status(c, label) for name, c in counts.items()}
        summary["wins"] += int(ok)
        summary["forced_both"] += int(pair_q.argmax() == label)
        summary["only_first"] += int(single_q.argmax() == label)
        summary["only_other"] += int(other_q.argmax() == label)
        summary["forced_both_fixes"] += int(not ok and pair_q.argmax() == label)
        summary["forced_both_harms"] += int(ok and pair_q.argmax() != label)
        summary["only_other_fixes"] += int(not ok and other_q.argmax() == label)
        summary["only_other_harms"] += int(ok and other_q.argmax() != label)
        summary["other_cue_is_label"] += int(cue[next(j for j in path[-2].retained
                                                       if j != step.source)] == label)
        summary["first_cue_is_label"] += int(cue[step.source] == label)
        a, b = (cue[j] for j in path[-2].retained)
        retained = slices["held_"+str(a+b)]
        retained["total"] += 1
        retained["label_1"] += label
        retained["first_is_1"] += int(cue[step.source])
        retained["wrong"] += int(not ok)
        if not ok:
            slices["errors_history"]["mixed" if any(
                int(h.count("1") >= 2) != label for h in histories[key(step)])
                else "pure_or_missing"] += 1
        summary["no_nonempty_read_subset_works"] += int(
            not ok and all(v.argmax() != label for v in (single_q, other_q, pair_q)))
        s = slices[gate]
        s["worlds"] += 1
        s["errors"] += int(not ok)
        s["unseen_pair"] += int(other not in support)
        s["forced_both_fixes"] += int(not ok and pair_q.argmax() == label)
        s["forced_both_harms"] += int(ok and pair_q.argmax() != label)
        for name, result in verdict.items():
            slices[name][result] += 1
            if not ok:
                slices["errors_"+name][result] += 1
        if not ok:
            slices["error_shift"][verdict["actual"]+" -> "+verdict["remapped"]] += 1
            slices["errors_"+gate+"_shift"][verdict["actual"]+" -> "+verdict["remapped"]] += 1
        bits = "".join(map(str, cue))
        if bits not in examples:
            examples[bits] = dict(
                world=base+i, target=label, win=ok, gate=gate,
                retained=path[-2].retained, first=step.source, second=step.second_source,
                retention=[mapping.effect(t.query) for t in path[:-1]],
                relevance={j: mapping.effect(path[j].query, step.query)
                           for j in path[-2].retained},
                score=step.second_effect, write_gain=step.write_gain,
                q=q.tolist(), both=pair_q.tolist(), only_other=other_q.tolist(),
                observed_pairs=list(support.values()), counts=counts, verdict=verdict,
                actual_training_prefixes=histories[key(step)])
    summary["read_ceiling"] = sum(max(x.values()) for x in targets.values())
    summary["slot_ceiling"] = sum(max(x.values()) for x in available.values())
    assert len(model.experience_tree.frames) == len(rows)
    return dict(seed=seed, summary=summary, slices=slices, changed=changed, examples=examples)


def audit_moving(seed):
    model, _, _ = train(seed, moving=True)
    base = seed + 200000
    trace = []
    score = model.evaluate(256, base, details=True, register_trace=trace.append)
    counts = Counter()
    for i, reward in enumerate(score["world_returns"]):
        path = trace[8*i:8*i+8]
        last = path[-1]
        assert len(path[-2].retained) == 2 and last.source in path[-2].retained
        other = next(j for j in path[-2].retained if j != last.source)
        env = MovingCue(base + i, 7)
        counts["first_is_cue"] += int(last.source == env.start)
        counts["other_is_cue"] += int(other == env.start)
        state = State([x for _, _, x in last.query])
        for name, first, second in (("wins", last.read, last.second_read),
                                    ("only_first", last.read, ()),
                                    ("only_other", path[other].query, ()),
                                    ("forced_both", last.read, path[other].query)):
            state.info.update(register_read=first, register_second_read=second)
            ok = int(model.value.q_values(state).argmax() == env.cue)
            if name == "wins":
                assert ok == reward
            counts[name] += ok
    return dict(seed=seed, summary=counts, slices={}, changed={})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--reference", type=Path)
    p.add_argument("--start", type=int, default=62001)
    p.add_argument("--moving", action="store_true")
    args = p.parse_args()
    if args.moving and args.reference:
        p.error("--reference checks previously recorded MultiCueWalk worlds only")
    args.output.mkdir(parents=True, exist_ok=True)
    totals, changes = Counter(), Counter()
    slices = defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=args.jobs) as workers:
        for report in workers.map(audit_moving if args.moving else audit,
                                  range(args.start, args.start + 12000, 1000)):
            seed = report["seed"]
            if args.reference:
                prior = json.loads((args.reference/f"multi{seed}.json").read_text())["adaptive"]
                assert prior["wins"] == report["summary"]["wins"]
                for bits, case in report.get("examples", {}).items():
                    np.testing.assert_allclose(case["q"], prior["examples"][bits]["after"])
            (args.output/f"{seed}.json").write_text(json.dumps(report, indent=2))
            totals.update(report["summary"])
            changes.update(report["changed"])
            for name, counts in report["slices"].items():
                slices[name].update(counts)
    out = json.dumps(dict(totals=totals, changes=changes, slices=slices), indent=2)
    (args.output/"summary.json").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
