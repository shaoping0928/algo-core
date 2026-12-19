"""Paired DelayedCartPole R4 shadow predictions, with no imported rules.

Only the connection from verified roots to property memory differs. Train
both systems independently and require exact equality of their trajectories,
rule inputs, background forecasts and real successors before comparing them.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
from unittest.mock import patch

from core.arch import SystemConfig, WindowMemory, build_search_system
from probes.rule_retention_audit import FACTORIES
from probes.rule_upgrade_audit import ROOT


TASK = "DelayedCartPole"
OLD = (7301, 12101, 12301)
FRESH = tuple(range(15101, 16001, 200))
ROUNDS = 4


def train(seed, enabled):
    # Same setup as property_concept_audit.run, without an external library.
    factory = FACTORIES[TASK]
    cfg = SystemConfig(steps_per_round=384, rounds=ROUNDS, max_episode_steps=60,
                       horizon=3, epsilon=.4, max_history=2, seed=seed, experience_tree=True)
    system = build_search_system(
        factory, cfg, memory=WindowMemory(factory(seed).obs_dim, 2), node_circuit_gpu=False,
        n_trees=4, min_leaf=2, step_stride=1, beam_width=6, ensemble_rounds=1,
        residual_rules=True, world_rule_review=True, world_rule_affine=True,
        world_rule_sharing=True, world_rule_properties=True,
        stage_search=True, concept_growth=True, shared_concept_slots=12)
    bank = system.world.rule_bank
    props = bank.properties
    training, trajectory, forecasts, roots, trials = [], [], [], [], {}
    settle = bank.settle

    def record(y, **kwargs):
        assert not bank.control.allowed()
        # Copy the issued forecast before seeing any settlement updates.
        x = tuple(bank.learners[0].pending[0].values())
        bg, predicted = tuple(bank.baseline), tuple(v for v, _, _ in bank._issued)
        step = bank.learners[0].clock + 1
        issued = []
        if enabled:
            for i, learner in enumerate(bank.learners):
                for rule, _, value, _ in learner.pending[-1]:
                    key = i, rule.rule_id, rule.version
                    if key not in trials:
                        trials[key] = dict(born=rule.metadata["born"], coordinate=i,
                                           concept=rule.metadata.get("property", {}).get("concept"),
                                           term=learner.expressions[rule.rule_id], losses={})
                    issued.append((trials[key], rule, value))
        feedback = settle(y, **kwargs)
        for trial, rule, value in issued:
            if value is not None:
                trial["losses"][step] = float((value-y[trial["coordinate"]])**2)
            if rule.metadata.get("verified_step") == step:
                trial["verified"] = step
        picks = feedback["selected"]
        assert all(not use["applied"] for use in picks.values())
        assert isclose(feedback["mse"], fsum((v-a)**2 for v, a in
                       zip(predicted, y, strict=True))/len(y), abs_tol=1e-24)
        forecasts.append(((step, bank.control.version, bank.learners[0].archive.revision,
                           x, bg, tuple(y)), predicted, picks))
        return feedback

    disable = nullcontext() if enabled else patch.object(props, "bind_concepts", lambda *a, **k: None)
    with disable:
        for index in range(1, ROUNDS+1):
            roots.append(len(props.concepts))
            before = len(forecasts)
            system.begin_training_round()
            with patch.object(bank, "settle", record):
                rows = system.collect_round()
            assert len(forecasts)-before == sum("rule_feedback" in r.info for r in rows)
            for r in rows:
                trajectory.append((index, r.episode, r.step, tuple(r.obs), r.action,
                                   tuple(r.next_obs), r.signal, "rule_feedback" in r.info))
            training.extend(rows)
            system.fit(training)
            assert bank is system.world.rule_bank and props is bank.properties
            assert not bank.control.allowed() and not props.library.summary()["imported"]
            if not enabled:
                assert not props.concepts and not props.bindings
    return trajectory, forecasts, roots, trials


def scores(rows):
    n = len(rows)
    off = fsum(r["off_sse"] for r in rows)
    on = fsum(r["on_sse"] for r in rows)
    gain = fsum(r["off_sse"]-r["on_sse"] for r in rows)
    return dict(n=n, off_sse=off, on_sse=on, off_mse=off/n if n else None,
                on_mse=on/n if n else None, gain=gain/n if n else None,
                relative_gain=gain/off if off else None,
                wins=sum(r["off_sse"] > r["on_sse"] for r in rows),
                losses=sum(r["off_sse"] < r["on_sse"] for r in rows))


SCOPES = ("all", "selected", "selected_frames", "other", "same_revision", "carried")


def stats(rows):
    selected = [r for r in rows if r["concept"]]
    selected_steps = {r["step"] for r in selected}
    return dict(steps=len({r["step"] for r in rows}), selected_steps=len(selected_steps),
                all=scores(rows), selected=scores(selected),
                same_revision=scores([r for r in selected if not r["carried"]]),
                carried=scores([r for r in selected if r["carried"]]),
                selected_frames=scores([r for r in rows if r["step"] in selected_steps]),
                other=scores([r for r in rows if not r["concept"]]))


def simultaneous(trials):
    """Only compare versions actually issued by the enabled learner."""
    for concept in trials.values():
        if not concept["concept"] or "verified" not in concept:
            continue
        for peer in trials.values():
            if peer["concept"] or any(concept[k] != peer.get(k)
                                      for k in ("coordinate", "born", "verified")):
                continue
            end = concept["verified"]
            keys = sorted(concept["losses"].keys() & peer["losses"].keys())
            def overlap(start, stop=None):
                return scores([dict(off_sse=peer["losses"][k], on_sse=concept["losses"][k])
                               for k in keys if start < k and (stop is None or k <= stop)])

            mid = (end + concept["born"])//2
            yield dict(target=peer["coordinate"], concept=concept["term"], peer=peer["term"],
                       born=peer["born"], verified=end, first=overlap(peer["born"], mid),
                       second=overlap(mid, end), after=overlap(end))


def paired(seed):
    trace, off, _, _ = train(seed, False)
    other, on, roots, trials = train(seed, True)
    if trace != other:
        raise ValueError(f"trajectory changed at seed {seed}")
    positions = [t[:3] for t in trace if t[-1]]
    rows, examples, digest = [], {}, sha256()
    for pos, a, b in zip(positions, off, on, strict=True):
        if a[0] != b[0]:
            raise ValueError(f"rule inputs or background changed at seed {seed}, step {pos}")
        digest.update(repr((pos, a[0])).encode())
        step, version, revision, inputs, bg, actual = a[0]
        for i, (left, right, y) in enumerate(zip(a[1], b[1], actual, strict=True)):
            local, chosen = a[2].get(i, {}), b[2].get(i, {})
            assert local.get("property", {}).get("concept") is None
            origin = chosen.get("property", {})
            concept = origin.get("concept")
            row = dict(step=step, round=pos[0], concept=concept, coordinate=i,
                       carried=bool(concept and revision != chosen["verified_revision"]),
                       off_sse=float((left-y)**2), on_sse=float((right-y)**2))
            rows.append(row)
            if not concept and left == right:
                continue
            example = dict(**row, episode=pos[1], episode_step=pos[2],
                           inputs=inputs, baseline=bg[i], version=version, actual=y,
                           revision=revision, verified_revision=chosen.get("verified_revision"),
                           off=left, on=right, off_expression=local.get("expression"),
                           on_term=chosen.get("term"), route=origin.get("route"),
                           proposed=origin.get("born"), verified=chosen.get("verified_step"),
                           gain=row["off_sse"]-row["on_sse"])
            if not concept:
                if example["gain"] < examples.get("largest_indirect_loss", {}).get("gain", 0):
                    examples["largest_indirect_loss"] = example
                continue
            assert origin["born"] < chosen["verified_step"] < step
            examples.setdefault("first", example)
            for key, sign in (("largest_gain", 1), ("largest_loss", -1)):
                if sign*example["gain"] > sign*examples.get(key, {}).get("gain", 0):
                    examples[key] = example
    return dict(seed=seed, frames=len(trace), facts_hash=digest.hexdigest(),
                verified_same_trajectory=True, available_roots=roots, examples=examples,
                simultaneous=list(simultaneous(trials)),
                coordinates={i: stats([r for r in rows if r["coordinate"] == i])
                             for i in sorted({r["coordinate"] for r in rows})},
                overall=stats(rows), rounds=[stats([r for r in rows if r["round"] == k])
                                            for k in range(1, ROUNDS+1)])


def aggregate(parts):
    data = {key: sum(p[key] for p in parts) for key in ("steps", "selected_steps")}
    for scope in SCOPES:
        totals = {k: sum(p[scope][k] for p in parts) for k in ("n", "wins", "losses")}
        off, on = (fsum(p[scope][k] for p in parts) for k in ("off_sse", "on_sse"))
        delta = fsum(p[scope]["off_sse"]-p[scope]["on_sse"] for p in parts)
        n = totals["n"]
        data[scope] = dict(**totals, off_sse=off, on_sse=on,
                           off_mse=off/n if n else None, on_mse=on/n if n else None,
                           gain=delta/n if n else None, relative_gain=delta/off if off else None)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--out", type=Path, default=ROOT/"property_concept_gain.json")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        runs = list(pool.map(paired, OLD + FRESH))
    summary = {}
    for name, seeds in (("prior", OLD), ("fresh", FRESH), ("all", OLD+FRESH)):
        rows = [r for r in runs if r["seed"] in seeds]
        stats_all = aggregate([r["overall"] for r in rows])
        summary[name] = dict(seeds=seeds, overall=stats_all,
                             rounds=[aggregate([r["rounds"][i] for r in rows]) for i in range(ROUNDS)])
        print(name, stats_all["selected_steps"], stats_all["all"], stats_all["selected"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(task=TASK, summary=summary, rows=runs), indent=2,
                                   allow_nan=False), encoding="utf8")
