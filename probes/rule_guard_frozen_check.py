"""Score discovery-time guards on factual forecasts, without issuing rules.

Run after flappy_rule_lifecycle, flappy_stage_sources and rule_screen_facts. The source expression
and cutoffs are fixed before replay. The checks use only measurements from
ordinary rollouts and confer no formal credit. These are diagnostic worlds.
"""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from core.arch.residual_search import _show
from probes.architecture_flow_audit import ROOT, build


def hypotheses():
    catalog = json.loads((ROOT/"flappy_rule_lifecycle_22101.json").read_text("utf8"))["catalog"]
    key = "4/learned_10/1"
    rule = catalog[key]
    source = rule["discovery_guard"]
    op, (comparison, operand, bound), arm, fallback = rule["term"]
    assert op == "select" and comparison == "le" and fallback == "baseline"
    # The smallest allowed split and the stricter splits it excluded. The
    # original probe saved their in-sample supports at the proposal clock.
    cuts = [c for c in source["cuts"] if c["bound"] <= bound]
    assert len(cuts) == 3 and cuts[-1]["selected"] and not any(c["eligible"] for c in cuts[:-1])
    terms = [(op, (comparison, operand, c["bound"]), arm, fallback) for c in cuts]
    with gzip.open(ROOT/"rule_screen_Flappy_22101.json.gz", "rt", encoding="utf8") as stream:
        screen = json.load(stream)
    route, = [r for b in screen["blocks"] for r in b["routes"]
              if r["clock"] == rule["born"] and r["target"] == rule["target"]]
    assert route["ordinary"] == rule["term"]
    assert route["narrow"][1] == list(terms[0][1]) and route["narrow"][3] == fallback
    terms.append(route["narrow"])
    return dict(source=key, target=rule["target"], clock=rule["born"], window=source["window"],
                terms=terms, cuts=cuts, rerouted=route)


def replay(job):
    seed, plan = job
    refs = json.loads((ROOT/"flappy_stage_sources.json").read_text("utf8"))
    ref, = [r for r in refs if r["seed"] == seed]
    system = build("Flappy", seed, "current")
    cfg, data, digest = system.config, [], sha256()
    for i, fit in enumerate(ref["fits"]):
        system.begin_training_round()
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        rows = system.collect_round()
        for r in rows:
            digest.update(repr((r.episode, r.step, tuple(r.obs), r.action, tuple(r.next_obs), r.signal)).encode())
        assert digest.hexdigest() == fit["digest"]
        data.extend(rows)
        system.fit(data)

    reference = score_rollouts(system, plan, 9_300_000+seed, ref)
    fresh = score_rollouts(system, plan, 13_700_000+seed)
    return seed, digest.hexdigest(), reference, fresh


def score_rollouts(system, plan, seed_base, ref=None):
    world, target = system.world, plan["target"]
    assert not world.rule_bank.control.allowed()
    learner = world.rule_bank.learners[target]
    clocks = [m.clock for m in world.rule_bank.learners]
    records, lengths = [], []
    predict, create = system._feedback_prediction, system.env_factory

    def forecast(state, action, history):
        prediction = predict(state, action, history)
        assert not world.rule_bank.control.allowed()
        baseline = prediction.as_array()[:world.obs_dim].copy()
        if "rule_baseline" in prediction.info:
            np.testing.assert_array_equal(baseline, prediction.info["rule_baseline"])
        inputs = (*world.concept_inputs(state.as_array()[None])[0], action)
        fact = SimpleNamespace(inputs={f"x{i}": float(v) for i, v in enumerate(inputs)},
                               baseline=float(baseline[target]), links={})
        ready = not state.info.get("rule_warmup", 0)
        estimates = [learner._evaluate(t, fact) if ready else fact.baseline for t in plan["terms"]]
        records.append(dict(action=action, baseline=baseline, predicted=estimates, ready=ready,
                            before=state.as_array()[:world.obs_dim].copy()))
        return prediction

    def factory(world_seed):
        episode = len(lengths)
        assert world_seed == seed_base+episode
        lengths.append(0)
        env = create(world_seed)
        execute = env.step

        def observed(action):
            entry = records[-1]
            assert "actual" not in entry and entry["action"] == action
            after, signal, done = execute(action)
            t = lengths[episode]
            if t:
                np.testing.assert_array_equal(entry["before"], records[-2]["actual"])
            if ref is not None:
                original = ref["frozen"]["steps"][len(records)-1]
                assert (episode, t, action, done) == tuple(original[k] for k in ("episode", "step", "action", "done"))
                np.testing.assert_array_equal(entry["before"], original["before"])
                np.testing.assert_array_equal(after, original["after"])
            entry.update(world=world_seed, step=t, actual=after.copy(), done=done)
            lengths[episode] += 1
            return after, signal, done

        env.step = observed
        return env

    with (patch.object(system, "_feedback_prediction", forecast),
          patch.object(system, "env_factory", factory)):
        report = system.evaluate(24, seed_base=seed_base, details=True)
    assert len(lengths) == 24 and report["world_steps"] == lengths and len(records) == sum(lengths)
    assert ref is None or lengths == ref["world_steps"]
    assert [m.clock for m in world.rule_bank.learners] == clocks
    return records


def summarize(plan, rows):
    """SSE gains include every selected row. Unchanged forecasts have zero gain."""
    base = np.stack([r["baseline"] for r in rows])
    truth = np.stack([r["actual"] for r in rows])
    worlds = np.array([r["world"] for r in rows])
    target = plan["target"]
    full_loss = (base-truth)**2
    original = full_loss[:, target]
    by_cut = []
    for term, prediction in zip(plan["terms"], np.asarray([r["predicted"] for r in rows]).T, strict=True):
        fired = prediction != base[:, target]
        loss = (truth[:, target]-prediction)**2
        gain = original-loss
        assert np.isfinite(gain).all()
        per_world = []
        for world in np.unique(worlds):
            members = worlds == world
            per_world.append(dict(world=world, count=members.sum(), changed=(members & fired).sum(),
                                  gain=gain[members].sum()))
        by_cut.append(dict(expression=_show(term), bound=term[1][-1], changed=fired.sum(),
                           better=(gain>0).sum(), worse=(gain<0).sum(), gain=gain.sum(),
                           sse=loss.sum(), mse=loss.mean(), world_mse=(full_loss.sum()-gain.sum())/base.size,
                           supporting_worlds=sum(w["changed"] > 0 for w in per_world),
                           improved_worlds=sum(w["gain"] > 0 for w in per_world),
                           hurt_worlds=sum(w["gain"] < 0 for w in per_world), per_world=per_world))
    return dict(count=len(rows), worlds=len(np.unique(worlds)), baseline_sse=original.sum(),
                baseline_mse=original.mean(), baseline_world_mse=full_loss.mean(), cuts=by_cut)


def evaluate(plan, rows):
    return dict(all=summarize(plan, rows),
                nonterminal=summarize(plan, [r for r in rows if not r["done"]]),
                settleable=summarize(plan, [r for r in rows if not r["done"] and r["ready"]]))


if __name__ == "__main__":
    plan = hypotheses()
    with ProcessPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(replay, [(seed, plan) for seed in (18701, 22101)]))
    output = dict(proposal=plan, by_seed={}, total=evaluate(plan, [r for _, _, rows, _ in runs for r in rows]))
    output["fresh"] = dict(by_seed={}, total=evaluate(plan, [r for _, _, _, fresh in runs for r in fresh]))
    for seed, digest, rows, fresh in runs:
        output["by_seed"][seed] = dict(digest=digest, **evaluate(plan, rows))
        output["fresh"]["by_seed"][seed] = dict(digest=digest, seed_base=13_700_000+seed, **evaluate(plan, fresh))
    (ROOT/"rule_guard_frozen_check.json").write_text(
        json.dumps(output, indent=2, default=lambda x: x.item(), allow_nan=False), encoding="utf8")
    for name, report in (*output["by_seed"].items(), ("all", output["total"]), ("fresh", output["fresh"]["total"])):
        summary = report["nonterminal"]
        print(name, summary["count"], summary["baseline_mse"],
              [(cut["bound"], cut["changed"], cut["supporting_worlds"], cut["gain"])
               for cut in summary["cuts"]])
