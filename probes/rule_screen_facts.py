"""Record actual scalar proposals and their background versions, without new trials."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import json
from unittest.mock import patch

import numpy as np

from core.arch import residual_search
from core.arch.rule_budget import fits_rule_budget
from probes.architecture_flow_audit import CASES, ROOT, build


JOBS = (*CASES, ("Flappy", 22101))


def capture(job):
    task, seed = job
    system = build(task, seed, "current")
    bank, cfg = system.world.rule_bank, system.config
    training, blocks, digest = [], [], sha256()
    seen = set()
    settle = type(bank).settle
    selector = residual_search.propose_selection
    search = residual_search.ResidualRuleSearch._search

    def inspect_search(learner, *args, **kwargs):
        def inspect_route(columns, alternatives, **options):
            ordinary = selector(columns, alternatives, **options)
            # The original pass already tried every local operand. Read a
            # copy, never call the discovery closure or write back scores.
            shadow = dict(options, minimum=1, measure=lambda *unused: None)
            narrow = selector(columns, alternatives.copy(), **shadow)
            if (narrow and narrow != ordinary and fits_rule_budget(narrow, learner.memory_hops)):
                routes.append(dict(target=learner.target, position=learner.clock-start,
                                   clock=learner.clock, window=learner.window,
                                   ordinary=ordinary, narrow=narrow))
            return ordinary

        with patch.object(residual_search, "propose_selection", inspect_route):
            return search(learner, *args, **kwargs)

    def record(owner, observed, **kwargs):
        result = settle(owner, observed, **kwargs)
        if owner is not bank:
            return result
        facts = [m.history[-1] for m in owner.learners]
        assert all(f.inputs == facts[0].inputs and not f.links for f in facts)
        assert all(m.archive.revision == revision and m.clock == owner.learners[0].clock
                   for m in owner.learners)
        frames.append(dict(inputs=list(facts[0].inputs.values()), clock=owner.learners[0].clock,
                           actual=[f.actual for f in facts], baseline=[f.baseline for f in facts],
                           error=[f.error for f in facts]))
        for m in owner.learners:
            for rule in m.library.macro_rules():
                identity = (m.target, rule.rule_id, rule.version)
                if identity in seen:
                    continue
                seen.add(identity)
                assert rule.status == "candidate" and rule.metadata["born"] == m.clock
                proposals.append(dict(identity=identity, term=m.expressions[rule.rule_id],
                                      position=len(frames), window=m.window, clock=m.clock,
                                      minimum=max(2, m.library.min_confirmations // 2)))
        return result

    for i in range(6):
        system.begin_training_round()
        system.behavior.epsilon = max(cfg.min_epsilon, cfg.epsilon * cfg.epsilon_decay**i)
        revision = bank.learners[0].archive.revision
        start = bank.learners[0].clock
        frames, proposals, routes = [], [], []
        with (patch.object(type(bank), "settle", record),
              patch.object(residual_search.ResidualRuleSearch, "_search", inspect_search)):
            rows = system.collect_round()
        settled = [r for r in rows if r.info.get("rule_feedback")]
        for r, f in zip(settled, frames, strict=True):
            f.update(episode=r.episode, step=r.step)
            np.testing.assert_array_equal(r.next_obs, f["actual"])
        for r in rows:
            digest.update(repr((r.episode, r.step, tuple(r.obs), r.action, tuple(r.next_obs), r.signal)).encode())
        training.extend(rows)
        system.fit(training)
        blocks.append(dict(revision=revision, digest=digest.hexdigest(), frames=frames,
                           proposals=proposals, routes=routes))
    assert len(seen) == sum(m.serial for m in bank.learners)
    reference = ROOT/"architecture_flow_confirmed.json"
    if reference.exists():
        for case in json.loads(reference.read_text("utf8")):
            if (case["task"], case["seed"], case["mode"]) == (task, seed, "current"):
                assert [r["digest"] for r in case["rounds"]] == [b["digest"] for b in blocks]
    if task == "Flappy":
        archived = ROOT/f"flappy_rule_lifecycle_{seed}.json"
        if archived.exists():
            assert [r["digest"] for r in json.loads(archived.read_text("utf8"))["rounds"]] == [
                b["digest"] for b in blocks]
    with gzip.open(ROOT/f"rule_screen_{task}_{seed}.json.gz", "wt", encoding="utf8") as out:
        json.dump(dict(task=task, seed=seed, blocks=blocks), out, allow_nan=False,
                  default=lambda x: x.item())
    return task, seed, digest.hexdigest()[:12], len(seen)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=len(JOBS)) as pool:
        for item in pool.map(capture, JOBS):
            print(*item, flush=True)
