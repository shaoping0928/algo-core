"""Track actual versioned rule calls through unannounced A -> B -> A shifts."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from random import Random
from statistics import mean, median

from core.arch.world_rules import WorldRuleBank


SEEDS = range(101, 109)
TRAIN, TEST = 192, 128


def fresh():
    # Adopt the continuous bank's learner budgets without any hand-seeded rules.
    return WorldRuleBank(1).learners[0]


def phase(model, samples, sign=0, original=None):
    def target(x):
        a = x[0] + x[1]
        return a if not sign else x[2] + x[3] + sign * a

    end = model.clock + TRAIN
    winner = witness = removed = None
    child_calls = direct = tail = 0
    changes = []
    for step, x in enumerate(samples[:TRAIN], 1):
        trace = {}
        yhat = model.predict(x, 0., learn=True, trace=trace)
        selected = trace["winner"]
        if selected != winner:
            changes.append(dict(step=step, **trace))
        winner = selected
        if original and winner:
            # Inspect only the transition that supplied the issued prediction.
            event = next(e for e in reversed(model.session.kernel.episodes)
                         if e.metadata["step"] == model.clock and e.result.metadata["rule_id"] == winner)
            direct += int((winner, event.result.metadata["rule_version"]) == original)
            for call in event.result.trace:
                if call.success and (call.transition_id, call.version) == original:
                    child_calls += 1
                    if witness is None:
                        witness = dict(step=step, x=x, prediction=yhat, actual=target(x), **trace,
                                       child=original, outputs=call.metadata["outputs"])
        tail = tail + 1 if abs(yhat - target(x)) < 1e-10 else 0
        model.settle(target(x))
        if original and removed is None and not any(
                (r.rule_id, r.version) == original and r.status == "active"
                for r in model.library.macro_rules()):
            removed = step
    errors = [model.predict(x, 0.) - target(x) for x in samples[TRAIN:]]
    assert model.clock == end
    return dict(changes=changes, old_inactive_at=removed, old_direct=direct, old_calls=child_calls,
                first_call=witness, exact_tail_start=TRAIN-tail+1 if tail else None,
                active=model.active(), mse=mean(e*e for e in errors),
                exact=sum(abs(e) < 1e-10 for e in errors))


def run(seed):
    rng = Random(seed)
    blocks = [[tuple(rng.uniform(.5, 1.5) for _ in range(4)) for _ in range(TRAIN+TEST)]
              for _ in range(3)]
    result = dict(seed=seed, cold_return=phase(fresh(), blocks[2]))
    for name, sign in (("plus", 1), ("minus", -1)):
        model = fresh()
        a = phase(model, blocks[0])
        last = a["changes"][-1]["winner"]
        original = next((r.rule_id, r.version) for r in model.library.macro_rules()
                        if r.rule_id == last and r.status == "active")
        if sign < 0:
            # Hold B fixed. Supply the frozen output of A as a fifth input
            # to a fresh search, paired against the same predictor on
            # independent inputs. This checks availability, not discovery.
            independent = Random(seed + 10000)
            visible = [(*x, model.predict(x, 0.)) for x in blocks[1]]
            control = [(*x, model.predict(tuple(independent.uniform(.5, 1.5)
                                                for _ in x), 0.)) for x in blocks[1]]
            result["visible"] = phase(fresh(), visible, sign)
            result["unrelated"] = phase(fresh(), control, sign)
        b = phase(model, blocks[1], sign, original)
        back = phase(model, blocks[2], original=original)
        result[name] = dict(a=a, original=original, b=b, cold_b=phase(fresh(), blocks[1], sign),
                            back=back)
    return result


def summarize(rows):
    report = {}
    for name in ("plus", "minus"):
        runs = [r[name] for r in rows]
        removed = [r["b"]["old_inactive_at"] for r in runs if r["b"]["old_inactive_at"]]
        report[name] = dict(
            b_exact=sum(r["b"]["exact"] for r in runs),
            cold_b_exact=sum(r["cold_b"]["exact"] for r in runs),
            b_mse=mean(r["b"]["mse"] for r in runs),
            cold_b_mse=mean(r["cold_b"]["mse"] for r in runs),
            seeds_reusing=sum(bool(r["b"]["old_calls"]) for r in runs),
            calls=sum(r["b"]["old_calls"] for r in runs), old_inactive_at=removed,
            recovered_original=sum(bool(r["back"]["old_direct"]) for r in runs),
            return_exact=sum(r["back"]["exact"] for r in runs),
            return_median=median(r["back"]["exact_tail_start"] for r in runs),
            cold_return_median=median(r["cold_return"]["exact_tail_start"] for r in rows))
    report["minus_operand"] = {arm: dict(exact=sum(r[arm]["exact"] for r in rows),
                                         mse=mean(r[arm]["mse"] for r in rows))
                               for arm in ("visible", "unrelated")}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/feedback_integrity/rule_reuse_audit.json"))
    path = parser.parse_args().out
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(run, SEEDS))
    report = summarize(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(train=TRAIN, test=TEST, summary=report, runs=rows),
                               indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2))
