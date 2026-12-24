"""Learn when to inspect the existing outward predictor under hidden changes.

The initial estimate is shared and excluded from the incremental call counts.
An inspection runs only the coarse alternative analysis. A review integrates
acceleration. Prices are experimental utility units, independent of elapsed
time. Only the evaluator knows the regime or the other arms' forecasts.
Recovery measures continued adaptation on fresh inputs.
"""
from collections import Counter
from copy import deepcopy
from math import isclose
from random import Random

from core.arch.demand_prediction import DemandPredictor
from core.arch.self_monitoring import SelfMonitor
from probes.demand_prediction_probe import MOTION, _issue, _observe, _successor


QUERY = MOTION[1]
INSPECT_COST, REVIEW_UNITS = .05, 4
LEARN = ("no_check", "shuffled", "no_history", "history")
ARMS = ("initial", "always_review", "ambiguity") + LEARN


def _forecast(arm, obs, initial, predictor, model, learn, displaced=None):
    calls = Counter(checks=0, reviews=0, coarse_fields=0, fine_fields=0)

    def inspect():
        calls["checks"] += 1
        inputs = displaced if arm == "shuffled" else obs
        result, fields = _issue((QUERY,), inputs, "demand", predictor, budget=0)
        calls["coarse_fields"] += len(fields["coarse"])
        if fields["fine"]:
            raise AssertionError("inspection requested a fine estimate")
        return len(result.possible[QUERY.name]) != 1

    def review():
        calls["reviews"] += 1
        result, fields = _issue((QUERY,), obs, "always_fine")
        calls["fine_fields"] += len(fields["fine"])
        return result.answers[QUERY.name]

    if arm in ("initial", "always_review", "ambiguity"):
        refine = arm == "always_review" or (arm == "ambiguity" and inspect())
        return review() if refine else initial, calls, None

    report = model.issue(initial, () if arm == "no_check" else (inspect,), review, learn=learn)
    fee = INSPECT_COST * (calls["checks"] + REVIEW_UNITS * calls["reviews"])
    if (calls["checks"] != int(report.checked is not None)
            or calls["reviews"] != int(report.reviewed)
            or not isclose(report.trace.cost, fee)):
        raise AssertionError("monitor trace disagrees with actual provider calls")
    return report.answer, calls, report


def _block(case, models, rng, noise, samples, *, learn):
    predictor = DemandPredictor((QUERY,))
    totals = {arm: Counter() for arm in ARMS}
    # Rotate only pre-existing observations, before sampling disturbances.
    observations = [_observe(rng, case) for _ in range(samples)]
    for i, obs in enumerate(observations):
        first, _ = _issue((QUERY,), obs, "first_coarse")
        initial = first.answers[QUERY.name]
        forecasts = {arm: _forecast(arm, obs, initial, predictor, models.get(arm),
                                    learn, observations[i-1])
                     for arm in ARMS}
        state = _successor(obs, noise)
        actual = QUERY.answer(*(state[field] for field in QUERY.fields))
        # The reference review is available for paired scoring only.
        correctable = initial != actual and forecasts["always_review"][0] == actual
        for arm, (answer, calls, report) in forecasts.items():
            if learn and report is not None:
                calls["updates"] = len(models[arm].settle(report, actual))
            counts = totals[arm]
            counts.update(calls)
            counts["errors"] += int(answer != actual)
            counts["false_stops"] += int(answer != actual and not calls["reviews"])
            counts["missed_fixes"] += int(correctable and not calls["reviews"])
            counts["spoiled"] += int(initial == actual and answer != actual)

    scores = {}
    for arm, counts in totals.items():
        cost = INSPECT_COST * (counts["checks"] + REVIEW_UNITS * counts["reviews"])
        scores[arm] = dict(counts, samples=samples, cost=cost,
                           net=(samples - counts["errors"] - cost) / samples)
    # Descriptive hindsight reference, never an input to either policy.
    best_unchecked = max(scores[arm]["net"] for arm in ("initial", "always_review"))
    for arm in ("ambiguity", *LEARN):
        scores[arm]["gain_over_best_unchecked"] = scores[arm]["net"] - best_unchecked
    return scores


def _models(seed):
    return {arm: SelfMonitor(0 if arm == "no_check" else 1, seed=seed,
                             use_history=arm != "no_history", cost=INSPECT_COST,
                             review_units=REVIEW_UNITS)
            for arm in LEARN}


def run(seed=41, *, train=1024, test=256):
    """Keep each learner across all phases, with separate test streams."""
    if any(type(n) is not int or n < 1 for n in (train, test)):
        raise ValueError("train and test must be positive sample counts")
    models = _models(seed)
    online = Random(seed), Random(seed + 1_000_000)
    frozen = Random(seed + 2_000_000), Random(seed + 3_000_000)
    stages = {}
    for phase, case in (("motion", "motion"), ("strong_force", "strong_force"),
                        ("recovery", "motion")):
        stages[phase] = dict(online=_block(case, models, *online, train, learn=True),
                             frozen=_block(case, models, *frozen, test, learn=False))
        if phase == "motion":
            original = deepcopy(models)

    def replay(agents):
        return _block("motion", agents, Random(seed + 2_000_000), Random(seed + 3_000_000),
                      test, learn=False)

    for arm in original:
        original[arm].policy = models[arm].policy
    return dict(seed=seed, train=train, test=test, query=QUERY.name,
                old=replay(models), matched=replay(original),
                inspect_cost=INSPECT_COST, review_cost=INSPECT_COST * REVIEW_UNITS,
                stages=stages)
