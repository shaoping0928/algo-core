"""Bounded credit along one committed wiring, then a fresh episode.

Successes raise the stage value. Failures lower it. Censored goals and
unwired actions stay out of the update. The fresh candidates are not part
of the training goals.
"""

import json
from pathlib import Path

from core.arch.stage_feedback import (
    Candidate,
    FactorBelief,
    GoalTrace,
    StageBelief,
    WiringBelief,
    absolute_error,
    guided_action,
    proposed_factors,
    settle,
    settle_all,
)


CROSSING, ALIGN, HEIGHT = 5, 1, 0


def success():
    return GoalTrace(
        CROSSING, 0.0, (ALIGN,), 1, (HEIGHT, ALIGN),
        (HEIGHT, ALIGN, 99), CROSSING, 1.0,
    )


def failure():
    return GoalTrace(
        CROSSING, 1.0, (ALIGN,), 1, (HEIGHT, ALIGN),
        (HEIGHT, ALIGN), None, 0.0,
    )


def candidates():
    return (
        Candidate(0, 1.0, (HEIGHT,)),
        Candidate(1, 0.2, (HEIGHT, ALIGN)),
    )


def main():
    raised, up = settle(WiringBelief(), success(), rate=0.5, clip=1.0)
    confident = WiringBelief(
        (StageBelief(CROSSING, 1.0, 1),),
        (FactorBelief(CROSSING, ALIGN, 1, 1, 1, 1.0),),
    )
    lowered, down = settle(confident, failure(), rate=0.5, clip=1.0)
    _same, censored = settle(raised, GoalTrace(
        CROSSING, 0.0, (ALIGN,), 1, (ALIGN,), (ALIGN,), None, -5.0,
        role="censored", censored=True,
    ))
    train = tuple(success() for _ in range(6))
    holdout = tuple(success() for _ in range(4))
    initial = WiringBelief()
    updated = settle_all(initial, train, rate=0.5, clip=1.0)
    learned = settle_all(WiringBelief(), (success(),), rate=1.0, clip=1.0)
    discouraged = settle_all(confident, (failure(),), rate=1.0, clip=1.0)
    body = {
        "success": {
            "error": up.error,
            "value": raised.value_of(CROSSING),
            "factor_credit": raised.factor_of(CROSSING, ALIGN).credit,
            "ignored": list(up.ignored_nodes),
        },
        "failure": {
            "error": down.error,
            "value": lowered.value_of(CROSSING),
            "factor_credit": lowered.factor_of(CROSSING, ALIGN).credit,
        },
        "censored_applied": censored.applied,
        "holdout_mae": {
            "before": absolute_error(initial, holdout),
            "after": absolute_error(updated, holdout),
        },
        "fresh_episode": {
            "before_action": guided_action(WiringBelief(), CROSSING, candidates()),
            "after_success_action": guided_action(learned, CROSSING, candidates()),
            "after_success_factors": list(proposed_factors(learned, CROSSING)),
            "after_failure_action": guided_action(discouraged, CROSSING, candidates()),
            "after_failure_factors": list(proposed_factors(discouraged, CROSSING)),
        },
    }
    path = Path("results") / "architecture_stage_feedback.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2), encoding="utf-8")
    print(json.dumps(body, indent=2))


if __name__ == "__main__":
    main()
