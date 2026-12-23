"""Frozen leave-one-rule-out forecasts along real action sequences.

This retrospective audit is never a control review. It measures the effect of
each active rule as a direct output, retaining nested uses of its definition.
"""
from __future__ import annotations

from copy import copy, deepcopy

import numpy as np

from .rule_sharing import encode_term
from .targets import contiguous_spans


def _view(world, omit=None, *, winner_only=False):
    """Use the same predictor and fallback arbitration in every variant."""
    view = copy(world)
    bank = view.rule_bank = copy(world.rule_bank)
    # Inspect the active pool even when deployment has not been approved.
    # The real review, including its intervention flag, remains untouched.
    bank.control = None
    if winner_only:
        # Freeze the same pool, scores and background. Only the arbitration
        # setting changes. The learners' shared internals are read-only here.
        bank.learners = tuple(copy(m) for m in bank.learners)
        for learner in bank.learners:
            learner.weighted_predictions = False
    if omit is not None:
        coord, rule_id, version = omit
        learners = list(bank.learners)
        learner = learners[coord] = deepcopy(learners[coord])
        learner.library.retire(rule_id, version)
        bank.learners = tuple(learners)
    return view


def _rollout(world, origins, histories, actions, horizons, dim):
    # Only the original state and commands enter the recurrence. predict_batch
    # updates the model's memory window using its own simulated observations.
    states = origins.copy()
    history = histories.copy()
    endpoints = {}
    for depth, command in enumerate(actions.T, 1):
        states = world.predict_batch(states, command, history)
        if not np.isfinite(states).all():
            raise ValueError("non-finite recursive forecast")
        if history.shape[1]:
            history = np.column_stack((command, history[:, :-1]))
        if depth in horizons:
            endpoints[depth] = states[:, :dim].copy()
    return endpoints


def audit_rule_trajectories(world, rows, *, horizons=(1, 4, 12), scale=None):
    """Audit a frozen RidgeWorldModel on held-out StateTransition rows.

    Each horizon uses identical origins, excluding gaps, warmup, incomplete
    suffixes and terminal targets (which might be reset observations). Positive
    gain is a reduction of endpoint MSE due to the rule. Report all active
    versions, including those whose removal never changes the forecast.
    For a weighted pool, also compare the full pool with single-winner
    arbitration on the very same origins, actions and model checkpoint.
    """
    horizons = tuple(horizons)
    if (not horizons or any(type(h) is not int or h < 1 for h in horizons)
            or tuple(sorted(set(horizons))) != horizons):
        raise ValueError("expected increasing positive horizons")
    bank = world.rule_bank
    if world.weights is None or bank is None or bank.baseline is not None:
        raise ValueError("expected a fitted world with a settled rule bank")
    dim = len(bank.learners)
    scale = np.ones(dim) if scale is None else np.asarray(scale, dtype=float)
    if scale.shape != (dim,) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("expected positive finite scales for the observation coordinates")

    longest = horizons[-1]
    starts = []
    for span in contiguous_spans(rows):
        stop = len(span) - int(span[-1].signal.done)
        for i in range(stop - longest + 1):
            info = span[i].state.info
            if not info.get("rule_warmup") and not info.get("history_truncated"):
                starts.append((span, i))
    rules = [
        dict(coordinate=coord, rule_id=r.rule_id, version=r.version,
             expression=r.metadata["expression"], term=encode_term(learner.expressions[r.rule_id]),
             born=r.metadata.get("born"), verified_step=r.metadata.get("verified_step"),
             verified_revision=r.metadata.get("verified_revision"),
             horizons={})
        for coord, learner in enumerate(bank.learners)
        for r in learner.library.macro_rules() if r.status == "active"
    ]
    control = bank.control
    result = dict(scope="active_pool_shadow", windows=len(starts),
                  episodes=len({s[i].episode for s, i in starts}),
                  control_allowed=control is None or control.allowed(),
                  world_version=control.version if control is not None else None,
                  horizons=list(horizons), scale=scale.tolist(), rules=rules)
    weighted = any(getattr(m, "weighted_predictions", False) for m in bank.learners)
    if weighted:
        result["weighted_vs_winner"] = {}
    if not starts or not rules:
        return result

    origins = np.stack([s[i].state.as_array() for s, i in starts])
    histories = world._history_block([s[i].history for s, i in starts], len(starts))
    actions = np.asarray([[r.action for r in s[i:i+longest]] for s, i in starts])
    if (origins.shape != (len(starts), world.state_dim) or not np.isfinite(origins).all()
            or not np.isfinite(histories).all() or not np.isin(actions, world.action_space).all()):
        raise ValueError("invalid origin or command sequence")
    inputs = origins, histories, actions, horizons, dim
    full = _rollout(_view(world), *inputs)
    targets = {h: np.stack([s[i+h-1].next_state.as_array()[:dim] for s, i in starts])
               for h in horizons}
    for target in targets.values():
        if target.shape != (len(starts), dim) or not np.isfinite(target).all():
            raise ValueError("invalid observed target")
    with np.errstate(over="raise", invalid="raise"):
        losses = {h: ((full[h] - targets[h]) / scale)**2 for h in horizons}

        def compare(view, reference):
            alternative = _rollout(view, *inputs)
            stats = {}
            for h in horizons:
                loss = ((alternative[h] - targets[h]) / scale)**2
                gains = loss - losses[h]
                means = gains.mean(axis=1)
                changed = np.any(alternative[h] != full[h], axis=1)
                stats[str(h)] = dict(
                    changed=int(changed.sum()), improved=int((means > 0).sum()),
                    harmed=int((means < 0).sum()), full_mse=float(losses[h].mean()),
                    **{reference: float(loss.mean())}, gain=float(means.mean()),
                    gain_by_coordinate=gains.mean(axis=0).tolist())
            return stats

        if weighted:
            result["weighted_vs_winner"] = compare(_view(world, winner_only=True), "winner_mse")
        for row in rules:
            omit = row["coordinate"], row["rule_id"], row["version"]
            row["horizons"] = compare(_view(world, omit), "without_mse")
    return result
