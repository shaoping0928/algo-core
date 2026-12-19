"""Inspect fast-risk evidence and planner sensitivity on controlled inputs.

Run with python -B -m probes.joint_p0_gate_check [--out PATH]. The JSON is a
measurement, not a golden file. Only the experimental inputs are constrained.
No task trajectories, saved models or learning defaults are modified.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from core.arch.forest_field import LocalForestValue
from core.arch.online_value import OnlineValueHead
from core.arch.readout import ReadoutBank
from core.arch.score_policy import ScorePolicy
from core.arch.types import Signal, State, StateTransition


class ConstantField:
    """Keep the base predictor fixed while observing the risk evidence."""

    read_only = False
    pain_gamma = 0.8

    def __init__(self, pain=0., target="horizon", horizon=1):
        self.pain = pain
        self.effective_risk_target = target
        self.pain_horizon = horizon

    def predict_batch(self, states):
        return np.full(len(states), self.pain), np.zeros(len(states))


def attach(bank):
    bank.enable_fast_risk(OnlineValueHead(1), gate=True, residual_deadzone=1e-3)
    return bank


def evidence(bank):
    return dict(steps=bank.fast_risk_steps, positive_steps=bank.fast_risk_positive_steps,
                base_mse=bank.fast_risk_base_mse, candidate_mse=bank.fast_risk_cand_mse,
                advantage=bank.fast_risk_advantage, gate=bank.fast_risk_gate_value)


def near_tie(bank):
    """Keep the same two candidate values while changing only fast risk."""
    x = np.array([[1.], [1.005]])
    values = np.array([0., 10.])
    policy = ScorePolicy(risk_weight=100., value_weight=1e-4)

    def costs(scale):
        view = bank.shadow_readout()
        view.fast_risk_scale = scale
        risk, _ = view.decision_batch(x)
        cost = policy.score(risk, risk, values, values, np.ones(2), np.zeros(2))[0]
        return dict(risk=risk.tolist(), cost=cost.tolist(), choice=int(np.argmin(cost)))

    raw = bank.fast_risk_scale * bank.fast_risk_head.predict(x)
    return dict(x=x.ravel().tolist(), values=values.tolist(), raw=raw.tolist(),
                raw_gap=float(np.ptp(raw)), deadzone=bank.fast_risk_residual_deadzone,
                gate=bank.fast_risk_gate_value, off=costs(0.), on=costs(bank.fast_risk_scale))


def refit():
    field = LocalForestValue(n_trees=4, use_boundary_rules=True)
    bank = attach(ReadoutBank(field))
    x = np.array([[-1.], [1.]])
    target = np.array([0., 1.])
    rows = []
    for i in range(384):
        state = State(x[i % 2])
        signal = Signal(pain=float(target[i % 2]), done=True)
        bank.arrival_feedback().observe(state, signal)
        rows.append(StateTransition(state, 0, state, signal, episode=i))

    def snapshot():
        base = bank.field.predict_batch(x)[0]
        combined = bank.predict_batch(x)[0]
        return dict(evidence=evidence(bank), base=base.tolist(), combined=combined.tolist(),
                    base_mse=float(np.mean((target-base)**2)),
                    combined_mse=float(np.mean((target-combined)**2)))

    choices = near_tie(bank)
    before = snapshot()
    # Replace the fast head on a separate bank to isolate each version change.
    swapped = bank.shadow_readout()
    attach(swapped)
    bank.fit(rows)
    return dict(before=before, after_refit=snapshot(),
                after_fast_head_replaced=evidence(swapped)), choices


def delayed(horizon=128):
    """Freeze each ungated forecast at issue time, before revealing the event."""
    assert horizon >= 2
    bank = attach(ReadoutBank(ConstantField(horizon=horizon)))
    state = State(np.ones(1))
    feedback = bank.arrival_feedback()
    pains = np.zeros(horizon)
    pains[-1] = 1.
    forecasts = []
    for i, pain in enumerate(pains):
        view = bank.shadow_readout()
        view.fast_risk_use_gate = False
        forecasts.append(float(view.predict_batch(state.as_array()[None])[0][0]))
        feedback.observe(state, Signal(pain=float(pain), done=i == horizon-1))
    targets = np.maximum.accumulate(pains[::-1])[::-1]
    return dict(horizon=horizon, events=int(np.count_nonzero(pains)),
                positive_targets=int(np.count_nonzero(targets)),
                issued_candidate_mse=float(np.mean((targets-forecasts)**2)),
                issued_base_mse=float(np.mean(targets**2)), settled=evidence(bank))


def td():
    bank = attach(ReadoutBank(ConstantField(pain=.5, target="td")))
    state = State(np.ones(1))
    episodes, steps = 4, 96
    for _ in range(episodes):
        feedback = bank.arrival_feedback()
        for i in range(steps):
            feedback.observe(state, Signal(pain=0., done=i == steps-1))
    return dict(episodes=episodes, steps_per_episode=steps, events=0,
                base_prediction=bank.field.pain, settled=evidence(bank))


def weak_gate():
    """Inject a fixed weak gate and compare it with the fully weighted candidate."""
    bank = attach(ReadoutBank(ConstantField()))
    bank.fast_risk_head.weights[0] = .2
    x = np.array([[3.], [1000.]])

    def correction(gate):
        bank.fast_risk_gate_value = gate
        return bank.predict_batch(x)[0] - bank.field.predict_batch(x)[0]

    weak = .01
    full = correction(1.)
    return dict(x=x.ravel().tolist(), weak_gate=weak, full=full.tolist(),
                weak=correction(weak).tolist(), linear_reference=(weak*full).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    versions, contrast = refit()
    result = dict(versions=versions, delayed=delayed(), td=td(),
                  weak_gate=weak_gate(), near_tie=contrast)
    data = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(data + "\n", encoding="utf8")
    else:
        print(data)


if __name__ == "__main__":
    main()
