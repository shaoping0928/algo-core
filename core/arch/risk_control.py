"""Authorize a frozen fast risk predictor using disjoint factual episodes."""
from copy import deepcopy

from .control_review import review_control, validate_review_args


def review_fast_risk(system, seed_base, pairs_per_window, confidence, calibration_worlds):
    """Separate evidence for prediction from evidence for changing actions.

    A frozen copy collects forecasts without modifying either head. Once
    calibrated, its score is fixed throughout both randomized review windows.
    Only the actual episode is scored. The comparison plan never takes a step.
    """
    bank = system.value
    if not getattr(bank, "fast_risk_control_review", False) or bank.fast_risk_head is None:
        raise ValueError("requires fast_risk with fast_risk_control_review")
    validate_review_args(seed_base, pairs_per_window, confidence)
    if type(calibration_worlds) is not int or calibration_worlds < 1:
        raise ValueError("calibration_worlds must be a positive integer")
    version = bank.fast_risk_version
    if (getattr(system, "_risk_review_version", None) == version
            or bank.fast_risk_trial_version is not None):
        raise RuntimeError("this fast risk policy has already been reviewed")
    frozen = system._stage_review_view()
    candidate = frozen.value
    candidate.clear_fast_risk_evidence()
    system._review_worlds.reserve(seed_base, calibration_worlds)
    system._risk_review_version = version
    system.fast_risk_review = dict(version=version, approved=False, reason="interrupted",
                                   seed_base=seed_base)
    for seed in range(seed_base, seed_base + calibration_worlds):
        frozen._evaluate(1, seed, False, review=True, risk_calibration=True)
    calibration = dict(seed_base=seed_base, worlds=calibration_worlds,
                       samples=candidate.fast_risk_evidence_steps,
                       positives=candidate.fast_risk_positive_steps,
                       baseline_mse=candidate.fast_risk_base_mse,
                       candidate_mse=candidate.fast_risk_cand_mse,
                       gain=candidate.fast_risk_advantage,
                       gate=candidate.fast_risk_gate_value)

    def rollout(seed, enabled):
        candidate.fast_risk_trial_version = version if enabled else None
        try:
            return frozen._evaluate(1, seed, False, review=True, risk_review=True)
        finally:
            candidate.fast_risk_trial_version = None

    control_start = seed_base + calibration_worlds
    if candidate.fast_risk_use_gate and candidate.fast_risk_gate_value <= 0.:
        report = dict(seed_base=control_start, windows=[], ledger=[], approved=False,
                      reason="prediction_gate_closed")
    else:
        report = review_control(rollout, seed_base=control_start, pairs_per_window=pairs_per_window,
                                confidence=confidence, reserve=system._review_worlds.reserve)
    report.update(version=version, calibration=calibration)
    collector = getattr(frozen, "_review_shadow_collector", None)
    if collector is not None and collector.has_activity:
        report["self_interface"] = collector.summary()
    bank.adopt_fast_risk_evidence(candidate)
    if report["approved"]:
        bank.fast_risk_approved_version = version
    system.fast_risk_review = deepcopy(report)
    return report
