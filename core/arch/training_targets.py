"""Single-component fits that can reuse a fixed state representation.

The host owns replay selection, graph refresh, growth, reviews and activation
of the behavior policy. A partial fit must not silently perform any of them.
"""
from copy import copy, deepcopy

from .targets import chronological


def independent_targets(system) -> tuple[str, ...]:
    """Return the components that can be fitted outside the full host pass."""
    world, value = system.world, system.value
    state_map = getattr(value, "state_map", None)
    # Plain quadratic Q has no fitted feature map and never consumes the
    # refit flag. Only a fitted basis can actually be pending replacement.
    pending_basis = (getattr(value, "_refit_features", False)
                     and (state_map is not None or getattr(value, "feature_map", None) is not None))
    # A reviewed policy depends on the joint model. A stage transition or
    # pending change of basis likewise needs the host's coordinated refresh.
    if (getattr(value, "read_only", False) or pending_basis
            or system.config.stage_wiring or system.stage_bridge is not None
            or system.virtual_bridge is not None or system.event_guard is not None
            or system._reflection() is not None or system._world_rule_control() is not None
            or getattr(value, "fast_risk_control_review", False)):
        return ()

    targets = []
    # A world refit can consume a replay review or create a new basis for
    # residual rules. Those lifecycles belong to the coordinated pass.
    if (callable(getattr(world, "fit", None))
            and getattr(world, "replay_gate", None) is None
            and getattr(world, "rule_bank", None) is None
            and not getattr(world, "concept_growth", False)
            and not getattr(world, "transition_patches", False)
            and not getattr(world, "outcome_rule_kb", False)):
        targets.append("world")

    # Registers require their factual evidence head, review and projection.
    # A shared or online feature basis cannot be replaced under another head.
    provider = getattr(value, "feature_provider", state_map)
    layout = getattr(provider, "feature_map", provider)
    refresh_edges = (system.config.edge_refresh and system.local_learner is None
                     and system.edge_bank is not None and getattr(layout, "edge_features", 0))
    if (callable(getattr(value, "fit", None))
            and system._register_model() is None and system._register_evidence is None
            and not getattr(system.node_bank, "concept_capacity", 0)
            and getattr(value, "fast_head", None) is None
            and getattr(value, "fast_risk_head", None) is None
            and not refresh_edges):
        targets.append("value")
    if callable(getattr(system.termination, "fit", None)):
        targets.append("termination")
    return tuple(targets)


def fit_independent(system, target: str, rows) -> None:
    """Fit exactly one component on the supplied real rows, once per address."""
    if target not in independent_targets(system):
        raise ValueError(f"independent fit unavailable for {target!r}")
    ordered = chronological(rows)
    if not ordered:
        # In particular, TerminationModel.fit clears its old horizon weights.
        raise ValueError("independent fit requires training rows")
    # Replay resets the episode cursors. Keep the live observation history
    # intact while reading the same already deployed graph and world model.
    replay = copy(system)
    replay.encoder, replay.memory = deepcopy((system.encoder, system.memory))
    encoded = replay.encode_transitions(
        ordered, observe_regions=False, observe_edges=False, track_candidates=False)
    getattr(system, target).fit(encoded)
