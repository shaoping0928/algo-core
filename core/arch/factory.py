"""Reference construction of the architecture layer."""
from __future__ import annotations

from dataclasses import replace
from typing import Callable

from .feature_gate import FeatureGate
from .features import RBFFeatureMap
from .interfaces import Environment
from .node_features import NodeFeatureMap
from .loop import System, SystemConfig
from .reference import (
    EdgeAwareQPlanner,
    FittedQ,
    IdentityEncoder,
    MonteCarloValue,
    NullMemory,
    QPlanner,
    RidgeWorldModel,
    RiskAwareQPlanner,
    RolloutPlanner,
    ScalarObjective,
)
from .termination import TerminationModel


def build_slot_growth_system(
    env_factory: Callable[[int], Environment],
    config: SystemConfig | None = None,
    memory=None,
    **kwargs,
) -> System:
    """Opt-in profile: fitted-Q plus control-gated slot growth.

    This is not the default stack.  After growth the value model is asked to
    refit its basis centers, so RBF and NodeFeatureMap can represent the new
    slot.  A replay window is enabled by default to retain coverage while the
    behavior policy changes.  The profile keeps the normal fitted-Q/world-
    lookahead machinery and only enables the fixed-slot growth/gate path.
    """
    config = replace(
        config or SystemConfig(),
        slot_growth=True,
        slot_growth_start_round=1,
        slot_gate=True,
        slot_gate_mode="control",
        slot_control_top_groups=8,
        slot_post_validate=True,
    )
    kwargs.setdefault("feature_map", "quadratic")
    kwargs.setdefault("lookahead", True)
    kwargs.setdefault("replay_size", 1500)
    return build_reference_q_system(
        env_factory, config, memory=memory, **kwargs,
    )


def build_reference_system(
    env_factory: Callable[[int], Environment],
    config: SystemConfig | None = None,
    memory=None,
    quadratic: bool = False,
    outcomes: bool = False,
    outcome_ridge: float = 1e-3,
    positive_weight: float = 5.0,
    node_bank=None,
    edge_bank=None,
) -> System:
    """Build the minimal stack: identity state, ridge model, MC value, rollout."""
    config = config or SystemConfig()
    env = env_factory(config.seed)
    encoder = IdentityEncoder(env.obs_dim)
    memory = memory if memory is not None else NullMemory()
    state_dim = (
        int(node_bank.dim) if node_bank is not None
        else encoder.dim + memory.dim
    )
    world = RidgeWorldModel(
        state_dim, env.action_space, outcomes=outcomes,
        outcome_ridge=outcome_ridge, positive_weight=positive_weight,
    )
    value = MonteCarloValue(
        state_dim, gamma=config.gamma, quadratic=quadratic,
    )
    planner = RolloutPlanner(config.horizon, max_history=config.max_history)
    objective = ScalarObjective(config.gamma)
    return System(
        env_factory=env_factory,
        encoder=encoder,
        memory=memory,
        world=world,
        value=value,
        planner=planner,
        objective=objective,
        config=config,
        node_bank=node_bank,
        edge_bank=edge_bank,
    )


def build_reference_q_system(
    env_factory: Callable[[int], Environment],
    config: SystemConfig | None = None,
    memory=None,
    quadratic: bool = True,
    ridge: float = 1e-4,
    inner_iters: int = 8,
    tau: float = 0.5,
    risk_weight: float = 0.0,
    goal_bonus: float = 0.0,
    normalize: bool = False,
    feature_map: str = "quadratic",
    rbf_centers: int = 64,
    rbf_seed: int = 0,
    error_weighting: bool = False,
    replay_size: int = 0,
    lookahead: bool = False,
    lookahead_blend: float = 0.5,
    lookahead_risk: float | None = None,
    veto_threshold: float = 1.1,
    outcomes: bool = False,
    outcome_ridge: float = 1e-3,
    positive_weight: float = 5.0,
    outcome_goal_bonus: float | None = None,
    node_bank=None,
    edge_bank=None,
    node_values: bool = True,
    node_regions: bool = True,
    node_edge_features: bool = True,
    node_include_rbf: bool = True,
    node_rbf_centers: int = 64,
    node_normalize: bool = True,
    node_feature_gate: bool = False,
    gate_threshold: float = 0.5,
    gate_temperature: float = 0.1,
    edge_lookahead: bool = False,
    edge_blend: float = 0.5,
    edge_risk: float = 0.0,
    edge_outcome: float = 0.0,
    edge_prefer_cross: bool = True,
    edge_shrink: float = 5.0,
    termination: bool = False,
) -> System:
    """The fitted-Q stack: Bellman backups, greedy Q, same loop."""
    config = config or SystemConfig()
    if replay_size > 0:
        config = replace(config, replay_size=int(replay_size))
    env = env_factory(config.seed)
    encoder = IdentityEncoder(env.obs_dim)
    memory = memory if memory is not None else NullMemory()
    state_dim = (
        int(node_bank.dim) if node_bank is not None
        else encoder.dim + memory.dim
    )
    world = RidgeWorldModel(
        state_dim, env.action_space,
        outcomes=outcomes, outcome_ridge=outcome_ridge,
        positive_weight=positive_weight,
    )
    if feature_map not in ("quadratic", "rbf", "node"):
        raise ValueError("unknown feature_map: %s" % feature_map)
    state_map = None
    basis = None
    if feature_map == "node":
        if node_bank is None:
            raise ValueError("feature_map='node' requires node_bank")
        base_map = NodeFeatureMap(
            node_bank, edge_bank=edge_bank,
            include_values=bool(node_values),
            include_regions=bool(node_regions),
            include_edges=bool(node_edge_features),
            include_rbf=bool(node_include_rbf),
            rbf_centers=node_rbf_centers,
            rbf_seed=rbf_seed,
            normalize=bool(node_normalize),
        )
        if node_feature_gate:
            protected_from = (
                base_map.node_feature_dim
                if base_map.rbf is not None
                else base_map.dim - 1
            )
            state_map = FeatureGate(
                base_map,
                protected_from=protected_from,
                threshold=gate_threshold,
                temperature=gate_temperature,
            )
        else:
            state_map = base_map
    elif feature_map == "rbf":
        basis = RBFFeatureMap(n_centers=rbf_centers, seed=rbf_seed)
    value = FittedQ(
        state_dim, env.action_space, gamma=config.gamma,
        quadratic=quadratic, ridge=ridge,
        inner_iters=inner_iters, tau=tau,
        risk_weight=risk_weight, goal_bonus=goal_bonus,
        normalize=normalize, feature_map=basis,
        error_weighting=error_weighting, state_map=state_map,
    )
    termination_model = None
    if termination:
        if edge_lookahead or not lookahead:
            raise ValueError(
                "termination requires the risk-aware lookahead planner"
            )
        termination_model = TerminationModel(
            state_dim, env.action_space,
            horizons=(1, max(int(config.horizon), 1)),
        )
    planner_horizon = (
        int(config.horizon) if config.multi_step_planner else 1
    )
    if edge_lookahead:
        if node_bank is None or edge_bank is None:
            raise ValueError(
                "edge_lookahead requires node_bank and edge_bank"
            )
        planner = EdgeAwareQPlanner(
            node_bank, edge_bank,
            blend=edge_blend,
            risk_weight=edge_risk,
            outcome_weight=edge_outcome,
            prefer_cross=edge_prefer_cross,
            shrink=edge_shrink,
        )
    elif lookahead:
        planner = RiskAwareQPlanner(
            blend=lookahead_blend,
            risk_weight=(
                float(risk_weight)
                if lookahead_risk is None
                else float(lookahead_risk)
            ),
            veto_threshold=veto_threshold,
            goal_bonus=(
                float(goal_bonus)
                if outcome_goal_bonus is None
                else float(outcome_goal_bonus)
            ),
            horizon=planner_horizon,
            termination=termination_model,
            max_history=config.max_history,
        )
    else:
        planner = QPlanner()
    objective = ScalarObjective(
        config.gamma, risk_weight=float(risk_weight),
    )
    return System(
        env_factory=env_factory,
        encoder=encoder,
        memory=memory,
        world=world,
        value=value,
        planner=planner,
        objective=objective,
        config=config,
        node_bank=node_bank,
        edge_bank=edge_bank,
        termination=termination_model,
    )
