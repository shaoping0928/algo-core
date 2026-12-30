"""Reference construction of the architecture layer."""
from __future__ import annotations

from dataclasses import replace
from typing import Callable

from .edges import EdgeBank
from .decision_registers import DecisionRegisters, RegisterConfig
from .feature_gate import FeatureGate
from .features import RBFFeatureMap
from .forest_field import LocalForestValue
from .interfaces import Encoder, Environment
from .node_features import NodeFeatureMap
from .nodes import Node, NodeBank
from .online_value import OnlineValueHead
from .readout import ReadoutBank
from .search_monitor import SearchMonitor, SearchMonitorConfig
from .static_features import StaticStateFeatures
from .loop import System, SystemConfig
from .novelty import InputNovelty
from .reference import (
    CircuitMemory,
    DiverseColdStartBehavior,
    EdgeAwareQPlanner,
    FittedQ,
    IdentityEncoder,
    MonteCarloValue,
    NullMemory,
    WindowMemory,
    QPlanner,
    RidgeWorldModel,
    RiskAwareQPlanner,
    RolloutPlanner,
    ScalarObjective,
)
from .sequence_planner import SequenceSearchPlanner
from .stage_bridge import StageBridge
from .stage_recall import StageRecall, StageRecallConfig
from .stage_forecast import StageForecastConfig, StageForecasts
from .termination import TerminationModel
from .transition_operators import TransitionOperatorConfig
from .discovery_budget import AdaptiveProposalConfig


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
        slot_post_validate=False,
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
    encoder: Encoder | None = None,
    quadratic: bool = False,
    outcomes: bool = False,
    outcome_ridge: float = 1e-3,
    positive_weight: float = 5.0,
    node_bank=None,
    edge_bank=None,
) -> System:
    """Build the minimal stack: identity (or pluggable) state, ridge model, MC value, rollout."""
    config = config or SystemConfig()
    env = env_factory(config.seed)
    encoder = IdentityEncoder(env.obs_dim) if encoder is None else encoder
    memory = memory if memory is not None else NullMemory()
    state_dim = (
        int(node_bank.dim) if node_bank is not None
        else encoder.dim + memory.dim
    )
    world = RidgeWorldModel(
        state_dim, env.action_space, outcomes=outcomes,
        outcome_ridge=outcome_ridge, positive_weight=positive_weight,
        history_dim=config.max_history,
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
    registers: RegisterConfig | None = None,
    local_value_capacity: int = 0,
) -> System:
    """The fitted-Q stack: Bellman backups, greedy Q, same loop."""
    config = config or SystemConfig()
    if replay_size > 0:
        config = replace(config, replay_size=int(replay_size))
    env = env_factory(config.seed)
    encoder = IdentityEncoder(env.obs_dim)
    lag = registers.concept_lag if registers else 0
    if registers and (lag or registers.value_concepts):
        config = replace(config, experience_tree=True)
        if lag:
            if memory is None:
                memory = WindowMemory(env.obs_dim, lag+1)
            if not (isinstance(memory, WindowMemory) and memory.history == lag+1
                    and memory.obs_dim == env.obs_dim):
                raise ValueError("register concept lag requires a matching observation window")
            if node_bank is not None and (node_bank.dim != env.obs_dim+memory.dim or
                    not all(node_bank.observed_mask[:env.obs_dim]) or
                    any(node_bank.observed_mask[env.obs_dim:])):
                raise ValueError("concept window requires an observed prefix and private history")
    memory = memory if memory is not None else NullMemory()
    state_dim = (
        int(node_bank.dim) if node_bank is not None
        else encoder.dim + memory.dim
    )
    world = RidgeWorldModel(
        state_dim, env.action_space,
        outcomes=outcomes, outcome_ridge=outcome_ridge,
        positive_weight=positive_weight,
        history_dim=config.max_history,
        obs_dim=env.obs_dim if lag else None,
        memory_step_fn=memory.advance_window if lag else None,
    )
    if registers and (lag or registers.value_concepts):
        world.concept_growth = True
        world.concept_lag = lag
    if feature_map not in ("quadratic", "rbf", "node"):
        raise ValueError("unknown feature_map: %s" % feature_map)
    state_map = None
    basis = None
    if registers is not None:
        if feature_map != "quadratic" or lookahead or edge_lookahead or normalize:
            raise ValueError("register reads require the direct fitted-Q feature path")
        if node_bank is None:
            node_bank = NodeBank([
                Node(i, f"coordinate_{i}", "observed" if i < encoder.dim else "latent",
                     i, i+1, i < encoder.dim) for i in range(state_dim)])
        axes = [(n.id, i) for n in node_bank.nodes if n.observed
                for i in range(n.stop-n.start)]
        state_map = DecisionRegisters(
            registers, axes, quadratic, action_space=tuple(env.action_space),
        )
    elif feature_map == "node":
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
        local_value_capacity=local_value_capacity,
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


def build_search_system(
    env_factory: Callable[[int], Environment],
    config: SystemConfig | None = None,
    memory=None,
    step_stride: int = 2,
    beam_width: int = 64,
    n_trees: int = 24,
    max_depth: int = 6,
    min_leaf: int = 2,
    pain_horizon: int = 1,
    risk_weight: float = 100.0,
    sum_pain_weight: float = 0.5,
    value_weight: float = 1e-4,
    risk_stat: str = "max_plus_sum",
    value_aggregation: str = "blend",
    value_blend: float = 0.25,
    drop_terminal: bool = True,
    drop_decreasing_drift: bool = False,
    diverse_cold_start: bool = True,
    cold_start_mode: str = "alternate",
    cold_start_low: float = 0.02,
    cold_start_high: float = 0.35,
    ridge: float = 1e-6,
    robust_mad: float = 8.0,
    pain_gamma: float = 0.80,
    precursor_weight: float = 0.0,
    ensemble_rounds: int = 3,
    max_pos_weight: float = 150.0,
    augment_quadratic: bool = False,
    value_trees: int = 0,
    value_depth: int = 0,
    value_gamma: float | None = None,
    value_target: str = "mc",
    value_td_iters: int = 4,
    value_td_damping: float = 0.5,
    value_td_truncated: str = "bootstrap",
    value_model: str = "forest",
    value_ridge: float = 1.0,
    value_rules_quality_gate: bool = True,
    value_rules_scale: float = 1.0,
    value_rules_confidence: bool = False,
    value_rules_min_streak: int = 0,
    value_td_refit_leaves: bool = False,
    risk_target: str = "horizon",
    td_iters: int = 4,
    td_damping: float = 1.0,
    risk_action: bool = False,
    risk_model: str = "forest",
    risk_ridge: float = 1e-2,
    risk_combine: str = "gated",
    curiosity_weight: float | None = None,
    decision_noise: float | None = None,
    risk_forest_threshold: float = 0.8,
    risk_action_weight: float = 0.0,
    stage_search: bool | None = None,
    stage_prefer_validated_factor: bool = False,
    stage_guard_return: bool = False,
    stage_reward_mode: str = "first",
    stage_return_horizon: int = 0,
    stage_split_credit: bool = False,
    stage_action_contrast: bool = False,
    stage_rule_memory: bool = False,
    stage_partition_memory: bool = False,
    stage_bonus_weight: float = 0.05,
    stage_tie_break: bool = False,
    stage_tie_margin: float = 0.05,
    stage_veto: bool = False,
    stage_risk_guard: float = 0.0,
    stage_cooldown_steps: int = 0,
    node_bank=None,
    edge_bank=None,
    feature_readout: str = "node",
    node_include_edges: bool = True,
    node_include_rbf: bool = False,
    node_rbf_centers: int = 64,
    node_normalize: bool = False,
    node_include_input_edges: bool = True,
    node_include_circuit: bool = True,
    node_circuit_gpu: bool = True,
    node_select_features: bool = True,
    node_min_next_corr: float = 0.0,
    node_max_next_cols: int = 0,
    novelty_mask_drift: bool = False,
    fast_value: bool = False,
    fast_value_lr: float = 1e-3,
    fast_value_scale: float = 0.5,
    fast_value_clip: float = 10.0,
    fast_value_cap_abs: float = 1.0,
    fast_value_cap_frac: float = 0.05,
    fast_value_gate: bool = False,
    fast_value_gate_alpha: float = 0.02,
    fast_value_gate_deadzone: float = 0.01,
    fast_value_gate_warmup: int = 64,
    fast_value_gate_cap_scale: float = 10.0,
    fast_risk: bool = False,
    fast_risk_lr: float = 1e-3,
    fast_risk_scale: float = 0.5,
    fast_risk_clip: float = 2.0,
    fast_risk_gate: bool = True,
    fast_risk_control_review: bool = True,
    fast_risk_gate_alpha: float = 0.02,
    fast_risk_gate_deadzone: float = 0.05,
    fast_risk_gate_warmup: int = 64,
    fast_risk_gate_min_positive: int = 2,
    fast_risk_residual_deadzone: float = 1e-3,
    risk_ensemble_uncertainty_weight: float = 0.0,
    value_uncertainty_bonus: float = 0.0,
    circuit_memory: bool = False,
    use_boundary_rules: bool = False,
    hop_steps: int = 0,
    virtual_bridge: bool = False,
    virtual_bridge_weight: float = 0.0,
    world_residual: bool = False,
    concept_growth: bool = False,
    shared_concept_slots: int = 0,
    transition_patches: bool = False,
    adaptive_replay: bool = False,
    online_transition: bool = False,
    stage_recall: StageRecallConfig | None = None,
    stage_forecasts: StageForecastConfig | None = None,
    residual_rules: bool = False,
    path_tie_break: bool = False,
    beam_tie_reserve: int = 0,
    search_monitor: SearchMonitorConfig | None = None,
    world_rule_review: bool = False,
    world_rule_affine: bool = False,
    world_rule_specialization: bool = False,
    world_rule_sharing: bool = False,
    world_rule_properties: bool = False,
    stage_demand_review: bool = False,
    stage_value_mode: str = "legacy",
    stage_event_horizons: tuple[int, ...] = (),
    world_rule_quick_screen: bool = False,
    world_rule_opportunity_windows: bool = False,
    event_rule_shadow: bool = False,
    dyadic_shadow: bool = False,
    event_inquiry_shadow: bool = False,
    event_scene_shadow: bool = False,
    active_inquiry_explore: bool = False,
    active_inquiry_budget: int = 0,
    event_rule_control_review: bool = False,
    event_rule_dyadic_preview: bool = False,
    event_rule_online_review: bool = False,
    event_rule_online_review_pairs: int = 12,
    stage_dyadic_view: bool = False,
    encoder: Encoder | None = None,
    outcome_rule_kb: bool = False,
    world_rule_operators: TransitionOperatorConfig | None = None,
    world_rule_proposals: AdaptiveProposalConfig | None = None,
    world_rule_weighted_predictions: bool = False,
    unified_self: UnifiedSelfConfig | bool | None = None,
    passive_attributes: PassiveAttributeConfig | bool | None = None,
    component_protocol: bool = False,
    self_interface: SelfInterfaceConfig | None = None,
) -> System:
    """Sequence-search stack: history-aware world, forest field, beam search.

    Conditional retries, sharing, property memory, quick screening, opportunity
    windows, learned transition operators, adaptive proposals and weighted
    predictions imply world_rule_review.

    ``unified_self`` is opt-in: when supplied, bounded internal input nodes are
    shared with the host graph and one multilayer transition model predicts
    task state and system input nodes jointly from (external, internal) actions.
    """
    from ..self_interface import (
        CapabilityLibrary,
        ComponentRegistry,
        EncoderComponent,
        InternalControlConfig,
        InternalController,
        MemoryComponent,
        PassiveAttributeComponent,
        PassiveAttributeConfig,
        PassiveAttributeField,
        ProgramAttributeStore,
        ProgramAuditLog,
        ProgramGraphStore,
        ProgramRuntime,
        ReplayLog,
        ResidualTracker,
        RetentionComponent,
        SelfInterface,
        SelfInterfaceConfig,
        UnifiedSelfConfig,
        UnifiedSelfModel,
        WorldModelComponent,
    )
    config = config or SystemConfig()
    audit_capacity = 256
    attribute_capacity = 256
    residual_capacity = 256
    max_pending_predictions = 128
    program_triggers = ()
    internal_control = InternalControlConfig()
    edge_capacity = 512
    edge_receipt_capacity = 256
    max_graph_edits_per_step = 8
    replay_capacity = 0
    if self_interface is not None:
        if not isinstance(self_interface, SelfInterfaceConfig):
            raise TypeError("self_interface must be a SelfInterfaceConfig or None")
        if (unified_self not in (None, False)
                or passive_attributes not in (None, False)
                or component_protocol):
            raise ValueError(
                "pass self_interface or legacy self flags, not both"
            )
        unified_self = self_interface.unified
        passive_attributes = self_interface.passive
        component_protocol = self_interface.components
        audit_capacity = self_interface.audit_capacity
        attribute_capacity = self_interface.attribute_capacity
        residual_capacity = self_interface.residual_capacity
        max_pending_predictions = self_interface.max_pending_predictions
        program_triggers = self_interface.program_triggers
        internal_control = self_interface.internal_control
        edge_capacity = self_interface.edge_capacity
        edge_receipt_capacity = self_interface.edge_receipt_capacity
        max_graph_edits_per_step = self_interface.max_graph_edits_per_step
        replay_capacity = self_interface.replay_capacity
    if unified_self is True:
        unified_self = UnifiedSelfConfig()
    elif unified_self is False:
        unified_self = None
    elif unified_self is not None and not isinstance(unified_self, UnifiedSelfConfig):
        raise TypeError("unified_self must be UnifiedSelfConfig, bool or None")
    if passive_attributes is True:
        passive_attributes = PassiveAttributeConfig()
    elif passive_attributes is False:
        passive_attributes = None
    elif (passive_attributes is not None
          and not isinstance(passive_attributes, PassiveAttributeConfig)):
        raise TypeError(
            "passive_attributes must be PassiveAttributeConfig, bool or None"
        )
    if type(component_protocol) is not bool:
        raise TypeError("component_protocol must be a boolean")
    self_runtime = None
    self_capabilities = None
    if (unified_self is not None or passive_attributes is not None
            or component_protocol):
        self_runtime = ProgramRuntime()
        self_capabilities = CapabilityLibrary(self_runtime)
    use_stage = bool(config.stage_search if stage_search is None else stage_search)
    if stage_value_mode not in ("legacy", "split", "validated"):
        raise ValueError("stage_value_mode must be legacy, split or validated")
    if (stage_demand_review or stage_value_mode != "legacy") and not use_stage:
        raise ValueError("stage demand review requires stage search")
    if stage_event_horizons != () and not use_stage:
        raise ValueError("stage event forecasts require stage search")
    if world_rule_review and not residual_rules:
        raise ValueError("world_rule_review requires residual_rules=True")
    if world_rule_affine and not residual_rules:
        raise ValueError("world_rule_affine requires residual_rules=True")
    if world_rule_specialization and not residual_rules:
        raise ValueError("world_rule_specialization requires residual_rules=True")
    if world_rule_quick_screen and not residual_rules:
        raise ValueError("world_rule_quick_screen requires residual_rules=True")
    if world_rule_opportunity_windows and not residual_rules:
        raise ValueError("world_rule_opportunity_windows requires residual_rules=True")
    if world_rule_operators is not None and not residual_rules:
        raise ValueError("world_rule_operators requires residual_rules=True")
    if world_rule_proposals is not None and not residual_rules:
        raise ValueError("world_rule_proposals requires residual_rules=True")
    if world_rule_weighted_predictions and not residual_rules:
        raise ValueError("world_rule_weighted_predictions requires residual_rules=True")
    if active_inquiry_explore and not event_scene_shadow:
        raise ValueError("active_inquiry_explore requires event_scene_shadow=True")
    if event_rule_control_review and not (event_rule_shadow or event_scene_shadow):
        raise ValueError("event_rule_control_review requires event_rule_shadow=True or event_scene_shadow=True")
    if event_rule_dyadic_preview and not (event_rule_control_review and dyadic_shadow):
        raise ValueError("event_rule_dyadic_preview requires event_rule_control_review=True and dyadic_shadow=True")
    if event_rule_online_review and not event_rule_control_review:
        raise ValueError("event_rule_online_review requires event_rule_control_review=True")
    if stage_dyadic_view and not (use_stage and dyadic_shadow):
        raise ValueError("stage_dyadic_view requires stage_search=True and dyadic_shadow=True")
    event_rule_shadow = event_rule_shadow or event_inquiry_shadow or event_scene_shadow
    if event_rule_shadow or dyadic_shadow:
        config = replace(config, experience_tree=True)
    if world_rule_sharing:
        if not residual_rules:
            raise ValueError("world_rule_sharing requires residual_rules=True")
        config = replace(config, experience_tree=True)
    if world_rule_properties:
        if not residual_rules:
            raise ValueError("world_rule_properties requires residual_rules=True")
        config = replace(config, experience_tree=True)
    if config.monitor_operations and search_monitor is None:
        search_monitor = SearchMonitorConfig()
    if search_monitor is not None and search_monitor.reflection:
        config = replace(config, monitor_operations=True, experience_tree=True)
    if stage_recall is not None or stage_forecasts is not None or stage_event_horizons:
        if not (config.stage_search if stage_search is None else stage_search):
            raise ValueError("stage recall and forecasts require stage search")
        config = replace(config, experience_tree=True)
    if shared_concept_slots:
        from .conditional_transition import MAX_SHARED
        if not isinstance(shared_concept_slots, int) or not 1 <= shared_concept_slots <= MAX_SHARED:
            raise ValueError(f"shared_concept_slots must be in [0, {MAX_SHARED}]")
        if not concept_growth or feature_readout != "node":
            raise ValueError("shared concept slots require concept growth and node readout")
        if (config.stage_search if stage_search is None else stage_search):
            config = replace(config, stage_entry_shadow=True)
    adaptive_replay = adaptive_replay or online_transition
    if concept_growth or config.stage_transfer_shadow or adaptive_replay:
        config = replace(config, experience_tree=True)
    if int(config.replay_size) <= 0:
        config = replace(
            config,
            replay_size=max(int(config.rounds), 1) * max(int(config.steps_per_round), 1),
        )
    env = env_factory(config.seed)
    encoder = IdentityEncoder(env.obs_dim) if encoder is None else encoder
    if memory is None:
        memory = CircuitMemory(encoder.dim) if circuit_memory else NullMemory()
    state_dim = encoder.dim + memory.dim
    if node_bank is None:
        nodes = [
            Node(
                id=idx,
                name=("obs_%d" % idx) if idx < encoder.dim else ("mem_%d" % (idx - encoder.dim)),
                kind="observed" if idx < encoder.dim else "latent",
                start=idx,
                stop=idx + 1,
                observed=idx < encoder.dim,
            )
            for idx in range(state_dim)
        ]
        node_bank = NodeBank(
            nodes,
            circuit_field=bool(node_include_circuit),
            circuit_gpu=bool(node_circuit_gpu),
        )
    elif node_include_circuit and getattr(node_bank, "circuit_field", None) is None:
        from .node_circuit import NodeCircuitField
        node_bank.circuit_field = NodeCircuitField(
            len(node_bank.feature_nodes), use_gpu=bool(node_circuit_gpu),
        )
    if shared_concept_slots:
        if node_bank.concept_capacity not in (0, shared_concept_slots):
            raise ValueError("cannot resize an existing concept registry")
        node_bank.concept_capacity = shared_concept_slots
    if edge_bank is None:
        edge_bank = EdgeBank()
    # Reserve shared internal node IDs before fitting feature maps/readouts so
    # an opted-in unified graph keeps one consistent width.
    internal_transitions = None
    retention_policy = None
    if stage_recall is not None and stage_recall.search.discovery is not None:
        retention = stage_recall.search.discovery.retention
        retention_policy = retention
        if retention is not None:
            from .pointer_retention import pool_transitions
            internal_transitions = pool_transitions(
                node_bank, config, lookahead=retention.lookahead != "off",
                improvement=retention.improvement != "off",
                evaluation=retention.evaluation is not None,
                shared=unified_self is not None,
            )
    passive_field = None
    if passive_attributes is not None:
        passive_field = PassiveAttributeField(
            node_bank, passive_attributes, edge_bank,
        )
    memory_step_fn = (
        getattr(memory, "step_batch", None)
        if memory.dim > 0 else None
    )
    window = isinstance(memory, WindowMemory)
    lag = memory.history - 1 if window and (concept_growth or residual_rules) else 0
    if lag or (residual_rules and window):
        memory_step_fn = memory.advance_window
    world = RidgeWorldModel(
        state_dim, env.action_space,
        ridge=ridge,
        history_dim=config.max_history,
        drop_terminal=drop_terminal,
        robust_mad=robust_mad,
        obs_dim=encoder.dim if memory_step_fn is not None else None,
        memory_step_fn=memory_step_fn,
        use_gpu=bool(node_circuit_gpu),
        residual_width=encoder.dim if world_residual else 0,
        transition_patches=transition_patches,
        outcomes=path_tie_break or value_aggregation == "path" or search_monitor is not None or outcome_rule_kb,
        outcome_rule_kb=outcome_rule_kb,
        positive_weight=1.0,
    )
    world.concept_growth = concept_growth
    world.concept_lag = lag
    if residual_rules:
        from .world_rules import WorldRuleBank
        world.rule_bank = WorldRuleBank(encoder.dim, review=world_rule_review, share=world_rule_sharing,
                                        properties=world_rule_properties,
                                        quick_screen=world_rule_quick_screen,
                                        opportunity_windows=world_rule_opportunity_windows,
                                        operator_config=world_rule_operators,
                                        proposal_config=world_rule_proposals,
                                        weighted_predictions=world_rule_weighted_predictions,
                                        fit_baseline=world_rule_affine, specialize=world_rule_specialization)
        world.rule_bank.bind_associations(edge_bank, world.concept_inputs(node_bank.layout_ids[None, :])[0])
        # Shifting the corrected window must not remove the history features
        # used by the original ridge predictor.
        world.include_memory_features = window and not (concept_growth and lag)
    if concept_growth or adaptive_replay:
        from .transition_replay import TransitionReplay
        world.replay_gate = TransitionReplay(adaptive=adaptive_replay)
        if online_transition:
            from .online_transition import OnlineTransition
            world.replay_gate.online = OnlineTransition()
    component_registry = None
    if component_protocol:
        component_registry = ComponentRegistry(capabilities=self_capabilities)
        component_registry.register(EncoderComponent(encoder))
        component_registry.register(MemoryComponent(memory))
        component_registry.register(WorldModelComponent(world))
        if passive_field is not None:
            component_registry.register(PassiveAttributeComponent(passive_field))
        if retention_policy is not None:
            retention_kinds = (
                ("swap", "defer") if retention_policy.defer else ("swap",)
            )
            component_registry.register(RetentionComponent(
                lambda: planner.stage_recall.rules.retention,
                kinds=retention_kinds,
            ))
        # Keep protocol channels in the unified input space without expanding
        # the existing host feature maps unless callers bind them shared.
        component_registry.bind_node_bank(node_bank, shared=False)
    feature_extractor = StaticStateFeatures(
        drop_drift=True,
        drop_decreasing_drift=bool(drop_decreasing_drift),
        augment_abs=True,
        augment_quadratic=bool(augment_quadratic),
        core_dim=encoder.dim if memory.dim > 0 else None,
        min_extra_corr=0.10 if memory.dim > 0 else 0.0,
    )
    value = LocalForestValue(
        n_trees=n_trees,
        max_depth=max_depth,
        min_leaf=min_leaf,
        gamma=float(config.gamma),
        pain_horizon=pain_horizon,
        max_pos_weight=max_pos_weight,
        augment_quadratic=augment_quadratic,
        value_trees=value_trees,
        value_depth=value_depth,
        value_gamma=value_gamma,
        value_target=value_target,
        value_td_iters=value_td_iters,
        value_td_damping=value_td_damping,
        value_td_truncated=value_td_truncated,
        value_model=value_model,
        use_boundary_rules=bool(use_boundary_rules),
        value_ridge=value_ridge,
        drop_decreasing_drift=drop_decreasing_drift,
        seed=int(config.seed),
        pain_gamma=pain_gamma,
        precursor_weight=precursor_weight,
        ensemble_rounds=ensemble_rounds,
        risk_target=risk_target,
        td_iters=td_iters,
        td_damping=td_damping,
        risk_action=risk_action,
        risk_model=risk_model,
        risk_ridge=risk_ridge,
        risk_combine=risk_combine,
        risk_forest_threshold=risk_forest_threshold,
        value_rules_quality_gate=value_rules_quality_gate,
        value_rules_scale=value_rules_scale,
        value_rules_confidence=value_rules_confidence,
        value_rules_min_streak=value_rules_min_streak,
        value_td_refit_leaves=value_td_refit_leaves,
        feature_extractor=feature_extractor,
        use_gpu=bool(node_circuit_gpu),
    )
    if feature_readout not in ("state", "node"):
        raise ValueError("feature_readout must be 'state' or 'node'")
    fast_dim = int(state_dim)
    provider = None
    if feature_readout == "node":
        provider = NodeFeatureMap(
            node_bank,
            edge_bank,
            include_edges=bool(node_include_edges),
            include_input_edges=bool(node_include_input_edges),
            include_circuit=bool(node_include_circuit),
            include_rbf=bool(node_include_rbf),
            rbf_centers=int(node_rbf_centers),
            rbf_seed=int(config.seed),
            normalize=bool(node_normalize),
        )
        fast_dim = int(provider.dim)
        if node_select_features or node_include_circuit:
            feature_extractor.core_cols = provider.core_feature_indices
            feature_extractor.min_extra_corr = 0.10
            feature_extractor.min_next_corr = float(node_min_next_corr)
            feature_extractor.max_next_cols = int(node_max_next_cols)
    # The readout bank is canonical: value and risk are sibling heads over the
    # same features, and the forest is only its slow field implementation.
    value = ReadoutBank(
        value, provider, node_bank=node_bank,
        feature_extractor=feature_extractor,
        target_builder=value.target_builder,
        risk_ensemble_uncertainty_weight=float(
            risk_ensemble_uncertainty_weight,
        ),
        value_uncertainty_bonus=float(value_uncertainty_bonus),
    )
    if fast_value:
        head = OnlineValueHead(
            fast_dim,
            learning_rate=float(fast_value_lr),
            clip=float(fast_value_clip),
        )
        value.enable_fast(
            head,
            scale=float(fast_value_scale),
            gamma=float(value.field.value_gamma),
            residual_cap_abs=float(fast_value_cap_abs),
            residual_cap_frac=float(fast_value_cap_frac),
            gate=bool(fast_value_gate),
            gate_alpha=float(fast_value_gate_alpha),
            gate_deadzone=float(fast_value_gate_deadzone),
            gate_warmup=int(fast_value_gate_warmup),
            gate_cap_scale=float(fast_value_gate_cap_scale),
        )
    if fast_risk:
        risk_head = OnlineValueHead(
            fast_dim,
            learning_rate=float(fast_risk_lr),
            clip=float(fast_risk_clip),
        )
        value.enable_fast_risk(
            risk_head,
            scale=float(fast_risk_scale),
            gamma=float(getattr(value.field, "pain_gamma", 0.8)),
            gate=bool(fast_risk_gate),
            control_review=bool(fast_risk_control_review),
            gate_alpha=float(fast_risk_gate_alpha),
            gate_deadzone=float(fast_risk_gate_deadzone),
            gate_warmup=int(fast_risk_gate_warmup),
            gate_min_positive=int(fast_risk_gate_min_positive),
            residual_deadzone=float(fast_risk_residual_deadzone),
        )
    bridge = (
        StageBridge(
            shadow_transfer=config.stage_transfer_shadow,
            min_cut_gap=int(getattr(config, "stage_min_cut_gap", 1)),
            prefer_validated_factor=stage_prefer_validated_factor,
            guard_stage_return=stage_guard_return,
            reward_mode=stage_reward_mode,
            return_horizon=stage_return_horizon,
            split_credit=stage_split_credit,
            action_contrast=stage_action_contrast,
            rule_memory=stage_rule_memory,
            partition_memory=stage_partition_memory,
            demand_review=stage_demand_review,
            value_mode=stage_value_mode,
            event_horizons=stage_event_horizons,
            dyadic_view=bool(stage_dyadic_view),
        )
        if use_stage else None
    )
    vbridge = None
    if virtual_bridge:
        from .virtual_nodes import VirtualBridgeAdvisor
        vbridge = VirtualBridgeAdvisor()
    planner = SequenceSearchPlanner(
        horizon=int(config.horizon),
        step_stride=step_stride,
        beam_width=beam_width,
        max_history=int(config.max_history),
        risk_weight=risk_weight,
        sum_pain_weight=sum_pain_weight,
        value_weight=value_weight,
        risk_stat=risk_stat,
        value_aggregation=value_aggregation,
        value_blend=value_blend,
        value_gamma=value_gamma,
        gamma=float(config.gamma),
        stage_bridge=bridge,
        stage_bonus_weight=stage_bonus_weight,
        stage_tie_break=stage_tie_break,
        stage_tie_margin=stage_tie_margin,
        stage_veto=stage_veto,
        stage_risk_guard=stage_risk_guard,
        stage_cooldown_steps=stage_cooldown_steps,
        risk_action_weight=risk_action_weight,
        novelty_model=InputNovelty(auto_scale=True, mask_drift=bool(novelty_mask_drift)),
        curiosity_weight=(
            float(config.curiosity_weight)
            if curiosity_weight is None else float(curiosity_weight)
        ),
        decision_noise=(
            float(config.decision_noise)
            if decision_noise is None else float(decision_noise)
        ),
        noise_seed=int(config.seed),
        hop_steps=int(hop_steps),
        path_tie_break=path_tie_break,
        beam_tie_reserve=beam_tie_reserve,
        virtual_bridge=vbridge,
        virtual_bridge_weight=float(virtual_bridge_weight),
    )
    objective = ScalarObjective(config.gamma, risk_weight=float(risk_weight))
    behavior = (
        DiverseColdStartBehavior(
            None, env.action_space, config.epsilon, seed=config.seed,
            low=cold_start_low, high=cold_start_high,
            mode=cold_start_mode,
        )
        if diverse_cold_start
        else None
    )
    if stage_recall is not None:
        planner.stage_recall = StageRecall(stage_recall, encoder.dim, planner.stage_bridge)
    if search_monitor is not None:
        planner.search_monitor = SearchMonitor(search_monitor, node_bank)
    if stage_forecasts is not None:
        planner.stage_forecasts = StageForecasts(stage_forecasts)
    unified_model = None
    if unified_self is not None:
        internal_actions = (tuple(dict.fromkeys(
            (*internal_transitions.actions, "skip")),
        ) if internal_transitions is not None else ())
        if component_registry is not None or program_triggers or internal_control.mode != "off":
            # Fix the vocabulary before fitting, including the shadow/off arms.
            component_actions = component_registry.actions if component_registry else ()
            internal_actions = tuple(dict.fromkeys((
                *internal_actions, *component_actions, "graph.bind", "graph.unbind", "graph.update",
            )))
        unified_model = UnifiedSelfModel(
            node_bank, edge_bank, env.action_space, internal_actions, unified_self,
        )
        if internal_transitions is not None:
            internal_transitions.unified_model = unified_model
    self_handle = (
        SelfInterface(
            unified=unified_model,
            passive=passive_field,
            components=component_registry,
            runtime=self_runtime,
            capabilities=self_capabilities,
            audit=ProgramAuditLog(audit_capacity),
            attributes=ProgramAttributeStore(attribute_capacity),
            residuals=ResidualTracker(
                capacity=residual_capacity,
                max_pending=max_pending_predictions,
            ),
            triggers=program_triggers,
            control=InternalController(internal_control),
            edges=ProgramGraphStore(
                capacity=edge_capacity,
                history_capacity=edge_receipt_capacity,
            ),
            max_graph_edits_per_step=max_graph_edits_per_step,
            replay=ReplayLog(replay_capacity),
        )
        if any(item is not None for item in (
            unified_model, passive_field, component_registry,
        )) else None
    )
    if self_handle is not None:
        self_handle.edges.bind_edge_bank(edge_bank, sync=False)
    system = System(
        env_factory=env_factory,
        encoder=encoder,
        memory=memory,
        world=world,
        value=value,
        planner=planner,
        objective=objective,
        config=config,
        behavior=behavior,
        node_bank=node_bank,
        edge_bank=edge_bank,
        stage_bridge=bridge,
        novelty=planner.novelty_model,
        virtual_bridge=vbridge,
        internal_transitions=internal_transitions,
        unified_self=unified_model,
        passive_attributes=passive_field,
        component_registry=component_registry,
        self_interface=self_handle,
    )
    if event_rule_shadow or dyadic_shadow:
        from .transition_shadow import TransitionShadow
        planner.record_shadow_path = True
        planner.record_shadow_branches = event_inquiry_shadow or event_scene_shadow
        system.transition_shadow = TransitionShadow(
            events=event_rule_shadow, jumps=dyadic_shadow, history_size=config.max_history,
            inquiry=event_inquiry_shadow, scenes=event_scene_shadow)
        system.active_inquiry_explore = bool(active_inquiry_explore)
        system.active_inquiry_budget = max(int(active_inquiry_budget), 0)
        if event_rule_control_review:
            from .event_control import EventRiskGuard
            guard = EventRiskGuard(
                system.transition_shadow,
                dyadic_preview=bool(event_rule_dyadic_preview and dyadic_shadow),
            )
            system.transition_shadow.event_guard = guard
            planner.event_guard = guard
            system.event_guard = guard
            system.event_rule_online_review = bool(event_rule_online_review)
            system.event_rule_online_review_pairs = max(int(event_rule_online_review_pairs), 2)
            if not hasattr(system, "_review_worlds"):
                from .control_review import ReviewWorlds
                system._review_worlds = ReviewWorlds(config.seed)
    return system
