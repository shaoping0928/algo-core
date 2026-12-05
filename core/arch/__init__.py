"""Architecture layer: one state space, one objective, one closed loop."""
from .edges import Edge, EdgeBank
from .factory import (
    build_reference_q_system,
    build_reference_system,
    build_slot_growth_system,
)
from .feature_gate import FeatureGate
from .features import RBFFeatureMap
from .interfaces import (
    BehaviorPolicy,
    Encoder,
    Environment,
    Memory,
    Objective,
    Planner,
    ValueModel,
    WorldModel,
)
from .loop import System, SystemConfig
from .local_error import EligibilityTrace, LocalPrediction, LocalTransitionLearner
from .node_features import NodeFeatureMap
from .nodes import Node, NodeBank, NodeRegion, NodeRegions, SlotNodeBank
from .slot_growth import SlotUtilityGate
from .reference import (
    BeliefFilter,
    EdgeAwareQPlanner,
    EpsilonGreedy,
    FittedQ,
    IdentityEncoder,
    MonteCarloValue,
    NullMemory,
    PlannerPolicy,
    QPlanner,
    RidgeWorldModel,
    RiskAwareQPlanner,
    RolloutPlanner,
    ScalarObjective,
    WindowMemory,
)
from .termination import TerminationModel
from .toy import (
    CueDelayWalk,
    CueWalk,
    LineWalk,
    MultiCueWalk,
    PointMass,
    PointMassGoal,
    RegimeBandit,
    RegimeGoalMass,
    RegimePointMass,
)
from .types import Plan, Signal, State, StateTransition, Transition

__all__ = [
    "BehaviorPolicy",
    "BeliefFilter",
    "CueDelayWalk",
    "CueWalk",
    "Edge",
    "EdgeAwareQPlanner",
    "EdgeBank",
    "EligibilityTrace",
    "Encoder",
    "Environment",
    "EpsilonGreedy",
    "FeatureGate",
    "FittedQ",
    "IdentityEncoder",
    "LineWalk",
    "MultiCueWalk",
    "Memory",
    "MonteCarloValue",
    "LocalPrediction",
    "LocalTransitionLearner",
    "Node",
    "NodeBank",
    "NodeFeatureMap",
    "NodeRegion",
    "NodeRegions",
    "SlotNodeBank",
    "SlotUtilityGate",
    "NullMemory",
    "Objective",
    "Plan",
    "Planner",
    "PlannerPolicy",
    "PointMass",
    "PointMassGoal",
    "RegimeBandit",
    "RegimeGoalMass",
    "RegimePointMass",
    "QPlanner",
    "RBFFeatureMap",
    "RidgeWorldModel",
    "RiskAwareQPlanner",
    "RolloutPlanner",
    "ScalarObjective",
    "Signal",
    "State",
    "StateTransition",
    "System",
    "SystemConfig",
    "TerminationModel",
    "Transition",
    "ValueModel",
    "WindowMemory",
    "WorldModel",
    "build_reference_q_system",
    "build_reference_system",
    "build_slot_growth_system",
]
