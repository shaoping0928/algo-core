"""Architecture layer: one state space, one objective, one closed loop."""
from .factory import build_reference_system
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
from .reference import (
    EpsilonGreedy,
    IdentityEncoder,
    MonteCarloValue,
    NullMemory,
    PlannerPolicy,
    RidgeWorldModel,
    RolloutPlanner,
    ScalarObjective,
    WindowMemory,
)
from .toy import CueWalk, LineWalk, PointMass
from .types import Plan, Signal, State, StateTransition, Transition

__all__ = [
    "BehaviorPolicy",
    "CueWalk",
    "Encoder",
    "Environment",
    "EpsilonGreedy",
    "IdentityEncoder",
    "LineWalk",
    "Memory",
    "MonteCarloValue",
    "NullMemory",
    "Objective",
    "Plan",
    "Planner",
    "PlannerPolicy",
    "PointMass",
    "RidgeWorldModel",
    "RolloutPlanner",
    "ScalarObjective",
    "Signal",
    "State",
    "StateTransition",
    "System",
    "SystemConfig",
    "Transition",
    "ValueModel",
    "WindowMemory",
    "WorldModel",
    "build_reference_system",
]
