"""Self-Growing System: Unified Tiered Node Store + Experience-Driven Processor + Immutable Kernel.

Reuses v2 ``core.arch.nodes.NodeBank``, ``core.arch.reference.RidgeWorldModel``, and
``core.arch.provenance`` while keeping all self-growing logic cleanly isolated.
"""
from .control import ControlConfig, SelfGrowingControlAgent
from .homeostasis import HomeostasisPool
from .kernel import BoundExpression, FrozenForecast, ImmutableKernel, KernelConfig
from .ledger import GrowthCreditStats, ProvenanceLedger
from .nodes import (
    SELF_MONITOR_NODES,
    DerivedNodeSpec,
    SelfGrowingNodeSpace,
    ShortTermFrame,
    UnifiedNodeStore,
)
from .operators import (
    AtomicOp,
    ExprNode,
    LiftedOperator,
    RuntimeRoutine,
    default_atomic_seed,
    lift_expression,
)
from .runtime import (
    INSTR_NOOP,
    INSTR_STUDY,
    INSTR_WAKE,
    ExperienceProcessor,
    GrowthConfig,
    SelfGrowingRuntime,
)

__all__ = [
    "AtomicOp",
    "BoundExpression",
    "ControlConfig",
    "DerivedNodeSpec",
    "ExperienceProcessor",
    "ExprNode",
    "FrozenForecast",
    "GrowthConfig",
    "GrowthCreditStats",
    "HomeostasisPool",
    "INSTR_NOOP",
    "INSTR_STUDY",
    "INSTR_WAKE",
    "ImmutableKernel",
    "KernelConfig",
    "LiftedOperator",
    "ProvenanceLedger",
    "RuntimeRoutine",
    "SELF_MONITOR_NODES",
    "SelfGrowingControlAgent",
    "SelfGrowingNodeSpace",
    "SelfGrowingRuntime",
    "ShortTermFrame",
    "UnifiedNodeStore",
    "default_atomic_seed",
    "lift_expression",
]
