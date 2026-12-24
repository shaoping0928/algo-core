"""Self-Growing System: Unified Tiered Node Store + Experience-Driven Processor + Immutable Kernel.

Reuses v2 ``core.arch.nodes.NodeBank``, ``core.arch.reference.RidgeWorldModel``, and
``core.arch.provenance`` while keeping all self-growing logic cleanly isolated.
"""
from .bridge import (
    AssociativeIndex,
    BidirectionalFrontierBridge,
    BridgeResult,
    IntermediateFeature,
    SymbolicBidirectionalBridge,
    TransitionPathResult,
)
from .control import ControlConfig, SelfGrowingControlAgent
from .homeostasis import HomeostasisPool
from .kernel import BoundExpression, FrozenForecast, ImmutableKernel, KernelConfig
from .ledger import GrowthCreditStats, ProvenanceLedger
from .nodes import (
    SELF_MONITOR_NODES,
    CooccurrenceGraph,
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
from .symbolic import (
    FrozenSymbolicForecast,
    ManagedSymbolicRule,
    SymbolicConfig,
    SymbolicPointerRule,
    SymbolicSelfGrowingRuntime,
)
from .unified import (
    ConditionalBoundExpression,
    FrozenHybridForecast,
    UnifiedHybridRuntime,
)

__all__ = [
    "AssociativeIndex",
    "AtomicOp",
    "BidirectionalFrontierBridge",
    "BoundExpression",
    "BridgeResult",
    "ConditionalBoundExpression",
    "ControlConfig",
    "CooccurrenceGraph",
    "DerivedNodeSpec",
    "ExperienceProcessor",
    "ExprNode",
    "FrozenForecast",
    "FrozenHybridForecast",
    "FrozenSymbolicForecast",
    "GrowthConfig",
    "GrowthCreditStats",
    "HomeostasisPool",
    "INSTR_NOOP",
    "INSTR_STUDY",
    "INSTR_WAKE",
    "ImmutableKernel",
    "IntermediateFeature",
    "KernelConfig",
    "LiftedOperator",
    "ManagedSymbolicRule",
    "ProvenanceLedger",
    "RuntimeRoutine",
    "SELF_MONITOR_NODES",
    "SelfGrowingControlAgent",
    "SelfGrowingNodeSpace",
    "SelfGrowingRuntime",
    "ShortTermFrame",
    "SymbolicBidirectionalBridge",
    "SymbolicConfig",
    "SymbolicPointerRule",
    "SymbolicSelfGrowingRuntime",
    "TransitionPathResult",
    "UnifiedHybridRuntime",
    "UnifiedNodeStore",
    "default_atomic_seed",
    "lift_expression",
]
