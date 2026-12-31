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
from .funding import FundingConfig
from .gating import ConditionalGateResult, discover_conditional_gate
from .homeostasis import HomeostasisPool
from .kernel import BoundExpression, FrozenForecast, ImmutableKernel, KernelConfig
from .ledger import GrowthCreditStats, ProvenanceLedger
from .meta_strategy import (
    ALL_META_THINKING,
    META_BIDIR_SPLICE,
    META_LOCAL_REFINE,
    META_SALIENT_SLICE,
    META_SHALLOW,
    MetaKnowledgeBank,
    MetaStrategyConfig,
    MetaStrategyRuntime,
)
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
from .program import RuleProgram
from .recursive import RecursiveConfig, RecursiveRuntime
from .retention import RetentionPolicy
from .revision_monitor import EDIT_KINDS, RevisionMonitor
from .stateful import (
    HiddenStateReading,
    StatefulDiscoveryResult,
    build_accumulator_program,
    build_bias_tracker_program,
    build_momentum_program,
    build_scale_tracker_program,
    diagnose_hidden_state,
    discover_stateful_program,
)
from .study_value import MemoryGateReading, MemoryStudyGate
from .tape import Tape, instruction
from .runtime import (
    INSTR_NOOP,
    INSTR_REVISE,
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
from .world_model import SelfGrowingWorldModel

__all__ = [
    "ALL_META_THINKING",
    "AssociativeIndex",
    "AtomicOp",
    "BidirectionalFrontierBridge",
    "BoundExpression",
    "BridgeResult",
    "ConditionalBoundExpression",
    "ConditionalGateResult",
    "ControlConfig",
    "CooccurrenceGraph",
    "DerivedNodeSpec",
    "EDIT_KINDS",
    "ExperienceProcessor",
    "ExprNode",
    "FrozenForecast",
    "FrozenHybridForecast",
    "FrozenSymbolicForecast",
    "FundingConfig",
    "GrowthConfig",
    "GrowthCreditStats",
    "HiddenStateReading",
    "HomeostasisPool",
    "INSTR_NOOP",
    "INSTR_REVISE",
    "INSTR_STUDY",
    "INSTR_WAKE",
    "ImmutableKernel",
    "IntermediateFeature",
    "KernelConfig",
    "LiftedOperator",
    "META_BIDIR_SPLICE",
    "META_LOCAL_REFINE",
    "META_SALIENT_SLICE",
    "META_SHALLOW",
    "ManagedSymbolicRule",
    "MemoryGateReading",
    "MemoryStudyGate",
    "MetaKnowledgeBank",
    "MetaStrategyConfig",
    "MetaStrategyRuntime",
    "ProvenanceLedger",
    "RecursiveConfig",
    "RetentionPolicy",
    "RecursiveRuntime",
    "RevisionMonitor",
    "RuleProgram",
    "RuntimeRoutine",
    "SELF_MONITOR_NODES",
    "SelfGrowingControlAgent",
    "SelfGrowingNodeSpace",
    "SelfGrowingRuntime",
    "SelfGrowingWorldModel",
    "StatefulDiscoveryResult",
    "ShortTermFrame",
    "SymbolicBidirectionalBridge",
    "SymbolicConfig",
    "SymbolicPointerRule",
    "SymbolicSelfGrowingRuntime",
    "Tape",
    "TransitionPathResult",
    "UnifiedHybridRuntime",
    "UnifiedNodeStore",
    "build_accumulator_program",
    "build_bias_tracker_program",
    "build_momentum_program",
    "build_scale_tracker_program",
    "default_atomic_seed",
    "diagnose_hidden_state",
    "discover_conditional_gate",
    "discover_stateful_program",
    "instruction",
    "lift_expression",
]
