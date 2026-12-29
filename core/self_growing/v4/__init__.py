"""v4.1 Minimal Unified Self-Growing Substrate (Capability Retention + Autonomous Case Storage)."""
from .activity import ActivityConfig, ActivityField
from .aggregate import argmax_by, count, exists, top_k
from .agent import UnifiedControlAgent, UnifiedControlConfig, UnifiedSelfGrowingAgent
from .checkpoint import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_VERSION,
    load_checkpoint,
    load_meta_checkpoint,
    save_checkpoint,
)
from .contract import OutcomeContract, StandardOutcomeContract
from .edits import AtomicGraphEditor, EditScheduler
from .fit_history import select_fit_history
from .genetic import (
    GeneticConfig,
    GeneticIndividual,
    GeneticV4Population,
    StrategyGenome,
    clone_agent,
    crossover_genomes,
    crossover_rule,
    individual_distance,
    mutate_genome,
    mutate_graph,
    population_diversity,
)
from .graph import GraphNode, HistoryFrame, UnifiedGraph
from .kernel import FrozenStep, UnifiedKernel, UnifiedKernelConfig
from .learning_core import (
    EDIT_CONTEXT_NAMES,
    LEARNING_CORE_FORMAT,
    LEARNING_CORE_VERSION,
    ContextualMetaStrategy,
    LearningCore,
    LiftedMotif,
    LiftedMotifBank,
    compute_edit_context,
)
from .memory import EpisodicMemoryBank, MemoryCase, MemoryReadHit, WritePolicy
from .passive import PassiveConfig, PassiveField, PassiveTrace, PassiveTrial
from .workspace import Workspace, WorkspaceSlot
from .metacontrol import (
    INTERNAL_FEATURE_NAMES,
    InternalStateMonitor,
    MetaControlAgent,
    MetaControlConfig,
    SelfPlasticityConfig,
    SelfPlasticityController,
    audit_meta_rules,
)

__all__ = [
    "ActivityConfig",
    "ActivityField",
    "Workspace",
    "WorkspaceSlot",
    "argmax_by",
    "count",
    "exists",
    "top_k",
    "AtomicGraphEditor",
    "CHECKPOINT_FORMAT",
    "CHECKPOINT_VERSION",
    "EditScheduler",
    "EpisodicMemoryBank",
    "FrozenStep",
    "GeneticConfig",
    "GeneticIndividual",
    "GeneticV4Population",
    "StrategyGenome",
    "clone_agent",
    "crossover_genomes",
    "crossover_rule",
    "individual_distance",
    "mutate_genome",
    "mutate_graph",
    "population_diversity",
    "GraphNode",
    "HistoryFrame",
    "INTERNAL_FEATURE_NAMES",
    "InternalStateMonitor",
    "EDIT_CONTEXT_NAMES",
    "LEARNING_CORE_FORMAT",
    "LEARNING_CORE_VERSION",
    "LearningCore",
    "LiftedMotif",
    "LiftedMotifBank",
    "ContextualMetaStrategy",
    "MemoryCase",
    "MemoryReadHit",
    "OutcomeContract",
    "StandardOutcomeContract",
    "PassiveConfig",
    "PassiveField",
    "PassiveTrace",
    "PassiveTrial",
    "MetaControlAgent",
    "MetaControlConfig",
    "SelfPlasticityConfig",
    "SelfPlasticityController",
    "UnifiedControlAgent",
    "UnifiedControlConfig",
    "UnifiedGraph",
    "UnifiedKernel",
    "UnifiedKernelConfig",
    "UnifiedSelfGrowingAgent",
    "WritePolicy",
    "audit_meta_rules",
    "compute_edit_context",
    "load_checkpoint",
    "load_meta_checkpoint",
    "save_checkpoint",
    "select_fit_history",
]
