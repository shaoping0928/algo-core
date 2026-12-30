"""Consolidated V2 self-monitoring and self-control package.

Canonical home for the component protocol, unified self state model, passive
attribute layer, and residual feedback interface.  Legacy ``core.arch`` module
paths remain thin compatibility re-exports during migration.
"""
from __future__ import annotations

from .adapters import build_snapshot_view
from .attributes import AttributeEntry, ProgramAttributeStore
from .audit import ProgramAuditEntry, ProgramAuditLog
from .capabilities import (
    AUTHORITY_CEILING,
    CapabilityLibrary,
    CapabilitySpec,
    required_authority,
)
from .checkpoint import (
    CHECKPOINT_VERSION,
    checkpoint_self_interface,
    decode_checkpoint_value,
    encode_checkpoint_value,
    restore_self_interface,
)
from .composition import ProgramCall, compose_programs
from .control import (
    CONTROL_MODES,
    ControlReport,
    InternalControlConfig,
    InternalController,
    OperationReceipt,
    select_scored,
)
from .graph import (
    GraphCommitReport,
    GraphEditReceipt,
    GraphWritebackReceipt,
    GraphWritebackReport,
    ProgramGraphStore,
)
from .evaluation import (
    ReviewShadowCollector,
    merge_shadow_diagnostic,
    new_shadow_diagnostic,
    record_shadow_reports,
    shadow_diagnostic_summary,
)
from .interface import SelfInterface, SelfInterfaceConfig
from .intrinsics import (
    ATTRIBUTE_LAYERS,
    INTRINSIC_OPCODES,
    MAX_GRAPH_FANOUT,
    PREDICTION_SOURCES,
    EdgeView,
    IntrinsicContext,
    SnapshotView,
    default_intrinsics,
    intrinsic_specs,
    resolve_snapshot_ref,
)
from .isa import (
    MISSING,
    Effect,
    Instruction,
    InstructionSpec,
    OperandRef,
    ProgramSpec,
    ValueType,
    default_instruction_specs,
)
from .machine import (
    ProgramError,
    ProgramResult,
    ProgramRuntime,
    ProgramValidationError,
)
from .passive import (
    NodeAttributeGraph,
    PassiveAttribute,
    PassiveAttributeConfig,
    PassiveAttributeField,
)
from .programs import (
    passive_prediction_program,
    residual_gate_program,
    scalar_change_program,
    self_monitor_program,
    threshold_gate_program,
)
from .protocol import (
    ActionSpec,
    ChannelSpec,
    ComponentAdapter,
    ComponentRegistry,
    ComponentSpec,
    EncoderComponent,
    InternalTransitionsComponent,
    MemoryComponent,
    PassiveAttributeComponent,
    UnifiedComponent,
    WorldModelComponent,
)
from .replay import (
    EnvironmentReplayMismatch,
    EnvironmentReplayResult,
    ReplayLog,
    ReplayResult,
    ReplaySignal,
    ReplayStep,
)
from .retention import RetentionComponent, RetentionControlPolicy
from .residual import PendingPrediction, ResidualReport, ResidualStats, ResidualTracker
from .session import InternalOperation, ProgramTrigger, StepReport
from .unified import (
    LayeredTransitionPredictor,
    UnifiedNodeGraph,
    UnifiedSelfConfig,
    UnifiedSelfModel,
    UnifiedTransition,
)

__all__ = [
    "ATTRIBUTE_LAYERS",
    "AUTHORITY_CEILING",
    "ActionSpec",
    "AttributeEntry",
    "CHECKPOINT_VERSION",
    "CONTROL_MODES",
    "CapabilityLibrary",
    "CapabilitySpec",
    "ChannelSpec",
    "ComponentAdapter",
    "ComponentRegistry",
    "ComponentSpec",
    "ControlReport",
    "EdgeView",
    "Effect",
    "EncoderComponent",
    "EnvironmentReplayMismatch",
    "EnvironmentReplayResult",
    "GraphCommitReport",
    "GraphEditReceipt",
    "GraphWritebackReceipt",
    "GraphWritebackReport",
    "INTRINSIC_OPCODES",
    "Instruction",
    "InstructionSpec",
    "IntrinsicContext",
    "InternalControlConfig",
    "InternalController",
    "InternalTransitionsComponent",
    "LayeredTransitionPredictor",
    "MAX_GRAPH_FANOUT",
    "MISSING",
    "MemoryComponent",
    "NodeAttributeGraph",
    "OperandRef",
    "OperationReceipt",
    "InternalOperation",
    "PREDICTION_SOURCES",
    "PassiveAttribute",
    "PassiveAttributeComponent",
    "PassiveAttributeConfig",
    "PassiveAttributeField",
    "PendingPrediction",
    "ProgramAttributeStore",
    "ProgramAuditEntry",
    "ProgramAuditLog",
    "ProgramCall",
    "ProgramError",
    "ProgramGraphStore",
    "ProgramResult",
    "ProgramRuntime",
    "ProgramSpec",
    "ProgramTrigger",
    "ProgramValidationError",
    "ReplayLog",
    "ReplayResult",
    "ReplaySignal",
    "ReplayStep",
    "ReviewShadowCollector",
    "ResidualReport",
    "ResidualStats",
    "ResidualTracker",
    "RetentionComponent",
    "RetentionControlPolicy",
    "SelfInterface",
    "SelfInterfaceConfig",
    "SnapshotView",
    "StepReport",
    "UnifiedComponent",
    "UnifiedNodeGraph",
    "UnifiedSelfConfig",
    "UnifiedSelfModel",
    "UnifiedTransition",
    "ValueType",
    "WorldModelComponent",
    "build_snapshot_view",
    "checkpoint_self_interface",
    "compose_programs",
    "decode_checkpoint_value",
    "default_instruction_specs",
    "default_intrinsics",
    "encode_checkpoint_value",
    "intrinsic_specs",
    "merge_shadow_diagnostic",
    "new_shadow_diagnostic",
    "record_shadow_reports",
    "restore_self_interface",
    "shadow_diagnostic_summary",
    "passive_prediction_program",
    "required_authority",
    "residual_gate_program",
    "resolve_snapshot_ref",
    "scalar_change_program",
    "select_scored",
    "self_monitor_program",
    "threshold_gate_program",
]
