"""Consolidated V2 self-monitoring and self-control package.

Canonical home for the component protocol, unified self state model, passive
attribute layer, and residual feedback interface.  Legacy ``core.arch`` module
paths remain thin compatibility re-exports during migration.
"""
from __future__ import annotations

from .interface import SelfInterface, SelfInterfaceConfig
from .passive import (
    NodeAttributeGraph,
    PassiveAttribute,
    PassiveAttributeConfig,
    PassiveAttributeField,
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
from .unified import (
    LayeredTransitionPredictor,
    UnifiedNodeGraph,
    UnifiedSelfConfig,
    UnifiedSelfModel,
    UnifiedTransition,
)

__all__ = [
    "ActionSpec",
    "ChannelSpec",
    "ComponentAdapter",
    "ComponentRegistry",
    "ComponentSpec",
    "EncoderComponent",
    "InternalTransitionsComponent",
    "LayeredTransitionPredictor",
    "MemoryComponent",
    "NodeAttributeGraph",
    "PassiveAttribute",
    "PassiveAttributeComponent",
    "PassiveAttributeConfig",
    "PassiveAttributeField",
    "SelfInterface",
    "SelfInterfaceConfig",
    "UnifiedComponent",
    "UnifiedNodeGraph",
    "UnifiedSelfConfig",
    "UnifiedSelfModel",
    "UnifiedTransition",
    "WorldModelComponent",
]
