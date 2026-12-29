"""Single entry types for the consolidated V2 self interface."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .audit import ProgramAuditEntry, ProgramAuditLog
from .capabilities import CapabilityLibrary
from .intrinsics import SnapshotView
from .machine import ProgramResult, ProgramRuntime
from .passive import PassiveAttributeConfig, PassiveAttributeField
from .protocol import ComponentRegistry
from .unified import UnifiedSelfConfig, UnifiedSelfModel


@dataclass(frozen=True)
class SelfInterfaceConfig:
    """Aggregate the three opt-in self layers behind one configuration.

    The old ``unified_self`` / ``passive_attributes`` / ``component_protocol``
    arguments remain accepted by ``build_search_system`` for compatibility;
    new callers should pass one ``SelfInterfaceConfig``.
    """

    unified: UnifiedSelfConfig | bool | None = None
    passive: PassiveAttributeConfig | bool | None = None
    components: bool = False
    audit_capacity: int = 256

    def __post_init__(self) -> None:
        unified = self.unified
        if unified is True:
            unified = UnifiedSelfConfig()
        elif unified is False:
            unified = None
        elif unified is not None and not isinstance(unified, UnifiedSelfConfig):
            raise TypeError("unified must be UnifiedSelfConfig, bool or None")
        passive = self.passive
        if passive is True:
            passive = PassiveAttributeConfig()
        elif passive is False:
            passive = None
        elif passive is not None and not isinstance(passive, PassiveAttributeConfig):
            raise TypeError("passive must be PassiveAttributeConfig, bool or None")
        if type(self.components) is not bool:
            raise TypeError("components must be a boolean")
        if type(self.audit_capacity) is not int or self.audit_capacity < 1:
            raise ValueError("audit_capacity must be a positive integer")
        object.__setattr__(self, "unified", unified)
        object.__setattr__(self, "passive", passive)


@dataclass
class SelfInterface:
    """Runtime handles for the connected self layers and capability ISA.

    ``runtime`` and ``capabilities`` are always present on an instantiated
    self interface, but they are not wired into the host loop unless a
    caller explicitly registers/executes capabilities.  This keeps the
    default V2 path unchanged while giving the ISA a single canonical home.
    """

    unified: UnifiedSelfModel | None = None
    passive: PassiveAttributeField | None = None
    components: ComponentRegistry | None = None
    runtime: ProgramRuntime = field(default_factory=ProgramRuntime)
    capabilities: CapabilityLibrary | None = None
    audit: ProgramAuditLog = field(default_factory=ProgramAuditLog)

    def __post_init__(self) -> None:
        if not isinstance(self.runtime, ProgramRuntime):
            raise TypeError("runtime must be a ProgramRuntime")
        if self.capabilities is None:
            self.capabilities = CapabilityLibrary(self.runtime)
        elif not isinstance(self.capabilities, CapabilityLibrary):
            raise TypeError("capabilities must be a CapabilityLibrary or None")
        elif self.capabilities.runtime is not self.runtime:
            raise ValueError("capabilities must use the self interface runtime")
        if not isinstance(self.audit, ProgramAuditLog):
            raise TypeError("audit must be a ProgramAuditLog")

    def execute_capability(
        self,
        capability_id: str,
        inputs: Mapping[str, Any] | None = None,
        *,
        version: str | None = None,
        snapshot: SnapshotView | None = None,
        predictor: Any = None,
        residuals: Mapping[str, Any] | None = None,
    ) -> ProgramResult:
        """Execute one registered capability and record bounded audit state."""
        if snapshot is None:
            snapshot = SnapshotView()
        elif not isinstance(snapshot, SnapshotView):
            raise TypeError("snapshot must be a SnapshotView")
        capability = self.capabilities.get(capability_id, version)
        try:
            result = self.capabilities.execute(
                capability.capability_id,
                inputs,
                version=capability.version,
                snapshot=snapshot,
                predictor=predictor,
                residuals=residuals,
            )
        except Exception as exc:
            self.audit.append(ProgramAuditEntry.from_error(
                snapshot.clock, snapshot.version, capability, exc,
            ))
            raise
        self.audit.append(ProgramAuditEntry.from_result(
            snapshot.clock, snapshot.version, capability, result,
        ))
        return result

    def reset_audit(self) -> None:
        self.audit.clear()
