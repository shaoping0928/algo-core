"""Versioned, authority-bounded capability library on top of the ISA runtime.

A capability wraps one immutable ``ProgramSpec`` with an id, version and
authority ceiling.  Registration validates the program against
``ProgramRuntime`` and rejects programs whose declared effect exceeds the
capability's authority.  Execution always returns staged outputs; this layer
never commits state changes or executes an internal operation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping

from .intrinsics import SnapshotView
from .isa import EFFECT_RANK, Effect, ProgramSpec
from .machine import ProgramResult, ProgramRuntime


AUTHORITY_CEILING: dict[str, Effect] = {
    # May compute/read and emit pending predictions/attributes, but cannot
    # propose internal operations.
    "none": Effect.EMIT,
    # May also propose operation candidates; execution still requires an
    # explicit live controller.
    "propose_only": Effect.PROPOSE,
    # Trusted runtime capabilities may use system-effect intrinsics.
    "controlled": Effect.SYSTEM,
}


def required_authority(effect: Effect) -> str:
    """Return the least capability authority that permits ``effect``."""

    if not isinstance(effect, Effect):
        raise TypeError("effect must be an Effect")
    for authority, ceiling in AUTHORITY_CEILING.items():
        if EFFECT_RANK[effect] <= EFFECT_RANK[ceiling]:
            return authority
    raise AssertionError(f"unreachable effect rank: {effect}")


def _identifier(value: str, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or any(char.isspace() for char in value)
    ):
        raise ValueError(f"{label} must be a nonempty string without whitespace")
    return value


@dataclass(frozen=True)
class CapabilitySpec:
    """Static declaration of one versioned ISA capability."""

    capability_id: str
    program: ProgramSpec
    version: str | None = None
    authority: str = "none"
    description: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "capability_id",
            _identifier(self.capability_id, "capability id"),
        )
        if not isinstance(self.program, ProgramSpec):
            raise TypeError("capability program must be a ProgramSpec")
        version = self.program.version if self.version is None else self.version
        if not isinstance(version, str) or not version:
            raise ValueError("capability version must be a nonempty string")
        object.__setattr__(self, "version", version)
        if self.authority not in AUTHORITY_CEILING:
            raise ValueError(f"unknown capability authority: {self.authority!r}")
        ceiling = AUTHORITY_CEILING[self.authority]
        if EFFECT_RANK[self.program.max_effect] > EFFECT_RANK[ceiling]:
            raise ValueError(
                f"capability effect {self.program.max_effect.value!r} exceeds "
                f"authority {self.authority!r} ceiling {ceiling.value!r}"
            )
        if not isinstance(self.description, str):
            raise TypeError("capability description must be a string")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("capability metadata must be a mapping")
        object.__setattr__(self, "metadata", dict(self.metadata))


class CapabilityLibrary:
    """Register, version and execute validated ISA capabilities."""

    def __init__(self, runtime: ProgramRuntime | None = None) -> None:
        if runtime is not None and not isinstance(runtime, ProgramRuntime):
            raise TypeError("runtime must be a ProgramRuntime")
        self.runtime = runtime if runtime is not None else ProgramRuntime()
        self._entries: dict[str, dict[str, CapabilitySpec]] = {}
        self._order: dict[str, list[str]] = {}

    # ---- registration ----------------------------------------------------
    def register(self, capability: CapabilitySpec) -> CapabilitySpec:
        if not isinstance(capability, CapabilitySpec):
            raise TypeError("capability must be a CapabilitySpec")
        self.runtime.validate(
            capability.program, call_resolver=self.resolve,
        )
        versions = self._entries.setdefault(capability.capability_id, {})
        if capability.version in versions:
            raise ValueError(
                f"duplicate capability: {capability.capability_id}@"
                f"{capability.version}"
            )
        versions[capability.version] = capability
        self._order.setdefault(capability.capability_id, []).append(
            capability.version
        )
        return capability

    def register_program(
        self,
        program: ProgramSpec,
        *,
        capability_id: str | None = None,
        version: str | None = None,
        authority: str = "none",
        description: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> CapabilitySpec:
        if not isinstance(program, ProgramSpec):
            raise TypeError("program must be a ProgramSpec")
        capability = CapabilitySpec(
            capability_id if capability_id is not None else program.name,
            program,
            version=version,
            authority=authority,
            description=program.description if description is None else description,
            metadata={} if metadata is None else metadata,
        )
        return self.register(capability)

    def unregister(
        self, capability_id: str, version: str | None = None,
    ) -> CapabilitySpec:
        versions = self._entries.get(capability_id)
        if not versions:
            raise KeyError(f"unknown capability: {capability_id}")
        resolved = versions[self._order[capability_id][-1]] if version is None else (
            versions.get(version)
        )
        if resolved is None:
            raise KeyError(f"unknown capability version: {capability_id}@{version}")
        del versions[resolved.version]
        order = self._order[capability_id]
        order.remove(resolved.version)
        if not versions:
            del self._entries[capability_id]
            del self._order[capability_id]
        return resolved

    # ---- lookup ----------------------------------------------------------
    def get(
        self, capability_id: str, version: str | None = None,
    ) -> CapabilitySpec:
        versions = self._entries.get(capability_id)
        if not versions:
            raise KeyError(f"unknown capability: {capability_id}")
        if version is None:
            version = self._order[capability_id][-1]
        if version not in versions:
            raise KeyError(f"unknown capability version: {capability_id}@{version}")
        return versions[version]

    def resolve(
        self, capability_id: str, version: str | None = None,
    ) -> ProgramSpec:
        return self.get(capability_id, version).program

    def _resolve_versioned(
        self, capability_id: str, version: str | None,
    ) -> tuple[ProgramSpec, str]:
        capability = self.get(capability_id, version)
        return capability.program, capability.version

    def versions(self, capability_id: str) -> tuple[str, ...]:
        if capability_id not in self._entries:
            raise KeyError(f"unknown capability: {capability_id}")
        return tuple(self._order[capability_id])

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(self._entries)

    @property
    def specs(self) -> dict[tuple[str, str], CapabilitySpec]:
        return {
            (capability_id, version): spec
            for capability_id, versions in self._entries.items()
            for version, spec in versions.items()
        }

    def __len__(self) -> int:
        return sum(len(versions) for versions in self._entries.values())

    def __contains__(self, capability_id: object) -> bool:
        return capability_id in self._entries

    def __iter__(self) -> Iterator[str]:
        return iter(self._entries)

    # ---- execution -------------------------------------------------------
    def execute(
        self,
        capability_id: str,
        inputs: Mapping[str, Any] | None = None,
        *,
        version: str | None = None,
        snapshot: SnapshotView | None = None,
        predictor: Any = None,
        residuals: Mapping[str, Any] | None = None,
        caller_action: int | str | None = None,
    ) -> ProgramResult:
        capability = self.get(capability_id, version)
        return self.runtime.execute(
            capability.program,
            inputs,
            snapshot=snapshot,
            predictor=predictor,
            residuals=residuals,
            call_resolver=self._resolve_versioned,
            capability_origin=(capability.capability_id, capability.version),
            caller_action=caller_action,
        )


__all__ = [
    "AUTHORITY_CEILING",
    "CapabilityLibrary",
    "CapabilitySpec",
    "required_authority",
]
