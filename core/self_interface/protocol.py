"""Protocol for plugging any component into the unified self I/O layers.

A component does not write core ``phi`` directly.  It declares finite typed
channels and optional internal operations, publishes current values through a
read-only ``read`` call, receives factual feedback through ``settle``, and may
be asked to perform a declared operation through ``invoke``.

``ComponentRegistry`` is the component-side hub.  It validates declared
channels/actions, namespaces them by component, can bind channels as input
nodes on a ``NodeBank`` (so ``UnifiedNodeGraph`` / ``UnifiedSelfModel`` see
them as ordinary unified inputs), and distributes factual feedback.

The protocol is deliberately small and task-agnostic.  Components remain
responsible for their own bounded storage, causality and cost accounting;
passing a channel through this registry grants no control authority.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Callable, Dict, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from ..arch.nodes import NodeBank, SlotNodeBank
from ..arch.types import State
from .capabilities import CapabilityLibrary, CapabilitySpec
from .machine import ProgramResult


def _name(value: str, label: str) -> str:
    if not isinstance(value, str) or not value or any(ch == "." for ch in value):
        raise ValueError(f"{label} must be a nonempty name without dots")
    return value


@dataclass(frozen=True)
class ChannelSpec:
    """A finite scalar/vector channel published by a component."""

    name: str
    dim: int = 1
    layer: str = "component"
    description: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _name(self.name, "channel name"))
        object.__setattr__(self, "layer", _name(self.layer, "channel layer"))
        if type(self.dim) is not int or self.dim < 1:
            raise ValueError("channel dim must be a positive integer")
        if not isinstance(self.description, str):
            raise TypeError("channel description must be a string")


@dataclass(frozen=True)
class ActionSpec:
    """One internal operation a component makes available to a controller.

    ``program`` optionally binds the action to a capability program: either a
    local capability declared by the same component or an existing qualified
    capability id.  The binding is resolved and pinned to a concrete version
    when the component is registered.
    """

    name: str
    cost: float = 0.0
    description: str = ""
    program: str | None = None
    program_version: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _name(self.name, "action name"))
        if (type(self.cost) not in (int, float)
                or not isfinite(float(self.cost)) or float(self.cost) < 0.0):
            raise ValueError("action cost must be finite and nonnegative")
        object.__setattr__(self, "cost", float(self.cost))
        if not isinstance(self.description, str):
            raise TypeError("action description must be a string")
        if self.program is not None:
            if (
                not isinstance(self.program, str)
                or not self.program
                or any(char.isspace() for char in self.program)
            ):
                raise ValueError(
                    "action program must be a nonempty string without whitespace"
                )
        if self.program_version is not None:
            if not isinstance(self.program_version, str) or not self.program_version:
                raise ValueError(
                    "action program_version must be a nonempty string"
                )
            if self.program is None:
                raise ValueError(
                    "action program_version requires an action program binding"
                )


@dataclass(frozen=True)
class ComponentSpec:
    """Static declaration of a component's bounded state/action interface."""

    name: str
    version: str = "1"
    channels: tuple[ChannelSpec, ...] = ()
    actions: tuple[ActionSpec, ...] = ()
    programs: tuple[CapabilitySpec, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _name(self.name, "component name"))
        if not isinstance(self.version, str) or not self.version:
            raise ValueError("component version must be a nonempty string")
        channels = tuple(self.channels)
        actions = tuple(self.actions)
        programs = tuple(self.programs)
        if any(not isinstance(item, ChannelSpec) for item in channels):
            raise TypeError("channels must contain ChannelSpec entries")
        if any(not isinstance(item, ActionSpec) for item in actions):
            raise TypeError("actions must contain ActionSpec entries")
        if any(not isinstance(item, CapabilitySpec) for item in programs):
            raise TypeError("programs must contain CapabilitySpec entries")
        names = [item.name for item in channels]
        if len(set(names)) != len(names):
            raise ValueError("duplicate channel name in component spec")
        action_names = [item.name for item in actions]
        if len(set(action_names)) != len(action_names):
            raise ValueError("duplicate action name in component spec")
        program_keys = [(item.capability_id, item.version) for item in programs]
        if len(set(program_keys)) != len(program_keys):
            raise ValueError("duplicate program capability in component spec")
        object.__setattr__(self, "channels", channels)
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "programs", programs)
        if not isinstance(self.description, str):
            raise TypeError("component description must be a string")


@runtime_checkable
class UnifiedComponent(Protocol):
    """A component that can be attached to the unified self interface.

    ``read`` returns every declared channel (scalar float for dim=1, or a
    1-D vector of the declared width).  It must not mutate core state.
    ``invoke`` executes one declared internal operation and returns a mapping
    of results.  ``settle`` receives factual feedback after a real step; it
    must not use future information.
    """

    def spec(self) -> ComponentSpec:
        ...

    def read(self, context: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
        ...

    def invoke(
        self, action: str, context: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        ...

    def settle(self, feedback: Mapping[str, Any]) -> None:
        ...


class ComponentAdapter:
    """Small base class for wrapping existing objects without subclassing."""

    def __init__(
        self,
        spec: ComponentSpec,
        read: Callable[[Mapping[str, Any] | None], Mapping[str, Any]]
        | None = None,
        invoke: Callable[[str, Mapping[str, Any] | None], Mapping[str, Any]]
        | None = None,
        settle: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        if not isinstance(spec, ComponentSpec):
            raise TypeError("spec must be a ComponentSpec")
        self._spec = spec
        self._read = read
        self._invoke = invoke
        self._settle = settle
        self.feedback: list[dict] = []

    def spec(self) -> ComponentSpec:
        return self._spec

    def read(self, context: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
        if self._read is None:
            return {
                channel.name: (
                    0.0 if channel.dim == 1
                    else np.zeros(channel.dim, dtype=float)
                )
                for channel in self._spec.channels
            }
        return self._read(context)

    def invoke(
        self, action: str, context: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        if self._invoke is None:
            raise ValueError(f"component does not implement actions: {self._spec.name}")
        return self._invoke(action, context)

    def settle(self, feedback: Mapping[str, Any]) -> None:
        self.feedback.append(dict(feedback))
        if len(self.feedback) > 256:
            del self.feedback[:-256]
        if self._settle is not None:
            self._settle(feedback)


class EncoderComponent(ComponentAdapter):
    """Expose an encoder's width and reset action."""

    def __init__(self, encoder, name: str = "encoder") -> None:
        self.encoder = encoder
        spec = ComponentSpec(
            name,
            channels=(ChannelSpec("dim", 1, "model"),),
            actions=(ActionSpec("reset", 0.0),),
            description="V2 observation encoder width/reset",
        )
        super().__init__(spec, self._read_impl, self._invoke_impl)

    def _read_impl(self, context=None):
        return {"dim": float(getattr(self.encoder, "dim", 0))}

    def _invoke_impl(self, action, context=None):
        if action != "reset":
            raise ValueError(f"unknown encoder action: {action}")
        self.encoder.reset()
        return {"action": action, "done": True}


class WorldModelComponent(ComponentAdapter):
    """Read model metadata and optional prediction error for a V2 world model."""

    def __init__(self, world, name: str = "world") -> None:
        self.world = world
        spec = ComponentSpec(
            name,
            channels=(
                ChannelSpec("state_dim", 1, "model"),
                ChannelSpec("weight_norm", 1, "model"),
                ChannelSpec("signal_version", 1, "model"),
            ),
            actions=(ActionSpec("reset_bias", 0.0),),
            description="V2 world-model state/health channel",
        )
        super().__init__(spec, self._read_impl, self._invoke_impl, self._settle_impl)

    def _read_impl(self, context=None):
        weights = getattr(self.world, "weights", None)
        if weights is None:
            norm = 0.0
        else:
            norm = float(np.sqrt(sum(float(np.sum(part * part)) for part in weights)))
        return {
            "state_dim": float(getattr(self.world, "state_dim", 0)),
            "weight_norm": norm,
            "signal_version": float(getattr(self.world, "signal_version", 0)),
        }

    def _invoke_impl(self, action, context=None):
        if action != "reset_bias":
            raise ValueError(f"unknown world action: {action}")
        bias = getattr(self.world, "residual_bias", None)
        reset = getattr(bias, "reset", None)
        if not callable(reset):
            return {"action": action, "done": False, "changed": False}
        # ResidualBias resets both the correction and its innovation history.
        # A successful reset of an already empty bias has no learning effect.
        before = {
            key: np.copy(getattr(bias, key))
            for key in ("offset", "previous") if hasattr(bias, key)
        }
        result = reset()
        changed = any(
            not np.array_equal(value, getattr(bias, key, None))
            for key, value in before.items()
        ) if before else result is True
        return {"action": action, "done": True, "changed": changed}

    def _settle_impl(self, feedback):
        self.last_feedback = dict(feedback)


class MemoryComponent(ComponentAdapter):
    """Expose bounded memory width/activity and a reset action."""

    def __init__(self, memory, name: str = "memory") -> None:
        self.memory = memory
        spec = ComponentSpec(
            name,
            channels=(
                ChannelSpec("dim", 1, "memory"),
                ChannelSpec("norm", 1, "memory"),
                ChannelSpec("frames", 1, "memory"),
            ),
            actions=(ActionSpec("reset", 0.0),),
            description="V2 memory channel/activity",
        )
        super().__init__(spec, self._read_impl, self._invoke_impl)

    def _read_impl(self, context=None):
        vector = np.asarray(self.memory.vector(), dtype=float).reshape(-1)
        frames = len(getattr(self.memory, "frames", ()))
        return {
            "dim": float(getattr(self.memory, "dim", vector.size)),
            "norm": float(np.sqrt(np.sum(vector * vector))),
            "frames": float(frames),
        }

    def _invoke_impl(self, action, context=None):
        if action != "reset":
            raise ValueError(f"unknown memory action: {action}")
        self.memory.reset()
        return {"action": action, "done": True}


class InternalTransitionsComponent(ComponentAdapter):
    """Expose a component's internal node readings and declared operations."""

    def __init__(self, transitions, name: str = "internal", *, execute=None):
        self.transitions = transitions
        self._execute = execute
        prefix = str(transitions.prefix)
        bank = transitions.bank
        original_names = sorted(
            node_name[len(prefix):]
            for node_name in bank.input_ids
            if node_name.startswith(prefix)
        )
        self._channel_fields = {
            field.replace(".", "_"): field for field in original_names
        }
        spec = ComponentSpec(
            name,
            channels=tuple(
                ChannelSpec(channel, 1, "self")
                for channel in self._channel_fields
            ),
            actions=tuple(
                ActionSpec(action, 0.0) for action in transitions.actions
            ),
            description="rule-pool/internal-transition component",
        )
        super().__init__(spec, self._read_impl, self._invoke_impl)

    def _read_impl(self, context=None):
        prefix = self.transitions.prefix
        values = {}
        for channel in self._spec.channels:
            field = self._channel_fields[channel.name]
            key = prefix + field
            values[channel.name] = float(
                self.transitions.latest.get(key, 0.0)
            )
        return values

    def _invoke_impl(self, action, context=None):
        if action not in self.transitions.actions:
            raise ValueError(f"unknown internal transition action: {action}")
        if self._execute is None:
            raise RuntimeError("no execution handler was supplied for this component")
        return self._execute(action, context or {})


class PassiveAttributeComponent(ComponentAdapter):
    """Expose the layered passive attribute graph as typed read-only channels."""

    def __init__(self, field, name: str = "passive") -> None:
        self.field = field
        channels = []
        for kind in field.KINDS:
            for node_id, node in zip(field.node_ids, field.nodes):
                dim = (
                    int(node.dim)
                    if kind in ("memory", "prediction")
                    else 1
                )
                channels.append(
                    ChannelSpec(f"{kind}__node{node_id}", dim, "passive")
                )
        spec = ComponentSpec(
            name,
            channels=tuple(channels),
            actions=(),
            description="passive layered node attributes",
        )
        super().__init__(spec, self._read_impl)

    def _read_impl(self, context=None):
        result = {}
        for channel in self._spec.channels:
            kind, suffix = channel.name.split("__node", 1)
            node_id = int(suffix)
            record = self.field.graph.get(node_id, kind)
            if record is None:
                value = 0.0 if channel.dim == 1 else np.zeros(
                    channel.dim, dtype=float,
                )
            else:
                value = record.value
                if isinstance(value, np.ndarray):
                    value = value.astype(float, copy=True)
                else:
                    value = float(value)
            result[channel.name] = value
        return result


class ComponentRegistry:
    """Register components and provide their shared input/feedback/action hub.

    Components may also declare versioned ISA capabilities.  Those are
    registered into a shared ``CapabilityLibrary`` under
    ``<component>.<capability_id>`` so the same runtime/library can be used
    by the self interface without granting any extra authority.
    """

    def __init__(self, capabilities: CapabilityLibrary | None = None) -> None:
        if capabilities is not None and not isinstance(
            capabilities, CapabilityLibrary,
        ):
            raise TypeError("capabilities must be a CapabilityLibrary or None")
        self.capabilities = (
            CapabilityLibrary() if capabilities is None else capabilities
        )
        self._components: Dict[str, UnifiedComponent] = {}
        self._channels: Dict[str, dict] = {}
        self._actions: Dict[str, dict] = {}
        self._component_programs: Dict[str, tuple[tuple[str, str], ...]] = {}
        self._action_programs: Dict[str, tuple[str, str]] = {}
        self._bound_bank = None
        self._bound_names: Dict[str, tuple[str, ...]] = {}

    @staticmethod
    def _qualified_program(component: str, capability: CapabilitySpec) -> str:
        return f"{component}.{capability.capability_id}"

    def _has_capability(self, qualified: str, version: str) -> bool:
        if qualified not in self.capabilities:
            return False
        return version in self.capabilities.versions(qualified)

    def _resolve_action_bindings(
        self, spec: ComponentSpec,
    ) -> dict[str, tuple[str, str]]:
        bindings: dict[str, tuple[str, str]] = {}
        for action in spec.actions:
            if action.program is None:
                continue
            local_versions = [
                program.version for program in spec.programs
                if program.capability_id == action.program
            ]
            if local_versions:
                qualified = f"{spec.name}.{action.program}"
                if action.program_version is not None:
                    if action.program_version not in local_versions:
                        raise ValueError(
                            f"action {action.name} references unknown local "
                            f"program {action.program}@{action.program_version}"
                        )
                    version = action.program_version
                else:
                    version = local_versions[-1]
            else:
                qualified = action.program
                if qualified not in self.capabilities:
                    raise ValueError(
                        f"action {action.name} references unknown capability "
                        f"{action.program!r}"
                    )
                available = self.capabilities.versions(qualified)
                if action.program_version is not None:
                    if action.program_version not in available:
                        raise ValueError(
                            f"action {action.name} references unknown capability "
                            f"version {qualified}@{action.program_version}"
                        )
                    version = action.program_version
                else:
                    version = available[-1]
            bindings[action.name] = (qualified, version)
        return bindings

    # ---- registration ----------------------------------------------------
    def register(self, component: UnifiedComponent) -> ComponentSpec:
        if not isinstance(component, UnifiedComponent):
            raise TypeError("component does not implement UnifiedComponent")
        spec = component.spec()
        if not isinstance(spec, ComponentSpec):
            raise TypeError("component.spec() must return ComponentSpec")
        if spec.name in self._components:
            raise ValueError(f"duplicate component name: {spec.name}")
        for channel in spec.channels:
            qualified = f"{spec.name}.{channel.name}"
            if qualified in self._channels:
                raise ValueError(f"duplicate channel: {qualified}")
        for action in spec.actions:
            qualified = f"{spec.name}.{action.name}"
            if qualified in self._actions:
                raise ValueError(f"duplicate action: {qualified}")
        for program in spec.programs:
            qualified = self._qualified_program(spec.name, program)
            if self._has_capability(qualified, program.version):
                raise ValueError(
                    f"duplicate component program: {qualified}@{program.version}"
                )
            self.capabilities.runtime.validate(program.program)
        action_bindings = self._resolve_action_bindings(spec)
        for channel in spec.channels:
            qualified = f"{spec.name}.{channel.name}"
            self._channels[qualified] = dict(
                component=component,
                channel=channel,
                qualified=qualified,
            )
        for action in spec.actions:
            qualified = f"{spec.name}.{action.name}"
            self._actions[qualified] = dict(
                component=component,
                action=action,
                qualified=qualified,
            )
        entries = []
        for program in spec.programs:
            qualified = self._qualified_program(spec.name, program)
            self.capabilities.register(CapabilitySpec(
                qualified,
                program.program,
                version=program.version,
                authority=program.authority,
                description=program.description,
                metadata=program.metadata,
            ))
            entries.append((qualified, program.version))
        for action_name, binding in action_bindings.items():
            self._action_programs[f"{spec.name}.{action_name}"] = binding
        self._components[spec.name] = component
        self._component_programs[spec.name] = tuple(entries)
        return spec

    @property
    def components(self) -> tuple[str, ...]:
        return tuple(self._components)

    @property
    def specs(self) -> Dict[str, ComponentSpec]:
        return {
            name: component.spec()
            for name, component in self._components.items()
        }

    @property
    def channels(self) -> tuple[str, ...]:
        return tuple(self._channels)

    @property
    def actions(self) -> tuple[str, ...]:
        return tuple(self._actions)

    @property
    def programs(self) -> tuple[str, ...]:
        return tuple(
            qualified
            for entries in self._component_programs.values()
            for qualified, _ in entries
        )

    def channel_spec(self, qualified: str) -> ChannelSpec:
        return self._channels[qualified]["channel"]

    def action_spec(self, qualified: str) -> ActionSpec:
        return self._actions[qualified]["action"]

    def action_program(self, qualified: str) -> tuple[str, str] | None:
        if qualified not in self._actions:
            raise KeyError(f"unknown component action: {qualified}")
        return self._action_programs.get(qualified)

    def execute_action_program(
        self,
        qualified_action: str,
        inputs: Mapping[str, Any] | None = None,
        *,
        snapshot=None,
        predictor=None,
        residuals: Mapping[str, Any] | None = None,
        caller_action: int | str | None = None,
    ) -> ProgramResult:
        if qualified_action not in self._actions:
            raise KeyError(f"unknown component action: {qualified_action}")
        binding = self._action_programs.get(qualified_action)
        if binding is None:
            raise ValueError(
                f"action has no capability program binding: {qualified_action}"
            )
        capability_id, version = binding
        return self.capabilities.execute(
            capability_id,
            inputs,
            version=version,
            snapshot=snapshot,
            predictor=predictor,
            residuals=residuals,
            caller_action=caller_action,
        )

    def program_spec(
        self, qualified: str, version: str | None = None,
    ) -> CapabilitySpec:
        return self.capabilities.get(qualified, version)

    def execute_program(
        self,
        qualified: str,
        inputs: Mapping[str, Any] | None = None,
        *,
        version: str | None = None,
        snapshot=None,
        predictor=None,
        residuals: Mapping[str, Any] | None = None,
    ) -> ProgramResult:
        return self.capabilities.execute(
            qualified,
            inputs,
            version=version,
            snapshot=snapshot,
            predictor=predictor,
            residuals=residuals,
        )

    # ---- runtime I/O -----------------------------------------------------
    def read(self, context: Mapping[str, Any] | None = None) -> Dict[str, Any]:
        """Collect/validate all component channels into a flat mapping."""
        context = {} if context is None else dict(context)
        result = {}
        for name, component in self._components.items():
            spec = component.spec()
            values = component.read(context)
            if not isinstance(values, Mapping):
                raise TypeError(
                    f"component {name} read() must return a mapping"
                )
            declared = {channel.name for channel in spec.channels}
            unknown = set(values) - declared
            if unknown:
                raise ValueError(
                    f"component {name} returned undeclared channels: {sorted(unknown)}"
                )
            for channel in spec.channels:
                if channel.name not in values:
                    raise ValueError(
                        f"component {name} omitted channel {channel.name}"
                    )
                value = values[channel.name]
                if channel.dim == 1:
                    if isinstance(value, np.ndarray):
                        if value.size != 1:
                            raise ValueError(
                                f"component {name} channel {channel.name} "
                                "must be scalar"
                            )
                        value = float(value.reshape(-1)[0])
                    else:
                        value = float(value)
                    if not isfinite(value):
                        raise ValueError(
                            f"component {name} channel {channel.name} is non-finite"
                        )
                else:
                    array = np.asarray(value, dtype=float).reshape(-1)
                    if array.size != channel.dim:
                        raise ValueError(
                            f"component {name} channel {channel.name} expected "
                            f"{channel.dim} values, got {array.size}"
                        )
                    if not np.isfinite(array).all():
                        raise ValueError(
                            f"component {name} channel {channel.name} is non-finite"
                        )
                    value = array.copy()
                result[f"{name}.{channel.name}"] = value
        return result

    def read_by_layer(
        self, context: Mapping[str, Any] | None = None,
    ) -> Dict[str, Dict[str, Any]]:
        values = self.read(context)
        layers: Dict[str, Dict[str, Any]] = {}
        for qualified, value in values.items():
            spec = self._channels[qualified]["channel"]
            layers.setdefault(spec.layer, {})[qualified] = value
        return layers

    def invoke(
        self, qualified_action: str, context: Mapping[str, Any] | None = None,
    ) -> Dict[str, Any]:
        if qualified_action not in self._actions:
            raise KeyError(f"unknown component action: {qualified_action}")
        entry = self._actions[qualified_action]
        local = entry["action"].name
        result = entry["component"].invoke(
            local, {} if context is None else dict(context),
        )
        if not isinstance(result, Mapping):
            raise TypeError("component invoke() must return a mapping")
        return dict(result)

    def settle(
        self, feedback: Mapping[str, Any], *, component: str | None = None,
    ) -> None:
        payload = dict(feedback)
        if component is not None:
            if component not in self._components:
                raise KeyError(f"unknown component: {component}")
            targets = (self._components[component],)
        else:
            targets = tuple(self._components.values())
        for target in targets:
            target.settle(payload)

    # ---- binding to the unified node/state graph ------------------------
    def bind_node_bank(self, node_bank, *, shared: bool = False) -> None:
        """Register every declared channel as input node(s) on ``node_bank``.

        ``shared=False`` keeps channels out of the host feature map while
        ``UnifiedNodeGraph`` still sees them as ordinary input nodes.
        ``shared=True`` also exposes them through ``NodeFeatureMap.input_nodes``
        when the bank is bound before feature/reasoning layouts are built.
        """
        if self._bound_bank is not None and self._bound_bank is not node_bank:
            raise RuntimeError("registry is already bound to another node bank")
        if not isinstance(node_bank, (NodeBank, SlotNodeBank)):
            raise TypeError("expected NodeBank or SlotNodeBank")
        names_to_register = []
        mappings = {}
        for qualified in self._channels:
            channel = self._channels[qualified]["channel"]
            if channel.dim == 1:
                names = (qualified,)
            else:
                names = tuple(
                    f"{qualified}.{index}" for index in range(channel.dim)
                )
            mappings[qualified] = names
            names_to_register.extend(names)
        if names_to_register:
            register = (
                node_bank.register_shared_inputs
                if shared else node_bank.register_internal_inputs
            )
            register(names_to_register)
        self._bound_bank = node_bank
        self._bound_names = mappings

    def annotate(
        self, state: State, context: Mapping[str, Any] | None = None,
    ) -> State:
        """Return a State copy with component channels in ``node_values``."""
        return self.read_state(state, context)[0]

    def read_state(
        self, state: State, context: Mapping[str, Any] | None = None,
    ) -> tuple[State, Dict[str, Any]]:
        """Sample once for both bound input nodes and the named ISA channels."""
        if self._bound_bank is None:
            raise RuntimeError("bind_node_bank() must be called before annotate()")
        values = self.read(context)
        node_values = {}
        for qualified, names in self._bound_names.items():
            value = values[qualified]
            if len(names) == 1:
                node_values[names[0]] = float(value)
            else:
                for name, item in zip(names, value):
                    node_values[name] = float(item)
        return self._bound_bank.annotate_inputs(state, node_values), values

    def unregister(self, component: str) -> None:
        """Remove a component; its channels/actions/programs disappear."""
        if component not in self._components:
            raise KeyError(f"unknown component: {component}")
        spec = self._components.pop(component).spec()
        for channel in spec.channels:
            self._channels.pop(f"{component}.{channel.name}", None)
            self._bound_names.pop(f"{component}.{channel.name}", None)
        for action in spec.actions:
            qualified_action = f"{component}.{action.name}"
            self._actions.pop(qualified_action, None)
            self._action_programs.pop(qualified_action, None)
        for qualified, version in self._component_programs.pop(component, ()):
            try:
                self.capabilities.unregister(qualified, version)
            except KeyError:
                pass
