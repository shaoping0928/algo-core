"""Single entry types for the consolidated V2 self interface."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping

from .attributes import ProgramAttributeStore
from .audit import ProgramAuditEntry, ProgramAuditLog
from .capabilities import CapabilityLibrary
from .control import ControlReport, InternalControlConfig, InternalController
from .graph import GraphCommitReport, ProgramGraphStore
from .intrinsics import SnapshotView, resolve_snapshot_ref
from .isa import _copy_value
from .machine import ProgramResult, ProgramRuntime
from .passive import PassiveAttributeConfig, PassiveAttributeField
from .protocol import ComponentRegistry
from .replay import ReplayLog
from .residual import ResidualReport, ResidualTracker
from .session import ProgramTrigger, StepReport, operation_records
from .unified import UnifiedSelfConfig, UnifiedSelfModel


MAX_PROGRAM_TRIGGERS = 64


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
    attribute_capacity: int = 256
    residual_capacity: int = 256
    max_pending_predictions: int = 128
    program_triggers: tuple[ProgramTrigger, ...] = ()
    internal_control: InternalControlConfig = field(
        default_factory=InternalControlConfig,
    )
    edge_capacity: int = 512
    edge_receipt_capacity: int = 256
    max_graph_edits_per_step: int = 8
    replay_capacity: int = 0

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
        for name in (
            "audit_capacity", "attribute_capacity", "residual_capacity",
            "max_pending_predictions", "edge_capacity",
            "edge_receipt_capacity", "max_graph_edits_per_step",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.program_triggers, (str, bytes)) or not isinstance(
            self.program_triggers, (tuple, list),
        ):
            raise TypeError("program_triggers must be a sequence of ProgramTrigger")
        triggers = tuple(self.program_triggers)
        if any(not isinstance(item, ProgramTrigger) for item in triggers):
            raise TypeError("program_triggers must contain ProgramTrigger entries")
        if len(triggers) > MAX_PROGRAM_TRIGGERS:
            raise ValueError(
                f"at most {MAX_PROGRAM_TRIGGERS} program triggers are allowed"
            )
        if any(
            triggers[i] == triggers[j]
            for i in range(len(triggers))
            for j in range(i + 1, len(triggers))
        ):
            raise ValueError("duplicate program trigger")
        if not isinstance(self.internal_control, InternalControlConfig):
            raise TypeError(
                "internal_control must be an InternalControlConfig"
            )
        if type(self.replay_capacity) is not int or self.replay_capacity < 0:
            raise ValueError("replay_capacity must be a nonnegative integer")
        object.__setattr__(self, "unified", unified)
        object.__setattr__(self, "passive", passive)
        object.__setattr__(self, "program_triggers", triggers)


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
    attributes: ProgramAttributeStore = field(
        default_factory=ProgramAttributeStore,
    )
    residuals: ResidualTracker = field(default_factory=ResidualTracker)
    triggers: tuple[ProgramTrigger, ...] = ()
    control: InternalController = field(default_factory=InternalController)
    edges: ProgramGraphStore = field(default_factory=ProgramGraphStore)
    max_graph_edits_per_step: int = 8
    replay: ReplayLog = field(default_factory=ReplayLog)
    clock: int = 0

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
        if not isinstance(self.attributes, ProgramAttributeStore):
            raise TypeError("attributes must be a ProgramAttributeStore")
        if not isinstance(self.residuals, ResidualTracker):
            raise TypeError("residuals must be a ResidualTracker")
        if not isinstance(self.control, InternalController):
            raise TypeError("control must be an InternalController")
        if not isinstance(self.edges, ProgramGraphStore):
            raise TypeError("edges must be a ProgramGraphStore")
        if (
            type(self.max_graph_edits_per_step) is not int
            or self.max_graph_edits_per_step < 1
        ):
            raise ValueError("max_graph_edits_per_step must be a positive integer")
        if not isinstance(self.replay, ReplayLog):
            raise TypeError("replay must be a ReplayLog")
        triggers = tuple(self.triggers)
        if any(not isinstance(item, ProgramTrigger) for item in triggers):
            raise TypeError("triggers must contain ProgramTrigger entries")
        if len(triggers) > MAX_PROGRAM_TRIGGERS:
            raise ValueError(
                f"at most {MAX_PROGRAM_TRIGGERS} program triggers are allowed"
            )
        if any(
            triggers[i] == triggers[j]
            for i in range(len(triggers))
            for j in range(i + 1, len(triggers))
        ):
            raise ValueError("duplicate program trigger")
        if type(self.clock) is not int or self.clock < 0:
            raise ValueError("clock must be a nonnegative integer")
        self.triggers = triggers

    @property
    def has_lifecycle(self) -> bool:
        return bool(self.triggers) or bool(self.residuals.pending)

    def register_trigger(self, trigger: ProgramTrigger) -> ProgramTrigger:
        if not isinstance(trigger, ProgramTrigger):
            raise TypeError("trigger must be a ProgramTrigger")
        if len(self.triggers) >= MAX_PROGRAM_TRIGGERS:
            raise ValueError(
                f"at most {MAX_PROGRAM_TRIGGERS} program triggers are allowed"
            )
        if trigger in self.triggers:
            raise ValueError("duplicate program trigger")
        self.triggers = self.triggers + (trigger,)
        return trigger

    def clear_triggers(self) -> None:
        self.triggers = ()

    def execute_capability(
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
                caller_action=caller_action,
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

    def _trigger_inputs(
        self, trigger: ProgramTrigger, snapshot: SnapshotView,
    ) -> dict[str, Any]:
        inputs = {
            name: _copy_value(value)
            for name, value in trigger.inputs.items()
        }
        for name, ref in trigger.input_refs.items():
            inputs[name] = resolve_snapshot_ref(snapshot, ref)
        return inputs

    def begin_step(
        self,
        snapshot: SnapshotView,
        *,
        predictor: Any = None,
        raise_errors: bool = False,
    ) -> StepReport:
        """Settle due predictions, run triggers on a frozen snapshot and commit.

        Trigger results are all staged against the same snapshot; attribute
        and prediction commits happen after every trigger has run so outputs
        from one trigger cannot affect another trigger in the same clock.
        """
        if not isinstance(snapshot, SnapshotView):
            raise TypeError("snapshot must be a SnapshotView")
        if type(snapshot.clock) is not int or snapshot.clock < 0:
            raise ValueError("snapshot clock must be a nonnegative integer")
        if snapshot.clock < self.clock:
            raise ValueError("snapshot clock moved backwards")
        self.clock = snapshot.clock
        settled = self.residuals.settle(snapshot)
        settled_attributes = self.attributes.settle_before(snapshot.clock)
        results: list[ProgramResult] = []
        failures: list[tuple[str, str]] = []
        staged_attributes: list[dict] = []
        staged_predictions: list[dict] = []
        staged_proposals: list[dict] = []
        staged_edge_updates: list[dict] = []
        staged_graph_edits: list[dict] = []
        for trigger in self.triggers:
            try:
                inputs = self._trigger_inputs(trigger, snapshot)
                result = self.execute_capability(
                    trigger.capability_id,
                    inputs,
                    version=trigger.version,
                    snapshot=snapshot,
                    predictor=predictor,
                    residuals=self.residuals.snapshot(),
                )
            except Exception as exc:
                failures.append((
                    trigger.capability_id,
                    f"{type(exc).__name__}: {exc}",
                ))
                if raise_errors:
                    raise
                continue
            results.append(result)
            staged_attributes.extend(result.staged_attributes)
            staged_predictions.extend(result.staged_predictions)
            staged_proposals.extend(result.staged_proposals)
            staged_edge_updates.extend(result.staged_edge_updates)
            staged_graph_edits.extend(result.staged_graph_edits)
        for staged in staged_attributes:
            if (
                staged.get("clock") != snapshot.clock
                or staged.get("state_version") != snapshot.version
            ):
                raise ValueError(
                    "staged attribute clock/version does not match snapshot"
                )
        # Validate the entire trigger batch before invoking any live component.
        # The program outputs are still private until the action batch passes.
        issued = self.residuals.validate_issue(staged_predictions, snapshot)
        if self.unified is not None and self.control.mode == "live":
            self.unified.validate_program_actions(
                staged_proposals, self.components, staged_edge_updates, staged_graph_edits,
            )
        if staged_proposals and self.control.mode == "live":
            self.attributes.validate_commit(staged_attributes)
            if staged_edge_updates or staged_graph_edits:
                self.edges.commit(
                    staged_edge_updates, staged_graph_edits, snapshot=snapshot,
                    mode=self.control.mode, validate_only=True,
                )
        control_report = None
        if staged_proposals and self.control.mode != "off":
            if self.components is None:
                control_report = ControlReport(
                    mode=self.control.mode,
                    considered=len(staged_proposals),
                    reason="no_components",
                )
            else:
                control_report = self.control.run(
                    staged_proposals,
                    snapshot=snapshot,
                    registry=self.components,
                    predictor=predictor,
                    residuals=self.residuals.snapshot(),
                    execute_capability=self.execute_capability,
                )
        action_attributes: list[dict] = []
        action_predictions: list[dict] = []
        action_proposals: list[dict] = []
        action_edge_updates: list[dict] = []
        action_graph_edits: list[dict] = []
        if control_report is not None:
            for result in control_report.action_results:
                action_attributes.extend(result.staged_attributes)
                action_predictions.extend(result.staged_predictions)
                action_proposals.extend(result.staged_proposals)
                action_edge_updates.extend(result.staged_edge_updates)
                action_graph_edits.extend(result.staged_graph_edits)
        for staged in action_attributes:
            if (
                staged.get("clock") != snapshot.clock
                or staged.get("state_version") != snapshot.version
            ):
                raise ValueError(
                    "action staged attribute clock/version does not match snapshot"
                )
        staged_attributes.extend(action_attributes)
        if action_predictions:
            issued = self.residuals.validate_issue(
                staged_predictions + action_predictions, snapshot,
            )
        staged_proposals.extend(action_proposals)
        staged_edge_updates.extend(action_edge_updates)
        staged_graph_edits.extend(action_graph_edits)
        graph_report = None
        if (
            (staged_edge_updates or staged_graph_edits)
            and self.control.mode != "off"
        ):
            self.attributes.validate_commit(staged_attributes)
            graph_report = self.edges.commit(
                staged_edge_updates,
                staged_graph_edits,
                snapshot=snapshot,
                mode=self.control.mode,
                max_edits=self.max_graph_edits_per_step,
            )
        committed = self.attributes.commit(staged_attributes)
        self.residuals._publish(issued, snapshot.clock)
        return StepReport(
            clock=snapshot.clock,
            state_version=snapshot.version,
            results=tuple(results),
            failures=tuple(failures),
            residuals=tuple(settled),
            issued_predictions=len(issued),
            committed_attributes=len(committed),
            staged_proposals=tuple(_copy_value(item) for item in staged_proposals),
            staged_edge_updates=tuple(
                _copy_value(item) for item in staged_edge_updates
            ),
            staged_graph_edits=tuple(
                _copy_value(item) for item in staged_graph_edits
            ),
            settled_attributes=settled_attributes,
            control_report=control_report,
            graph_report=graph_report,
            operations=tuple(operation_records(
                staged_proposals, staged_edge_updates, staged_graph_edits,
                control_report, graph_report,
            )),
        )

    def finish_step(
        self, snapshot: SnapshotView, *, executed_action: int | str | None = None,
    ) -> tuple[ResidualReport, ...]:
        """Settle predictions due at the post-transition real snapshot."""
        if not isinstance(snapshot, SnapshotView):
            raise TypeError("snapshot must be a SnapshotView")
        if type(snapshot.clock) is not int or snapshot.clock < 0:
            raise ValueError("snapshot clock must be a nonnegative integer")
        if snapshot.clock < self.clock:
            raise ValueError("snapshot clock moved backwards")
        reports = self.residuals.settle(snapshot, executed_action=executed_action)
        self.clock = snapshot.clock
        self.attributes.settle_before(snapshot.clock)
        return reports

    def end_episode(self, reason: str = "episode_end") -> tuple[ResidualReport, ...]:
        """Cancel predictions that can no longer be settled this episode."""
        return self.residuals.cancel_pending(reason, clock=self.clock)

    def reset_runtime_state(self) -> None:
        """Reset transient lifecycle state while keeping registered programs."""
        self.clock = 0
        self.audit.clear()
        self.attributes.clear()
        self.residuals.reset()
        self.control.clear_receipts()
        self.edges.reset()
        self.replay.clear()

    def evaluation_shadow(self) -> "SelfInterface":
        """Return an isolated, read-only diagnostic interface for evaluation.

        Shared read-only services (runtime, capabilities, components, passive
        field) are reused, while all mutable lifecycle stores are fresh and the
        controller is forced into ``shadow`` mode so evaluation can never
        execute internal operations or grant authority.
        """
        return SelfInterface(
            unified=self.unified,
            passive=self.passive,
            components=self.components,
            runtime=self.runtime,
            capabilities=self.capabilities,
            audit=ProgramAuditLog(self.audit.capacity),
            attributes=ProgramAttributeStore(self.attributes.capacity),
            residuals=ResidualTracker(
                capacity=self.residuals.capacity,
                max_pending=self.residuals.max_pending,
                ema_rate=self.residuals.ema_rate,
            ),
            triggers=self.triggers,
            control=InternalController(replace(
                self.control.config, mode="shadow",
            )),
            edges=ProgramGraphStore(
                capacity=self.edges.capacity,
                history_capacity=self.edges.history_capacity,
            ),
            max_graph_edits_per_step=self.max_graph_edits_per_step,
            replay=ReplayLog(capacity=self.replay.capacity),
        )

    def reset_audit(self) -> None:
        self.audit.clear()

    def checkpoint(self) -> dict:
        """Return a JSON-safe snapshot of dynamic runtime state."""
        from .checkpoint import checkpoint_self_interface
        return checkpoint_self_interface(self)

    def load_checkpoint(self, checkpoint_data) -> None:
        """Atomically restore dynamic state; control mode/config stay local."""
        from .checkpoint import restore_self_interface
        restore_self_interface(self, checkpoint_data)
