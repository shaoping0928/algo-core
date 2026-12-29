import unittest

from core.arch import SystemConfig, build_search_system
from core.self_interface.capabilities import CapabilityLibrary, CapabilitySpec
from core.self_interface.control import (
    ControlReport,
    InternalControlConfig,
    InternalController,
    OperationReceipt,
    select_scored,
)
from core.self_interface.intrinsics import SnapshotView
from core.self_interface.interface import SelfInterface, SelfInterfaceConfig
from core.self_interface.isa import (
    Effect,
    Instruction,
    OperandRef,
    ProgramSpec,
    ValueType,
)
from core.self_interface.programs import threshold_gate_program
from core.self_interface.protocol import (
    ActionSpec,
    ChannelSpec,
    ComponentRegistry,
    ComponentSpec,
)
from core.self_interface.session import ProgramTrigger
from tests.test_stage_recall import Stream


class _FakeComponent:
    def __init__(self, spec):
        self._spec = spec
        self.invoked = []
        self.feedback = []

    def spec(self):
        return self._spec

    def read(self, context=None):
        return {"value": 1.0}

    def invoke(self, action, context=None):
        self.invoked.append((action, dict(context or {})))
        if action == "fail_invoke":
            raise RuntimeError("invoke boom")
        return {"action": action, "args": dict(context or {})}

    def settle(self, feedback):
        self.feedback.append(dict(feedback))


def _proposal(operation, score, params=None, *, clock=0, version=0,
              component="probe"):
    return {
        "clock": clock,
        "state_version": version,
        "component": component,
        "operation": operation,
        "score": score,
        "params": {} if params is None else dict(params),
    }


def _registry_with_probe():
    library = CapabilityLibrary()
    spec = ComponentSpec(
        "probe",
        channels=(ChannelSpec("value"),),
        actions=(
            ActionSpec("act", cost=0.25, program="gate"),
            ActionSpec("invoke_only", cost=0.1),
            ActionSpec("fail_invoke", cost=0.2),
            ActionSpec("expensive", cost=2.0, program="gate"),
        ),
        programs=(
            CapabilitySpec("gate", threshold_gate_program(), authority="none"),
        ),
    )
    component = _FakeComponent(spec)
    registry = ComponentRegistry(capabilities=library)
    registry.register(component)
    return library, registry, component


def _proposal_program(component="probe", operation="act", params=None):
    return ProgramSpec(
        "propose_action",
        inputs=(("score", ValueType("scalar")),),
        outputs=(("ok", ValueType("scalar")),),
        instructions=(
            Instruction(
                "propose_operation",
                (OperandRef.input("score"),),
                ("ok",),
                {
                    "component": component,
                    "operation": operation,
                    "params": {} if params is None else dict(params),
                },
            ),
        ),
        output_map={"ok": OperandRef.temp("ok")},
        max_effect=Effect.PROPOSE,
        max_fuel=4,
    )


class InternalControlTests(unittest.TestCase):
    def test_config_and_receipt_validation(self):
        config = InternalControlConfig()
        self.assertEqual(config.mode, "off")
        for kwargs in (
            {"mode": "auto"},
            {"max_candidates": 0},
            {"max_executions_per_step": 0},
            {"max_step_cost": -1.0},
            {"max_step_cost": float("nan")},
            {"max_step_cost": True},
            {"min_score": float("inf")},
            {"min_score": True},
            {"history_capacity": 0},
        ):
            with self.assertRaises(ValueError):
                InternalControlConfig(**kwargs)
        with self.assertRaises(TypeError):
            InternalController(object())
        controller = InternalController()
        with self.assertRaises(ValueError):
            controller.set_mode("auto")
        self.assertEqual(controller.set_mode("shadow"), "shadow")
        self.assertEqual(controller.mode, "shadow")
        controller.clear_receipts()
        self.assertEqual(controller.receipts, ())
        with self.assertRaises(TypeError):
            SelfInterfaceConfig(internal_control=object())

        good = OperationReceipt(
            0, 0, "probe.act", "shadow", "shadow",
            params={"x": 1.0},
        )
        self.assertEqual(good.params, {"x": 1.0})
        executed = OperationReceipt(
            0, 0, "probe.act", "live", "executed", result={"ok": True},
        )
        self.assertEqual(executed.result, {"ok": True})
        for args, kwargs in (
            ((0, 0, "probe.act", "off", "shadow"), {}),
            ((0, 0, "probe.act", "shadow", "unknown"), {}),
            ((0, 0, "probe.act", "shadow", "rejected"), {}),
            ((0, 0, "probe.act", "shadow", "failed"), {}),
            ((0, 0, "probe.act", "live", "executed"), {}),
            ((0, 0, "probe.act", "shadow", "shadow"), {"error": "x"}),
            ((0, 0, "probe.act", "shadow", "shadow"), {"reason": "x"}),
            ((0, 0, "probe.act", "shadow", "shadow"), {"score": float("nan")}),
            ((0, 0, "probe.act", "shadow", "shadow"), {"action_cost": -1.0}),
            ((0, 0, "probe.act", "shadow", "shadow"), {"params": "bad"}),
        ):
            with self.assertRaises((ValueError, TypeError)):
                OperationReceipt(*args, **kwargs)
        with self.assertRaises(ValueError):
            ControlReport("auto")
        with self.assertRaises(ValueError):
            ControlReport("shadow", considered=-1)
        with self.assertRaises(ValueError):
            ControlReport("shadow", selected=("",))
        with self.assertRaises(TypeError):
            ControlReport("shadow", receipts=(object(),))

    def test_select_scored_shared_policy_modes_margin_and_validation(self):
        shadow = select_scored(
            {"keep": 1.0, "swap": 1.5},
            baseline="keep", margin=0.0, mode="shadow",
        )
        self.assertEqual(shadow["selected"], "swap")
        self.assertEqual(shadow["mode"], "shadow")
        self.assertFalse(shadow["applied"])
        self.assertIsNone(shadow["reason"])

        live = select_scored(
            {"keep": 1.0, "swap": 1.5},
            baseline="keep", margin=0.5, mode="live",
        )
        self.assertEqual(live["selected"], "keep")
        self.assertEqual(live["reason"], "margin")
        self.assertTrue(live["applied"])

        live_apply = select_scored(
            {"keep": 1.0, "swap": 1.6},
            baseline="keep", margin=0.5, mode="live",
        )
        self.assertEqual(live_apply["selected"], "swap")
        self.assertTrue(live_apply["applied"])
        self.assertIsNone(live_apply["reason"])

        off = select_scored(
            {"keep": 1.0, "swap": 99.0},
            baseline="keep", margin=0.0, mode="off",
        )
        self.assertEqual(off["selected"], "keep")
        self.assertEqual(off["reason"], "disabled")
        self.assertFalse(off["applied"])

        controller = InternalController(InternalControlConfig(mode="shadow"))
        delegated = controller.select_scored(
            {"keep": 0.0, "swap": 1.0}, baseline="keep",
        )
        self.assertEqual(delegated["mode"], "shadow")
        self.assertEqual(delegated["selected"], "swap")
        overridden = controller.select_scored(
            {"keep": 0.0, "swap": 1.0}, baseline="keep", mode="live",
        )
        self.assertTrue(overridden["applied"])

        for kwargs in (
            {"baseline": "keep", "mode": "bad"},
            {"baseline": "missing"},
            {"baseline": "keep", "margin": -1.0},
            {"baseline": "keep", "margin": float("nan")},
        ):
            with self.assertRaises(ValueError):
                select_scored({"keep": 1.0, "swap": 2.0}, **kwargs)
        with self.assertRaises(ValueError):
            select_scored({}, baseline="keep")
        with self.assertRaises(ValueError):
            select_scored(
                {"keep": 1.0, "swap": float("nan")}, baseline="keep",
            )
        with self.assertRaises(ValueError):
            select_scored({"": 1.0}, baseline="")

    def test_off_shadow_live_selection_budgets_and_execution(self):
        _, registry, component = _registry_with_probe()
        snapshot = SnapshotView(clock=0, version=0)
        proposals = (
            _proposal("act", 2.5, {"value": 2.0, "threshold": 1.5}),
            _proposal("invoke_only", 1.0, {"a": 1}),
            _proposal("act", 0.25, {"value": 1.0, "threshold": 1.5}),
            _proposal("missing", 3.0, {}),
            _proposal("act", 4.0, {"value": 2.0, "threshold": 1.5}, clock=1),
        )

        off = InternalController(InternalControlConfig(mode="off"))
        report = off.run(proposals, snapshot=snapshot, registry=registry)
        self.assertEqual(report.mode, "off")
        self.assertEqual(report.considered, 5)
        self.assertEqual(report.receipts, ())
        self.assertEqual(report.reason, "disabled")
        self.assertEqual(off.receipts, ())
        self.assertEqual(component.invoked, [])

        shadow = InternalController(InternalControlConfig(
            mode="shadow",
            max_executions_per_step=2,
            max_step_cost=0.5,
            min_score=0.5,
        ))
        report = shadow.run(proposals, snapshot=snapshot, registry=registry)
        self.assertEqual(report.mode, "shadow")
        self.assertEqual(report.selected, ("probe.act", "probe.invoke_only"))
        self.assertEqual(report.reason, None)
        rejected = [
            receipt for receipt in report.receipts
            if receipt.status == "rejected"
        ]
        self.assertEqual(
            {receipt.qualified_action for receipt in rejected},
            {"probe.act", "probe.missing"},
        )
        self.assertEqual(
            {receipt.reason for receipt in rejected},
            {"low_score", "unknown_action", "stale_snapshot"},
        )
        shadow_receipts = [
            receipt for receipt in report.receipts
            if receipt.status == "shadow"
        ]
        self.assertEqual(
            [receipt.qualified_action for receipt in shadow_receipts],
            ["probe.act", "probe.invoke_only"],
        )
        self.assertEqual(component.invoked, [])
        self.assertEqual(len(shadow.receipts), len(report.receipts))
        self.assertEqual(shadow.latest.qualified_action, "probe.invoke_only")

        budget = InternalController(InternalControlConfig(
            mode="shadow",
            max_executions_per_step=3,
            max_step_cost=0.3,
            min_score=0.0,
        ))
        budget_report = budget.run((
            _proposal("expensive", 5.0, {"value": 2.0, "threshold": 1.5}),
            _proposal("act", 2.0, {"value": 2.0, "threshold": 1.5}),
            _proposal("act", 1.0, {"value": 1.0, "threshold": 1.5}),
            _proposal("invoke_only", 0.5, {}),
        ), snapshot=snapshot, registry=registry)
        self.assertEqual(budget_report.selected, ("probe.act",))
        reasons = {
            receipt.reason: receipt for receipt in budget_report.receipts
            if receipt.status == "rejected"
        }
        self.assertEqual(set(reasons), {"cost_budget"})
        self.assertEqual(len(reasons["cost_budget"].reason), len("cost_budget"))

        capacity = InternalController(InternalControlConfig(
            mode="shadow", max_candidates=1,
        ))
        capacity_report = capacity.run((
            _proposal("act", 2.0, {"value": 2.0, "threshold": 1.5}),
            _proposal("invoke_only", 1.0, {}),
        ), snapshot=snapshot, registry=registry)
        self.assertEqual(capacity_report.selected, ("probe.act",))
        self.assertTrue(any(
            receipt.reason == "candidate_capacity"
            for receipt in capacity_report.receipts
        ))

        live = InternalController(InternalControlConfig(
            mode="live",
            max_executions_per_step=3,
            max_step_cost=1.0,
            min_score=0.0,
        ))
        live_report = live.run((
            _proposal("act", 2.0, {"value": 2.0, "threshold": 1.5}),
            _proposal("invoke_only", 1.0, {"a": 1}),
            _proposal("fail_invoke", 0.8, {}),
            _proposal("missing", 10.0, {}),
        ), snapshot=snapshot, registry=registry)
        self.assertEqual(
            live_report.selected,
            ("probe.act", "probe.invoke_only", "probe.fail_invoke"),
        )
        executed = {
            receipt.qualified_action: receipt
            for receipt in live_report.receipts
            if receipt.status == "executed"
        }
        self.assertEqual(set(executed), {"probe.act", "probe.invoke_only"})
        self.assertEqual(executed["probe.act"].result["outputs"], {"active": True})
        self.assertEqual(executed["probe.invoke_only"].result["action"], "invoke_only")
        failed = [
            receipt for receipt in live_report.receipts
            if receipt.status == "failed"
        ]
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0].qualified_action, "probe.fail_invoke")
        self.assertIn("RuntimeError", failed[0].error)
        self.assertEqual(component.invoked, [("invoke_only", {"a": 1}),
                                             ("fail_invoke", {})])

        bad_inputs = InternalController(InternalControlConfig(
            mode="live", max_executions_per_step=1,
        ))
        bad_report = bad_inputs.run((
            _proposal("act", 2.0, {"value": 2.0}),
        ), snapshot=snapshot, registry=registry)
        self.assertEqual(len(bad_report.receipts), 1)
        self.assertEqual(bad_report.receipts[0].status, "failed")
        self.assertIn("ProgramError", bad_report.receipts[0].error)
        self.assertEqual(bad_report.selected, ("probe.act",))

        no_components = InternalController(InternalControlConfig(mode="shadow"))
        missing_report = no_components.run(
            proposals, snapshot=snapshot, registry=None,
        )
        self.assertEqual(missing_report.reason, "no_components")
        self.assertEqual(missing_report.receipts, ())
        with self.assertRaises(TypeError):
            shadow.run("bad", snapshot=snapshot, registry=registry)
        with self.assertRaises(TypeError):
            shadow.run((object(),), snapshot=snapshot, registry=registry)
        with self.assertRaises(TypeError):
            shadow.run(proposals, snapshot=object(), registry=registry)
        with self.assertRaises(ValueError):
            shadow.run((
                {
                    "clock": 0, "state_version": 0,
                    "component": "", "operation": "act",
                    "score": 1.0, "params": {},
                },
            ), snapshot=snapshot, registry=registry)
        with self.assertRaises(ValueError):
            shadow.run((
                {
                    "clock": 0, "state_version": 0,
                    "component": "probe", "operation": "act",
                    "score": float("nan"), "params": {},
                },
            ), snapshot=snapshot, registry=registry)

    def test_self_interface_begin_step_control_modes_and_loop_shadow(self):
        def make_interface(mode):
            library, registry, component = _registry_with_probe()
            interface = SelfInterface(
                components=registry,
                runtime=library.runtime,
                capabilities=library,
                control=InternalController(InternalControlConfig(
                    mode="live", max_executions_per_step=1,
                ) if mode == "live" else InternalControlConfig(mode=mode)),
                triggers=(ProgramTrigger("proposer", inputs={"score": 2.0}),),
            )
            interface.capabilities.register_program(
                _proposal_program(params={"value": 2.0, "threshold": 1.5}),
                capability_id="proposer",
                authority="propose_only",
            )
            return interface, component

        snapshot = SnapshotView(clock=0, version=0)
        off, off_component = make_interface("off")
        off_report = off.begin_step(snapshot)
        self.assertEqual(len(off_report.staged_proposals), 1)
        self.assertIsNone(off_report.control_report)
        self.assertEqual(off.control.receipts, ())
        self.assertEqual(off_component.invoked, [])
        self.assertEqual(len(off.audit), 1)

        shadow, shadow_component = make_interface("shadow")
        shadow_report = shadow.begin_step(snapshot)
        self.assertIsNotNone(shadow_report.control_report)
        self.assertEqual(shadow_report.control_report.mode, "shadow")
        self.assertEqual(shadow_report.control_report.selected, ("probe.act",))
        self.assertEqual(
            [receipt.status for receipt in shadow_report.control_report.receipts],
            ["shadow"],
        )
        self.assertEqual(len(shadow.control.receipts), 1)
        self.assertEqual(shadow_component.invoked, [])
        self.assertEqual(len(shadow.audit), 1)

        live, live_component = make_interface("live")
        live_report = live.begin_step(snapshot)
        self.assertEqual(live_report.control_report.mode, "live")
        self.assertEqual(
            live_report.control_report.selected, ("probe.act",),
        )
        receipt = live_report.control_report.receipts[0]
        self.assertEqual(receipt.status, "executed")
        self.assertEqual(receipt.result["outputs"], {"active": True})
        self.assertEqual(receipt.action_cost, 0.25)
        self.assertEqual(live_component.invoked, [])
        self.assertEqual(len(live.audit), 2)
        self.assertEqual(
            [entry.capability_id for entry in live.audit.entries],
            ["proposer", "probe.gate"],
        )
        live.reset_runtime_state()
        self.assertEqual(live.control.receipts, ())
        self.assertEqual(live.control.mode, "live")

        system = build_search_system(
            Stream,
            SystemConfig(max_episode_steps=2, steps_per_round=2,
                         horizon=1, epsilon=0.0),
            node_circuit_gpu=False, n_trees=2, ensemble_rounds=1,
            self_interface=SelfInterfaceConfig(
                components=True,
                internal_control=InternalControlConfig(
                    mode="shadow",
                    max_executions_per_step=1,
                    max_step_cost=1.0,
                ),
                program_triggers=(
                    ProgramTrigger("proposer", inputs={"score": 1.0}),
                ),
            ),
        )
        self.assertEqual(system.self_interface.control.mode, "shadow")
        system.self_interface.capabilities.register_program(
            _proposal_program(
                component="world", operation="reset_bias", params={},
            ),
            capability_id="proposer",
            authority="propose_only",
        )
        rows = system.collect_round(2)
        self.assertEqual(len(rows), 2)
        for row in rows:
            summary = row.info["self_interface"]
            self.assertEqual(summary["control_mode"], "shadow")
            self.assertEqual(summary["control_selected"], 1)
            self.assertGreaterEqual(summary["control_receipts"], 1)
        self.assertTrue(system.self_interface.control.receipts)
        self.assertTrue(all(
            receipt.status == "shadow"
            for receipt in system.self_interface.control.receipts
        ))
        self.assertTrue(all(
            receipt.qualified_action == "world.reset_bias"
            for receipt in system.self_interface.control.receipts
        ))
        system.reset_run_state()
        self.assertEqual(system.self_interface.control.receipts, ())
        self.assertEqual(system.self_interface.control.mode, "shadow")


if __name__ == "__main__":
    unittest.main()
