import unittest
from dataclasses import replace
from types import SimpleNamespace

from core.arch import (
    DiscoveryConfig,
    PointerSearchConfig,
    RetentionConfig,
    StageRecallConfig,
    SystemConfig,
    build_search_system,
)
from core.arch.internal_decision import InternalAction, InternalChoice
from core.arch.pointer_retention import PointerRetention
from core.self_interface.protocol import ComponentRegistry
from core.self_interface.retention import (
    RetentionComponent,
    RetentionControlPolicy,
)
from tests.test_stage_recall import Stream


class RetentionComponentTests(unittest.TestCase):
    def test_component_channels_actions_and_executor_routing(self):
        retention = PointerRetention.create(RetentionConfig(
            mode="live", horizon=4, min_pairs=2, capacity=8,
            max_candidates=8, defer=True,
        ))
        execute_calls = []

        def execute(action, context):
            execute_calls.append((action, dict(context)))
            return {"action": action, "value": context.get("value")}

        component = RetentionComponent(retention, execute=execute)
        registry = ComponentRegistry()
        registry.register(component)
        self.assertEqual(registry.components, ("retention",))
        for channel in RetentionComponent.CHANNELS:
            self.assertIn(f"retention.{channel}", registry.channels)
        for action in ("keep", "swap", "defer"):
            self.assertIn(f"retention.{action}", registry.actions)
        values = registry.read()
        self.assertEqual(values["retention.mode_live"], 1.0)
        self.assertEqual(values["retention.min_pairs"], 2.0)
        self.assertEqual(values["retention.policy_count"], 0.0)
        self.assertEqual(values["retention.applied"], 0.0)
        self.assertEqual(values["retention.evaluated"], 0.0)
        self.assertEqual(values["retention.active"], 0.0)
        self.assertEqual(values["retention.following"], 0.0)
        self.assertEqual(
            registry.invoke("retention.swap", {"value": 3}),
            {"action": "swap", "value": 3},
        )
        self.assertEqual(execute_calls[-1], ("swap", {"value": 3}))
        with self.assertRaises(KeyError):
            registry.invoke("retention.unknown")

        no_executor = RetentionComponent(retention)
        with self.assertRaises(RuntimeError):
            no_executor.invoke("keep")

        stub = SimpleNamespace(
            config=SimpleNamespace(mode="shadow", min_pairs=3, defer=False),
            policy=SimpleNamespace(count=2, kinds=("swap",)),
            applied=1,
            evaluated=4,
            active=SimpleNamespace(applied=True, waiting=False),
            following=None,
            last=SimpleNamespace(gain=0.25),
            last_review=SimpleNamespace(gain=-0.5),
        )
        read = RetentionComponent(stub).read()
        self.assertEqual(read["mode_live"], 0.0)
        self.assertEqual(read["policy_count"], 2.0)
        self.assertEqual(read["min_pairs"], 3.0)
        self.assertEqual(read["applied"], 1.0)
        self.assertEqual(read["evaluated"], 4.0)
        self.assertEqual(read["active"], 1.0)
        self.assertEqual(read["active_applied"], 1.0)
        self.assertEqual(read["active_waiting"], 0.0)
        self.assertEqual(read["last_gain"], 0.25)
        self.assertEqual(read["last_review_gain"], -0.5)
        self.assertNotIn("retention.defer", [
            f"retention.{action.name}"
            for action in RetentionComponent(stub).spec().actions
        ])
        with self.assertRaises(ValueError):
            RetentionComponent(None)
        with self.assertRaises(ValueError):
            RetentionComponent(retention, kinds="swap")
        with self.assertRaises(ValueError):
            RetentionComponent(retention, kinds=())
        bad = RetentionComponent(
            retention, execute=lambda action, context: "not-a-mapping",
        )
        with self.assertRaises(TypeError):
            bad.invoke("keep")

    def test_control_policy_selection_margin_apply_and_validation(self):
        policy = RetentionControlPolicy(mode="live", margin=0.25)
        decision = policy.decide({"keep": 1.0, "swap": 1.1})
        self.assertEqual(decision["selected"], "keep")
        self.assertEqual(decision["reason"], "margin")
        self.assertTrue(decision["applied"])
        action = InternalAction("swap", ("old", "new"), (0.0,))
        choice = InternalChoice(
            action, revision=0, evaluated=1, expected=0.0,
            preferred=True, exploring=False, layout=(("x",), ("swap",)),
        )
        kept_choice = policy.apply(choice, decision)
        self.assertIsNot(kept_choice, choice)
        self.assertEqual(kept_choice.action.kind, "swap")
        self.assertFalse(kept_choice.preferred)

        swap_decision = policy.decide({"keep": 1.0, "swap": 1.5})
        self.assertEqual(swap_decision["selected"], "swap")
        applied = policy.apply(choice, swap_decision)
        self.assertTrue(applied.preferred)
        self.assertEqual(applied.action.kind, "swap")

        defer_decision = policy.decide({
            "keep": 1.0, "swap": 1.1, "defer": 3.0,
        })
        self.assertEqual(defer_decision["selected"], "defer")
        deferred = policy.apply(choice, defer_decision)
        self.assertEqual(deferred.action.kind, "defer")
        self.assertTrue(deferred.preferred)

        frame = policy.frame_control(
            decision, baseline_kind="swap", baseline_preferred=True,
        )
        self.assertEqual(frame["mode"], "live")
        self.assertEqual(frame["baseline_kind"], "swap")
        self.assertTrue(frame["baseline_preferred"])
        self.assertEqual(frame["selected"], "keep")
        self.assertEqual(frame["scores"], {"keep": 1.0, "swap": 1.1})

        shadow = RetentionControlPolicy(mode="shadow")
        shadow_decision = shadow.decide({"keep": 1.0, "swap": 2.0})
        self.assertIs(shadow.apply(choice, shadow_decision), choice)
        self.assertEqual(shadow.frame_control(
            shadow_decision, baseline_kind="swap", baseline_preferred=True,
        )["mode"], "shadow")

        for kwargs in (
            {"mode": "bad"},
            {"margin": -1.0},
            {"margin": float("nan")},
            {"margin": True},
            {"baseline": ""},
        ):
            with self.assertRaises(ValueError):
                RetentionControlPolicy(**kwargs)
        with self.assertRaises(TypeError):
            policy.frame_control("bad", baseline_kind="swap",
                                 baseline_preferred=True)
        with self.assertRaises(TypeError):
            policy.apply(choice, "bad")


class RetentionPolicyInjectionTests(unittest.TestCase):
    def _fixture(self, *, mode="live"):
        retention = PointerRetention.create(RetentionConfig(
            mode="live", horizon=4, min_pairs=1, capacity=8,
            max_candidates=8, defer=False,
        ))
        retention.policy.count = 1
        names = retention.policy.names
        action = InternalAction(
            "swap", ("old", "new"), (0.0,) * len(names),
        )
        choice = InternalChoice(
            action, revision=0, evaluated=1, expected=0.0,
            preferred=True, exploring=False,
            layout=(names, retention.policy.kinds),
        )

        class Model:
            config = SimpleNamespace(
                control_mode=mode, control_margin=0.0,
            )
            internal_actions = ("keep", "swap")

            def ready(self):
                return True

            def choose_internal_action(
                self, state, external_action, candidates, *,
                utility, candidate_states,
            ):
                return {
                    "action": "swap",
                    "scores": {"keep": 1.0, "swap": 2.0},
                    "predictions": {},
                }

        frame = SimpleNamespace(
            owner=SimpleNamespace(
                unified_model=Model(),
                bank=SimpleNamespace(input_ids={}, node_values={}),
            ),
            external_action=0,
            control=None,
            candidate_state=lambda *args, **kwargs: SimpleNamespace(
                node_values={},
            ),
        )
        host = SimpleNamespace(verified=lambda path, evidence: False)
        kept = {
            "old": SimpleNamespace(hits=1, misses=0),
            "new": SimpleNamespace(hits=0, misses=0),
        }
        discovery = SimpleNamespace(waiting=[])
        return retention, choice, frame, host, kept, discovery

    def test_pointer_retention_uses_injected_control_policy(self):
        retention, choice, frame, host, kept, discovery = self._fixture()

        class SpyPolicy(RetentionControlPolicy):
            def __init__(self):
                super().__init__(mode="shadow", margin=0.0)
                self.seen = None

            def decide(self, scores):
                self.seen = dict(scores)
                return {
                    "mode": "live",
                    "baseline": "keep",
                    "selected": "keep",
                    "scores": {"keep": 1.0, "swap": 2.0},
                    "applied": True,
                    "reason": None,
                }

        spy = SpyPolicy()
        retention = replace(retention, control_policy=spy)
        result = retention._unified_choice(
            choice, frame, host, kept, discovery,
        )
        self.assertEqual(spy.seen, {"keep": 1.0, "swap": 2.0})
        self.assertEqual(frame.control["mode"], "live")
        self.assertEqual(frame.control["selected"], "keep")
        self.assertEqual(frame.control["baseline_kind"], "swap")
        self.assertTrue(frame.control["baseline_preferred"])
        self.assertFalse(result.preferred)
        self.assertEqual(result.action.kind, "swap")

    def test_default_policy_uses_model_mode_and_preserves_shadow_choice(self):
        retention, choice, frame, host, kept, discovery = self._fixture(
            mode="shadow",
        )
        result = retention._unified_choice(
            choice, frame, host, kept, discovery,
        )
        self.assertIs(result, choice)
        self.assertEqual(frame.control["mode"], "shadow")
        self.assertEqual(frame.control["selected"], "swap")


class RetentionFactoryTests(unittest.TestCase):
    def test_factory_registers_retention_component_when_configured(self):
        system = build_search_system(
            Stream,
            SystemConfig(
                seed=0, max_episode_steps=2, horizon=1,
                stage_search=True, epsilon=0.0,
            ),
            stage_recall=StageRecallConfig(
                rules=1,
                search=PointerSearchConfig(
                    min_confirmations=4,
                    discovery=DiscoveryConfig(
                        retention=RetentionConfig(
                            mode="shadow", horizon=4, min_pairs=2,
                            capacity=8, max_candidates=8, defer=True,
                        ),
                    ),
                ),
            ),
            node_circuit_gpu=False,
            n_trees=2,
            ensemble_rounds=1,
            component_protocol=True,
        )
        registry = system.component_registry
        self.assertIn("retention", registry.components)
        self.assertIn("retention.mode_live", registry.channels)
        self.assertIn("retention.policy_count", registry.channels)
        self.assertIn("retention.keep", registry.actions)
        self.assertIn("retention.swap", registry.actions)
        self.assertIn("retention.defer", registry.actions)
        values = registry.read()
        self.assertEqual(values["retention.mode_live"], 0.0)
        self.assertEqual(values["retention.min_pairs"], 2.0)
        self.assertEqual(values["retention.policy_count"], 0.0)
        self.assertIn("retention.mode_live", system.node_bank.input_ids)
        retention = system.planner.stage_recall.rules.retention
        retention.policy.count = 3
        self.assertEqual(
            registry.read()["retention.policy_count"], 3.0,
        )


if __name__ == "__main__":
    unittest.main()
