from functools import partial
import pickle
import unittest

import numpy as np

from core.arch import (
    DiscoveryConfig,
    EdgeBank,
    InputNode,
    InternalControlConfig,
    LayeredTransitionPredictor,
    Node,
    NodeBank,
    PointerSearchConfig,
    RetentionConfig,
    SearchMonitorConfig,
    Signal,
    StageRecallConfig,
    State,
    SystemConfig,
    UnifiedNodeGraph,
    UnifiedSelfConfig,
    UnifiedSelfModel,
    UnifiedTransition,
    build_search_system,
)
from core.arch.node_features import NodeFeatureMap
from probes.internal_state_transition_probe import build_host, trace_host, warm_source
from tests.test_arch_action_contrast import make_bridge
from tests.test_stage_recall import Stream


def _fixed_demand(target, current_stage, *, observation=None):
    return target


class UnifiedNodeGraphTests(unittest.TestCase):
    def test_roundtrip_contains_state_and_all_input_nodes(self):
        bank = NodeBank(
            [Node(0, "x", "observed", 0, 1, True)],
            input_nodes=(
                InputNode(-1, "shared_self", source="internal"),
                InputNode(-2, "isolated_rule", source="internal", internal_only=True),
            ),
        )
        graph = UnifiedNodeGraph(bank)
        state = bank.annotate_inputs(
            bank.annotate(State([1.5])),
            {"shared_self": 0.25, "isolated_rule": 1.0},
        )
        encoded = graph.encode(state)
        np.testing.assert_array_equal(encoded, [1.5, 0.25, 1.0])
        restored = graph.decode(encoded, template=state)
        self.assertEqual(restored.dim, 1)
        self.assertEqual(bank.input_values(restored), {"shared_self": 0.25, "isolated_rule": 1.0})
        self.assertEqual(graph.names, ("x", "shared_self", "isolated_rule"))

    def test_shared_registration_participates_in_node_features(self):
        bank = NodeBank([Node(0, "x", "observed", 0, 1, True)])
        bank.register_shared_inputs(("self.metric",))
        bank.register_internal_inputs(("detached.metric",))
        node = bank.input_node_for("self.metric")
        detached = bank.input_node_for("detached.metric")
        self.assertFalse(node.internal_only)
        self.assertTrue(detached.internal_only)
        features = NodeFeatureMap(bank, EdgeBank(), include_input_edges=True, include_rbf=False)
        names = tuple(n.name for n in features.input_nodes)
        self.assertIn("self.metric", names)
        self.assertNotIn("detached.metric", names)


class LayeredTransitionPredictorTests(unittest.TestCase):
    def test_nonlinear_transition_is_learned(self):
        rng = np.random.RandomState(4)
        x = rng.uniform(-2.0, 2.0, size=(240, 3))
        y = np.column_stack((
            x[:, 0] * x[:, 1],
            np.tanh(x[:, 2]) + 0.5 * x[:, 0],
        ))
        train = np.arange(180)
        test = np.arange(180, 240)
        model = LayeredTransitionPredictor(
            x.shape[1], y.shape[1], hidden_dims=(24, 12),
            learning_rate=0.02, epochs=180, batch_size=64, seed=0,
        )
        model.fit(x[train], y[train])
        self.assertTrue(model.fitted_)
        self.assertTrue(np.isfinite(model.predict(x[test])).all())
        split_score = model.score(x[test], y[test])
        baseline = np.mean((y[test] - y[test].mean(axis=0)) ** 2)
        self.assertLess(split_score, baseline * 0.25)

    def test_online_update_learns_without_resetting_predictor(self):
        rng = np.random.RandomState(7)
        x = rng.uniform(-1.0, 1.0, size=(320, 2))
        y = np.column_stack((
            x[:, 0] * x[:, 1],
            np.tanh(x[:, 1]) - 0.5 * x[:, 0],
        ))
        train, test = np.arange(240), np.arange(240, 320)
        model = LayeredTransitionPredictor(
            x.shape[1], y.shape[1], hidden_dims=(16, 8),
            learning_rate=0.01, batch_size=32, seed=3,
        )
        model.configure_online_normalization(
            x[train].mean(axis=0), x[train].std(axis=0),
            y[train].mean(axis=0), y[train].std(axis=0),
        )
        sample_rng = np.random.RandomState(0)
        losses = []
        for _ in range(300):
            indices = sample_rng.randint(0, len(train), size=32)
            losses.append(model.online_update(x[indices], y[indices]))
        self.assertTrue(model.fitted_)
        self.assertTrue(np.isfinite(model.predict(x[test])).all())
        self.assertLess(np.mean(losses[-20:]), np.mean(losses[:20]))
        baseline = np.mean((y[test] - y[test].mean(axis=0)) ** 2)
        self.assertLess(model.score(x[test], y[test]), baseline * 0.5)

    def test_online_update_validates_normalization_and_shapes(self):
        model = LayeredTransitionPredictor(2, 1, hidden_dims=(4,), seed=0)
        with self.assertRaises(ValueError):
            model.configure_online_normalization([0.0], [1.0], [0.0], [1.0])
        with self.assertRaises(ValueError):
            model.configure_online_normalization(
                [0.0, 0.0], [0.0, 1.0], [0.0], [1.0],
            )
        with self.assertRaises(ValueError):
            model.configure_online_normalization(
                [0.0, 0.0], [1.0, 1.0], [0.0], [float("nan")],
            )
        model.configure_online_normalization(
            [0.0, 0.0], [1.0, 1.0], [0.0], [1.0],
        )
        with self.assertRaises(ValueError):
            model.online_update(np.zeros((2, 3)), np.zeros((2, 1)))
        with self.assertRaises(ValueError):
            model.online_update(np.zeros((0, 2)), np.zeros((0, 1)))
        with self.assertRaises(ValueError):
            model.online_update(np.zeros((1, 2)), np.zeros((1, 1)),
                                learning_rate=0.0)
        with self.assertRaises(ValueError):
            model.online_update(np.full((1, 2), np.nan), np.zeros((1, 1)))


class UnifiedSelfModelTests(unittest.TestCase):
    def _bank(self):
        return NodeBank(
            [Node(0, "x", "observed", 0, 1, True), Node(1, "z", "observed", 1, 2, True)],
            input_nodes=(
                InputNode(-1, "self.level", source="internal"),
                InputNode(-2, "self.mode", source="internal"),
            ),
        )

    def _transition(self, state, external_action, internal_action):
        x, z = state.as_array()
        level = state.node_values.get(-1, 0.0)
        if external_action == 1:
            x += 1.0
            z = 0.5 * z + x
        else:
            z = 0.5 * z - 0.25
        if internal_action == "charge":
            level = min(1.0, level + 0.5)
        elif internal_action == "drain":
            level = max(0.0, level - 0.5)
        return State(
            np.asarray([x, z], dtype=float),
            node_values={-1: level, -2: float(internal_action == "charge")},
        )

    def _samples(self):
        bank = self._bank()
        rows = []
        for x in (0.0, 1.0, 2.0):
            for z in (-0.5, 0.0, 0.5):
                for level in (0.0, 0.5, 1.0):
                    for external in (0, 1):
                        for internal in ("none", "charge", "drain"):
                            state = bank.annotate_inputs(
                                bank.annotate(State([x, z])),
                                {"self.level": level, "self.mode": 0.0},
                            )
                            next_state = self._transition(
                                state, external, internal,
                            )
                            rows.append(UnifiedTransition(
                                state, next_state, external, internal, Signal(),
                            ))
        return bank, rows

    def test_joint_prediction_and_counterfactual_internal_choice(self):
        bank, rows = self._samples()
        model = UnifiedSelfModel(
            bank, EdgeBank(), external_actions=(0, 1),
            internal_actions=("charge", "drain"),
            config=UnifiedSelfConfig(
                hidden_dims=(24, 12), epochs=120, batch_size=64, seed=1,
            ),
        )
        for row in rows:
            model.observe(
                row.state, row.external_action, row.internal_action,
                row.next_state, signal=row.signal,
            )
        model.fit()
        report = model.evaluate()
        self.assertTrue(report["fitted"])
        self.assertLess(report["all_mae"], report["all_baseline_mae"] * 0.5)
        self.assertLess(report["input_mae"], report["input_baseline_mae"])

        state = bank.annotate_inputs(
            bank.annotate(State([0.0, 0.0])), {"self.level": 0.0, "self.mode": 0.0},
        )
        choice = model.choose_internal_action(
            state, 0, ("none", "charge", "drain"),
            utility=lambda predicted: predicted.node_values[-1],
        )
        self.assertEqual(choice["action"], "charge")
        self.assertGreater(choice["scores"]["charge"], choice["scores"]["none"])
        self.assertGreater(choice["scores"]["charge"], choice["scores"]["drain"])

        state_high = bank.annotate_inputs(
            bank.annotate(State([0.0, 0.0])), {"self.level": 1.0, "self.mode": 0.0},
        )
        choice = model.choose_internal_action(
            state_high, 0, ("none", "charge", "drain"),
            utility=lambda predicted: predicted.node_values[-1],
        )
        self.assertEqual(choice["action"], "none")

    def test_control_configuration_is_validated(self):
        for bad in ("run", "LIVE", "", None):
            with self.assertRaises(ValueError):
                UnifiedSelfConfig(control_mode=bad)
        with self.assertRaises(ValueError):
            UnifiedSelfConfig(control_warmup=-1)
        with self.assertRaises(ValueError):
            UnifiedSelfConfig(control_margin=float("nan"))
        model = UnifiedSelfModel(
            self._bank(), EdgeBank(), external_actions=(0, 1),
            internal_actions=("charge",), config=UnifiedSelfConfig(control_mode="off"),
        )
        model.set_control_mode("shadow")
        self.assertEqual(model.config.control_mode, "shadow")
        with self.assertRaises(ValueError):
            model.set_control_mode("bad")

    def test_candidate_specific_states_are_used_by_counterfactual_choice(self):
        bank, rows = self._samples()
        model = UnifiedSelfModel(
            bank, EdgeBank(), external_actions=(0, 1),
            internal_actions=("charge", "drain"),
            config=UnifiedSelfConfig(hidden_dims=(8,), epochs=5, seed=0),
        )
        for row in rows[:40]:
            model.observe(row.state, row.external_action, row.internal_action, row.next_state)
        model.fit()
        base = rows[0].state
        high = bank.annotate_inputs(
            bank.annotate(State([0.0, 0.0])), {"self.level": 1.0, "self.mode": 1.0},
        )
        choice = model.choose_internal_action(
            base, 0, ("none", "charge"),
            utility=lambda predicted: predicted.node_values[-1],
            candidate_states={"none": base, "charge": high},
        )
        self.assertEqual(set(choice["predictions"]), {"none", "charge"})
        predicted_charge = choice["predictions"]["charge"]
        self.assertIn(-1, predicted_charge.node_values)

    def test_observation_validation_and_pickle(self):
        bank, rows = self._samples()
        model = UnifiedSelfModel(
            bank, EdgeBank(), external_actions=(0, 1),
            internal_actions=("charge", "drain"), config=UnifiedSelfConfig(epochs=2),
        )
        with self.assertRaises(ValueError):
            model.observe(rows[0].state, 9, "none", rows[0].next_state)
        with self.assertRaises(ValueError):
            model.observe(rows[0].state, 0, "unknown", rows[0].next_state)
        bad = State([np.nan, 0.0])
        with self.assertRaises(ValueError):
            model.observe(rows[0].state, 0, "none", bad)
        model.observe(
            rows[0].state, rows[0].external_action, rows[0].internal_action,
            rows[0].next_state,
        )
        model.fit()
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_allclose(
            restored.predict(rows[0].state, 0, "none").as_array(),
            model.predict(rows[0].state, 0, "none").as_array(),
        )


class UnifiedHostIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = warm_source()

    def _build(self, unified, mode="shadow"):
        config = SystemConfig(
            max_episode_steps=3, horizon=1, stage_search=True,
            epsilon=0., monitor_operations=True,
        )
        search = PointerSearchConfig(
            min_confirmations=30,
            discovery=DiscoveryConfig(
                control=InternalControlConfig(),
                retention=RetentionConfig(mode=mode, horizon=8, defer=True),
            ),
        )
        system = build_search_system(
            Stream, config,
            stage_recall=StageRecallConfig(rules=1, search=search),
            search_monitor=SearchMonitorConfig(reflection=True),
            node_circuit_gpu=False, n_trees=3, ensemble_rounds=1,
            unified_self=unified,
        )
        system.planner.stage_recall.rules.reuse_retention_policy(self.source)
        system.fit(system.collect_round(24))
        system.world.weights.fill(0.)
        system.stage_bridge.plan_stage = partial(
            _fixed_demand, make_bridge().demand,
        )
        return system

    def test_opt_in_host_collects_and_fits_joint_self_transitions(self):
        cfg = UnifiedSelfConfig(hidden_dims=(16,), epochs=20, batch_size=64, seed=0)
        system = self._build(cfg)
        model = system.unified_self
        self.assertIsNotNone(model)
        self.assertGreater(model.count, 0)
        self.assertTrue(model.fitted)
        self.assertGreater(len(model.replay), 0)
        bank = system.node_bank
        # All rule input nodes now participate in the same graph, not a private
        # internal_only namespace.
        rule_nodes = [
            node for node in bank.input_nodes
            if node.name.startswith("internal.rule.")
        ]
        self.assertTrue(rule_nodes)
        self.assertTrue(all(not node.internal_only for node in rule_nodes))

        rows = system.collect_round(24)
        trace = trace_host(system, 24)
        self.assertGreater(trace["summary"]["steps"], 0)
        self.assertGreater(model.count, len(model.replay) - 1)
        state = model.replay[-1].state
        predicted = model.predict(state, rows[-1].action, "none")
        self.assertEqual(predicted.dim, bank.dim)
        self.assertEqual(
            set(predicted.node_values),
            {node.id for node in bank.input_nodes},
        )
        counterfactual = model.predict_counterfactuals(state, rows[-1].action)
        self.assertIn("none", counterfactual)
        self.assertIn("swap", counterfactual)
        utility = lambda candidate: -sum(
            abs(value) for value in candidate.node_values.values()
        )
        choice = model.choose_internal_action(
            state, rows[-1].action, ("none", "swap"), utility=utility,
        )
        self.assertIn(choice["action"], ("none", "swap"))
        report = model.evaluate()
        self.assertEqual(report["count"], len(model.replay))
        self.assertTrue(np.isfinite(report["all_mae"]))

        system.fit(rows)
        restored = pickle.loads(pickle.dumps(system))
        self.assertIsNotNone(restored.unified_self)
        self.assertEqual(restored.unified_self.count, model.count)

    def test_unified_control_shadow_logs_without_authority_and_live_changes_choice(self):
        cfg = UnifiedSelfConfig(
            hidden_dims=(16,), epochs=20, batch_size=64, seed=0,
            control_mode="off", control_warmup=20, control_margin=0.005,
        )
        system = self._build(cfg, mode="live")
        system.collect_round(80)
        system.unified_self.fit()
        self.assertTrue(system.unified_self.ready())

        def run_arm(mode, steps=80):
            arm = pickle.loads(pickle.dumps(system))
            arm.unified_self.set_control_mode(mode)
            rows = arm.collect_round(steps)
            report = {"controls": [], "actions": []}
            for row in rows:
                record = row.info.get("internal_decision")
                if record is None:
                    continue
                report["actions"].append(record["action"])
                control = record.get("unified_control")
                if control is not None:
                    report["controls"].append(control)
            return report

        off = run_arm("off")
        shadow = run_arm("shadow")
        live = run_arm("live")
        self.assertFalse(off["controls"])
        self.assertTrue(shadow["controls"])
        self.assertTrue(live["controls"])
        self.assertEqual(off["actions"], shadow["actions"])
        self.assertTrue(all(
            c["mode"] == "shadow" and c["selected"] in ("keep", "swap", "defer")
            for c in shadow["controls"]
        ))
        self.assertTrue(all(
            c["mode"] == "live" and c["selected"] in ("keep", "swap", "defer")
            for c in live["controls"]
        ))
        # Turning authority off restores the ordinary policy path on the next
        # decision without deleting the learned unified model.
        system.unified_self.set_control_mode("off")
        self.assertEqual(system.unified_self.config.control_mode, "off")
        restarted = pickle.loads(pickle.dumps(system))
        restarted.unified_self.set_control_mode("off")
        rows = restarted.collect_round(20)
        for row in rows:
            record = row.info.get("internal_decision")
            if record is not None:
                self.assertNotIn("unified_control", record)

    def test_default_path_remains_unchanged(self):
        system = self._build(None)
        self.assertIsNone(system.unified_self)
        rule_nodes = [
            node for node in system.node_bank.input_nodes
            if node.name.startswith("internal.rule.")
        ]
        self.assertTrue(rule_nodes)
        self.assertTrue(all(node.internal_only for node in rule_nodes))


if __name__ == "__main__":
    unittest.main()
