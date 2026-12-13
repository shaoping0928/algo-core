"""Built-in input nodes (pain/value/risk) on the node bank."""
from __future__ import annotations

import unittest

import numpy as np

from core.arch import (
    EdgeBank,
    InputNode,
    Node,
    NodeBank,
    PointMass,
    Signal,
    SlotNodeBank,
    State,
    SystemConfig,
    build_search_system,
)
from core.arch.online_value import OnlineValueHead
from core.arch.readout import ReadoutBank
from core.arch.sequence_planner import _eval_batch_intensities


class _Field:
    read_only = False
    value_gamma = 0.9

    def __init__(self, pain: float = 0.2, value: float = 0.0):
        self.pain = float(pain)
        self.value = float(value)
        self.fit_calls = 0

    def predict_batch(self, states):
        states = np.asarray(states, dtype=float)
        n = len(states)
        return np.full(n, self.pain), np.full(n, self.value)

    def predict_risk_actions(self, states):
        n = len(np.asarray(states, dtype=float))
        return np.zeros((n, 2))

    def fit(self, transitions):
        self.fit_calls += 1


def _bank() -> NodeBank:
    return NodeBank([Node(
        id=0, name="x", kind="observed",
        start=0, stop=1, observed=True,
    )])


class InputNodeTests(unittest.TestCase):
    def test_default_input_nodes_are_built_in(self) -> None:
        bank = _bank()
        self.assertEqual(bank.dim, 1)
        self.assertEqual(
            [(node.id, node.name, node.source) for node in bank.input_nodes],
            [(-1, "pain", "world"), (-2, "value", "internal"),
             (-3, "risk", "internal")],
        )
        self.assertEqual(
            bank.input_node_for("pain").id, -1,
        )
        summary = bank.summary()["input_nodes"]
        self.assertEqual(summary[0]["name"], "pain")
        self.assertEqual(summary[0]["source"], "world")

    def test_annotate_inputs_updates_state_values(self) -> None:
        bank = _bank()
        state = bank.annotate(State(np.asarray([1.0])))
        annotated = bank.annotate_inputs(state, {
            "pain": 1.0, "value": 0.5, "risk": 0.75,
        })
        self.assertEqual(bank.input_values(annotated), {
            "pain": 1.0, "value": 0.5, "risk": 0.75,
        })
        self.assertEqual(annotated.node_values, {
            -1: 1.0, -2: 0.5, -3: 0.75,
        })
        # The source state is unchanged.
        self.assertEqual(state.node_values, {})
        # Re-annotation preserves existing input values.
        same = bank.annotate(annotated)
        self.assertEqual(bank.input_values(same), bank.input_values(annotated))

    def test_slot_bank_exposes_input_nodes(self) -> None:
        bank = SlotNodeBank(max_nodes=2, slot_dim=1, active=1)
        state = bank.annotate(State(np.asarray([1.0, 0.0])))
        annotated = bank.annotate_inputs(state, {"risk": 0.4})
        self.assertEqual(bank.input_values(annotated), {"risk": 0.4})
        self.assertEqual(
            [node.name for node in bank.input_nodes],
            ["pain", "value", "risk"],
        )

    def test_custom_input_node_source_is_validated(self) -> None:
        with self.assertRaises(ValueError):
            InputNode(id=-9, name="x", source="unknown")
        with self.assertRaises(ValueError):
            InputNode(id=9, name="x")

    def test_old_state_pickle_backfills_node_values(self) -> None:
        state = State(np.asarray([1.0]))
        old = dict(state.__dict__)
        del old["node_values"]
        restored = State.__new__(State)
        restored.__setstate__(old)
        self.assertEqual(restored.node_values, {})
        self.assertEqual(restored.as_array().tolist(), [1.0])


class InputGraphTests(unittest.TestCase):
    def test_edge_bank_records_input_node_edges(self) -> None:
        bank = _bank()
        edges = EdgeBank()
        state = bank.annotate_inputs(bank.annotate(State([0.0])), {
            "pain": 0.0, "value": 0.0, "risk": 0.0,
        })
        next_state = bank.annotate_inputs(bank.annotate(State([1.0])), {
            "pain": 1.0, "value": 0.8, "risk": 1.0,
        })
        edges.observe_state_transition(
            bank, state, next_state, 1,
            Signal(pain=1.0, done=True),
        )
        for name in ("pain", "value", "risk"):
            node_id = bank.input_ids[name]
            self.assertTrue(
                edges.edges_of(kind="action", source=node_id),
                name,
            )
            self.assertTrue(
                edges.edges_of(kind="transition", source=node_id),
                name,
            )
        # Pain co-occurs with the changed observed node.
        self.assertTrue(
            edges.edges_of(
                kind="association", source=-1, target=0,
            ),
        )

    def test_region_bank_tracks_input_node_values(self) -> None:
        bank = NodeBank(
            [Node(
                id=0, name="x", kind="observed",
                start=0, stop=1, observed=True,
            )],
            region_growth=True,
            min_count=1,
            birth_distance=10.0,
            birth_error=10.0,
            birth_cooldown=1,
        )
        state = bank.annotate_inputs(bank.annotate(State([0.0])), {
            "pain": 1.0, "value": 0.5, "risk": 0.75,
        })
        bank.observe_regions(
            state, np.zeros(1), Signal(pain=1.0, done=True),
        )
        summary = bank.region_bank.summary()["input_nodes"]
        self.assertEqual(summary["pain"]["count"], 1)
        self.assertAlmostEqual(summary["pain"]["mean"], 1.0)
        self.assertEqual(summary["pain"]["terminal_hits"], 1)
        self.assertAlmostEqual(summary["risk"]["mean"], 0.75)

    def test_risk_pressure_cannot_trigger_region_birth(self) -> None:
        def build() -> NodeBank:
            return NodeBank(
                [Node(
                    id=0, name="x", kind="observed",
                    start=0, stop=1, observed=True,
                )],
                region_growth=True,
                min_count=1,
                max_per_node=4,
                birth_distance=10.0,
                birth_error=10.0,
                birth_cooldown=1,
            )

        neutral = build()
        neutral.observe_regions(
            neutral.annotate(State([0.0])), np.zeros(1), Signal(),
        )
        neutral.observe_regions(
            neutral.annotate(State([0.0])), np.zeros(1), Signal(),
        )
        self.assertEqual(len(neutral.region_bank.regions[0]), 1)

        pressured = build()
        pressured.observe_regions(
            pressured.annotate(State([0.0])), np.zeros(1), Signal(),
        )
        risky = pressured.annotate_inputs(
            pressured.annotate(State([0.0])),
            {"pain": 0.0, "value": 0.0, "risk": 1.0},
        )
        pressured.observe_regions(risky, np.zeros(1), Signal())
        self.assertEqual(len(pressured.region_bank.regions[0]), 1)


class ReadoutInputTests(unittest.TestCase):
    def test_annotate_state_uses_world_pain_and_risk_inputs(self) -> None:
        bank = _bank()
        readout = ReadoutBank(_Field(pain=0.2, value=1.5), node_bank=bank)
        state = bank.annotate(State(np.asarray([1.0])))
        annotated = readout.annotate_state(
            state, signal=Signal(pain=1.0, done=True),
        )
        values = bank.input_values(annotated)
        self.assertAlmostEqual(values["pain"], 1.0)
        self.assertAlmostEqual(values["value"], 1.5)
        self.assertGreaterEqual(values["risk"], values["pain"])
        self.assertEqual(
            readout.input_values(annotated), values,
        )
        # Without a world signal the pain input is zero, but risk still uses
        # the predicted pain field.
        initial = readout.annotate_state(state)
        initial_values = bank.input_values(initial)
        self.assertAlmostEqual(initial_values["pain"], 0.0)
        self.assertGreaterEqual(initial_values["risk"], 0.2)

    def test_risk_input_includes_fast_head_uncertainty(self) -> None:
        bank = _bank()
        readout = ReadoutBank(
            _Field(pain=0.1, value=-2.0), node_bank=bank,
            risk_uncertainty_weight=0.2,
            risk_value_weight=0.1,
        )
        head = OnlineValueHead(1, learning_rate=0.0)
        readout.enable_fast(head, scale=1.0)
        inputs = readout.input_batch(np.zeros((1, 1)))
        # pain 0.1 + uncertainty 0.2 + negative-value term 0.2
        self.assertAlmostEqual(float(inputs["pain"][0]), 0.1)
        self.assertAlmostEqual(float(inputs["risk"][0]), 0.5)
        risk, value = readout.decision_batch(np.zeros((1, 1)))
        self.assertAlmostEqual(float(risk[0]), 0.5)
        self.assertAlmostEqual(float(value[0]), -2.0)

    def test_planner_consumes_decision_batch(self) -> None:
        class Value:
            def decision_batch(self, states):
                n = len(np.asarray(states))
                return np.full(n, 7.0), np.full(n, 3.0)

        states = np.zeros((2, 1))
        risk, value = _eval_batch_intensities(
            Value(), states, State(np.zeros(1)),
        )
        np.testing.assert_allclose(risk, [7.0, 7.0])
        np.testing.assert_allclose(value, [3.0, 3.0])

    def test_system_state_carries_input_nodes(self) -> None:
        config = SystemConfig(
            rounds=1, steps_per_round=2, max_episode_steps=2,
            horizon=1, seed=0,
        )
        system = build_search_system(
            lambda seed: PointMass(seed=seed), config,
            n_trees=2, max_depth=1, ensemble_rounds=1,
        )
        env = system.env_factory(0)
        obs = np.asarray(env.reset(), dtype=float)
        state = system.state(
            obs, np.zeros(0), signal=Signal(pain=1.0, done=True),
        )
        values = system.node_bank.input_values(state)
        self.assertEqual(set(values), {"pain", "value", "risk"})
        self.assertAlmostEqual(values["pain"], 1.0)
        self.assertGreaterEqual(values["risk"], 1.0)
        plan = system.policy.planner.plan(
            state, system.world, system.value, system.objective,
            (0, 1), np.zeros(0),
        )
        self.assertAlmostEqual(plan.components["input_pain"], 1.0)
        self.assertAlmostEqual(
            plan.components["input_risk"], values["risk"],
        )
        transitions = system.collect_round(2)
        self.assertTrue(transitions)
        self.assertIn("input_values", transitions[0].info)
        encoded = system.encode_transitions(transitions)
        self.assertTrue(encoded)
        self.assertEqual(
            set(system.node_bank.input_values(encoded[0].state)),
            {"pain", "value", "risk"},
        )
        self.assertEqual(
            set(system.node_bank.input_values(encoded[0].next_state)),
            {"pain", "value", "risk"},
        )

    def test_node_feature_map_can_include_input_node_edges(self) -> None:
        from core.arch.edges import EdgeBank
        from core.arch.node_features import NodeFeatureMap

        bank = _bank()
        edges = EdgeBank()
        edges.observe(
            bank.input_nodes[0].id, bank.feature_nodes[0].id,
            kind="association",
        )
        base_map = NodeFeatureMap(
            bank, edges, include_edges=True, include_input_edges=False,
            include_rbf=False, normalize=False,
        )
        with_inputs = NodeFeatureMap(
            bank, edges, include_edges=True, include_input_edges=True,
            include_rbf=False, normalize=False,
        )
        self.assertEqual(
            with_inputs.node_feature_dim,
            base_map.node_feature_dim + len(bank.input_nodes) * 7,
        )
        X = np.asarray([[0.5], [1.0]])
        out = with_inputs.transform_batch(X)
        self.assertEqual(out.shape, (2, with_inputs.dim))
        self.assertTrue(np.any(out[:, base_map.dim:] != 0.0))

        config = SystemConfig(
            rounds=1, steps_per_round=2, max_episode_steps=2,
            horizon=1, seed=0,
        )
        system = build_search_system(
            lambda seed: PointMass(seed=seed), config,
            n_trees=2, max_depth=1, ensemble_rounds=1,
            feature_readout="node", node_include_edges=True,
            node_include_input_edges=True,
        )
        self.assertTrue(system.value.feature_provider.include_input_edges)

    def test_node_circuit_field_on_node_graph_keeps_obs_dim(self) -> None:
        from core.arch.edges import EdgeBank
        from core.arch.node_features import NodeFeatureMap

        bank = NodeBank(
            [
                Node(id=0, name="x0", kind="observed", start=0, stop=1, observed=True),
                Node(id=1, name="x1", kind="observed", start=1, stop=2, observed=True),
            ],
            circuit_field=True,
        )
        edges = EdgeBank()
        edges.observe(0, 1, kind="association")
        fmap = NodeFeatureMap(
            bank, edges, include_edges=False, include_circuit=True,
            include_rbf=False, normalize=False,
        )
        self.assertEqual(fmap.circuit_features, 4)
        self.assertEqual(fmap.node_feature_dim, 2 + 2 * 4)

        bank.reset_circuit()
        bank.step_circuit(np.asarray([1.0, 0.0]), edges)
        bank.step_circuit(np.asarray([2.0, 0.5]), edges)
        self.assertGreater(bank.circuit_field.v_diff[0], 0.0)
        self.assertGreater(bank.circuit_field.v_cap[1], 0.0)
        bank.adapt_circuit(np.asarray([1.0, 0.0]))
        self.assertLess(bank.circuit_field.R[0], 4.0)

        out = fmap.transform_batch(np.asarray([[3.0, 1.0], [0.0, 0.0]]))
        self.assertEqual(out.shape, (2, fmap.dim))

        config = SystemConfig(
            rounds=1, steps_per_round=4, max_episode_steps=4,
            horizon=1, seed=0,
        )
        system = build_search_system(
            lambda seed: PointMass(seed=seed), config,
            n_trees=2, max_depth=1, ensemble_rounds=1,
            feature_readout="node", node_include_edges=True,
            node_include_circuit=True,
        )
        self.assertEqual(system.world.state_dim, system.encoder.dim)
        self.assertTrue(system.value.feature_provider.include_circuit)
        system.collect_round(4)
        self.assertIsNotNone(system.node_bank.circuit_field)

    def test_node_circuit_gpu_parity_and_snapshot_replay(self) -> None:
        from core.arch.node_circuit import NodeCircuitField

        nodes = [
            Node(id=0, name="x0", kind="observed", start=0, stop=1, observed=True),
            Node(id=1, name="x1", kind="observed", start=1, stop=2, observed=True),
        ]
        cpu = NodeCircuitField(2, use_gpu=False)
        gpu = NodeCircuitField(2, use_gpu=True, gpu_min_batch=4)
        step_vec = np.asarray([0.5, -1.2])
        cpu.step(step_vec, nodes)
        cpu.step(np.asarray([1.0, 0.3]), nodes)
        gpu.step(step_vec, nodes)
        gpu.step(np.asarray([1.0, 0.3]), nodes)

        batch = np.asarray([[float(i) * 0.1, -float(i) * 0.05] for i in range(8)])
        out_cpu = cpu.eval_batch(batch, nodes)
        out_gpu = gpu.eval_batch(batch, nodes)
        np.testing.assert_allclose(out_gpu, out_cpu, atol=1e-5, rtol=1e-5)

        config = SystemConfig(
            rounds=1, steps_per_round=6, max_episode_steps=6,
            horizon=1, seed=0,
        )
        system = build_search_system(
            lambda seed: PointMass(seed=seed), config,
            n_trees=2, max_depth=1, ensemble_rounds=1,
            feature_readout="node", node_include_edges=True,
            node_include_circuit=True, node_circuit_gpu=True,
            node_select_features=True,
        )
        rows = system.collect_round(6)
        self.assertIn("next_circuit_values", rows[0].info)
        enc = system.encode_transitions(rows)
        self.assertIn("circuit", enc[0].state.info)
        self.assertIn("circuit", enc[0].next_state.info)

    def test_forest_and_world_gpu_parity_and_novelty_auto_scale(self) -> None:
        from core.arch.forest_field import LocalForestValue
        from core.arch.novelty import InputNovelty
        from core.arch.reference import RidgeWorldModel
        from core.arch.types import StateTransition

        rng = np.random.RandomState(0)
        rows = []
        for i in range(40):
            s = rng.randn(3)
            ns = 0.8 * s + 0.1 * rng.randn(3)
            rows.append(StateTransition(
                state=State(s), action=i % 2, next_state=State(ns),
                signal=Signal(dopamine=float(s[0]), pain=1.0 if s[1] > 1.0 else 0.0, done=False),
                episode=i // 10, step=i % 10,
            ))
        w_cpu = RidgeWorldModel(3, (0, 1), use_gpu=False)
        w_gpu = RidgeWorldModel(3, (0, 1), use_gpu=True, gpu_min_batch=4)
        w_cpu.fit(rows)
        w_gpu.fit(rows)
        probe = rng.randn(10, 3)
        acts = np.arange(10) % 2
        np.testing.assert_allclose(
            w_gpu.predict_batch(probe, acts),
            w_cpu.predict_batch(probe, acts),
            atol=1e-5, rtol=1e-5,
        )

        f_cpu = LocalForestValue(n_trees=8, max_depth=3, ensemble_rounds=1, drop_drift=False, use_boundary_rules=False, seed=0, use_gpu=False)
        f_gpu = LocalForestValue(n_trees=8, max_depth=3, ensemble_rounds=1, drop_drift=False, use_boundary_rules=False, seed=0, use_gpu=True, gpu_min_batch=4)
        f_cpu.fit(rows)
        f_gpu.fit(rows)
        p_cpu, v_cpu = f_cpu.predict_batch(probe)
        p_gpu, v_gpu = f_gpu.predict_batch(probe)
        np.testing.assert_allclose(p_gpu, p_cpu, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(v_gpu, v_cpu, atol=1e-5, rtol=1e-5)

        nov = InputNovelty(precision=1, auto_scale=True)
        for v in (-0.05, -0.02, 0.0, 0.02, 0.05):
            nov.observe(np.asarray([0.0, v]))
        self.assertGreater(len(nov.counts), 1)
        prev_count = nov._count
        with self.assertRaises(ValueError):
            nov.observe(np.asarray([0.0, float("nan")]))
        self.assertEqual(nov._count, prev_count)

        # Verify GPU cache pruning across snapshot evictions.
        rows2 = [
            StateTransition(
                state=r.state, action=r.action, next_state=r.next_state,
                signal=Signal(dopamine=r.signal.dopamine + 1.0, pain=1.0, done=True),
                episode=r.episode, step=r.step,
            )
            for r in rows
        ]
        f_cpu.fit(rows2)
        f_gpu.fit(rows2)
        p_cpu2, v_cpu2 = f_cpu.predict_batch(probe)
        p_gpu2, v_gpu2 = f_gpu.predict_batch(probe)
        np.testing.assert_allclose(p_gpu2, p_cpu2, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(v_gpu2, v_cpu2, atol=1e-5, rtol=1e-5)
        self.assertLessEqual(len(f_gpu._gpu_cache), 2)


if __name__ == "__main__":
    unittest.main()
