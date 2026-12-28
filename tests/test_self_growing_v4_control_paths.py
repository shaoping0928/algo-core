"""Small causal checks for the trajectory, imagination and validation interfaces."""
from itertools import permutations
import math
from statistics import mean
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import connect_world
from core.arch.types import Signal
from core.legacy.env.mountaincar_env import DelayedMountainCar
from core.self_growing.operators import ExprNode
from core.self_growing.program import RuleProgram
from core.self_growing.v4 import GraphNode, LearningCore, UnifiedControlAgent, UnifiedControlConfig
from core.self_growing.v4.agent import _RolloutState
from core.self_growing.v4.edits import _build_wire_prev_program
from core.self_growing.v4.memory import WritePolicy
from probes.self_growing import v4_real_tasks_validation as validation


def _controller(**kwargs):
    return UnifiedControlAgent(1, (0, 1), config=UnifiedControlConfig(**kwargs))


def _rule(ctrl, port, expr, *, status="consolidated", stateful=False):
    ag = ctrl.agent
    if stateful:
        prog, deps, _ = _build_wire_prev_program("add_accum", expr, 0.0)
    else:
        prog, deps = RuleProgram.compile(expr), expr.referenced_vars()
    node = GraphNode(
        node_id=ag.graph.allocate_node_id(), target_port=port, program=prog, image=prog.tape,
        deps=deps, edit_kind="wire_prev" if stateful else "compose",
        origin_ref=ag.kernel.charge_cost(0, phase="edit", kind="test", target=port),
        canonical_key=expr.format(), expr_tree=expr, status=status, stateful=stateful,
    )
    assert ag.graph.register_node(node)
    return node


def _case(ctrl, port, key, value):
    ag = ctrl.agent
    bank = ag.graph.memory
    pid = bank.allocate_policy_id()
    pol = WritePolicy(
        pid, port, ("s0",), np.ones(1), "actual", "always_novel", 0.0, 0.01,
        ag.kernel.charge_cost(0, phase="edit", kind="test", target=port),
        pid, status="consolidated",
    )
    bank.policies[pid] = pol
    bank.maybe_write(pol, {"s0": key}, actual_y=value, base_pred=0.0, step=0)
    return pol


class _TwoSteps:
    def __init__(self, terminal=True):
        self.terminal = terminal

    def reset(self):
        self.t = 0
        return [0.0]

    def step(self, action):
        self.t += 1
        return [self.t], Signal(dopamine=float(self.t == 2)), self.terminal and self.t == 2


class TestControlPaths(unittest.TestCase):
    def test_restricted_key_cannot_reenter_via_memory_rollout_or_reflex(self):
        ctrl = _controller()
        ag = ctrl.agent
        pol = _case(ctrl, "dx0", 0., .3)
        alias = _rule(ctrl, "a_reflex", ExprNode("var", "s0"))
        ag.editor.forbidden_inputs_by_port.update(dx0=("s0",), a_reflex=("s0",))
        self.assertIsNone(ag.preview([0., 0.]).chosen_memory_hits["dx0"])
        chain, _, chosen = ctrl._select_rollout_nodes()
        state, _ = ctrl._step_dynamics_batch(np.zeros((1, 1)), None, np.zeros(1), chain, chosen)
        self.assertEqual(state[0, 0], 0.)
        self.assertIsNone(ctrl._eval_system1_reflex(np.zeros(1), ())[0])
        ag.settle(ag.predict([0., 0.]), {"dx0": .3}, allow_edits=False)
        self.assertEqual(pol.live_hits, 0)
        self.assertEqual(pol.status, "dormant")
        alias.status = "dormant"
        ag.graph.invalidate_topo()
        self.assertIsNone(ctrl._wake_best_dormant("a_reflex"))

    def test_missing_transition_is_unknown_not_an_input_prohibition(self):
        ctrl = UnifiedControlAgent(3, (0, 1), config=UnifiedControlConfig(horizon=2))
        ed = ctrl.agent.editor
        ed.gate_only_inputs_by_port["pain"] = ("s1",)
        ed.inferred_gate_only["pain"] = ("s0",)
        _rule(ctrl, "dx1", ExprNode("var", "a"))
        _rule(ctrl, "dx2", ExprNode("const", 0.1))
        for i in range(10):
            ctrl.agent.graph.record_history(i, {"s0": i, "s1": .1, "s2": .3, "a": 0.},
                                            {"dx1": 0., "dx2": .1}, {})
        ctrl._update_controllable_inputs()
        np.testing.assert_array_equal(ctrl._ctrl_mask, [0., 1., 0.])
        self.assertEqual(ed.gate_only_inputs("pain"), ("s1", "s2"))
        self.assertEqual(ed.gate_only_inputs("value"), ("s2",))

    def test_terminal_on_cap_is_not_bootstrapped_and_frames_keep_their_origin(self):
        for cap in (2, 3):
            ctrl = _controller(horizon=1, cold_start_steps=0, explore_eps=0, risk_discount=0.6)
            ctrl._learn_reward = True
            _rule(ctrl, "value", ExprNode("const", 4.0))
            ctrl.run_episode(_TwoSteps(), max_steps=cap)
            history = ctrl.agent.graph.history
            frames = [f for f in history if f.event_kind == "frame"]
            arrivals = [f for f in history if f.event_kind == "arrival"]
            self.assertEqual([f.origin_step for f in arrivals], [f.step for f in frames])
            self.assertEqual([f.targets["value"] for f in arrivals], [1.0, 0.0])
            self.assertEqual([f.signals["action"] for f in arrivals], [f.node_values["a"] for f in frames])
            self.assertIn("gap", frames[0].signals)
            self.assertEqual(ctrl.last_episode_trace[1]["leaf_error"], -4.0)

    def test_actual_truncation_only_bootstraps_preceding_states(self):
        ctrl = _controller(risk_discount=0.6)
        ctrl._learn_reward = True
        _rule(ctrl, "value", ExprNode("const", 4.0))
        ctrl.run_episode(_TwoSteps(terminal=False), max_steps=2)
        values = [f.targets["value"] for f in ctrl.agent.graph.history if "value" in f.targets]
        np.testing.assert_allclose(values, [1.0 + 0.6 * 4.0])

    def test_discounted_leaf_competes_with_immediate_reward(self):
        ctrl = _controller(horizon=1, risk_discount=0.5)
        ctrl._learn_reward = True
        ctrl._reward_scale = 2.0
        ctrl._ctrl_mask[:] = 0.0
        _rule(ctrl, "dx0", ExprNode("var", "a"))
        _rule(ctrl, "dopamine", ExprNode("call", "sub", (ExprNode("const", 1.0), ExprNode("var", "a"))))
        leaf = _rule(ctrl, "value", ExprNode("var", "s0"), status="provisional")
        self.assertEqual(ctrl._plan_system2_rollout(np.zeros(1), ())[0], 0)
        self.assertNotIn(leaf.node_id, ctrl.last_plan.used)
        leaf.status = "consolidated"
        ctrl._plan_system2_rollout(np.zeros(1), ())
        self.assertAlmostEqual(ctrl.last_plan.gap, 0.5)
        self.assertIn(leaf.node_id, ctrl.last_plan.used)
        mem = _case(ctrl, "value", 1.0, 3.0)
        self.assertEqual(ctrl._plan_system2_rollout(np.zeros(1), ())[0], 1)
        self.assertIn(mem.policy_id, ctrl.last_plan.used)
        self.assertAlmostEqual(ctrl.last_plan.gap, 0.5)

    def test_memory_prediction_participates_in_simulated_dynamics(self):
        ctrl = _controller()
        pol = _case(ctrl, "dx0", 0.0, 0.3)
        pred = ctrl.agent.preview([0.0, 0.0]).formal_preds["dx0"]
        chain, _, chosen = ctrl._select_rollout_nodes()
        state, _ = ctrl._step_dynamics_batch(np.array([[0.0], [1.0]]), None, np.zeros(2), chain, chosen)
        np.testing.assert_allclose(state[:, 0], [pred, 1.0])
        self.assertEqual(pred, 0.3)
        self.assertEqual(pol.live_hits, 0)

    def test_fault_is_local_and_stateful_forks_do_not_mutate_live_registers(self):
        ctrl = _controller()
        _rule(ctrl, "dx0", ExprNode("call", "div", (ExprNode("const", 1.0), ExprNode("var", "a"))))
        chain, _, chosen = ctrl._select_rollout_nodes()
        state, _ = ctrl._step_dynamics_batch(np.zeros((2, 1)), None, np.array([0.0, 1.0]), chain, chosen)
        np.testing.assert_allclose(state[:, 0], [0.0, 1.0])
        ctrl = _controller()
        nd = _rule(ctrl, "dx0", ExprNode("var", "a"), stateful=True)
        image = nd.image
        chain, _, chosen = ctrl._select_rollout_nodes()
        forks = _RolloutState()
        state, _ = ctrl._step_dynamics_batch(
            np.zeros((2, 1)), None, np.array([1.0, 0.0]), chain, chosen, branch=forks,
        )
        state, _ = ctrl._step_dynamics_batch(state, None, np.zeros(2), chain, chosen, branch=forks)
        np.testing.assert_allclose(state[:, 0], [2.0, 0.0])
        self.assertIs(nd.image, image)
        self.assertEqual(len(ctrl.agent.graph.history), 0)

    def test_delayed_promotions_wait_for_actual_use(self):
        ctrl = _controller(enable_self_meta=True)
        ctrl._learn_reward = True
        node = _rule(ctrl, "value", ExprNode("var", "s0"), status="shadow")
        vals = np.array([-1.0, 1.0] * 6 + [0.0])
        rewards = np.r_[0.0, vals[:-1] - ctrl.config.risk_discount * vals[1:]]
        ctrl._finish_episode([np.asarray([x]) for x in vals], [0.0] * len(vals),
                             ep_dopamines=list(rewards), terminated=True)
        self.assertIn(node.node_id, {item["nid"] for item in ctrl._watched_promotions})
        ctrl._on_episode_end_ratchet(20, 20, 0, 10, used=set())
        self.assertEqual(ctrl._watched_promotions[0]["eps_checked"], 0)
        node.status = "consolidated"
        ctrl._on_episode_end_ratchet(20, 20, 0, 11, used={node.node_id})
        self.assertEqual(ctrl._watched_promotions[0]["eps_checked"], 1)
        self.assertEqual(ctrl._watched_promotions[0]["pre_util"], 0.5)

    def test_public_queue_and_exception_recovery(self):
        ctrl = UnifiedControlAgent(3, (0, 1, 2), config=UnifiedControlConfig(lag=1))
        env = connect_world(DelayedMountainCar(seed=5000, lag=1, cap=2))
        ctrl.run_episode(env, max_steps=1)
        self.assertEqual(ctrl.agent.graph.history[0].node_values["pa0"], 1.0)
        n = len(ctrl.agent.graph.history)
        with patch.object(env, "step", side_effect=RuntimeError("interrupted")):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                ctrl.run_episode(env, max_steps=1, train=False)
        ctrl.agent.kernel.ensure_ready()
        ctrl.run_episode(env, max_steps=1, train=False)
        self.assertEqual(len(ctrl.agent.graph.history), n)


class TestValidationProtocol(unittest.TestCase):
    def test_equal_scores_use_the_exact_tie_expectation(self):
        row = [(1.0, 1), (1.0, 0), (1.0, 1), (1.0, 0)]
        expected = list(permutations([1, 0, 1, 0]))
        metrics = validation._eval_ranking_metrics([row])
        self.assertEqual(metrics, validation._eval_ranking_metrics([row[::-1]]))
        self.assertEqual(metrics["hit_1"], 0.5)
        self.assertEqual(metrics["recall_1"], 0.25)
        self.assertEqual(metrics["constant_query_frac"], 1.0)
        self.assertEqual(metrics["mrr_10"], round(mean(1 / (x.index(1) + 1) for x in expected), 4))
        ideal = 1.0 + 1.0 / math.log2(3)
        self.assertEqual(metrics["ndcg_5"], round(0.5 * sum(1 / math.log2(r+2) for r in range(4)) / ideal, 4))

    def test_spawn_uses_the_supplied_base_core(self):
        core = LearningCore(tasks_trained=37)
        payload = validation._core_snapshot(core)
        core.tasks_trained = 40
        with patch.object(validation, "UnifiedControlAgent", side_effect=RuntimeError("captured")) as ctor:
            for worker in (validation._r4a_worker, validation._r4b_worker):
                with self.assertRaisesRegex(RuntimeError, "captured"):
                    worker(("base_core", 1, payload))
                self.assertEqual(ctor.call_args.kwargs["learning_core"].tasks_trained, 37)
