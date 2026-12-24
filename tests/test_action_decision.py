"""External decisions learn from the committed action and its real signal."""
import unittest
from unittest.mock import patch

from core.arch import SearchMonitorConfig, Signal, StageRecallConfig, SystemConfig, build_search_system
from core.arch.adaptive_runtime import AdaptiveRuntime
from core.arch.decision_runtime import DecisionRuntime
from core.arch.event_rules import _Test
from core.arch.transition_kernel import (
    FunctionTransition, TransitionResult, TransitionSpec, TransitionState,
)
from tests.test_arch_action_contrast import make_bridge
from tests.test_arch_event_control_stage2 import (
    _install_verified_pain_rule, _make_system as inquiry_system,
)
from tests.test_search_monitor_integration import ActionWorld, BrokenWorld, make_system
from tests.test_stage_recall import Stream


class AlternatingWorld(ActionWorld):
    """The preferred action changes with the observed state."""

    def step(self, action):
        correct = action == self.step_count % 2
        obs, _, done = super().step(action)
        return obs, Signal(dopamine=float(correct), pain=float(not correct)), done


class CueWorld(AlternatingWorld):
    """Use two recurring states so a single observed cue suffices."""

    def step(self, action):
        obs, signal, done = super().step(action)
        return obs % 2, signal, done


def make_runtime(*, snapshots=None, invalid=None, output="output", feedback=False, exploration=0.):
    def switch(state):
        if snapshots is not None:
            snapshots.append(state)
        # No task labels or rule about when to switch are supplied.
        choice = 1 - state.values["initial"] if invalid is None else invalid
        values = {output: choice}
        return TransitionResult(True, state.with_values(values), outputs=values)

    spec = TransitionSpec("switch", inputs=("initial",), outputs=(output,))
    return DecisionRuntime(("x0", "initial"), [FunctionTransition(spec, switch)],
                           output=output, budget=1, cost=.05, exploration=exploration, seed=0,
                           feedback=feedback)


class ActionDecisionTests(unittest.TestCase):
    def test_learns_when_to_switch_from_real_signals_and_freezes_for_evaluation(self):
        system = build_search_system(
            AlternatingWorld, SystemConfig(seed=38, max_episode_steps=4, horizon=2),
            node_circuit_gpu=False, n_trees=3, ensemble_rounds=1, beam_width=3)
        self.assertIsNone(system.experience_tree)
        before = system.evaluate(2, details=True)
        self.assertNotIn("action_decision", before)
        self.assertEqual(before["mean_net_return"], 0.)
        snapshots = []
        runtime = make_runtime(snapshots=snapshots, output="pick", feedback=True)
        system.enable_action_decisions(runtime)
        with patch.object(runtime, "settle", wraps=runtime.settle) as feedback:
            self.assertEqual(system.evaluate(2)["mean_net_return"], 0.)
            rows = system.collect_round(64)
            issued = iter(snapshots)
            for i, row in enumerate(rows):
                summary = row.info["action_decision"]
                self.assertEqual(row.action, summary["action"])
                self.assertEqual(summary["changed"], row.action != summary["initial"])
                utility = row.signal.dopamine - row.signal.pain
                self.assertEqual(summary["utility"], utility)
                self.assertEqual(feedback.call_args_list[i].args[1], utility)
                if summary["changed"]:
                    self.assertEqual(summary["operations"], ("switch", "stop"))
                    snapshot = next(issued)
                    self.assertEqual(snapshot.values["x0"], row.obs[0])
                    self.assertEqual(snapshot.values["pick"], summary["initial"])
                    self.assertEqual(snapshot.artifacts["actions"], system.action_space)
                    pain = rows[i - 1].signal.pain if row.step else 0.
                    self.assertEqual(snapshot.values["input.pain"], pain)
                    last = snapshot.artifacts.get("runtime.feedback")
                    if i:
                        previous = rows[i - 1]
                        self.assertEqual(last.output, previous.action)
                        self.assertEqual(last.observation, dict(
                            next_obs=tuple(previous.next_obs), dopamine=previous.signal.dopamine,
                            pain=previous.signal.pain, done=previous.signal.done))
                    else:
                        self.assertIsNone(last)
                else:
                    self.assertEqual(summary["operations"], ("stop",))
            self.assertIsNone(next(issued, None))
            snapshots.clear()
            result = system.evaluate(2, details=True)
            self.assertEqual(result["world_net_returns"], [4., 4.])
            diagnostic = result["action_decision"]
            self.assertEqual(diagnostic["decisions"], 8)
            self.assertEqual(diagnostic["changed"], 4)
            self.assertEqual(diagnostic["operations"], {"switch": 4, "stop": 8})
            self.assertAlmostEqual(diagnostic["cost"], .2)
            self.assertEqual(system.evaluate(2)["mean_net_return"], 4.)
            # Every frozen call sees the same final training outcome.
            self.assertEqual(len(snapshots), 8)
            for state in snapshots:
                last = state.artifacts["runtime.feedback"]
                self.assertEqual(last.output, rows[-1].action)
                self.assertEqual(last.observation["next_obs"], tuple(rows[-1].next_obs))
                self.assertTrue(last.observation["done"])
            self.assertEqual(feedback.call_count, 64)
            self.assertIsNone(runtime.pending)
            system.fit(rows)
            self.assertEqual(feedback.call_count, 64)
            system.enable_action_decisions(None)
            self.assertNotIn("action_decision", system.evaluate(2, details=True))

    def test_executed_action_owns_forecasts_and_provenance(self):
        system = make_system(SearchMonitorConfig(control=True))
        system.fit(system.collect_round(64))
        tree = system.experience_tree
        log = tree.enable_provenance("action")
        system.enable_action_decisions(make_runtime())
        rows = system.collect_round(16)
        self.assertEqual({row.info["action_decision"]["changed"] for row in rows}, {False, True})
        for row in rows:
            info = row.info
            decision = info["action_decision"]
            feedback = info["search_feedback"]
            self.assertEqual(feedback["action"], row.action)
            self.assertEqual(feedback["planned"], not decision["changed"])
            if decision["changed"]:
                self.assertFalse(feedback["controlled"])
            fact = info["fact_ref"]
            self.assertEqual(tree.frames[fact.index].action, row.action)
            action = log.get(fact.op("action", 0))
            self.assertEqual(action.target, row.action)
            stop = fact.op("runtime", len(decision["operations"]) - 1)
            self.assertIn(stop, action.parents)
            self.assertEqual(log.get(stop).kind, "stop")

    def test_revised_action_does_not_credit_matching_alternative_stage_plan(self):
        config = SystemConfig(max_episode_steps=3, horizon=1, stage_search=True,
                              epsilon=0., monitor_operations=True)
        system = build_search_system(Stream, config, stage_recall=StageRecallConfig(),
                                     node_circuit_gpu=False, n_trees=3, ensemble_rounds=1)
        system.fit(system.collect_round(24))
        # Expose the same stage demand as the real stage recall integration test.
        system.world.weights.fill(0.)
        target = make_bridge().demand
        system.stage_bridge.plan_stage = lambda source: target
        log = system.experience_tree.enable_provenance("stage")
        system.collect_round(24)
        before = system.operation_monitor.report()["stage_recall"]["count"]
        system.enable_action_decisions(make_runtime(exploration=1.))
        counts = {False: 0, True: 0}
        for row in system.collect_round(36):
            if not row.info.get("stage_recall", {}).get(row.action):
                continue
            changed = row.info["action_decision"]["changed"]
            counts[changed] += 1
            fact = row.info["fact_ref"]
            plan, = (r for r in log.events(fact.index)
                     if r.ref.lane == "stage.plan" and r.target == row.action)
            self.assertEqual(plan.status, "alternative" if changed else "selected")
            self.assertEqual(plan.ref in log.get(fact.op("action", 0)).parents, not changed)
            self.assertEqual(row.info["stage_recall_audit"]["applied"], not changed)
        self.assertTrue(all(counts.values()))
        self.assertEqual(system.operation_monitor.report()["stage_recall"]["count"],
                         before + counts[False])

    def test_failed_or_uncommitted_steps_cancel_without_feedback(self):
        system = make_system(None)
        tree = system.experience_tree
        log = tree.enable_provenance("cancel")
        runtime = make_runtime()
        system.enable_action_decisions(runtime)
        with patch.object(runtime, "settle", wraps=runtime.settle) as feedback:
            system.env_factory = BrokenWorld
            with self.assertRaisesRegex(RuntimeError, "action failed"):
                system.collect_round(1)
            self.assertIsNone(runtime.pending)
            system.env_factory = ActionWorld
            with patch.object(tree, "append", return_value=False):
                row, = system.collect_round(1)
            self.assertIsNone(runtime.pending)
            self.assertNotIn("action_decision", row.info)
            self.assertEqual(log.events(0), ())
            feedback.assert_not_called()
            system.collect_round(1)
            self.assertEqual(feedback.call_count, 1)

    def test_invalid_outputs_cannot_reach_environment_or_overwrite_inputs(self):
        system = make_system(None)
        with self.assertRaisesRegex(ValueError, "host inputs"):
            system.enable_action_decisions(make_runtime(output="x0"))
        for bad in (2, .5, True):
            runtime = make_runtime(invalid=bad)
            system.enable_action_decisions(runtime)
            with self.assertRaisesRegex(ValueError, "legal action"):
                system.collect_round(16)
            self.assertIsNone(runtime.pending)

    def test_pending_decision_stays_with_its_owner(self):
        system = make_system(None)
        runtime = make_runtime()
        state = TransitionState(dict(x0=0, initial=0, output=0))
        run = runtime.issue(state)
        with self.assertRaises(RuntimeError):
            system.enable_action_decisions(runtime)
        self.assertIs(runtime.pending, run)
        runtime.cancel(run)
        system.enable_action_decisions(runtime)
        run = runtime.issue(state)
        with self.assertRaises(RuntimeError):
            system.enable_action_decisions(None)
        with self.assertRaises(RuntimeError):
            system.collect_round(1)
        self.assertIs(runtime.pending, run)
        runtime.cancel(run)
        system.enable_action_decisions(None)

    def test_active_inquiry_has_priority_and_control_reviews_remain_isolated(self):
        for runtime in (make_runtime(), AdaptiveRuntime()):
            system = inquiry_system(active_inquiry_explore=True)
            _install_verified_pain_rule(system)
            system.transition_shadow.scenes.anchor = _Test(0, .5, True)
            system.enable_action_decisions(runtime)
            with (patch.object(runtime, "issue", side_effect=AssertionError("unexpected decision")),
                  patch.object(system.transition_shadow, "suggest_inquiry_action", return_value=1)):
                rows = system.collect_round(4)
                self.assertTrue(all(r.action == 1 and "action_decision" not in r.info for r in rows))
                if getattr(runtime, "autonomous", False):
                    self.assertTrue(all(r.info["action_decision_skip"] == "active_inquiry" for r in rows))
                system._evaluate(1, 6100, False, review=True, event_review=True)


class AdaptiveActionDecisionTests(unittest.TestCase):
    def make_system(self):
        config = SystemConfig(seed=38, epsilon=0., max_episode_steps=4, horizon=2,
                              experience_tree=True, provenance="adaptive")
        system = build_search_system(CueWorld, config, node_circuit_gpu=False,
                                     n_trees=3, ensemble_rounds=1, beam_width=3)
        # Keep the original policy stable and deterministic. Only the runtime
        # learns from the resulting 4-step episodes in this experiment.
        system.behavior.mark_fitted()
        system.enable_action_decisions(AdaptiveRuntime())
        return system

    def test_requested_planning_and_direct_output_match_real_invocations(self):
        system = self.make_system()
        runtime = system.action_decisions
        log = system.experience_tree.provenance
        with (patch.object(system.behavior, "act", wraps=system.behavior.act) as behavior,
              patch.object(system.policy, "act", wraps=system.policy.act) as policy,
              patch.object(system.planner, "plan", wraps=system.planner.plan) as plan):
            with patch.object(runtime, "issue", wraps=runtime.issue) as issued:
                cold = system.evaluate(1, details=True)
                for call in issued.call_args_list:
                    snapshot, = call.args
                    self.assertNotIn("initial", snapshot.values)
                    self.assertNotIn(runtime.output, snapshot.values)
                    self.assertEqual(snapshot.artifacts["actions"], (0, 1))
            self.assertEqual(cold["action_decision"]["plan_calls"], 4)
            self.assertEqual((behavior.call_count, policy.call_count, plan.call_count), (0, 4, 4))
            self.assertEqual(cold["mean_net_return"], 0.)
            self.assertIsNone(runtime.pending)
            self.assertEqual(log.events(0), ())
            policy.reset_mock()
            plan.reset_mock()
            observed = []
            observe = system.encoder.observe

            def record(row):
                observed.append(system.policy.last_plan is not None)
                observe(row)

            with patch.object(system.encoder, "observe", record):
                rows = system.collect_round(256)
            requested = 0
            direct_seen = planned_after_direct = False
            for row, has_plan in zip(rows, observed, strict=True):
                summary = row.info["action_decision"]
                called = summary["plan_called"]
                requested += called
                planned_after_direct |= direct_seen and called
                direct_seen |= not called
                self.assertEqual(has_plan, called and not summary["changed"])
                self.assertEqual(summary["operations"].count("plan"), int(called))
                self.assertEqual(summary["initial"], 0 if called else None)
                self.assertEqual(summary["changed"], called and row.action != 0)
                fact = row.info["fact_ref"]
                action = log.get(fact.op("action", 0))
                self.assertEqual(action.target, row.action)
                self.assertIn(fact.op("runtime", len(summary["operations"]) - 1), action.parents)
            self.assertTrue(planned_after_direct)
            self.assertEqual((behavior.call_count, policy.call_count, plan.call_count), (requested,) * 3)
            policy.reset_mock()
            plan.reset_mock()
            previous = log.dump()
            with patch.object(runtime, "settle", side_effect=AssertionError("frozen feedback")):
                result = system.evaluate(2, details=True)
            stats = result["action_decision"]
            self.assertEqual(stats["decisions"], 8)
            self.assertEqual(stats["plan_calls"], policy.call_count)
            self.assertEqual(stats["plan_calls"], stats["operations"].get("plan", 0))
            self.assertEqual(stats["direct"], 8 - policy.call_count)
            self.assertEqual(plan.call_count, policy.call_count)
            self.assertGreater(stats["direct"], 0)
            if not policy.call_count:
                self.assertIsNone(system.policy.last_plan)
            self.assertEqual(behavior.call_count, requested)
            self.assertEqual(log.dump(), previous)
            self.assertIsNone(runtime.pending)

    def test_failed_step_cancels_autonomous_trajectory(self):
        system = self.make_system()
        runtime = system.action_decisions
        system.env_factory = BrokenWorld
        with self.assertRaisesRegex(RuntimeError, "action failed"):
            system.collect_round(1)
        self.assertIsNone(runtime.pending)
        self.assertEqual(system.experience_tree.provenance.events(0), ())
        system.env_factory = CueWorld
        system.collect_round(1)
        self.assertIsNone(runtime.pending)
