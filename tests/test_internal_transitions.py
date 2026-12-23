"""The host sees the last committed internal operation and learns from it once."""
import pickle
import unittest
from unittest.mock import patch

import numpy as np

from core.arch import EdgeBank, Node, NodeBank, Signal, State, SystemConfig
from core.arch.internal_ledger import InternalLedger
from core.arch.node_features import NodeFeatureMap
from core.arch.pointer_retention import pool_transitions
from probes.internal_state_transition_probe import build_host, trace_host, warm_source
from probes.pointer_retention_probe import controller, stream, _issue


class HostTransitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = warm_source()
        cls.saved = pickle.dumps(build_host(cls.source))

    def test_factual_actions_read_back_across_episodes_and_fit_only_once(self):
        system = pickle.loads(self.saved)
        model = system.internal_transitions
        self.assertIs(model.bank, system.node_bank)
        report = trace_host(system, 90)
        events = report["events"]
        self.assertEqual(report["summary"]["actions"], {"keep": 4, "swap": 2})
        self.assertEqual(report["summary"]["cross_episode_readbacks"], len(events))
        first, last = (r for r in events if r["action"] == "swap")
        self.assertEqual(first["prediction"], first["before"])
        self.assertGreater(first["corrected"], 0)
        matched = next(r for r in events if r["action"] == "keep" and r["before"] == last["before"])
        self.assertEqual(matched["proposal"], last["proposal"])
        self.assertLess(matched["prediction"]["new_present"], last["prediction"]["new_present"])
        self.assertEqual((matched["after"]["new_present"], last["after"]["new_present"]), (0, 1))
        self.assertEqual(last["next_action_inputs"]["internal.rule.prediction.new_present"],
                         last["prediction"]["new_present"])
        self.assertEqual(model.count, len(events))
        self.assertTrue(model.learner.edge_bank.edges)
        self.assertTrue(all(edge.action == model.actions.index("swap")
                            for edge in model.learner.edge_bank.edges.values()))

    def test_shadow_only_reports_skips_and_has_no_learning_trace(self):
        system = build_host(self.source, mode="shadow")
        report = trace_host(system, 90)
        self.assertEqual(report["summary"]["actions"], {"skip": 6})
        self.assertTrue(all(r["shadow"] and not r["corrected"] for r in report["events"]))
        self.assertEqual(system.internal_transitions.count, 0)
        self.assertFalse(system.internal_transitions.learner.edge_bank.edges)
        self.assertFalse(system.internal_transitions.learner.trace)

    def test_time_boundary_replay_evaluation_reset_and_checkpoint(self):
        system = pickle.loads(self.saved)
        rows = system.collect_round(6)
        event = rows[-1]
        self.assertTrue(event.signal.done)
        self.assertEqual(event.info["internal_decision"]["action"], "swap")
        key = system.node_bank.input_ids["internal.rule.executed.swap"]
        self.assertNotIn(key, event.info["input_values"])
        self.assertEqual(system.internal_transitions.count, 1)
        restored = pickle.loads(pickle.dumps(system))
        following = restored.collect_round(1)[0]
        self.assertEqual(following.info["input_values"][key], 1.)
        self.assertNotIn("internal_decision", following.info)
        model = system.internal_transitions
        saved = pickle.dumps((model.latest, model.learner.edge_bank, model.learner.trace))
        for _ in range(2):
            encoded = system.fit(rows)
            self.assertNotIn(key, encoded[-1].state.node_values)
            self.assertEqual(encoded[-1].next_state.node_values[key], 1.)
        system.evaluate(worlds=2)
        self.assertEqual(saved, pickle.dumps((model.latest, model.learner.edge_bank, model.learner.trace)))
        self.assertEqual(model.count, 1)
        system.reset_run_state()
        self.assertEqual(model.count, 0)
        self.assertFalse(model.latest)
        self.assertFalse(model.learner.edge_bank.edges)

    def test_defer_review_and_failed_settlement(self):
        # A learned decision to wait and then swap on the next observation.
        m = controller("parity", "live", source=self.source, defer=True)
        bank = NodeBank([Node(0, "external", "observed", 0, 1, True)])
        model = pool_transitions(bank, SystemConfig())
        state = bank.annotate(State([2.]))
        events = []
        for i, (rows, ctx, actual) in enumerate(stream("parity", 2001), 1):
            _issue(m, rows, ctx, learn=True)
            if i == 5:
                failed = model.frame(state)
                with patch.object(InternalLedger, "append", side_effect=RuntimeError("stop")):
                    with self.assertRaisesRegex(RuntimeError, "stop"):
                        m.rules.settle(ctx, actual, internal_frame=failed)
                self.assertEqual(failed.record["action"], "defer")
                self.assertFalse(model.latest)
                self.assertFalse(model.learner.trace)
                self.assertFalse(model.learner.edge_bank.edges)
            frame = model.frame(state)
            m.rules.settle(ctx, actual, internal_frame=frame)
            event = model.advance(frame)
            if event:
                events.append(event)
            state = model.annotate(bank.annotate(State([2.])))
            if i == 6:
                break
        self.assertEqual([e["action"] for e in events], ["defer", "swap"])
        self.assertEqual([(e["before"]["pending"], e["after"]["pending"])
                          for e in events], [(0, 1), (1, 0)])
        self.assertEqual(bank.input_values(state)["internal.rule.review"], 1.)
        self.assertEqual(bank.input_values(state)["internal.rule.context.probe.old_read"], 1.)
        self.assertEqual(model.count, 2)
        with self.assertRaisesRegex(ValueError, "already committed"):
            model.advance(frame)
        self.assertEqual(model.count, 2)

    def test_host_inputs_do_not_expand_environment_model_or_form_physical_edges(self):
        bank = NodeBank([Node(0, "x", "observed", 0, 1, True)])
        edges = EdgeBank()
        features = NodeFeatureMap(bank, edges, include_input_edges=True, include_rbf=False)
        before = bank.annotate(State([1.]))
        width = features.dim
        pool_transitions(bank, SystemConfig())
        key = bank.input_ids["internal.rule.executed.swap"]
        self.assertEqual(features.dim, width)
        after = bank.annotate_inputs(before, {key: 1.})
        np.testing.assert_array_equal(features.transform(before), features.transform(after))
        edges.observe_state_transition(bank, before, after, 1, Signal())
        self.assertFalse(edges.edges)
        host = pickle.loads(self.saved)
        monitor = host.planner.search_monitor.layout
        for name, ident in host.node_bank.input_ids.items():
            self.assertEqual(monitor.input_ids[name], ident)
        self.assertEqual(len(set(monitor.input_ids.values())), len(monitor.input_ids))
