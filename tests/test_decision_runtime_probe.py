"""Paired controls for the general runtime on two distinct provider sets."""
import json
import pickle
import unittest
from unittest.mock import patch

from core.arch.demand_prediction import DemandPredictor
from probes import decision_runtime_probe as probe
from probes import self_monitor_motion


class DecisionRuntimeProbeTests(unittest.TestCase):
    def test_original_motion_baseline_and_prices_are_preserved(self):
        ops = probe._operations("motion")
        model = DemandPredictor((probe.QUERY,))
        for state, _, _ in probe._requests("motion", 43, 64, False):
            initial, obs = state.values["output"], state.artifacts["obs"]
            for old, new in (("initial", "initial"), ("always_review", "full"),
                             ("ambiguity", "fixed")):
                previous, calls, _ = self_monitor_motion._forecast(
                    old, obs, initial, model, None, False)
                output, path = probe._baseline(new, "motion", None, ops, state)
                self.assertEqual(previous, output)
                units = sum(probe.WORK["motion"][op] for op in path)
                self.assertAlmostEqual(probe.PRICE * units,
                                       .05 * calls["checks"] + .20 * calls["reviews"])

    def test_disjoint_addresses_and_only_refresh_reads_live_store(self):
        ops = probe._operations("cache")
        train, test = [list(probe._requests("cache", 101, 64, learn)) for learn in (True, False)]
        self.assertTrue({s.artifacts["key"] for s, _, _ in train}.isdisjoint(
            s.artifacts["key"] for s, _, _ in test))
        self.assertCountEqual([s.artifacts["header"] for s, _, _ in test],
                              [other for _, other, _ in test])
        for state, other, _ in test:
            live = state.artifacts
            self.assertIsNot(live["header"], other)
            calls = []

            def read(key, version):
                calls.append((key, version))
                return live["read"](key, version)

            state = state.with_artifacts({"read": read, "header": other})
            for check in probe.CHECKS:
                state = ops[check].apply(state).state
            self.assertEqual(calls, [])
            value = ops["refresh"].apply(state).state.values["output"]
            self.assertEqual(calls, [(live["key"], live["head"])])
            self.assertEqual(value, live["read"](live["key"], live["head"]))

    def test_frozen_trials_release_truth_after_predictions_and_keep_policy_frozen(self):
        ops = probe._operations("motion")
        models = probe._learners("motion", 31, ops)
        probe._block("motion", 31, 24, models, ops, True)
        before = pickle.dumps(models)
        events = []
        issue, truth = probe._issue, probe._motion_truth

        def forecast(*args):
            events.append("issue")
            return issue(*args)

        def reveal(*args):
            events.append("truth")
            return truth(*args)

        with patch.object(probe, "_issue", forecast), patch.object(probe, "_motion_truth", reveal):
            report = probe._block("motion", 31, 12, models, ops, False)
        self.assertEqual(events, ["issue", "issue", "issue", "truth"] * 12)
        self.assertEqual(pickle.dumps(models), before)
        self.assertEqual(report, probe._block("motion", 31, 12, models, ops, False))

    def test_same_policy_entry_learns_to_branch_on_obtained_readings(self):
        for case, work in probe.WORK.items():
            with self.subTest(case=case):
                report = probe.run(case, 101, train=512, test=64)
                json.dumps(report, allow_nan=False)
                for split in ("online", "frozen"):
                    for arm, scores in report[split]["scores"].items():
                        self.assertEqual(sum(scores["paths"].values()), scores["samples"])
                        steps = units = 0
                        for route, count in scores["paths"].items():
                            actions = route.split(" > ")
                            self.assertEqual(actions[-1], "stop")
                            if arm == "no_checks":
                                self.assertTrue(set(actions).isdisjoint(probe.CHECKS))
                            spent = sum(work[name] for name in actions[:-1])
                            self.assertLessEqual(spent, probe.BUDGET)
                            units += count * spent
                            steps += count * len(actions)
                        self.assertEqual(units, scores["units"])
                        self.assertAlmostEqual(scores["net"], scores["accuracy"]
                                               - probe.PRICE * units / scores["samples"])
                        learn = split == "online" and arm in ("learned", "no_checks")
                        self.assertEqual(scores["updates"], steps if learn else 0)
                scores = report["frozen"]["scores"]
                examples = report["frozen"]["examples"].values()
                self.assertGreater(len({len(e["steps"]) for e in examples}), 1)
                for e in examples:
                    self.assertFalse(e["steps"][0]["before"])
                    self.assertEqual(e["steps"][0]["output_before"], e["initial"])
                    self.assertEqual(e["steps"][-1]["output_before"], e["output"])
                self.assertGreater(scores["learned"]["net"], scores["shifted"]["net"])
                self.assertLess(scores["learned"]["units"], scores["full"]["units"])
