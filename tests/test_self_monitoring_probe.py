"""Check paired environments, causal controls and scoring."""
import json
import pickle
from random import Random
import unittest

from probes import self_monitoring_probe as probe
from probes import self_monitor_motion


class MonitoringProbeTests(unittest.TestCase):
    def test_shuffled_headers_preserve_marginals_without_preserving_the_match(self):
        mapping = probe._mapping(14, 0)
        rows, shifted, source = probe._batch(mapping, "backup", 0, Random(4), 128)
        self.assertEqual(source, 1)
        self.assertCountEqual(rows, shifted)
        self.assertTrue(all(a is not b for a, b in zip(rows, shifted)))
        self.assertTrue(all(r.mirrors[source] == r.cached for r in rows))
        self.assertTrue(any((r.head != r.cached) != (s.head != s.mirrors[source])
                            for r, s in zip(rows, shifted)))
        self.assertTrue(set(mapping).isdisjoint(probe._mapping(15, 10000)))

    def test_shift_in_history_keeps_marginals_and_does_not_touch_live_data(self):
        models = probe._models(4)
        pairs = [(0, False), (1, True), (0, False), (1, True)]
        full, control = models["history"], models["shift_pairs"]
        for m in (full, control):
            m.history[0].extend(pairs)
        self.assertEqual(full._summary()[0][1], 1)
        self.assertEqual(control._summary()[0][1], -1)
        self.assertEqual(control.history, full.history)
        for m in (full, control):
            r = m.issue(0, (lambda: 1, lambda: 0), lambda: 3, learn=True)
            self.assertEqual(list(m.history[0]), pairs)
            m.cancel(r)

    def test_costs_and_replay_use_only_actual_work(self):
        flow = probe.run(7, cycles=1, train=24, test=12)
        motion = self_monitor_motion.run(7, train=24, test=12)
        report = probe.summarize([flow], [motion])
        json.dumps(report, allow_nan=False)
        for after in ("old", "matched"):
            for name in probe.FIXED:
                self.assertEqual(flow[after][name], flow["blocks"][0]["frozen"]["full"][name])
            for name in ("initial", "ambiguity", "always_review"):
                self.assertEqual(motion[after][name], motion["stages"]["motion"]["frozen"][name])
        for data in (report["cache"], report["motion"]):
            for split in ("online", "frozen"):
                for arm, x in data[split]["all"].items():
                    n = x["samples"]
                    self.assertLessEqual(x["units"], 5*n)
                    self.assertLessEqual(x["missed_fixes"], x["false_stops"])
                    self.assertLessEqual(x["false_stops"], x["errors"])
                    updates = x.get("updates", 0)
                    if split == "online" and arm in probe.LEARN:
                        self.assertEqual(updates, n + x["checks"] + x["reviews"])
                    else:
                        self.assertEqual(updates, 0)
                    self.assertAlmostEqual(x["after_training"],
                                           1 - (x["errors"] + .05*x["units"] + .005*updates) / n)
        self.assertEqual(report["cache"]["online"]["all"]["no_check"]["checks"], 0)

    def test_test_draws_do_not_train_or_change_next_block(self):
        models = probe._models(31)
        mapping = probe._mapping(31, 0)
        probe._block(models, mapping, "primary", 1, 5, 64, learn=True)
        before = pickle.dumps(models)
        probe._block(models, mapping, "outage", 1, 8, 12, learn=False)
        self.assertEqual(pickle.dumps(models), before)
        a, b = [probe.run(31, cycles=1, train=24, test=n) for n in (8, 16)]
        self.assertEqual([x["online"] for x in a["blocks"]], [x["online"] for x in b["blocks"]])
        self.assertEqual(a["transfer"], b["transfer"])
