import unittest

from probes.sequential_decision_probe import arithmetic_trial, demand_trial


def _path(example):
    return [s["action"]["kind"] for s in example["trace"]["steps"]]


class SequentialProbeTests(unittest.TestCase):
    def test_new_evidence_shortens_a_successful_but_wasteful_chain(self):
        current = arithmetic_trial(42, .06)
        control = arithmetic_trial(42, .06, revalue=False)
        self.assertEqual(current["test"]["correct"], control["test"]["correct"])
        self.assertLess(current["test"]["operations"], control["test"]["operations"])
        by_revision = {e["trace"]["revision"]: e for e in current["progress"]}
        self.assertEqual(_path(by_revision[0]), ["stop"])
        self.assertEqual(_path(by_revision[80]), ["read.0", "read.1", "add", "mul", "stop"])
        self.assertEqual(_path(by_revision[320]), ["read.0", "read.1", "mul", "stop"])
        self.assertEqual(by_revision[80]["answer"], by_revision[320]["answer"])
        stop = by_revision[320]["trace"]["steps"][-1]
        self.assertEqual((stop["remaining"], stop["reason"]), (1, "greedy"))
        self.assertEqual([o["kind"] for o in stop["options"]], ["stop", "add"])

    def test_higher_cost_can_trade_accuracy_for_earlier_stop(self):
        cheap, expensive = [arithmetic_trial(41, price)["test"] for price in (.06, .45)]
        self.assertGreater(cheap["correct"], expensive["correct"])
        self.assertGreater(cheap["operations"], expensive["operations"])
        self.assertEqual(expensive["stop.greedy"], 16)

    def test_real_provider_counts_and_terminal_reasons_cover_every_request(self):
        for case, n in (("motion", 3), ("strong_force", 3), ("symbols", 1)):
            report = demand_trial(41, case, train=128, test=32)
            for arm in report["test"].values():
                self.assertEqual(sum(arm[k] for k in ("correct", "wrong", "abstained")), 32*n)
                self.assertEqual(arm["coarse"], 32*n)
                self.assertLessEqual(arm["fine"], 32*n)
            counts = report["test"]["sequential"]
            self.assertEqual(sum(v for k, v in counts.items() if k.startswith("stop.")), 32)
