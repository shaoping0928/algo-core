import unittest

from probes.sequential_memory_trial import CASES, HELD_OUT, TRAIN, _Request, run_trial


class SequentialMemoryTrialTests(unittest.TestCase):
    def test_unread_values_and_masked_result_do_not_reach_policy(self):
        for arm in ("adaptive", "masked"):
            for slot in range(3):
                after = {}
                for row in CASES:
                    request = _Request(row, arm)
                    readings, actions = request.observe()
                    self.assertEqual(readings, (-1,) * 4)
                    self.assertEqual(set(actions.values()), {(0,), (1,), (2,)})
                    self.assertEqual(request.runtime.bank.hits, 0)
                    result = request.read(slot)
                    self.assertEqual(request.answer, row[slot])
                    value = -1 if arm == "masked" else row[slot]
                    self.assertEqual(result, (value,))
                    view = request.observe()
                    self.assertEqual(view[0], (slot, value, -1, -1))
                    self.assertEqual(view, after.setdefault(value, view))
                    self.assertEqual(request.runtime.bank.hits, 1)

    def test_learns_to_stop_or_switch_slots_with_the_same_candidates(self):
        self.assertTrue(set(TRAIN).isdisjoint(HELD_OUT))
        trial = run_trial(seed=41)
        test = trial["test"]
        self.assertEqual((test["fixed_one"]["reads"], test["fixed_two"]["reads"]), (27, 54))
        self.assertEqual(test["masked"]["correct"], 15)
        self.assertEqual(test["ordered"]["correct"], 21)
        self.assertEqual(test["adaptive"]["correct"], 27)
        self.assertEqual(test["adaptive"]["reads"], 45)
        self.assertEqual(test["adaptive"]["paths"], {
            "read.0 stop.greedy": 9, "read.0 read.1 stop.budget": 9, "read.0 read.2 stop.budget": 9,
        })
        self.assertEqual(trial["held_out"]["adaptive"]["correct"], len(HELD_OUT))
        choices = [row["steps"][1] for row in trial["examples"]]
        self.assertEqual([s["action"]["kind"] for s in choices], ["stop", "read.1", "read.2"])
        for step in choices:
            self.assertEqual(step["remaining"], 1)
            self.assertEqual({o["kind"] for o in step["options"]}, {"stop", "read.1", "read.2"})
            self.assertTrue(all(o["support"] > 0 for o in step["options"]))
