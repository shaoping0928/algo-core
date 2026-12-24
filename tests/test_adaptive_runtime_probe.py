"""Guard the boundary between the hidden task generator and runtime decisions."""
import json
import pickle
import unittest
from unittest.mock import patch

from probes import adaptive_runtime_probe as probe


class AdaptiveRuntimeExperimentTests(unittest.TestCase):
    def test_role_permutations_are_only_for_scoring(self):
        train = probe._inputs(101, 64, held_out=False)
        test = probe._inputs(101, 64, held_out=True)
        self.assertTrue({v for x in train for v in x}.isdisjoint(v for x in test for v in x))
        for x in train + test:
            a, b, c = x
            self.assertEqual(len(set(x)), 3)
            self.assertEqual(probe._state(x).values, dict(output=0, x0=a, x1=b, x2=c))
            self.assertEqual(probe._target("subtract", x, (1, 0, 2)), b - a)
            self.assertEqual(probe._target("nested", x, (1, 0, 2)), b * (a + c))

    def test_each_revealed_output_follows_an_issued_prediction(self):
        events = []
        model = probe.AdaptiveRuntime(seed=101, **probe.CONFIG)
        rows = probe._inputs(101, 16, held_out=False)
        issue, target, settle = probe.AdaptiveRuntime.issue, probe._target, model.settle

        def predict(owner, state, *, learn):
            self.assertEqual(set(state.values), {"x0", "x1", "x2", "output"})
            self.assertEqual(state.values["output"], 0)
            self.assertFalse(state.artifacts or state.metadata or state.context)
            if owner is model:
                events.append("issue")
            return issue(owner, state, learn=learn)

        def reveal(*args):
            events.append("reveal")
            return target(*args)

        def update(*args, **kwargs):
            events.append("settle")
            return settle(*args, **kwargs)

        with patch.object(probe.AdaptiveRuntime, "issue", predict), patch.object(probe, "_target", reveal), \
                patch.object(model, "settle", update):
            probe._train(model, rows, "multiply", (2, 0, 1))
        self.assertEqual(events, ["issue", "reveal", "settle"] * len(rows))

    def test_frozen_comparisons_leave_the_live_learner_intact(self):
        model = probe.AdaptiveRuntime(seed=101, **probe.CONFIG)
        order = (1, 2, 0)
        probe._train(model, probe._inputs(101, 48, held_out=False), "add", order)
        rows = probe._inputs(101, 16, held_out=True)
        before = pickle.dumps(model)
        probe._without_conditions(model, rows[0])
        self.assertEqual(pickle.dumps(model), before)
        scores = probe._frozen(model, rows, ("add", "subtract"), order)
        self.assertEqual(pickle.dumps(model), before)
        for score in scores.values():
            # The same answer cannot satisfy both relations on these positive inputs.
            self.assertLessEqual(sum(score["correct"].values()), len(rows))
            self.assertEqual(sum(score["paths"].values()), len(rows))
            self.assertFalse(any("learn(" in path for path in score["paths"]))

    def test_posthoc_replay_distinguishes_available_and_selected_expressions(self):
        rows = probe._inputs(101, 16, held_out=True)
        term = ("add", ("node", "x0"), ("node", "x2"))
        results = probe._matches((term,), rows, ("add", "subtract"), (2, 0, 1))
        self.assertEqual(results, {"add": [repr(term)], "subtract": []})

    def test_report_includes_timing_and_paired_switch_checkpoints(self):
        flow = probe.run(train=32, test=8)
        summary = probe.summarize([flow])
        json.dumps([flow, summary], allow_nan=False)
        name = "add/subtract/add"
        self.assertIn(name, summary)
        self.assertEqual(set(summary[name]["frozen"]["intact"]["accuracy"]), {"add", "subtract"})
        for phase, data in flow["phases"].items():
            online = data["online"]
            self.assertEqual(sum(online["paths"].values()), 32)
            self.assertEqual(sum(online["policy_targets"].values()), len(online["learn_at"]["policy"]))
            for name, steps in online["learn_at"].items():
                timings = summary[phase]["study"][name]
                self.assertEqual(timings["calls"], len(steps))
                self.assertEqual(timings["calls"], sum(timings["reasons"].values()))
                self.assertLessEqual(timings["updates"], timings["calls"])
                self.assertEqual(timings["calls"], timings["first16"] + timings["last16"])
                self.assertEqual(timings["first"], [steps[0] if steps else None])
                self.assertTrue(all(0 <= i < 32 for i in steps))
            self.assertEqual(set(data["frozen"]), set(probe.ARMS))
            for arm, score in data["frozen"].items():
                self.assertEqual(summary[phase]["frozen"][arm]["accuracy"], score["accuracy"])
