import unittest
from unittest.mock import patch

from probes import node_reasoning_probe as probe


class NodeReasoningProbeTests(unittest.TestCase):
    def test_controls_are_paired_and_delay_changes_only_at_evaluation(self):
        for training in (True, False):
            normal, moved, noise, mismatch = (
                list(probe._samples(7, stream, 128, training=training)) for stream in probe.STREAMS)
            self.assertEqual({g for g, _, _ in normal}, {4} if training else set(probe.GAPS))
            self.assertTrue(any(x[2] != y[2] for x, y in zip(normal, noise)))
            self.assertEqual(sum(x != y for x, y in zip(normal, mismatch)), 0 if training else 64)
            for (gap, xs, actual), perm, randomized, swapped in zip(normal, moved, noise, mismatch):
                self.assertEqual(xs[:4], [(-xs[4][0], 0., 0.)] * 4)
                self.assertEqual(xs[4:8], [xs[4]] * 4)
                self.assertEqual(xs[8:-1], [(0., 0., 0.)] * gap)
                self.assertEqual(actual, (0., xs[-1][1], xs[-1][1] * xs[4][0]))
                self.assertEqual(perm, (gap, [(z, x, y) for x, y, z in xs],
                                        (actual[2], actual[0], actual[1])))
                self.assertEqual(randomized[:2], (gap, xs))
                self.assertEqual(swapped, (gap, swapped[1][:8] + xs[8:], actual))

    def test_only_final_query_has_a_prediction_and_the_host_records_persistence(self):
        brain = probe.NodeReasoning(probe.IDS, probe.NodeReasoningConfig())
        tree = probe.ExperienceTree()
        tree.enable_node_history(probe.IDS)
        _, xs, actual = next(probe._samples(7, "original", 1, training=True))
        issue = brain.issue

        def before_commit(tree, episode, obs, action, baseline, *, learn):
            self.assertEqual((episode, obs, action, baseline, learn), (0, xs[-1], 0, xs[-1], True))
            self.assertEqual(len(tree.frames), len(xs) - 1)
            self.assertTrue(all(f.prediction is None and not f.done for f in tree.frames))
            return issue(tree, episode, obs, action, baseline, learn=learn)

        with patch.object(brain, "issue", side_effect=before_commit) as predict:
            probe._episode(brain, tree, 0, xs, actual, train=True)
            predict.assert_called_once()
        self.assertTrue(all(f.cut is None for f in tree.frames))
        self.assertEqual(len(tree.passages), 1)
        frame = tree.frames[-1]
        self.assertEqual((frame.prediction, frame.after, frame.done), (list(xs[-1]), list(actual), True))
        self.assertEqual(brain.clock, 1)

    def test_full_stream_issues_before_every_append_without_a_query_flag(self):
        for train in (True, False):
            brain = probe.NodeReasoning(probe.IDS, probe.NodeReasoningConfig())
            tree = probe.ExperienceTree()
            tree.enable_node_history(probe.IDS)
            _, xs, actual = next(probe._samples(7, "original", 1, training=train))
            issue = brain.issue
            seen = []

            def before_commit(history, episode, obs, action, baseline, *, learn):
                step = len(seen)
                self.assertIs(history, tree)
                self.assertEqual(len(history.frames), step)
                self.assertTrue(all(f.cut is None and not f.done for f in history.frames))
                self.assertEqual((episode, obs, action, baseline, learn), (0, xs[step], 0, xs[step], train))
                self.assertEqual(brain.clock, step if train else 0)
                seen.append(obs)
                return issue(history, episode, obs, action, baseline, learn=learn)

            with patch.object(brain, "issue", side_effect=before_commit):
                rows = probe._episode(brain, tree, 0, xs, actual, train=train, full_stream=True)
            self.assertEqual(seen, xs)
            self.assertEqual([r["actual"] for r in rows], xs[1:] + [actual])
            self.assertEqual(brain.clock, len(xs) if train else 0)
            self.assertEqual([f.prediction for f in tree.frames], [list(x) for x in xs])
            self.assertEqual([f.done for f in tree.frames], [False] * (len(xs) - 1) + [True])
            self.assertEqual(len(tree.passages), 1)

    def test_full_stream_pools_errors_by_frame_and_reports_final_queries_separately(self):
        results = [probe.run(seed, "original", train=2, held=1, full_stream=True)
                   for seed in probe.SEEDS]
        for r in results:
            self.assertEqual(r["training"]["all_steps"]["count"], 2 * 13)
            self.assertEqual(r["frozen"]["ordinary"]["count"], r["first"]["gap"] + 8)
        scores = [r["frozen"] for r in results]
        pooled = probe._summary([s["all_steps"] for s in scores])
        self.assertEqual(probe._summary(scores)["count"], 3)
        self.assertEqual(pooled["count"], sum(g + 9 for g in probe.GAPS))
        # Four changes per episode cost persistence 4, 1, 1 and 1.
        self.assertAlmostEqual(pooled["baseline_mean_squared_distance"], 21 / pooled["count"])

    def test_count_budget_reads_and_distinguish_spoiled_from_worsened(self):
        rows = [dict(baseline=(0.,), actual=(x,), prediction=(y,), operations=ops,
                     target=0, expression=None) for x, y, ops in (
                         (0., 1., ("change", "compute", "stop")),
                         (1., -1., ("lag", "stage", "stop")),
                         (1., 1., ("validate", "stop")))]
        scores = probe._scores(rows)
        self.assertEqual(scores["budget_reads"], 3)
        self.assertEqual((scores["spoiled"], scores["worsened"], scores["improved"]), (1, 2, 1))

    def test_frozen_reads_generalize_to_longer_delays_and_permuted_columns(self):
        for stream, coord in (("original", 2), ("permuted", 0)):
            run = probe.run(7, stream, held=24)
            self.assertEqual(run["frozen"]["targets"], {str(coord): 24})
            self.assertEqual(run["frozen"]["baseline_mean_squared_distance"], 1.)
            self.assertEqual(run["frozen"]["mean_squared_distance"], 0.)
            self.assertEqual({g: s["exact"] for g, s in run["by_gap"].items()},
                             {"7": 8, "13": 8, "29": 8})
            proposed, active = run["events"][:2]
            self.assertEqual((proposed["action"], active["action"]), ("propose", "active"))
            self.assertEqual(active["step"] - proposed["step"], 2 * probe.NodeReasoningConfig().window)
            self.assertGreaterEqual(run["first_change"]["episode"], active["step"])

    def test_history_corruption_breaks_predictions_and_noise_leaves_baseline_unchanged(self):
        swapped = probe.run(7, "mismatch", held=24)
        self.assertEqual(swapped["frozen"]["exact"], 12)
        self.assertEqual(swapped["frozen"]["mean_squared_distance"], 2.)
        noise = probe.run(27, "random_target", held=24)
        self.assertFalse(any(e["action"] == "active" for e in noise["events"]))
        self.assertEqual(noise["frozen"]["changed"], 0)

    def test_mutations_during_evaluation_are_detected(self):
        issue = probe.NodeReasoning.issue

        def mutate(brain, *args, learn):
            if not learn:
                brain.clock += 1
            return issue(brain, *args, learn=learn)

        with patch.object(probe.NodeReasoning, "issue", mutate):
            for full_stream in (False, True):
                with self.assertRaisesRegex(AssertionError, "frozen"):
                    probe.run(7, "original", train=2, held=1, full_stream=full_stream)
