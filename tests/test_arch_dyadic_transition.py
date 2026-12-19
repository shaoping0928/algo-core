"""Fixed-word motion checks. No control or feedback is simulated by the model."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

import numpy as np

from core.arch import ExperienceTree, Signal, Transition
from core.arch.dyadic_transition import DyadicTransition


def move(x, action, past, scale=1.):
    """Two independent channels with a two-step actuator delay."""
    u = {-3: -.4, 2: .8, 9: .1}
    lag = u[past[-2]] if len(past) >= 2 else 0.
    return np.array([.92*x[0] + scale*u[action] + .1*x[1], .8*x[1] + lag])


def records(*, window=0, scale=1., episodes=12, length=48):
    tree = ExperienceTree(frame_window=window)
    r = np.random.RandomState(17)
    for e in range(episodes):
        past = []
        x = r.normal(size=2)
        for t in range(length):
            a = int(r.choice((-3, 2, 9)))
            terminal = t == length-1
            y = np.full(2, 1e6) if terminal else move(x, a, past, scale)
            tree.append(Transition(x, a, y, Signal(pain=.3*t, done=terminal), e, t),
                        cut="test_cut" if t == 6 else None)
            past.append(a)
            x = y
    return tree


class DyadicTests(unittest.TestCase):
    def test_delay_order_composition_and_direct_map(self):
        model = DyadicTransition(history_size=3)
        model.fit(records())
        actions = (-3, 9, 2, 9) * 8
        x = np.array([3., -1.])
        hist = (9, 2, -3)
        past = list(reversed(hist))
        truth = [x]
        for a in actions:
            truth.append(move(truth[-1], a, past))
            past.append(a)
        path = model.path(x, hist, actions)
        np.testing.assert_allclose(path, truth[1:], atol=2e-5)
        for h in model.horizons:
            result = model.predict(x, hist, actions[:h])
            keys = {"step", "direct", "composed"}
            if h > 1:
                keys.add("halves")
            self.assertEqual(set(result), keys)
            np.testing.assert_allclose(result["step"], path[h-1])
            np.testing.assert_allclose(result["composed"], path[h-1], atol=1e-12)
            for value in result.values():
                np.testing.assert_allclose(value, truth[h], atol=2e-5)

    def test_no_crossing_terminal_or_gap_and_stage_cut_is_allowed(self):
        tree = records(episodes=4, length=32)
        model = DyadicTransition()
        model.fit(tree)
        self.assertEqual(model.report()["support"], {h:4*(32-h) for h in model.horizons})
        # A gap quarantines the affected episode. Truncation still allows
        # windows whose target is the last observed nonterminal successor.
        clipped = SimpleNamespace(frames=tree.frames[:4]+tree.frames[5:-1])
        model.fit(clipped)
        self.assertEqual(model.report()["support"], {h:3*(32-h) for h in model.horizons})
        self.assertNotIn(32, model.report()["fitted"])

    def test_bounded_storage_and_clipped_history(self):
        tree = records(window=8, episodes=2, length=64)
        model = DyadicTransition(history_size=3, max_frames=41)
        model.fit(tree)
        summary = model.report()
        self.assertEqual((summary["first"], summary["stop"]), (87, 128))
        self.assertEqual(summary["support"][8], 33)
        # Here, unlike the disk-backed slice, missing history is unavailable.
        model.fit(SimpleNamespace(frames=tree.frames[-41:]))
        self.assertEqual(model.report()["support"][8], 30)
        self.assertEqual(model.report()["support"][1], 37)
        json.dumps(model.report(), allow_nan=False)

    def test_sparse_maps_abstain_and_do_not_extrapolate_unknown_actions(self):
        model = DyadicTransition()
        model.fit(ExperienceTree())
        self.assertEqual(model.predict([0,0], (), [9]), {})
        self.assertIsNone(model.path([0,0], (), []))
        model.fit(records(episodes=2))
        self.assertEqual(model.predict([0,0], (), [4]), {})
        self.assertIsNone(model.path([0,0], (4,), [2]))
        self.assertEqual(model.predict([0,0], (), [9]*3), {})
        self.assertEqual(model.path([0,0], (), [9]*3).shape, (3,2))
        result = model.predict([0,0], (), [9]*32)
        self.assertEqual(set(result), {"step", "composed"})
        with self.assertRaises(ValueError):
            model.predict([1], (), [9])
        with self.assertRaises(ValueError):
            DyadicTransition(horizons=(1,2,6))

    def test_action_order_in_cache_and_no_state_or_version_leakage(self):
        tree = records()
        model = DyadicTransition(history_size=0, cache_size=3)
        model.fit(tree)
        a = np.array([2, -3, -3, 2, 9, 2, -3, 2])
        root = np.array([.2, .3])
        first = model.predict(root, (), a)
        hits = model.report()["hits"]
        first["composed"][:] = 100.
        second = model.predict(root+1, (), a)
        self.assertGreater(model.report()["hits"], hits)
        np.testing.assert_allclose(second["step"], second["composed"])
        reverse = model.predict(root, (), a[::-1])
        self.assertGreater(np.linalg.norm(reverse["step"]-first["step"]), .01)
        self.assertLessEqual(model.report()["cached"], 3)
        frozen = deepcopy(model)
        model.fit(records(scale=2.))
        self.assertEqual(model.report()["cached"], 0)
        self.assertGreater(model.version, frozen.version)
        current = model.predict(root, (), a)
        np.testing.assert_allclose(current["step"], current["composed"])
        self.assertGreater(np.linalg.norm(current["step"]-first["step"]), .01)
        np.testing.assert_allclose(frozen.predict(root, (), a)["composed"], first["step"])

    def test_unseen_action_slot_does_not_get_a_long_map_forecast(self):
        tree = ExperienceTree()
        for e in range(32):
            for t in range(5):
                tree.append(Transition(np.array([t]), int(t == 3), np.array([t+1]),
                                       Signal(done=t == 4), e, t))
        model = DyadicTransition(history_size=1)
        model.fit(tree)
        self.assertIn(4, model.report()["fitted"])
        # Action 1 has one-step support but was never in the first slot
        # of a longer, nonterminal transition.
        self.assertEqual(set(model.predict([0], (), [1,0,0,0])), {"step", "composed"})
        self.assertIn("direct", model.predict([0], (), [0,0,0,1]))
        bounded = DyadicTransition(history_size=1, max_features=6, cache_size=0)
        bounded.fit(tree)
        self.assertEqual(bounded.report()["fitted"], [1])
        bounded.predict([0], (), [0,0,0,1])
        self.assertEqual(bounded.report()["cached"], 0)

    def test_clipping_does_not_grant_support_to_history_only_actions(self):
        tree = ExperienceTree()
        for t in range(41):
            tree.append(Transition(np.array([t]), int(t == 0), np.array([t+1]),
                                   Signal(), 0, t))
        model = DyadicTransition(history_size=2, max_frames=40)
        model.fit(tree)
        self.assertIn("step", model.predict([1], (1,), [0]))
        self.assertEqual(model.predict([1], (1,), [1]), {})
        model.fit(ExperienceTree())
        self.assertEqual(model.report()["cached"], 0)
        self.assertEqual(model.predict([1], (1,), [0]), {})

    def test_permuting_channels_and_renaming_actions_keeps_forecasts(self):
        tree = records()
        swapped = ExperienceTree()
        rename = {-3: 12, 2: 4, 9: -30}
        for f in tree.frames:
            swapped.append(Transition(np.array(f.before[::-1]), rename[f.action],
                                      np.array(f.after[::-1]), Signal(done=f.done),
                                      f.episode, f.step))
        x, history, word = [.5, -.7], [9, 2], [2, -3, -3, 9] * 4
        a, b = DyadicTransition(), DyadicTransition()
        a.fit(tree)
        b.fit(swapped)
        expected = a.predict(x, history, word)
        actual = b.predict(x[::-1], [rename[u] for u in history], [rename[u] for u in word])
        self.assertEqual(expected.keys(), actual.keys())
        for key in expected:
            np.testing.assert_allclose(expected[key], actual[key][::-1], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
