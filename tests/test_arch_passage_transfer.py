import unittest

import numpy as np

from core.arch.passage_transfer import PassageTransfer, losses
from core.arch.stage_bridge import StageBridge
from core.arch.stage_memory import StagePassage
from core.arch.types import Signal


def history():
    for ep in range(20):
        x = float(ep % 2)
        for start, stop, source, target in (
            (0, 1, "a" if ep < 10 else "b", "cross"),
            (1, 2 + 4 * int(x), "cross", "right" if x else "left"),
        ):
            yield StagePassage(target, start, stop, (x,), True, stop - start,
                               ep, source, False, -100., (x,), (0.,), (x,), (0.,))


class PassageTransferTests(unittest.TestCase):
    def test_pool_is_local_to_boundary_and_excludes_partial_episodes(self):
        model = PassageTransfer()
        model.fit("v1", tuple(history()), 1, incomplete={0})
        f = model.predict("a", "cross", [1.], [1.])
        self.assertEqual(f["methods"]["route"]["support"], 9)
        self.assertEqual(f["methods"]["pool"]["other"], 10)
        self.assertEqual(f["methods"]["arrival_0"]["duration"], 5.)
        self.assertEqual(f["methods"]["joint"]["exits"], {"right": 1.})
        self.assertEqual(model.route_control["other"], 0)
        self.assertEqual(model.route_control["support"], 5)
        self.assertEqual(f["methods"]["joint"]["other"], 5)
        self.assertEqual(losses(f["methods"]["joint"], "unknown", 1), (4., 2.))
        model.censor()
        self.assertIsNone(model.predict("a", "other", [0.], [1.]))

    def test_successor_learned_once_and_censor_is_not_a_negative_example(self):
        model = PassageTransfer()
        model.fit("v1", (), 1)
        self.assertIsNone(model.predict("a", "cross", [0.], [1.]))
        model.settle("right", 7)
        model.settle("left", 1)
        f = model.predict("b", "cross", [0.], [1.])
        self.assertEqual(f["methods"]["pool"]["duration"], 7.)
        self.assertEqual(f["base"], "pool")
        model.censor()
        self.assertFalse(model.errors.get("cross"))
        self.assertEqual(len(model.pools["cross"]), 1)
        for _ in range(2):
            model.fit("v1", tuple(history()), 1)
            self.assertEqual(len(model.pools["cross"]), 20)

    def test_real_errors_can_promote_and_revoke_a_local_predictor(self):
        model = PassageTransfer(online=False)
        model.fit("v1", tuple(history()), 1)
        for i in range(41):
            f = model.predict("a", "cross", [1.], [1.])
            if i in (0, 40):
                self.assertEqual(f["selected"], ["route", "route"])
            if i == 8:
                self.assertEqual(f["selected"], ["joint", "joint"])
            model.settle("right" if i < 8 else "left", 5 if i < 8 else 1)
        model.fit("v2", tuple(history()), 1)
        self.assertFalse(model.errors)

    def test_read_only_rollout_does_not_settle_training_passage(self):
        bridge = StageBridge(shadow_transfer=True)
        bridge._obs_dim = 1
        bridge._jump_thresholds = np.array([.5])
        bridge.admitted = {"jump_0": 1.}
        bridge.transfer.fit(bridge.cut_schema(), (), 1)
        a, b = np.array([0.]), np.array([1.])
        bridge.begin_episode()
        bridge.observe_step(a, b, Signal(), False)
        with bridge.evaluation():
            bridge.begin_episode()
            bridge.observe_step(a, b, Signal(), False)
            bridge.observe_step(b, a, Signal(done=True), True)
        self.assertFalse(bridge.transfer.pools)
        bridge.observe_step(b, b, Signal(pain=1.), False)
        bridge.observe_step(b, a, Signal(dopamine=1.), False)
        f = bridge.transfer.pending
        self.assertEqual(f["methods"]["pool"]["duration"], 2.)
        self.assertEqual(f["methods"]["pool"]["exits"], {"jump_0": 1.})
