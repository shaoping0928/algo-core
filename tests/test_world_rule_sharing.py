"""Borrowed syntax must earn all its credit on the recipient's own future."""
from copy import deepcopy
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from core.arch import ExperienceTree, Signal, SystemConfig, Transition, build_search_system
from core.arch.rule_sharing import SharedExpressions
from core.arch.world_rules import WorldRuleBank
from tests.test_world_rule_review import CopyWorld


def samples(seed, count):
    rng = Random(seed)
    for _ in range(count):
        yield tuple(rng.uniform(.5, 1.5) for _ in range(4)), rng.randrange(2)


def factual(bank, x, action, y, tree=None):
    original = np.zeros((1, 2))
    bank.apply(np.array([x]), [action], original, learn=True)
    assert not original.any()
    report = bank.settle(y, tree=tree)
    if tree is not None:
        tree.append(Transition(np.zeros(2), action, np.asarray(y), Signal(done=True),
                               episode=len(tree.frames), step=0, info=dict(rule_feedback=report)))
    return report["selected"]


def source(x):
    return (x[0] + x[1]) * x[2]


def adapted(x):
    return x[2] - (x[0] + x[1]) * x[3]


class WorldRuleSharingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = WorldRuleBank(2, share=True)
        for i, (x, a) in enumerate(samples(201, 288)):
            factual(cls.bank, x, a, [source(x) if i < 160 else 0., 0.])

    def test_later_acceptance_uses_local_windows_and_cannot_steer(self):
        bank = deepcopy(self.bank)
        src, dst = bank.learners
        self.assertFalse(src.expressions)
        original, = src.archive.entries.values()
        private = deepcopy(bank)
        private.share = False
        for i, (x, a) in enumerate(samples(401, 97), 1):
            used = factual(bank, x, a, [0., adapted(x)])
            if i <= 32:
                factual(private, x, a, [0., adapted(x)])
            if i == 32:
                local = list(private.learners[1].expressions.values())
                self.assertEqual(len(local), dst.trials)
                self.assertEqual(list(dst.expressions.values())[:-1], local[:-1])
                trial, = [r for r in dst.library.macro_rules() if "recall" in r.metadata]
                self.assertEqual(dst.library.evidence_for(trial.rule_id).tries, 0)
            if i <= 96:
                self.assertNotIn(1, used)
            if i == 95:
                self.assertEqual(trial.status, "candidate")
            if i == 96:
                self.assertEqual(trial.status, "active")
        use = used[1]
        self.assertEqual(use["verified_step"] + 1, use["issued_step"])
        self.assertEqual(use["prediction"], adapted(x))
        self.assertFalse(use["applied"])
        self.assertEqual(use["recall"]["source_target"], 0)
        self.assertEqual(use["recall"]["source"], list(original.source))
        self.assertEqual(use["recall"]["binding"], ["x2", "x3"])
        self.assertEqual(use["term"], ["sub", "x2", ["mul", ["add", "x0", "x1"], "x3"]])
        deployed = np.zeros((1, 2))
        bank.apply(np.asarray([x]), [a], deployed)
        self.assertFalse(deployed.any())

    def test_refit_invalidates_an_open_loan(self):
        bank = deepcopy(self.bank)
        for i, (x, a) in enumerate(samples(401, 96), 1):
            factual(bank, x, a, [0., adapted(x)])
            if i == 64:
                bank.refit()
        self.assertNotIn("sub(x2,mul(add(x0,x1),x3))", bank.learners[1].active())

    def test_superior_mean_cannot_evict_a_locally_better_trial(self):
        bank, private = deepcopy(self.bank), deepcopy(self.bank)
        private.share = False
        for i, (x, a) in enumerate(samples(403, 32), 1):
            y = adapted(x) + (1.5 if i == 7 else 0.)
            for model in (bank, private):
                factual(model, x, a, [0., y])
        dst = bank.learners[1]
        deferred, = (e for e in dst.events if e["action"] == "defer")
        self.assertTrue(deferred["beats_leader"])
        self.assertFalse(deferred["dominates_last"])
        self.assertEqual(dst.expressions, private.learners[1].expressions)
        self.assertNotIn(deferred["term"], dst.expressions.values())
        self.assertEqual(dst.feedback_count, 0)

    def test_new_promotion_is_not_visible_during_same_settlement(self):
        bank = WorldRuleBank(2, share=True)
        for x, a in samples(201, 96):
            factual(bank, x, a, [source(x), 0.])
        src, dst = bank.learners
        self.assertTrue(src.archive.entries)
        self.assertEqual(list(SharedExpressions(bank.learners, None).borrow(dst)), [])
        factual(bank, x, a, [source(x), 0.])
        donor, = SharedExpressions(bank.learners, None).borrow(dst)
        self.assertEqual(donor.source_target, 0)

    def test_cold_formula_after_eviction_and_checkpoint(self):
        tree = ExperienceTree(frame_window=8)
        bank = WorldRuleBank(2, share=True)
        bank.learners[0].archive.capacity = 1
        for i, (x, a) in enumerate(samples(201, 576)):
            y = source(x) if i < 160 else x[3] if 288 <= i < 448 else 0.
            factual(bank, x, a, [y, 0.], tree)
        self.assertFalse(any(m.expressions for m in bank.learners))
        self.assertEqual(list(bank.learners[0].archive.entries), [("copy", "x3")])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "tree.json"
            tree.save(path)
            tree = ExperienceTree.load(path)
        for x, a in samples(401, 97):
            used = factual(bank, x, a, [0., adapted(x)], tree)
        record = used[1]["recall"]
        origin = record["source_frame"]
        self.assertLess(origin, 288)
        self.assertEqual(tree.rule_frames(0, *record["source"], limit=1), (origin,))
        self.assertEqual(tree.rule_frames(0, *record["source"], as_source=True), (672,))
        self.assertEqual(used[1]["prediction"], adapted(x))

    def test_invalid_or_future_history_does_not_enter_pool(self):
        bank = deepcopy(self.bank)
        tree = ExperienceTree()
        use = dict(rule_id="prior", version=1, input_width=5, verified_step=64,
                   verified_revision=0, issued_step=65, term=["copy", "x1"])
        # Nine distinct operations, all within the wire depth bound.
        def branch(slot):
            expr = ["mul", slot, "x2"]
            for _ in range(3):
                expr = ["sub", expr, expr]
            return expr

        too_big = ["add", branch("x0"), branch("x1")]
        for i, change in enumerate((dict(issued_step=288), dict(issued_step=64),
                                    dict(input_width=4), dict(term=["copy", "x5"]),
                                    dict(term=["read", "x2"]), dict(term=too_big),
                                    dict(term=["select", "x0", "x1", "x2"]),
                                    dict(term=["copy", "x²"]), dict(verified_revision=1), dict())):
            item = dict(use, **change, version=i + 1)
            tree.append(Transition(np.zeros(2), 0, np.zeros(2), Signal(), episode=0, step=i,
                                   info=dict(rule_feedback=dict(selected={0: item}))))
        valid, = SharedExpressions(bank.learners, tree).older
        self.assertEqual(valid.source, ("prior", 10))

    def test_future_use_cannot_hide_an_earlier_copy_of_the_same_version(self):
        tree = ExperienceTree()
        for i, issued in enumerate((80, 288)):
            use = dict(rule_id="prior", version=1, input_width=5, verified_step=64,
                       verified_revision=0, issued_step=issued, term=["copy", "x0"])
            tree.append(Transition(np.zeros(2), 0, np.zeros(2), Signal(), episode=0, step=i,
                                   info=dict(rule_feedback=dict(selected={0: use}))))
        valid, = SharedExpressions(self.bank.learners, tree).older
        self.assertEqual(valid.source_frame, 0)

    def test_system_wires_an_isolated_tree_and_review(self):
        config = SystemConfig(seed=13, max_episode_steps=4, horizon=1, epsilon=1.,
                              experience_tree=False, experience_frame_window=16)
        with self.assertRaises(ValueError):
            build_search_system(CopyWorld, config, world_rule_sharing=True)
        system = build_search_system(
            CopyWorld, config, residual_rules=True, world_rule_sharing=True,
            step_stride=1, node_circuit_gpu=False, n_trees=3, beam_width=3, ensemble_rounds=1)
        self.assertFalse(config.experience_tree)
        system.fit(system.collect_round(64))
        system.world.weights.fill(0.)
        system.collect_round(160)
        self.assertFalse(system.world.rule_bank.control.allowed())
        tree = system.experience_tree
        (frame, use), = tree.recent_rule_uses(limit=1)
        self.assertEqual(use["term"][0], "copy")
        self.assertFalse(use["applied"])
        self.assertEqual(tree.frames[frame].prediction[0], use["baseline"])
        self.assertLess(use["verified_step"], use["issued_step"])
