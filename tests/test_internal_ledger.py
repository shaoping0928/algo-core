import pickle
import unittest
from dataclasses import dataclass

from core.arch.internal_ledger import InternalLedger
from core.arch.transition_kernel import TransitionKernel


@dataclass(frozen=True)
class _Event:
    action: str = "search"
    index: int = 0
    context: tuple = (2, 5)
    expected: float = .1
    scores: tuple = (("search", .1), ("stop", 0.))
    work: int = 2
    cost: float = .01
    gain: float = -.01
    reason: str = "uncertain"
    objects: tuple = ("path1",)


@dataclass(frozen=True)
class _Credit:
    step: int
    index: int
    gain: float
    action: str | None = None


class TestInternalLedger(unittest.TestCase):
    def test_snapshot_feedback_and_pickle(self):
        initial = InternalLedger(8)
        first = initial.append(0, (_Event(), _Event("stop", 1)), ())
        self.assertIsInstance(first.kernel, TransitionKernel)
        self.assertEqual(initial.kernel.episodes, [])
        event = first.kernel.episodes[0]
        self.assertEqual(event.metadata, dict(step=0, index=0))
        self.assertEqual(event.transition_id, "internal.search")
        self.assertEqual(event.state_before.context, (2, 5))
        self.assertEqual(event.state_before.values, dict(expected=.1, scores=_Event.scores))
        self.assertEqual(event.result.outputs, dict(work=2, cost=.01, objects=("path1",)))
        self.assertEqual(event.result.reason, "uncertain")
        self.assertEqual(first.kernel.feedback[0].metadata["kind"], "immediate")
        before = pickle.dumps(first)
        second = first.append(3, (_Event("probe"),), (_Credit(0, 0, .5),))
        self.assertEqual(pickle.dumps(first), before)
        resumed = pickle.loads(pickle.dumps(second))
        last = resumed.kernel.feedback[-1]
        self.assertEqual(last.episode_id, event.episode_id)
        self.assertEqual(last.metadata, dict(kind="delayed", step=3, source_step=0, source_index=0))
        self.assertAlmostEqual(resumed.kernel.stats("internal.search").gain_sum, .49)
        third = resumed.append(4, (_Event(),), ())
        self.assertEqual(third.kernel.episodes[-1].episode_id, 4)
        self.assertEqual(third.kernel.stats("internal.search").attempts, 2)
        self.assertEqual(resumed.kernel.stats("internal.search").attempts, 1)

    def test_expired_credit_preserves_source_without_charging_new_action(self):
        ledger = InternalLedger(2)
        for step in range(10):
            ledger = ledger.append(step, (_Event(), _Event("keep", 1)), ())
        ledger = ledger.append(10, (_Event("recall"),), (_Credit(0, 1, 1., "keep"),))
        kernel = ledger.kernel
        self.assertEqual(len(kernel.episodes), 2)
        self.assertEqual(len(kernel.feedback), 2)
        self.assertEqual(kernel.stats("internal.keep").attempts, 10)
        self.assertAlmostEqual(kernel.stats("internal.recall").gain_sum, -.01)
        row, credit = kernel.episodes[-1], kernel.feedback[-1]
        self.assertEqual(row.transition_id, "internal.credit")
        self.assertEqual(credit.episode_id, row.episode_id)
        self.assertEqual(credit.gain, 1.)
        self.assertEqual(credit.metadata, dict(kind="delayed", step=10, source_step=0,
                                              source_index=1, source_action="keep"))

    def test_invalid_tail_does_not_partially_publish(self):
        ledger = InternalLedger(4).append(1, (_Event(),), ())
        before = pickle.dumps(ledger)
        for step, events, credits in (
            (1, (), ()),
            (2, (_Event(), _Event()), ()),
            (2, (_Event(), _Event("probe", 1, gain=float("nan"))), ()),
            (2, (_Event(),), (_Credit(2, 0, .1),)),
            (2, (_Event(),), (_Credit(1, 0, .1, "probe"),)),
            (2, (_Event(),), (_Credit(1, 0, .1), _Credit(1, 0, float("inf")))),
        ):
            with self.subTest(step=step, events=events, credits=credits):
                with self.assertRaises(ValueError):
                    ledger.append(step, events, credits)
                self.assertEqual(pickle.dumps(ledger), before)


if __name__ == "__main__":
    unittest.main()
