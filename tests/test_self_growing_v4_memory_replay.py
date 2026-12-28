"""Check that training-only key geometry cannot change memory decisions."""
from unittest import TestCase

import numpy as np

from core.arch.provenance import FactRef
from core.self_growing.v4.memory import EpisodicMemoryBank, ReplayKeys, WritePolicy


def _bank(names, scale, payload="actual", gate="always_novel", radius=1.):
    bank = EpisodicMemoryBank(max_slots=8)
    policy = WritePolicy("sim", "y", names, scale, payload, gate, .15, radius,
                         FactRef("replay", 0).op("edit", 0), "sim", status="provisional")
    bank.policies[policy.policy_id] = policy
    return bank, policy


def _step(bank, policy, obs, target, base, step, query):
    hit = bank.read_for_policy(policy, obs, base, _replay=query)
    if hit is not None:
        gain = abs(target - base) - abs(target - hit.predicted_value) - hit.read_cost
        bank.settle_retrieval_credit(hit, gain=gain, step=step, is_live=True)
    case, fee = bank.maybe_write(policy, obs, actual_y=target, base_pred=base, step=step,
                                 _replay=query)
    rent = bank.charge_rent_and_evaporate(step)
    slots = [(c.case_id, tuple(c.key_vec), c.value, c.created_step, c.last_hit_step,
              c.hits, c.credit, c.rent_paid, c.net_gain_sum) for c in bank.cases.values()]
    return (hit, case.case_id if case else None, fee, rent, policy.writes_made,
            policy.write_cost_paid, policy.royalty_earned, tuple(policy.live_gains), slots)


class TestMemoryReplay(TestCase):
    def test_reads_nearest_writes_first_and_preserves_original_key(self):
        scale = np.ones(1)
        bank, pol = _bank(("x",), scale)
        x = np.array([0., 1.25, .625, .75, 0.])
        queries = iter(ReplayKeys([x], scale))
        for i in (0, 1):
            bank.maybe_write(pol, {"x": x[i]}, actual_y=i + 1., base_pred=0.,
                             step=100 + 5 * i, _replay=next(queries))
        tie = bank.read_for_policy(pol, {"x": x[2]}, 0., _replay=next(queries))
        self.assertEqual(tie.case_id, "c0")
        q = next(queries)
        hit = bank.read_for_policy(pol, {"x": x[3]}, 0., _replay=q)
        self.assertEqual((hit.case_id, hit.distance), ("c1", .5))
        updated, cost = bank.maybe_write(pol, {"x": x[3]}, actual_y=4., base_pred=0.,
                                         step=115, _replay=q)
        self.assertEqual((updated.case_id, cost), ("c0", bank.write_cost * .5))
        last = bank.read_for_policy(pol, {"x": x[4]}, 0., _replay=next(queries))
        self.assertEqual((last.case_id, last.distance), ("c0", 0.))
        # Continuing validation uses the actual new input, with no replay row.
        self.assertIsNone(bank.read_for_policy(pol, {"x": 5.}, 0.))

    def test_trials_share_distances_but_not_slot_origins(self):
        scale = np.ones(1)
        table = ReplayKeys([np.array([0., 3., 3.], dtype=np.float32)], scale)
        first, second = list(table), list(table)
        self.assertEqual([len(q.distances) for q in first], [0, 1, 2])
        self.assertIs(first[2].distances, second[2].distances)
        a, pa = _bank(("x",), scale)
        b, pb = _bank(("x",), scale)
        a.maybe_write(pa, {"x": 0.}, actual_y=1., base_pred=0., step=3, _replay=first[0])
        b.maybe_write(pb, {"x": 3.}, actual_y=2., base_pred=0., step=7, _replay=second[1])
        self.assertIsNone(a.read_for_policy(pa, {"x": 3.}, 0., _replay=first[2]))
        self.assertEqual(b.read_for_policy(pb, {"x": 3.}, 0., _replay=second[2]).stored_value, 2.)

    def test_matches_live_lookup_through_eviction_and_validation(self):
        rng = np.random.default_rng(421)
        for width in (1, 2, 3):
            names = tuple(f"x{i}" for i in range(width))
            data = np.round(rng.standard_normal((128, width)), 1)
            data[4:8] = data[0]
            data[17:30] = data[1]
            data[:4, 0] = (0., .25, .125, .375)
            data[:4, 1:] = 0.
            scale = np.ones(width)
            if width > 1:
                scale[-1] = 1.e-6
            keys = ReplayKeys(data[:89].T, scale)
            for kind in ("actual", "residual"):
                for gate in ("always_novel", "high_residual"):
                    for radius in (0., .125, .25, .45):
                        a = _bank(names, scale, kind, gate, radius)
                        b = _bank(names, scale, kind, gate, radius)
                        queries = iter(keys)
                        for i, x in enumerate(data):
                            args = (dict(zip(names, x)), *map(float, rng.standard_normal(2)), 11 + 3 * i)
                            self.assertEqual(_step(*a, *args, None), _step(*b, *args, next(queries, None)),
                                             (width, kind, gate, radius, i))
