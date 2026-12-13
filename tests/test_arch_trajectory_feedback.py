from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from core.arch import ExperienceTree
from core.arch.boundary_rules import BoundaryLiteral, BoundaryRule, BoundaryRuleSet
from core.arch.continuation_demand import compile_demands, continuation_cost
from core.arch.sequence_planner import SequenceSearchPlanner
from core.arch.stage_bridge import StageBridge, PassageCredit, StageMacroEdge
from core.arch.conditional_transition import ConditionalTransition
from core.arch.trajectory_feedback import validated
from core.arch.types import State, Transition, Signal


def step(i, reward=0., episode=0, done=False):
    return Transition(np.array([float(i)]), 0, np.array([float(i+1)]),
                      Signal(dopamine=reward, done=done), episode=episode, step=i)


class TrajectoryFeedbackTests(unittest.TestCase):
    def test_forecasts_frozen_before_targets_and_normal_observations_count(self):
        tree = ExperienceTree(4, trajectory=True)
        other = ExperienceTree(4, trajectory=True)
        for i in range(10):
            cut = "transition" if i % 2 else None
            tree.append(step(i), cut=cut)
            other.append(step(i, 1. if i < 3 else -1.), cut=cut)
        self.assertEqual(tree.trajectory, other.trajectory)
        heads = tree.trajectory['frames']
        for lag in (1, 2, 4):
            # The first lag forecasts were issued before the first settlement.
            h = heads[str(lag)]
            self.assertEqual(h['count'], 10-lag)
            self.assertEqual(h['loss'], [lag**3])
        self.assertEqual([h['count'] for h in tree.trajectory['stages'].values()], [5, 4, 2])
        self.assertTrue(all(level == 'frame' for level, *_ in validated(tree.trajectory, 'other')))
        self.assertTrue(any(level == 'stage' for level, *_ in validated(tree.trajectory, '')))
        self.assertFalse(tree.append(step(9)))
        self.assertEqual(tree.trajectory, other.trajectory)

    def test_checkpoint_and_cutoff(self):
        tree = ExperienceTree(4, trajectory=True, frame_window=1)
        for i in range(6):
            tree.append(step(i), cut="exit" if i==2 else None)
        with TemporaryDirectory() as d:
            p = Path(d)/"log.json"
            tree.save(p)
            resumed = ExperienceTree.load(p)
        for t in (tree, resumed):
            t.append(step(6, done=True))
            self.assertEqual(t.trajectory['stages']['2']['count'], 1)
            t.append(step(0, episode=1))
            t.truncate()
            t.append(step(0, episode=2))
            self.assertEqual(t.trajectory['frames']['1']['count'], 6)
            self.assertEqual(t.trajectory['stages']['1']['count'], 2)
        self.assertEqual(tree.trajectory, resumed.trajectory)

    def test_single_witness_retained_but_replay_cannot_promote(self):
        bank = BoundaryRuleSet(provisional=True, margin_fraction=0.)
        x = np.arange(5.)[:, None]
        y = np.array([0.,0.,0.,0.,1.])
        bank.fit(x,y)
        self.assertEqual(bank.predict(x)[-1], .5)
        bank.fit(x,y)
        bank.fit(x[:-1],y[:-1])
        self.assertEqual(bank.predict(x)[-1], .5)
        bank.fit(np.arange(6.)[:, None], np.r_[y,1.])
        self.assertEqual(bank.predict(x)[-1], 1.)
        bank = BoundaryRuleSet(provisional=True)
        bank.fit(x,y).fit(x,y*0)
        self.assertFalse(bank.has_evidence)

    def test_two_disjoint_witnesses_and_no_provisional_margin(self):
        # No single literal covers both positives without covering a negative.
        states = np.array([[0.,0.],[1.,1.],[2.,0.],[0.,2.]])
        bank = BoundaryRuleSet(provisional=True, max_literals=1)
        bank.fit(states, np.array([0.,0.,1.,1.]))
        self.assertEqual(len(bank.rules_), 2)
        np.testing.assert_equal(bank.predict(states), [0.,0.,.5,.5])
        np.testing.assert_equal(bank.predict([[1.49,0.],[0.,1.49]]), [0.,0.])

    def test_stage_schema_change_does_not_mix_different_cuts(self):
        tree = ExperienceTree(4, trajectory=True)
        for i in range(5):
            tree.append(step(i, done=i==4), cut='a', schema='one')
        tree.append(step(0, episode=1), schema='two')
        self.assertEqual(tree.trajectory['stages']['1']['count'], 0)
        self.assertEqual(tree.trajectory['frames']['1']['count'], 4)

    def test_selected_columns_and_conjunction_integrity(self):
        tree = ExperienceTree(4, trajectory=True)
        for i in range(10):
            tree.append(step(i),cut='a')
        bank = BoundaryRuleSet()
        lit = BoundaryLiteral(1,False,'>',4.)
        bank.rules_ = [BoundaryRule((lit,),3,3,0)]
        value = SimpleNamespace(
            field=SimpleNamespace(_boundary_rules=bank, keep_cols=[1,3]),
            feature_provider=SimpleNamespace(normalize=False, core_feature_indices=[3],
                feature_nodes=[SimpleNamespace(active=True,observed=True,start=0,stop=1)]))
        demands = compile_demands(tree.trajectory, '', value)
        cost, stages = continuation_cost(demands, np.array([[3.],[3.]]),np.array([[1.],[4.]]))
        self.assertGreater(stages[0], 0.)
        self.assertEqual(cost[1], 0.)
        extra = BoundaryLiteral(0,False,'>',1.)
        bank.rules_ = [BoundaryRule((lit,extra),3,3,0)]
        self.assertFalse(compile_demands(tree.trajectory, '', value))

    def test_no_advance_on_ambiguous_crossing(self):
        lit = BoundaryLiteral(0, False, '>', 3.)
        directions = [('stage', 1, 1., [(0, 2., lit, .1, 1.)])]
        cost, _ = continuation_cost(directions, np.array([[2.], [2.]]),
                                    np.array([[1.25], [0.]]))
        np.testing.assert_equal(cost, [0., 1.])

    def test_verified_condition_compares_against_source_prior(self):
        b = StageBridge(split_credit=True)
        b._obs_dim = b._ext_dim = 1
        cond = ConditionalTransition(0, True, False, .4, 1., .2, .1, 20)
        b._stage_edges['start'] = [
            StageMacroEdge('start','next',0,.4,True,1.,.6,6,
                           source_support=10, safe_support=6, condition=cond)]
        b.begin_episode()
        self.assertEqual(b.demand.confidence, 1.)
        self.assertEqual(b._credit_weight(b.demand), 0.)
        b.passage_credit[b.return_key()] = PassageCredit(3,3,3)
        self.assertAlmostEqual(b._credit_weight(b.demand), .4)
        b._current_stage = 'elsewhere'
        self.assertEqual(b._credit_weight(b.demand), 0.)

    def test_parent_can_change_choice_without_changing_local_values(self):
        planner = SequenceSearchPlanner(horizon=1,max_horizon=1,stage_bridge=StageBridge(),
                                        stage_bonus_weight=.1,value_weight=.01)
        planner.stage_bridge.read_only=True
        lit = BoundaryLiteral(0,False,'>',2.)
        planner.continuation_demands = (('stage',1,1.,[(0,2.,lit,0.,0.)]),)
        world = SimpleNamespace(predict_batch=lambda s,a,h: s+a[:,None])
        value = SimpleNamespace(predict_batch=lambda s:(np.zeros(len(s)),s[:,0]))
        def plan():
            return planner.plan(State(np.zeros(1)),world,value,None,(0,1),np.zeros(0))
        x = plan()
        self.assertEqual(x.first_action,0)
        self.assertEqual(x.components['local_action'],1)
        self.assertEqual(x.components['continuation_change'],1)
        self.assertEqual(x.components['stage_exposure'],1.)
        planner.stage_bonus_weight=0.
        self.assertEqual(plan().first_action,1)
