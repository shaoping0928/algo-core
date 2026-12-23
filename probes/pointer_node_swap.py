"""Offline, paired, single-swap experiment. Run python -m probes.pointer_node_swap then repeat with --rank."""
import json
import pickle
from random import Random
from pathlib import Path
from unittest.mock import patch
from collections import Counter
import numpy as np
from core.arch import DiscoveryConfig, InternalControlConfig, PointerSearchConfig, ReferenceRuleController
from core.arch import pointer_search as ps
from core.arch.derived_pointer import formula_depth
from core.arch.nodes import NodeBank, Node
from core.arch.node_features import NodeFeatureMap
from core.arch.reference import FittedQ, QPlanner
from core.arch.types import State, StateTransition, Signal
from probes.pointer_subgoal_transfer import _examples, _issue
from probes.pointer_boolean_trace import _name

OUTPUT = Path("results/recursive_subgoals/node_swap.json")

NAMES = ('past.size','past.unsolved','pool.verified','pool.waiting','pool.proposed',
         'old.hits','old.misses','old.depth','new.replay','new.depth','new.waiting')
bank=NodeBank([Node(i,n,'observed',i,i+1,True) for i,n in enumerate(NAMES)])
ACTIONS=(0,1)
HORIZON=16
original=ps.PointerSearch._prune

def inspect_choice(r,evidence,usage_step,scores,recalled):
    kept, retired=original(r,evidence,usage_step,scores,recalled)
    assert not retired and not recalled and r.max_rules==len(kept)==8
    old=[p for p in kept if p in r.evidence and not r.verified(p,evidence)
         and evidence[p].hits+evidence[p].misses]
    new=[p for p in scores if p not in kept and p not in r.evidence]
    if not new or not old:
        return kept,retired,[]
    h=r.discovery_state.history
    q=r.discovery_state.waiting
    common=[len(h),sum(t.demand.needed for t in h),sum(r.verified(p,evidence) for p in kept),
            len(q),len(evidence)-len(r.evidence)]
    opts=[(p,t,common+[evidence[p].hits,evidence[p].misses,formula_depth(p.formula),
                       scores[t][0],formula_depth(t.formula),int(t in q)]) for p in old for t in new]
    return kept,retired,opts

def learn(m,sample):
    rows,ctx,y=sample
    result=_issue(m,rows,ctx,learn=True)
    m.observe_result(ctx,y)
    return 1 if result.value is y else 0

def follow(m,future):
    stats=Counter(m.rules.discovery_stats)
    hits=[learn(m,s) for s in future]
    assert len(m.rules.evidence)==8
    return dict(hits=hits,work=(Counter(m.rules.discovery_stats)-stats)['derive_work'])

def state(x):
    return bank.annotate(State(x))

def sample(seed,kind='parity',focal=False,policy=None,ranked=False):
    m=ReferenceRuleController(max_rules=8,path_search=PointerSearchConfig(
        max_hops=1,evaluation='incremental',discovery=DiscoveryConfig(
        operators=('and','or','xor'),recursive_subgoals=True,control=InternalControlConfig())))
    stream=[]
    for rows,ctx,y in _examples(seed,None,None):
        x,b,q=rows[0][1],rows[1][1],ctx[-1]
        if kind=='or_inner': y=x^(b or q)
        if kind=='and_inner': y=x^(b and q)
        stream.append((rows,ctx,y))
        if len(stream)==48:break
    rng=Random(928413+seed)
    start=10 if focal else rng.randint(6,14)
    for i,s in enumerate(stream[:24],1):
        if i<start:
            learn(m,s)
            continue
        before=pickle.dumps(m)
        options=[]
        def check(*a):
            keep,retired,opts=inspect_choice(*a)
            options.extend(opts)
            return keep,retired
        with patch.object(ps.PointerSearch,'_prune',check):
            learn(m,s)
        if not options:
            if focal: raise AssertionError('expected focus')
            continue
        # Only random pairs in ordinary trials. For the diagnostic example, take every pair.
        if ranked:
            # Compare assignments before the next sample. Randomize tie order; IDs are not features.
            rng.shuffle(options)
            random_pair=options[0]
            replay=max(options,key=lambda opt:opt[2][NAMES.index('new.replay')])
            best=max(options,key=lambda opt:float(np.diff(policy.q_values(state(opt[2])))[0]))
            alt_old=next((opt for opt in options if opt[1]==best[1] and opt[0]!=best[0]),best)
            alt_new=next((opt for opt in options if opt[0]==best[0] and opt[1]!=best[1]),best)
            count=len(options)
            options=[random_pair,replay,best,alt_old,alt_new]
        else:
            options=options if focal else [rng.choice(options)]
        out=[]
        for p,t,x in options:
            record=dict(seed=seed,kind=kind,step=i,old=_name(p),new=_name(t),x=x)
            if policy is not None:
                z=state(x)
                record['action']=int(QPlanner().plan(z,None,policy,None,ACTIONS,np.empty(0)).first_action)
                record['predicted_delta']=float(np.diff(policy.q_values(z))[0])
            out.append(record)
        future=stream[i:i+HORIZON]
        assert len(future)==HORIZON
        hold=follow(m,future)
        observed={}
        for (p,t,x),record in zip(options,out):
            if (p,t) in observed:
                record.update(hold=hold,swap=observed[p,t],delta=sum(observed[p,t]['hits'])-sum(hold['hits']))
                continue
            twin=pickle.loads(before)
            def change(r,evidence,usage_step,scores,recalled):
                keep,retired=original(r,evidence,usage_step,scores,recalled)
                assert t in scores and t not in keep and p in keep and not r.verified(p,evidence)
                keep.pop(p)
                keep[t]=evidence[t]
                return keep,retired
            with patch.object(ps.PointerSearch,'_prune',change):
                learn(twin,s)
            assert p not in twin.rules.evidence and t in twin.rules.evidence
            assert twin.rules.evidence[t].hits==twin.rules.evidence[t].misses==0
            other=follow(twin,future)
            observed[p,t]=other
            record.update(hold=hold,swap=other,delta=sum(other['hits'])-sum(hold['hits']))
        if ranked:
            return [dict(options=count,**dict(zip(('random','replay','best','alt_old','alt_new'),out)))]
        return out
    return []

def fit(train):
    fm=NodeFeatureMap(bank,include_edges=False,include_regions=False,rbf_centers=16,rbf_seed=0)
    model=FittedQ(len(NAMES),ACTIONS,state_map=fm,ridge=1.,inner_iters=1,gamma=0.)
    pairs=[]
    for r in train:
        z=state(r['x'])
        for action in ACTIONS:
            # Measured paired difference only. This is a terminal one-decision problem.
            pairs.append(StateTransition(z,action,z,Signal(dopamine=float(r['delta'] if action else 0),done=True)))
    model.fit(pairs)
    return model

def summarize(rs):
    return dict(n=len(rs),pairs=Counter('better' if r['delta']>0 else 'worse' if r['delta']<0 else 'tie' for r in rs),
                chosen=sum(r.get('action',0) for r in rs),base=sum(sum(r['hold']['hits']) for r in rs),
                all_swap_gain=sum(r['delta'] for r in rs),learned_gain=sum(r['delta']*r.get('action',0) for r in rs),
                work=[sum(r['hold']['work'] for r in rs),sum(r['swap' if r.get('action',0) else 'hold']['work'] for r in rs)])
def run():
    train=[r for i in range(100,228) for r in sample(i,'parity' if i%2 else 'or_inner')]
    print('train',summarize(train),flush=True)
    model=fit(train)
    cases={}
    for kind,start in [('parity',300),('or_inner',400),('and_inner',500)]:
        rs=[r for i in range(start,start+64) for r in sample(i,kind,policy=model)]
        cases[kind]=rs
        print(kind,summarize(rs),flush=True)
    focus=sample(17,focal=True,policy=model)
    for r in focus:
        print(r['old'],r['new'],r['action'],round(r['predicted_delta'],2),r['delta'])
    path=OUTPUT
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(nodes=NAMES,horizon=HORIZON,train=train,held=cases,focus=focus),
                               ensure_ascii=False,indent=2),encoding='utf-8')

def rank_test():
    saved=json.loads(OUTPUT.read_text(encoding='utf-8'))
    model=fit(saved['train'])
    for r in saved['focus']:
        assert np.isclose(np.diff(model.q_values(state(r['x'])))[0],r['predicted_delta'])
    groups={}
    for kind,start in [('parity',600),('or_inner',700),('and_inner',800)]:
        rs=[r for i in range(start,start+48) for r in sample(i,kind,policy=model,ranked=True)]
        groups[kind]=rs
        print(kind,len(rs),'base',sum(sum(r['best']['hold']['hits']) for r in rs),
              'deltas',{k:sum(r[k]['delta'] for r in rs) for k in ('random','replay','best','alt_old','alt_new')},
              'learned',summarize([r['best'] for r in rs]),flush=True)
    focus=sample(17,policy=model,focal=True,ranked=True)[0]
    assert len(saved['focus'])==focus['options']
    print('diagnostic',[(k,focus[k]['old'],focus[k]['new'],focus[k]['delta']) for k in ('random','replay','best','alt_old','alt_new')])
    OUTPUT.with_name('node_rank.json').write_text(json.dumps(dict(groups=groups,focus=focus),
                                   ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    import sys
    rank_test() if '--rank' in sys.argv else run()
