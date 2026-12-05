# Meta-regime decision design

## Question

The recent work built a loop of **hypothesis -> counterfactual reasoning ->
proposal -> validation** over candidate policies. This note records what is
general in that loop, what is still specific to the episodic-survival control
stack, and the next direction.

The short answer:

- the four-layer structure is task-agnostic and reusable;
- the current reward (`frames`), arms (chained depths), and short-horizon
  rollout are survival/planner specific;
- the loop is **not** yet a proven general state-transition decision mechanism,
  because the arms are path-dependent policies rather than stationary actions.

## The four layers

| Layer | What it does | General? | Current binding |
| --- | --- | --- | --- |
| Hypothesis | propose candidate regimes/policies | yes | arms = chained hops/beam/risk_weight |
| Reasoning | shadow/counterfactual evaluation | structurally yes | env-copy short rollout; no long-horizon online-state model |
| Proposal | choose by expected utility / probability | yes | win-rate UCB over survival |
| Validation | realized or block feedback, strong update | yes | reward = `frames`; block mean |

None of the four layers contains a task name, benchmark geometry, or a
hard-coded transition type. The structure is a generic safe policy-selection
loop: candidate policies, a counterfactual evaluator, an expected-value or
probability rule, and realized feedback.

## Task-agnostic in structure, task-specific in semantics

Structurally the portfolio passes the usual guard: `core/legacy/planning/policy_portfolio.py`
contains no `flappy`, `pipe`, `gap`, `gravity`, or other task tokens, and the
arms are abstract `(hops, beam, risk_weight)` tuples.

Semantically it is still an episodic-survival controller:

- the reward is `frames` (episode length), which is not the objective of a text,
  classification, or non-survival transition task;
- the shadow rollout assumes `env.step / env.dead / env.t` and a cheap
  deep-copyable environment;
- the arms are chained-search depths, so another planner needs a different arm
  definition.

The accurate statement is therefore: **task-agnostic structure, task-specific
semantics (episodic survival control)**.

To make the claim formal, extend
`tests/test_stage_regime.py::test_module_is_task_agnostic` to cover
`core/legacy/planning/policy_portfolio.py` and the evaluator wiring.

## What the Flappy experiments showed

Per-seed means over `eval 200-299`, 100 episodes per seed:

| Config | seed 100 | seed 101 | seed 103 | seed 105 | 4-seed mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| default 0.65 | 2618.6 | 3404.2 | 2719.8 | 579.0 | 2330.4 |
| plain 0.15 | 4127.8 | 3099.5 | 619.2 | 2260.8 | 2526.8 |
| 0.15 + W20 | 3870.4 | 3481.0 | 3822.0 | 531.1 | 2926.1 |
| portfolio v2 | 4083.5 | 3893.3 | 1025.0 | 2254.5 | 2814.1 |
| block portfolio | 4083.5 | 3737.8 | 658.6 | 2254.5 | 2683.6 |
| per-config oracle | 4127.8 | 3893.3 | 3822.0 | 2260.8 | **3526.0** |

The portfolio captures a strong single arm (`t1`, 2x4 beam 6, risk_weight 0)
that beats the default on seeds 100/101/105. It fails on 103 because 103 needs
the opposite regime, and a mid-stream block cannot reach it.

### The path-dependence evidence

- Seed 103, episodes 31-40: conservative-from-start (`W20`) is
  `~4943` frames; plain early-adaptive is `~551`; switching to `stable` at
  episode 31 in the block portfolio gives only `400.6`. All three refit at
  episode 10 with gain `~1.0`, so the difference is not the world model.
- Seed 105: plain and `W20` refit at episode 15 with gain `~1.0` and nearly
  identical first ten episodes. They diverge at episodes 19-27: plain reaches
  `5000` at episode 27 while `W20` stays at `72-393`. The early adaptive
  episodes are a bootstrap for the online demand/regime state.
- Consequently `stable`'s `4943/2719` belongs to a conservative start and
  `t1`'s `4083/2254` belongs to an adaptive start. Arms are **policies with a
  history**, not stationary actions; a selector that switches mid-stream can
  only produce the mixed `400/733` states.

This is why the per-config oracle (`3526`) is not reachable by a mid-stream
bandit or block selector.

## Next direction: meta-regime

Do not add another mid-stream selector. Choose the regime at the start or
across independent instances.

### Route A: early-signal commit

Use the first 5-10 episodes to predict whether the seed belongs to the
conservative-plus-refit regime or the early-adaptive regime, then commit for
the rest of the run. Candidate signals, all already available without running
the other trajectory:

- conservative/adaptive survival trend over the first few episodes;
- whether the world refit is accepted and its held-out gain;
- stage-gate Wilson-LCB trajectory;
- demand/regime online update rate and coverage.

The early-signal test must not require executing the other trajectory;
otherwise it inherits the same path dependence.

### Route B: parallel-instance comparison

Run the conservative and adaptive regimes on separate instances/worlds and
compare their outcomes. The existing six-seed benchmark is a coarse version of
this. This is the fallback if Route A cannot separate 103 from 105 within
5-10 episodes.

### Acceptance

On seeds 100/101/103/105, approach the per-config oracle **3526**, against
2330 (default), 2926 (`0.15+W20`) and 2814 (portfolio v2). If a 5-10 episode
signal cannot tell 103 and 105 apart, accept cross-instance selection as the
only reliable route.

## Interfaces for a general mechanism

```python
class Policy:
    def act(state): ...
    def value(state): ...   # optional
    def risk(state): ...    # optional

class Outcome:
    utility: float          # task adapter maps reward -> scalar
    terminal: bool

class Counterfactual:
    def evaluate(policy, state, horizon) -> Distribution: ...

class Selector:
    def choose(distributions) -> Policy: ...  # EV / LCB / UCB / Bayes

class Feedback:
    def update(policy, realized: Outcome): ...
```

A task adapter supplies `env / planner / reward`; the mechanism itself keeps no
task vocabulary, geometry, or transition type.

## Open risks

- **Counterfactual validity**: a short env-copy rollout does not see the
  online demand/regime/refit evolution that decides the long-run regime.
- **Non-stationarity**: refit and online updates change an arm's value over
  the run; recent windows and block boundaries are only partial fixes.
- **Irreversible exploration**: a bad early regime can lock a seed (105 under
  `W20`), so a trial is not a free counterfactual.
- **Static guard**: passing a token scan is not evidence of cross-task
  generalization; the next test should run the same mechanism on a second
  environment (for example `DelayedCartPole`) with a different reward adapter.

## Current artefacts

- `core/legacy/planning/policy_portfolio.py`: block/portfolio selector.
- `probes/portfolio_summary.py`: per-seed means, arm survival and block
  sequence.
- `probes/audit_gate_dissect.py`: stage/audit gate timelines.
- `probes/delay_sweep_summary.py`, `probes/warmup_six_seed.py`: fixed-warmup
  controls.
- Commits: `b779d98` (portfolio v1), `fa68c10` (rollout and risk weights),
  `6b6c67d` (block selection), `3712622` (path-dependence evidence).
