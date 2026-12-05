# Architecture layer

This layer defines the **contracts and the closed loop** for the next version of
the system.  It is deliberately small and independent of the legacy modules: the
legacy stack can be wrapped into these interfaces one component at a time.

The design goal is to remove the failure mode found in the cross-task diagnosis:
the planner queries a value/hazard readout on **imagined** states, while the
readout is a table over **experienced** states.  The architecture fixes this by
making one state representation and one objective explicit, and by requiring the
value to be a field defined on that representation.

## 1. Data contracts

| type | fields | meaning |
| --- | --- | --- |
| `Signal` | `dopamine`, `pain`, `done` | the environment's feedback for one transition |
| `Transition` | `obs`, `action`, `next_obs`, `signal`, `episode`, `step`, `history`, `prediction_error` | one real interaction, before abstraction |
| `State` | `vector`, `info` | the single shared state `φ` |
| `StateTransition` | `state`, `action`, `next_state`, `signal`, `episode`, `step`, `prediction_error` | the same interaction after abstraction |
| `Plan` | `actions`, `states`, `cost`, `components` | a candidate plan and its predicted states |

`State` is a flat vector on purpose: every component must be able to name the
coordinates it reads and writes.  A component that needs its own private state
space must expose a projection into `φ`, or it is outside the loop.

## 2. Component contracts

| component | contract | notes |
| --- | --- | --- |
| `Environment` | `reset() -> obs`, `step(a) -> (obs, Signal, done)`, `obs_dim`, `action_space` | task adapter; owns no learning |
| `Encoder` | `dim`, `reset`, `encode(obs, history) -> State`, `observe`, `fit` | state abstraction; the only component that sees raw `obs` |
| `Memory` | `dim`, `reset`, `update(obs, signal)`, `vector() -> np.ndarray` | belief/working memory appended to `φ`; may be zero-width |
| `WorldModel` | `state_dim`, `fit(StateTransition[])`, `predict(State, a, history) -> State` | must consume and produce the same `φ` |
| `ValueModel` | `fit(real, imagined=())`, `intensities(State) -> (pain, value)` | a **field** over `φ`; must be finite on imagined states |
| `Objective` | `step_cost(pain, value, step)`, `score(Plan)` | the one scalar the planner minimises; weights may be learned |
| `Planner` | `plan(State, world, value, objective, action_space, history) -> Plan` | rolls the world model, scores with the value field |
| `BehaviorPolicy` | `act(State) -> action` | exploration for collection |

The key invariant is the order of the arguments: the planner receives the same
`State` type that the value model reads and the world model predicts.  There is
no separate "planning state" or "readout state".

## 3. The closed loop

```text
for round in rounds:
    behavior.epsilon = schedule(round)
    transitions = collect(policy)
        for each episode:
            obs = env.reset(); encoder.reset(); memory.reset()
            loop:
                state = encoder.encode(obs) + memory.vector()
                action = behavior.act(state)
                predicted = world.predict(state, action, history)
                next_obs, signal, done = env.step(action)
                memory.update(next_obs, signal)
                prediction_error = |obs(next) - predicted_observed|
                store Transition
    replay.extend(transitions)                # opt-in, whole episodes
    encoded = re-encode(replay)               # replay memory per episode
    world.fit(encoded)
    value.fit(encoded)                        # + imagined rollouts (Dyna)
    metrics = evaluate(greedy policy)
```

Evaluation uses the greedy `PlannerPolicy`; collection uses the epsilon-greedy
wrapper.  The epsilon schedule (explore → exploit) is part of the loop, not a
separate data generator.

`System.encode_transitions` replays the encoder/memory per episode so the
training rows carry the same `φ` the collector produced; no cross-episode
leakage.  With `replay_size > 0`, episode ids are global across rounds and the
buffer is trimmed at whole-episode boundaries, so a replay row never starts in
the middle of an episode.

## 4. Invariants

1. **One `φ`.**  Encoder, memory, world model, value and planner read/write the
   same `State` vector; the world model's output is directly consumable by the
   value model.
2. **No raw-observation shortcuts.**  Only the encoder sees `obs`; every other
   component sees `φ`.
3. **Value is a field.**  `intensities(φ)` must return finite values for any
   `φ`, including states the planner imagines.  A support lookup that returns
   a baseline for imagined states is a contract violation.
4. **Episode boundaries are explicit.**  Encoder/memory reset per episode; no
   state or value update crosses an episode.
5. **One objective.**  The planner minimises `Objective.step_cost`; no hidden
   lexicographic weights.  If multiple terms are needed, they are components of
   the same scalar (and can be learned).
6. **Exploration is in the loop.**  The behavior policy is a component, not an
   external data file.
7. **Imagined states are training data.**  `ValueModel.fit` accepts `imagined`
   transitions; Dyna/model-based value expansion is an intended extension, not
   an afterthought.

## 5. Reference implementation

`core/arch/reference.py` provides the minimal stack used by the tests:

- `IdentityEncoder` — state = observation;
- `NullMemory` / `WindowMemory` / `BeliefFilter` — zero-width, window and
  predict-correct belief channels;
- `RidgeWorldModel` — one-step ridge over `[state, action one-hot, 1]`, with
  an optional `T1` signal head over state/action interactions;
- `TerminationModel` — `Tk` risk heads for `done`/`pain`/`goal` within a set of
  horizons;
- `MonteCarloValue` — linear pain/value field fitted to episode returns;
- `FittedQ` — per-action Bellman backups with a target network, optional risk
  cost, normalisation and prediction-error weighting;
- `RBFFeatureMap` — local Gaussian basis over the shared state;
- `ScalarObjective` — `Σ γ^t (risk·pain − value)`;
- `RolloutPlanner` — exhaustive short-horizon rollout;
- `RiskAwareQPlanner` — Q prior plus one-step world lookahead and a predicted
  pain veto;
- `EpsilonGreedy` + `PlannerPolicy` — collection and greedy evaluation.

`core/arch/toy.py` contains `LineWalk`, a one-hot corridor with a goal and a
cliff and analytic values.  The tests verify the contracts and that the loop
recovers the analytic value field on this toy.

### Memory layer demo

`WindowMemory` appends the last ``k`` observations; `CueWalk` shows a cue for
one frame and hides it at the choice frame.  With `NullMemory` the two cues are
indistinguishable at the choice and the loop stays at chance (0.4-0.6
success); with `WindowMemory(3)` the cue is still in `φ` and the quadratic
value field learns the cue-side interaction (1.00 success, 0.00 pain).  This is
the first component in the new layer that changes *learnability* rather than
just accuracy: the state carries information the current observation does not.

`PointMass` is the continuous counterpart (position observed, velocity hidden).
The belief filter tracks the hidden velocity, but a global quadratic value field
does not turn that belief into braking: at high speed it extrapolates the value
of continuing to accelerate.  The local RBF basis and the lookahead planner
below are the first fix; the toy is also the regression case for the feature
stage.

### Convergence: fitted Q with a target network

The Monte-Carlo value is a policy evaluation of the behavior policy, not a
Bellman fixed point.  `FittedQ` adds the missing operator: per-action
least-squares backups to ``r + γ max_a' Q(φ', a')`` with a soft target network
and ridge.  On the analytic LineWalk (scalar state, quadratic features, 100
steps per round):

```text
round        0     1     2     3     4     5     6     7
RMSE      0.728 0.558 0.322 0.164 0.076 0.032 0.013 0.006
success   0.95  1.00  1.00  1.00  1.00  1.00  1.00  1.00
```

The one-hot state is a table in disguise and reaches 0 after one round.
Removing the target network and the ridge (``tau=1``, ridge 1e-4) makes the
same loop diverge (0.219 -> 75.7) and the success oscillate.  So the contracts
are not the issue: convergence needs a contraction-shaped operator and a
stabilised target; the reference now has both.

### Belief filter: predict-correct latent

`BeliefFilter` makes the latent a state variable rather than an appended
window.  The world model predicts the next latent, the finite difference of the
observed part gives an observation-based latent (``gain`` is the inverse time
step), and ``alpha`` blends the two.  `System` predicts before stepping,
corrects after the observation, and records the observation error on the
transition as the `prediction_error` feedback channel.

On PointMass (position observed, velocity hidden) the belief velocity tracks
the true velocity within 0.01-0.02 and the one-step prediction error falls to
6.5e-4 after one round.

### Belief control: local basis, risk and lookahead

The first belief-state controller used the same global quadratic basis as the
analytic walk.  It is accurate on the sweep through the origin but extrapolates
positively at high speed: at `p=+0.09, v=-1.3` it still prefers action `0`
(accelerate left) over action `2` (brake).  The missing piece is the **feature
stage**, not the filter.

`RBFFeatureMap` places Gaussian centers on observed states and uses the median
center distance as the width.  `FittedQ` accepts a feature map and adds three
opt-in feedback mechanisms:

- `risk_weight`: the Bellman reward is `dopamine - risk_weight * pain`, so a
  terminal pain is a negative target rather than an unpenalised `done`;
- `error_weighting`: Bellman rows are weighted by `1 / (1 + prediction_error)`,
  so a transition the world model could not predict contributes less to the
  value fit;
- `replay_size`: transitions accumulate across rounds (whole episodes only).

`RiskAwareQPlanner` adds the prediction/rule edge: it asks the world model for
the next state of each candidate action, blends the predicted Q with the Q
prior, and vetoes a candidate if the value field predicts pain above
`veto_threshold`.  It is opt-in; the default planner is still greedy `QPlanner`.

Paired 6-seed screen on PointMass (4 rounds x 300 steps, 20 evaluation worlds,
same budget, 3 actions, `gamma=0.99`):

| stack | return | pain | success |
| --- | --- | --- | --- |
| global quadratic | 4.77 | 0.33 | 0.00 |
| RBF basis | 11.27 | 0.00 | 0.17 |
| RBF + lookahead | 12.98 | 0.00 | 0.00 |

Both RBF stacks beat the quadratic stack on return in 6/6 seeds; pain falls
from 2/6 seeds to 0/6.  At `p=+0.09, v=-1.3` the learned Q now ranks the brake
action first (`[0.84, 1.25, 1.75]`) and the policy chooses action `2`; the
lookahead also corrects states where the one-step Q ranking is still wrong.

The remaining limitation is goal precision, not braking: the PointMass dense
reward pays for hovering near the origin, so the policy collects a high return
without entering the narrow `|p|<0.1, |v|<0.2` goal.  `success_rate` therefore
stays at 0-0.17.  Making termination an explicit value/rule target (or making
the toy's goal bonus dominate the dense reward) is the next environment/objective
question; it is not evidence that the belief or brake representation failed.

The prediction-error weighting is a real feedback hook but did not improve the
3-seed PointMass result (seed 0 collapsed to return 0), so it stays default-off.

### Termination and outcome heads (P1)

`RidgeWorldModel(outcomes=True)` adds a one-step (`T1`) signal head: it fits
`dopamine`, `pain` and `done` on state/action interaction features, with
positive terminal rows upweighted, and exposes
`predict_signal(state, action) -> Signal`.  `TerminationModel` adds the `Tk`
layer: for horizons `1, 2, 4, 8` it predicts whether `done`, `pain` or a
positive `goal` occurs within `k` steps under the behavior policy.

`RiskAwareQPlanner` reads the `T1` signal when available: predicted pain vetoes
the action, and a predicted positive `done` adds `goal_bonus`.  `FittedQ` has a
matching opt-in `goal_bonus` for the terminal reward.  Both default to off.

LineWalk (one-hot state, 3 rounds x 300 steps): `T1` terminal-class match is
`6/6` (cliff: pain/done=1; goal: dopamine/done=1; neutral states: 0).  `Tk`
gives done/pain ~`1` at the cliff action, goal ~`1` at the goal action, and at
a neutral action three steps from the cliff it predicts pain/done only at
`k=4` - the horizon sees the terminal that the one-step model cannot.

The PointMass goal limitation is the objective, not the outcome head.  An oracle
MPC using the true dense reward stops at `p=-0.10, v=0.00` at step 30, just
outside `|p|<0.1, |v|<0.2`: entering the goal would end the episode and lose
the remaining dense reward.  The learner-side `goal_bonus` can make positive
termination valuable, but a 3-seed PointMass screen remains at `0-0.17` success.
The next step is a goal-dominant toy or goal-directed exploration/competence
gating, not another readout.

Run:

```powershell
python -m unittest tests.test_architecture -v
python probes/architecture_smoke.py
python probes/architecture_memory_smoke.py
python probes/architecture_convergence.py
python probes/architecture_belief_smoke.py
python probes/architecture_belief_control.py --seeds 3
python probes/architecture_belief_control.py --seeds 6
python probes/architecture_outcome_smoke.py
```

## 6. Mapping from the legacy stack

| legacy | architecture contract | migration note |
| --- | --- | --- |
| `substrate_generic.collect` | `System.collect_round` | keep the adapter, move episode reset into the loop |
| prototypes + feature rules (`node_learning`, `node_features`) | `Encoder` | split the state key from the value read |
| `live_stage_memory`, `temporal_memory` | `Memory` | append belief vectors, not raw coordinates |
| `LinearObservationModel` | `WorldModel` | same ridge, now on `φ` |
| node value + feature cells + valence + hazard composition | `ValueModel` | one field over `φ`; cells become basis functions |
| `trajectory_search`, `chained_search` | `Planner` | keep the algorithms, replace the cost |
| `policy_result` cost terms | `Objective` | lexicographic weights become one explicit scalar |
| `learn_objective_weight` | `Objective.update` | learn weights from regret, not a ledger heuristic |

## 7. Intentionally missing (next layers)

- **Discrete rule transition**: the transition layer should be a discrete rule
  bank selected by the current state (micro frame features plus macro stage
  context) and the desired outcome.  Macro rules issue temporary requests to
  lower levels; stage and frame rules choose discrete rules to satisfy them.
  See [discrete-rule-transition.md](discrete-rule-transition.md).
- **Runtime wiring audit**: the current loop is still a batch
  `collect -> fit -> evaluate` loop, not the predictive-error trace loop in
  `docs/learning-alignment.md`.  See
  [runtime-wiring-audit.md](runtime-wiring-audit.md) for the stage-by-stage
  wiring gaps and the next coding phases.
- **Node-intensity field**: the value should be a kernel/field over node
  intensities, `V(φ) = Σ_i w_i(φ) v_i`, so nodes remain the basis rather than
  the lookup key.
- **Tk action-sequence model**: `TerminationModel` predicts `done`/`pain`/`goal`
  under the behavior policy and is now consumed by the opt-in multi-step
  `RiskAwareQPlanner`; a jump model conditioned on candidate action sequences is
  still missing.
- **Goal-directed exploration**: positive terminal outcomes are rare, and there
  is no count/uncertainty bonus yet; a narrow goal can remain unreachable before
  the value field propagates to it.
- **Dyna**: `ValueModel.fit(imagined=...)` is the hook; the planner's rollouts
  should become value targets.
- **Uncertainty**: `WorldModel` can expose an uncertainty; the planner can use
  it for optimism/robustness.
- **Learned objective**: `Objective` can expose `update(outcomes)` and learn
  the risk/value trade-off.

## 8. Convergence diagnostics

A single final score cannot distinguish "not converged", "converged to a bad
optimum" and "diverged".  The layer therefore ships a toy with analytic values:

- value RMSE against `LineWalk.analytic_values`;
- success/pain rates across rounds;
- policy gap (chosen action vs the optimal action) per state;
- value/return stability across rounds.

Every architecture change should be judged on these curves, not on one seed of
one task.
