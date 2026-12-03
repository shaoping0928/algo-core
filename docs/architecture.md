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
| `Transition` | `obs`, `action`, `next_obs`, `signal`, `episode`, `step`, `history` | one real interaction, before abstraction |
| `State` | `vector`, `info` | the single shared state `φ` |
| `StateTransition` | `state`, `action`, `next_state`, `signal`, `episode`, `step` | the same interaction after abstraction |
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
                next_obs, signal, done = env.step(action)
                memory.update(next_obs, signal)
                store Transition
    encoded = re-encode(transitions)          # replay memory per episode
    world.fit(encoded)
    value.fit(encoded)                        # + imagined rollouts (Dyna)
    metrics = evaluate(greedy policy)
```

Evaluation uses the greedy `PlannerPolicy`; collection uses the epsilon-greedy
wrapper.  The epsilon schedule (explore → exploit) is part of the loop, not a
separate data generator.

`System.encode_transitions` replays the encoder/memory per episode so the
training rows carry the same `φ` the collector produced; no cross-episode
leakage.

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
- `NullMemory` — zero-width belief;
- `RidgeWorldModel` — one-step ridge over `[state, action one-hot, 1]`;
- `MonteCarloValue` — linear pain/value field fitted to episode returns;
- `ScalarObjective` — `Σ γ^t (risk·pain − value)`;
- `RolloutPlanner` — exhaustive short-horizon rollout;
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

`PointMass` is the continuous counterpart (position observed, velocity hidden):
the window exposes the finite difference, and a quadratic value field can rank
braking actions.  The reference loop is not yet tuned on it; it is there to
exercise the same contract on a control task.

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
6.5e-4 after one round.  The control policy on the belief is not yet better
than the window reference; the next task is the value/feature scaling on the
belief state, not the filter itself.

Run:

```powershell
python -m unittest tests.test_architecture -v
python probes/architecture_smoke.py
python probes/architecture_memory_smoke.py
python probes/architecture_convergence.py
python probes/architecture_belief_smoke.py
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

- **Belief**: `Memory` can host a filter/recurrent state; the current reference
  uses a zero-width channel.
- **Node-intensity field**: the value should be a kernel/field over node
  intensities, `V(φ) = Σ_i w_i(φ) v_i`, so nodes remain the basis rather than
  the lookup key.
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
