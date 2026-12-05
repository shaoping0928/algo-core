# Cross-task generalization tests

## Decision

The same CLI already runs on `flappy`, `cartpole`, `mountaincar` and `seq64`
with no task-specific code path.  The **structure** transfers.  The **selection
objective** does not: the portfolio and adaptive controller both score episodes
with `frames`, which is the survival score only for Flappy and CartPole.  Until
the selector consumes a task-supplied utility, cross-task results are evidence
about the world model and planner, not about a general learning mechanism.

## Why a second task at all

Flappy-only results cannot separate three things:

1. a general transition/decision mechanism;
2. tuning that happens to fit one geometry and reward;
3. a world model that only predicts well on one observation stream.

The repository has three ready tasks with different relations to `frames`:

| task | dynamics | actions | objective | relation to `frames` |
| --- | --- | --- | --- | --- |
| Flappy | 1D gravity + pipes | 2 | survive, pass pipes | aligned |
| DelayedCartPole | nonlinear coupled ODE | 2 symmetric | balance | aligned |
| DelayedMountainCar | momentum + sparse goal | 3 | reach the goal | **anti-aligned**: a timeout scores higher than a goal |
| DelayedSymbolicSeq | discrete grammar | 64 | match the next token | **orthogonal**: every episode is exactly `cap` frames |
| DelayedTextCorpus | character stream | vocabulary | predict the next character | **orthogonal**: every episode is exactly `cap` characters |

`gym:<env_id>` is wired too, but `gymnasium` is not installed in this
environment, so it is not part of the current screen.

## Frame is the input clock

`frame` is the atomic transition, not a task vocabulary.  Each modality is
mapped to frames by an adapter:

| modality | one frame |
| --- | --- |
| control (Flappy/CartPole/MountainCar) | one `env.step` tick |
| text (`--env text:<path>`) | one character |
| symbolic sequence (`--env seq64`) | one token |
| video (not implemented) | one decoded video frame |
| Gymnasium (`--env gym:<id>`) | one wrapped env step |

Once the stream is in frames, `lag`, `horizon`, the stage windows and the
planner rollout are all measured in the same unit.  This is a **time-axis**
adapter and it is independent of the **objective-axis** adapter:

- time axis: what counts as one frame (`FrameAdapter`);
- objective axis: what an episode is worth (`UtilityAdapter`).

The cross-task failures below are mostly objective-axis failures, plus one
time-axis failure that is easy to miss: the default `--lag 3` makes the text
and 64-way sequence tasks predict three tokens ahead instead of one.  With
`--lag 0` both tasks learn (see below).

## Current evidence (2026-12-01)

### CartPole: structure runs, tuning does not transfer

DelayedCartPole, 3 seeds x 50 episodes (`eval 200-249`), `cap=500`, identical
training budget (`steps=5000`, `epochs=5`, `max_nodes=5000`):

| config | seed 100 | seed 101 | seed 103 | mean | vs 0.65 |
| --- | ---: | ---: | ---: | ---: | ---: |
| default `0.65` | 67.1 | 40.1 | 56.8 | **54.7** | - |
| plain `0.15` | 50.5 | 39.8 | 62.0 | 50.8 | 1/3 |
| `0.15 + W20` | 66.2 | 39.9 | 54.3 | 53.5 | 0/3 |
| block portfolio | 46.8 | 34.2 | 57.4 | 46.2 | 1/3 |
| adaptive `0.0` | 45.9 | 34.1 | 56.8 | 45.6 | 0/3 |
| uniform random | 19.6 | | | | |

On CartPole the **default 0.65 is the best configuration**, the opposite of the
Flappy pattern where 0.15/W20/portfolio win on some seeds.  The block portfolio
and forced `0.0` are the two worst variants.  Forcing the gate open (`0.0`) is
also worse than the default, so early adaptive is not a CartPole bootstrap the
way it is for Flappy seed 105.  The current meta-regime result is Flappy tuning,
not a transferable improvement.

The archived CartPole result `369.3` (`18x` random, 6 seeds x 50 worlds,
`cap=500`, `phase12_full_online`) is **not reproduced** by the current stack;
the best current run is `54.7`, and `meta_lcb=0.0` gives `45.6`.  The archive
does not include the exact command, so the difference needs a configuration
audit before it can be called a regression.

On the current code, the same nominal protocol (seed 100, 50 evaluation
worlds) gives `89.6` with the `search` decision and a `0.65` regime weight;
the first ten worlds give `93.5`, so the ten-world screen below is
representative for that seed.  `horizon 8/10/12` gives `99.9/93.5/103.6` and
`lag 0/2/3` gives `110.2/93.5/97.8`, so neither explains the older `54.7`.

### CartPole: variable physics (long-online protocol)

The archived CartPole numbers come from a **long-online** run, not from fitting
one model and scoring a handful of worlds.  `probes/cartpole_online_screen.py`
reproduces that protocol: chained adaptive search (chunk 2, hops 3, beam 4, max
hops 5, wide beam 6, meta LCB `0.65`) with the regime continuation updated every
two episodes (8 regimes, dwell 3, 6 stages, abstain LCB `0.45`), controllable
feature demand updated online (weight `0.10`, every 2 episodes, EMA `0.30`),
and a warm-up window.

Seed 100, 50 episodes, `cap=500`: mean `397.6`, median `500`, `33/50` capped,
post-warm-up `458.9`; the archive records `369.3`, median `477.5`, `140/300`
capped.  The shape matches.  At `cap=2000` with 60 episodes the same seed keeps
climbing: mean `902.9`, last ten `1194.0`, max `2000`.  Seed 101 plateaus near
`400` and seed 103 near `200`, so the long-online level is seed-dependent; the
`1996`/`2512` figures in the archive are the delayed-control (Flappy) benchmark,
not CartPole.

Variable physics uses the same adapter switch (`physics` / `eval_physics`,
`--cartpole-gravity` / `--cartpole-masspole`, `--eval-cartpole-*`): only the
evaluation adapter changes, the learner does not.

Six seeds, 50 episodes (50 worlds), `cap=500`, paired per episode:

| variant | seed-mean delta | se | seeds worse |
| --- | ---: | ---: | ---: |
| gravity x0.75 | +54.9 | 60.4 | 2/6 |
| gravity x1.25 | -12.7 | 63.8 | 4/6 |
| masspole x1.5 | +29.6 | 57.8 | 3/6 |

No shift produces a consistent direction: the seed spread is an order of
magnitude larger than the shift effect.  The per-seed deltas for gravity x1.25
run from `-196.6` (seed 105) to `+199.8` (seed 103).  The pattern is explained by
the nominal level: seeds already near the `500` cap (`383`, `442`, `433`) can
only lose, while seeds whose nominal policy fails (`128`, `127`) improve under
almost any change, including the pole-mass shift (`+299.2` on seed 102).  At
`cap=2000` with 60 episodes the same three seeds give `-612.9`, `+253.4` and
`+544.1` for gravity x1.25, i.e. the same seed-dominated picture with headroom.

So in the long-online protocol the online stage/regime/demand updates absorb the
physics shift to within seed variance.  The earlier **short-horizon** screen
(`probes/cartpole_physics_screen.py`: one fit, ten worlds, `search`, no online
updates) told a different story, with a `5/6` gravity-x1.25 degradation at
regime `0.65`; that protocol is not the archived one and its conclusions do not
transfer.

Two mechanism-level observations still hold:

- **bare chained without the online stack degenerates**: `hops=3/beam=4` and
  `hops=5/beam=6` both give `10.1` frames with action rate `0.0-0.22` (almost
  always action `0`).  The phase-12 stage value and online demand are what make
  the chained path balance, so enabling `--decision chained` alone is not
  enough.  The short screen therefore uses `search`, the long-online screen
  uses the full stack.
- **world variables do not add in long-online**: on the same protocol they are
  `+2.8` on nominal, `-19.9` on gravity x1.25 and `-20.5` on gravity x0.75,
  with only 1-2 of 6 seeds positive.  Their short-screen gain (`4/6`, `+4.2`
  mean) came from a protocol without online regime/demand updates.  They stay
  opt-in.

The online world-refit gate was also tested in the short screen: the default
`z=1.64` never accepts inside ten episodes even at a `4.3%` relative prediction
gain, and a relaxed gate (`z=0`, `min_frames=200`, gain `0.005`) refits (7.6% /
31.1%) without improving control (`58.6 -> 53.3`, `70.0 -> 70.8`).  Prediction
gain is not control gain.

### General learning: one stack, four adapters

The same trainer, evaluator and planner, with no task branch in the learner,
trained at increasing budgets on three structurally different adapters
(`probes/cross_task_learning_curve.py`).  Three seeds, ten evaluation worlds,
`epochs=5`, `max_nodes=5000`, `coverage=0.1`:

| task | metric | random | 1500 | 5000 | 10000 | 20000 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CartPole | survival frames | 15.4 | 106.4 | 126.5 | 112.6 | - |
| seq64 | matched tokens | 1.5 | 6.3 | 8.7 | - | 8.9 |
| text | matched characters | 16.2 | 136.6 | 211.7 | - | 226.6 |

Per-seed values:

- CartPole: `85.7/81.6/151.9` at 1500, `93.5/123.0/162.9` at 5000,
  `146.2/101.6/89.9` at 10000;
- seq64: `7.7/5.2/6.0`, `8.9/8.1/9.0`, `10.0/7.5/9.1`;
- text: `169.8/170.4/69.6`, `214.3/250.9/169.9`, `214.1/185.3/280.3`.

Every task is far above its random baseline at the smallest budget.  The
sequence and text tasks improve monotonically and then saturate; CartPole gains
from 1500 to 5000 and is flat at 10000 within the seed spread (the three seeds
move by tens of frames in opposite directions).  The decision mode is part of
the task adapter: CartPole (two actions) uses the frame MPC search, while the
64-way sequence and 256-way text use the chained beam, because an unpruned
search over those action spaces is pathological at low budgets (a 200-step
seq64 fit did not finish a single evaluation in minutes; the chained beam does
it in seconds and reaches the documented level).

The fourth adapter, the direct-torque pendulum below, adds a different physical
system: at 5000 steps it reaches `347.6` frames over six seeds against `58.0`
random, with `6/6` seeds far above baseline and two seeded runs at the cap.

The lag sweep was re-run after the `collect` fix: seq64 at lag 1/2/3 gives
`1.77/2.23/2.47` matched tokens and text gives `9.7/5.2/9.0` matched characters,
against `8.7/226.6` at lag 0 and random `1.5/16.2`.  Token prediction really
does require `lag=0` (the acting action must predict the next token, not one to
three tokens ahead); correcting the action history does not change that.

This probe also exposed a real robustness bug: `_transition_table` sized its
action counter from the actions observed so far, so a rare action first seen
later raised `IndexError` (seq64 at 200 steps: action `63` against a `62`-wide
counter).  The counter now grows to the observed maximum
(`test_action_beyond_inferred_space_grows_the_counter`).

### A new task: direct-torque pendulum

`--env pendulum` is a fourth adapter, written after the screens above and never
tuned against the learner: one rotational degree of freedom driven by three
torque levels (`-3`, `0`, `+3`), the angle measured from upright, 3D
observation `[theta, theta_dot, alive_clock]`, `dt=0.02`, a `0.6` rad dead
band, `cap=400` and the same configurable action delay.

Reference levels on ten worlds: random `58.0`, zero torque `63.8`, and a
hand-written bang-bang controller reaches `400/400` on all ten, so the task is
controllable and the failure signal is unambiguous.

Same stack, 5000 training steps, `lag=1`, `horizon=8`, six seeds, ten worlds
each (after the `collect` fix below):

| seed | frames (mean of ten worlds) |
| --- | ---: |
| 100 | 342.7 |
| 101 | 400.0 |
| 102 | 400.0 |
| 103 | 370.8 |
| 104 | 295.2 |
| 105 | 277.0 |
| **mean** | **347.6** |

`6/6` seeds are far above the passive baseline and two reach the cap.  Before
the fix the same task was measured at 7000 steps and only `5/6` seeds learned,
with one at random level; that table is kept in the git history, not repeated
here.

The 7000-to-8000 collapse was traced to the shared data path, not to the
pendulum or the value readout.  `collect` built the world model's action
history from `lp.hist`, which `LayerPair.observe` only maintains for two-action
environments; with three or more actions the delayed slots stayed at zero, so
at `lag >= 1` the world model never saw the acting action.  On the pendulum the
correlation between `history[lag]` and the change in `theta_dot` was `-0.015`
and the fitted action coefficients were `~0.0002`, against CartPole's `0.39`.
The planner feeds the true prefix, so the failure presented as a constant-action
tie-break and looked like a value-readout problem.

The fix keeps an explicit per-episode queue of issued actions.  The same
`history` feeds `_encoded_pending`, so the stage/regime readouts had also been
reading zeroed pending actions for these tasks.  The two-action path is
unchanged (CartPole action weights `-0.5827` versus `-0.58252`) and `lag=0`
tasks are untouched.  After the fix the correlation is `0.768`, the
action coefficient `0.06`, and the collapse disappears: seed 100 at
5000/7000/8000/10000 steps gives `209/400/400`, `209/177/211`, `214/226/96`
and `201/149/168`.  The six-seed table above was measured before the fix and is
being re-run; the pre-fix numbers are kept only to document the failure mode.

### Memory: cue -> delay -> response

The `memory` adapter tests the memory pillar directly.  A trial shows a cue for
one frame, hides it for `delay=3` frames, asks the agent to reproduce it with
the action, and then shows a result frame carrying the old cue and the issued
action.  `memory_visible` keeps the cue on every frame as the no-memory
control.  An episode is 120 frames (20 trials) and the score is the number of
correct reproductions.

Reference levels: a scripted oracle scores `20/20`, random actions `5.8/20`, and
answering one fixed cue `5/20`.

Same stack, 5000 steps, chained beam, three seeds and five worlds:

| variant | passes | random |
| --- | ---: | ---: |
| `memory_visible` (control) | 4.93 | 5.8 |
| `memory` (cue hidden) | 4.80 | 5.8 |

Both variants sit at chance.  Replaying an episode shows the policy answers
action `0` for every cue (one exception in twenty trials), so it never uses the
visible cue.  Diagnostics at a response state:

- the learned value readout does rank the correct action slightly higher
  (`2.31` versus `2.08` dopamine), but the planner's first objective is the
  learned risk (`pain 0.29` for action `0` versus `0.36` for the correct
  action), so action `0` wins lexicographically;
- setting `risk_weight=0` and using an exhaustive one-step search lifts the
  control to `8.2/20`, still far from `20/20`; two-step search gives `5.7`;
- disabling the value weight, curiosity and the action-edge term, or enabling
  `action_edge_weight` up to `1.0`, does not change the result.

The negative result isolates two missing pieces rather than a task bug (the
oracle and random baselines behave correctly):

1. **working memory** — during the delay every cue leaves the observation
   identical, and the node state is a function of the current observation, so
   the hidden variant cannot be solved by construction;
2. **action-outcome readout** — the planner scores the *next state's* value,
   but the answer's reward is in the transition, not in the next state's
   return-to-go; with the visible cue the control still fails.

Enabling the stage memory and the stage-tree value does not change either
number.  On this task the fitted predictive stage tree collapses to a single
root (`1` node), so `make_stage_tree_value` returns the neutral `0.5` for every
endpoint and the term cannot discriminate candidates.  The compression tree
exists and is the right abstraction: it distils multi-frame spans into parent
nodes that keep entry/mean/delta states and key-information slots, with a
top-down confidence-gated attention in the language path.  In the control path
it is (a) fitted offline from the training stream, (b) described by a 32-frame
mean/recent window, so a one-frame cue averages to roughly `0.04` and the
monotone clock dominates, and (c) consumed only as an endpoint stage value,
not as a live per-decision memory channel.  Making it a working memory means
building it online per episode and feeding the attended parent summary (or its
slots) into the frame-level decision.

That online stage memory is now `core/legacy/memory/live_stage_memory.py`: it keeps an
open stage (entry, running mean, length), closes it when the observation
changes sharply relative to its long-run per-dimension scale, and appends the
open entry plus the recent closed-node entries and means to the observation
(`--live-memory-nodes`, `--live-memory-threshold`).  A replay of the memory
task confirms the cue is now present in the observation during the hidden
frames (the cue frame closes into a node and stays readable through the
three-frame delay with two recent nodes).

Even so, the score does not move: `memory_visible` `4.8/5.2/5.0` and `memory`
`5.4/4.8/4.6` over seeds 100/101/103 (five worlds each), against random `5.8`
and oracle `20`.  With the cue available in the state, the decision layer is
the binding constraint: the planner's step score is risk-first and has no
immediate-reward term, so it cannot convert a state feature into an action
choice on a reward-only task.

The value-readout diagnosis (`probes/value_readout_diagnosis.py`) explains why
adding that term is not enough:

- on the memory task the value readout has **zero support** on the predicted
  next states (`0/80` with the cells readout, `0/80` with association, and
  `0/80` with and without the live memory channels), so `trust = 0` and the
  value term is structurally inert;
- CartPole has support (`12/38` nonzero, mean `44`) but its **one-step** value
  spread is `0.0000`, because the planner there relies on the ten-step endpoint;
- the action-edge Q table *does* have coverage (565 nodes x 4 actions,
  `2029/2260` nonzero, `q_pain` in `0..2.59`), but its original read assumes a
  pending action column and therefore returns zeros at `lag = 0`.  An explicit
  action read (`action_edge_q_states`) was added and used as the outcome term,
  and it makes the task *worse* (`6/4/7` versus `8/9/6`): at a cue-2 response
  state the table's row is `[2.06, 1.68, 1.25, 0.76]`, so it favours action `3`
  over the correct action `2`.  The `(node, action)` resolution is too coarse
  for this task.

So the current value evidence is either absent (predicted states, cells) or too
coarse (action-edge Q), and the next step is a finer state-action outcome
readout rather than more search tuning.  A first attempt at reading the Q table
with the existing k-nearest-neighbour soft weights instead of the single
nearest prototype also fails (`3/4/8` on the visible control and `3/4/7` on the
hidden variant, against `8/9/6` for the valence outcome): the neighbours mix
different cues, so the averaged action values still do not separate the
answers.

The interaction experiment closes that line.  `pairwise_features` expands every
observation with coordinate differences, so `cue_i - last_action_i = 0` marks a
match, but the expansion is applied only in the value-cell readout
(`node_readout`), not in the prototype space `_nearest` uses to key the Q table.
Full 2x2 grid at 3000 steps, beam 8, three worlds:

| variant | valence outcome | action-edge Q outcome |
| --- | ---: | ---: |
| visible, pairwise | 5/9/8 | 3/4/5 |
| visible, no pairwise | 8/9/6 | 3/4/8 |
| hidden, pairwise | 9/6/6 | 2/5/7 |
| hidden, no pairwise | 9/6/6 | 3/5/7 |

Pairwise features do not move the result (identical hidden numbers), and the Q
outcome is consistently worse than the valence outcome.  The bottleneck is the
state-action resolution itself: prototypes merge different cues, and the value
cells have no support on the planner's predicted states.  The default stack is
unchanged: `--outcome-weight`, `--action-edge-weight` and
`--pairwise-features` are all opt-in and zero.

### MountainCar: `frames` rewards the wrong behaviour

DelayedMountainCar, seed 100, 10 episodes, `cap=200`:

| policy | frames | capped | goal reaches |
| --- | ---: | ---: | ---: |
| current stack (`0.0` adaptive) | 200.0 | 10/10 | 0 |
| uniform random | 200.0 | 200/200 | 0 |

The environment terminates on the goal, so `frames` is maximised by **not**
reaching it.  Both the model and random run to the timeout.  This is a direct
demonstration that the episode score used by the selector is task-bound.

### MountainCar diagnosis: the goal is reachable but never sampled

Before treating MountainCar as a planner failure, check the two halves
separately:

| check | result |
| --- | --- |
| random policy, 200 episodes | 0 goals, every episode 200 frames |
| energy-pumping heuristic (push with velocity), 200 episodes | **200/200 goals**, mean 121.6 frames, min 88 |
| same heuristic, action lag 0/1/2/3/5 | 100/100, 99/100, 100/100, 100/100, 100/100 |
| training stream `collect(5000 steps, coverage 0.0)` | **0 goal transitions** |
| training stream `collect(5000 steps, coverage 0.1)` | **0 goal transitions** |
| training stream `collect(5000 steps, coverage 0.3)` | **0 goal transitions** |

So the environment is solvable and lag-tolerant, but the behaviour stream never
enters the goal region, so the world/value/planner never receives a positive
goal label.  The `frames` selector then scores the timeout as the best outcome.
MountainCar has three separate blockers: **coverage** (the stream never sees the
goal), **utility** (`frames` rewards the timeout), and **planner depth** (the
chained search sees at most 10 frames while the solution needs ~122).

### Behaviour diagnosis: the policy is a left-only limit cycle

`probes/mountaincar_swing_diagnosis.py`, seed 100, evaluation world 200,
`cap=200`:

| policy | goals | position range | peak speed | velocity sign changes | action reversals | action 0/1/2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| learned | 0 | 0.53 | 0.021 | 5 | **0** | **199/1/0** |
| pump reference | 1 | 1.43 | 0.046 | 2 | 1 | 42/0/47 |
| random | 0 | 0.60 | 0.029 | 6 | 74 | 74/64/62 |

The learned trace cycles `-0.41 -> -0.60 -> -0.89 -> -0.91 -> -0.63 -> -0.41`
with action `0` throughout.  It builds a left-valley limit cycle but never
pushes right, so it cannot climb the right hill.  The pump policy alternates
42 left / 47 right and reaches the goal in 89 frames.

The bias is not removed by the obvious signals:

| condition | action 0/1/2 | goals |
| --- | ---: | ---: |
| baseline | 199/1/0 | 0 |
| demo 2000 (17 goal transitions) | 197/2/1 | 0 |
| progress shaping 0.5 | 197/3/0 | 0 |
| `risk_weight=0.0` (t1 arm) | 200/0/0 | 0 |
| demo 2000 x10 (170 goals) + normal 5000 | 200/0/0 | 0 |
| demo 5000 only (41 goals) + normal 500 | 200/0/0 | 0 |
| forced right queue (first 3 actions) | 197/0/3 | 0 |

So the system has **not** learned the left-right pump.  Goal demonstrations,
dense progress feedback, removing the risk term, oversampling the demo to 80%
of the training rows, and even priming the action queue with right pushes all
leave the policy in the left cycle.  The demonstrations are **observed but not
used as a behavioural prior**: the planner's candidate ranking still puts
action 0 first at every state.

The next attempt should use the demonstration as a **prior/guidance**, not as
more rows: learn a state-conditioned action distribution from the demo and add
it to the planner's candidate score (or inject the demonstrated action into the
beam), with the world/value still validating.  A stage-level rightward option
is the alternative.  More data or more value weight on the same frame-level
candidates cannot create the missing direction.

### The world model predicts the reverse push; the value does not price it

`probes/mountaincar_reverse_push.py`, lag-0 counterfactual, action 0 (left) vs
2 (right):

| velocity | action | predicted dx/dv | true dx/dv | value (cells) | pain | support |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| v>0 | 0 | +0.009 / +0.001 | +0.009 / +0.001 | 4.202 | 0.000 | 0 |
| v>0 | 2 | +0.011 / +0.003 | +0.011 / +0.003 | 4.202 | 0.000 | 0 |
| v<0 | 0 | -0.007 / -0.001 | -0.007 / -0.002 | 4.202 | 0.000 | 0 |
| v<0 | 2 | -0.005 / +0.001 | -0.005 / +0.000 | 4.202 | 0.000 | 0 |

The world model reproduces the one-step effect of both actions, including the
reverse push that builds momentum.  The value readout does not:

- `cells`: **support 0** on every state/action, so the read is the global
  baseline `4.202`;
- `association`: support is nonzero (11-224), but the value is **saturated at
  `1.000`** for every state/action;
- `pain` is `0.000` for every state/action.

With a flat value and flat risk, every candidate ties and the planner falls
back to action `0`.  The missing link is therefore **value/risk pricing**, not
the transition model, the demonstration data or the search depth.  The next
diagnostic is the label side: check whether the goal returns ever reach the
value labels and whether the feature cells cover the MountainCar states.

### Phase demo: the two transitions exist, and return-to-go prices them

`probes/mountaincar_phase_demo.py` splits the pump into the two phases:

| phase | time | position | velocity | action |
| --- | ---: | ---: | ---: | ---: |
| start | 0 | -0.410 | 0.0000 | 0 (away) |
| left extreme | 40 | -0.945 | -0.0001 | 0 |
| first right | 41 | -0.944 | +0.0013 | 2 (return) |
| goal | 86 | +0.496 | +0.0264 | 2 |

Both transitions are present in the learned model: at the start action 0
predicts `-0.001 / -0.001` (true `-0.002 / -0.002`), and at the left extreme
action 2 predicts `+0.003 / +0.003` (true `+0.003 / +0.003`).  A full world
rollout also separates them: pump reaches `x=+0.32`, all-left stays at
`x=-0.41`.

The demo return-to-go already contains the needed gradient:

| phase | return-to-go | current value | support |
| --- | ---: | ---: | ---: |
| start | +3.635 | +4.202 | 0 |
| left extreme | **+5.928** | +4.202 | 0 |
| first right | +5.998 | +4.202 | 0 |

Moving away from the goal raises the potential because the car has stored
reverse momentum and is closer in time to the goal.  The current value is flat
and cannot represent that.

Using the demo return-to-go as a k-NN potential (position/velocity only) gives:

| potential weight | goals (5 worlds) | position range | action 0/1/2 |
| ---: | ---: | --- | ---: |
| 0.0 | 0/5 | -0.95..-0.41 | 1000/0/0 |
| 0.2 | **3/5** | -1.20..+0.49 | 429/165/339 |
| 0.5 | 2/5 | -1.20..+0.50 | 478/166/309 |

So the system does learn the away-then-return behaviour once the demonstration
prices the reverse move.  The next step is to make the potential general
(full observation or learned latent, no hardcoded dimensions), put it behind a
flag, and validate it on the other tasks without the MountainCar geometry.

The potential is now `core/legacy/planning/demo_potential.py` with a
`--demo-potential-weight` flag (requires `seed_transitions`; `k=5`,
`gamma=0.99`).  It drops dimensions that are monotone across episodes (the
alive clock), standardizes the rest, and reads the discounted return-to-go by
k-nearest neighbours.  Nothing in the module names a task or a geometry.

The potential consumes only `obs`, `signals` and `episode`: stripping the
actions and `next_obs` from the demonstration leaves it bit-identical
(`max_abs_diff=0`, `test_actions_are_not_needed`).  It is therefore a passive
**offline observation + valence** reader.  The world model still consumes the
action-conditioned transitions; the demo can supply both, but only the
potential is action-free.

An ablation fits the world model **without** the demo actions (the potential
still comes from the full demo; the dynamics come only from the normal 5k
exploration stream):

| condition | seed 100 | seed 101 |
| --- | ---: | ---: |
| full demo (world + potential) | 5/5 | 5/5 |
| potential only (world without demo actions) | 5/5 | 4/5 |

So the demo's action channel is largely redundant with ordinary interaction in
this task; the irreplaceable demo content is the **valence/return-to-go**.  The
world model still needs action-conditioned transitions from somewhere: with no
action-labeled stream at all it could only learn a passive `P(s'|s)` and could
not answer “what happens if I take action a”.  This separation matters for a
later video/log adapter: the value side can watch, while the dynamics side
gets actions from the agent's own interaction or an action-labeled stream.

A compact analogy:

| input channel | analogy | trains |
| --- | --- | --- |
| `obs` | screen | state representation, passive `P(s'\|s)` |
| `obs + valence` | screen + score | potential (what is worth reaching) |
| `obs + valence + action` | screen + score + demonstrator controls | potential + action-conditioned dynamics |
| demo `obs + valence` + own `action` | watch, then practise with own controls | potential from the demo, dynamics from interaction |

Potential-only is therefore “watch the screen and score, practise the controls
yourself”; the full demo is “watch the screen, score and controls”.  A pure
video without score has no return-to-go; a pure video without actions cannot
teach counterfactual dynamics.

This is formalised as a two-stage teaching mode.  `--demo-potential-only`
takes the demonstration for the potential only and leaves the world model to
the normal action stream; without it the demo also trains the dynamics.  The
two stages are:

1. **watch** `obs + valence` -> `Φ(s)` (action-free);
2. **practise** `obs + action + next_obs` -> action-conditioned dynamics.

The full demo pre-learns both; potential-only pre-learns stage 1 and acquires
stage 2 by interaction.  The six-seed lag-0 ablation is:

| condition | seed means | total |
| --- | --- | ---: |
| full demo | 5/5 on all six seeds | **30/30** |
| potential-only | 5, 4, 5, 3, 3, 4 | **24/30** |

All six potential-only seeds still reach the goal, with the same away/return
pattern.  Watching the screen and score captures most of the behaviour; the
demonstrator's controls add a modest margin, so the valence is the
irreplaceable part.  The remaining generality gap is acquiring a
valence-labelled trajectory without a scripted pump.

Three-seed screen (seeds 100/101/103, five evaluation worlds each, lag 0,
5k training): weight 0 gives `0/5` goals on every seed and 989-1000 left
actions; weight 0.2 gives **15/15 goals**, with 201/227/289 left and
300/307/320 right actions and position ranges `-1.20..+0.50`.

At lag 2 the swing still appears but the 200-frame cap truncates it: seed 100
`1/5`, 101 `1/5`, 103 `0/5`.  With `cap=400` the same potential reached
**13/15** pre-fix (seed 100 `4/5`, 101 `5/5`, 103 `4/5`) and **15/15** after
the `collect` action-history fix, with ranges `-1.20..+0.50`.  The action delay
is not the failure; the evaluation window was.

The six-seed lag-0 confirmation is complete: seeds 100-105, five evaluation
worlds each.  Weight 0 gives **0/30** goals and 989-1000 left actions; weight
0.2 gives **30/30 goals**, frames 112-141, 215-289 left and 280-320 right
actions, position ranges `-1.20..+0.50`.

The lag-2 `cap=400` six-seed confirmation originally gave **26/30 goals**
(seed 100 `4/5`, 101 `5/5`, 102 `5/5`, 103 `4/5`, 104 `5/5`, 105 `3/5`), all
six seeds positive, with frames 155-305 and left/right actions in the same
away/return pattern.  After the `collect` action-history fix (see the pendulum
section) the same protocol gives **30/30 goals** with frames `103-148`: the
lag-2 world model now sees the acting action, and the three pre-fix misses
disappear.  The lag-1 check is also `15/15` (seeds 100/101/103).
The demonstration potential therefore works with and without action delay; the
remaining generality gap is **demo acquisition**, not the potential or the
world model.

## MountainCar verification plan

### Stage 1: mechanism validation (seeded coverage)

Inject a small number of goal-reaching transitions into the training stream
(a controlled demonstration, not part of the learner), then run the unchanged
stack.  Questions:

1. Does the world/value learn a gradient toward the goal from a handful of
   positive transitions?
2. Does the planner reach the goal with `horizon` 10/20/40?
3. Does `--portfolio-reward return` prefer a goal-reaching arm while `frames`
   prefers the timeout?

Acceptance for Stage 1: at least one goal in 20 evaluation episodes on seed
100; the `return` selector's chosen arm has a higher goal rate than the
`frames` arm; Flappy and CartPole results unchanged.

#### Stage 1 result (2026-12-01): goal data alone is not enough

| condition | demo goal transitions | eval goals |
| --- | ---: | ---: |
| no demo, `frames` | 0 | 0/20 |
| demo 1000 + normal 5000 | 9 | 0/20 |
| demo 5000 + normal 500 | 41 | 0/20 |
| demo 2000, value weight 0.5, trust 20 | 17 | 0/20 |

The world model is not the blocker: on goal-adjacent demo rows it predicts the
next position to within `0.003` (`0.501` predicted vs `0.504` actual at the
goal step).  The value readout does learn a small gradient (pre-goal feature
value `8.06-8.30` vs start `7.14`), but it is too shallow to matter at the
default plan depth.

#### Planner depth: `--horizon` is not used by `--decision chained`

The chained decision path calls `adaptive_chained_result` /
`chained_shallow_result` with `chunk_size` and `hops`; it never reads
`horizon`.  The default `chunk_size=2, hops=3, max_hops=5` therefore searches
at most `10` frames.  The energy-pumping trajectory needs `~122` frames.  A
10-frame planner cannot prefer the first left push that only pays off 100+
frames later, no matter how good the value head is.  The next test is a
long-chain planner (`chunk_size=10, max_hops=15` -> 150 frames) on the same
seeded data; if that reaches the goal, the first blocker is planner depth, and
exploration/coverage remains a separate Stage 2 problem.

`chunk_size` is **not** a horizon knob: `chained_shallow_result` enumerates
every action inside a chunk and prunes only at hop boundaries, so a chunk of
`20` with 3 actions expands to `3^20` candidates and OOMs (12.8 GiB requested).
The depth knob is `hops` / `max_hops` with a small chunk (`2`).

#### Feedback is sparse; progress shaping changes the return but not the depth

The current MountainCar feedback has no proximity gradient: `dopamine=10` only
on the goal, `pain=1.0` on timeout, and `pain=0.01` on every ordinary step.  A
diagnostic `--mountaincar-progress` adapter adds a dense bonus proportional to
the normalized position (task-specific, for hypothesis testing only):

| feedback | goal | frames | return |
| --- | ---: | ---: | ---: |
| sparse (baseline) | 0/10 | 200.0 | -2.99 |
| progress 0.5, no demo | 0/10 | 200.0 | **+33.79** |
| progress 0.5, demo | 0/10 | 200.0 | **+35.86** |

The learner immediately consumes the dense signal (return changes from -2.99 to
+33.8), so the sparse feedback is a real blocker.  But the default 10-frame
planner still cannot complete the swing-up, so feedback and depth are separate
problems.  The proper task-agnostic version is potential-based shaping
`r' = r + gamma*Phi(s') - Phi(s)` with `Phi` learned from terminal success or a
goal-distance model, not a hard-coded position.

### Stage 2: remove the demonstration

A hand-coded pump policy is task-specific and cannot be the final mechanism.
Replace the seed with a task-agnostic exploration rule and repeat Stage 1:

- count-based novelty over observation buckets (already the `coverage` idea,
  but with a goal-ward intrinsic bonus rather than action-count balancing);
- ensemble/world-model disagreement;
- reverse curriculum: start episodes closer to the goal and move the start
  state back as success becomes reliable (uses only `passed`/valence, not
  MountainCar geometry);
- hindsight relabelling: treat reached states as achieved goals and learn a
  goal-conditioned value.

### Stage 3: confirm

3-seed screen, then 6-seed confirmation; keep the default Flappy stack
bit-identical and report MountainCar goal rate separately from `frames`.


### Symbolic sequence: `frames` is constant, but frame alignment decides learning

DelayedSymbolicSeq (vocab 64), seed 100, 10 episodes, `cap=120`:

| policy | action lag | frames | matched tokens |
| --- | ---: | ---: | ---: |
| current stack (`0.0` adaptive) | 3 | 120.0 | 1.9 |
| current stack (`0.0` adaptive) | **0** | 120.0 | **8.9** (3-15) |
| uniform random | - | 120.0 | 1.93 |

Every episode is exactly `cap` frames, so `frames` still cannot rank arms.
With the default `--lag 3` the planner matches at chance.  With `--lag 0` the
same planner reaches `8.9/120` (`7.4%`) against `1.93` random (`1.6%`), so the
earlier "64-way action space is hopeless" reading was wrong: the dominant
problem was a **frame-axis misalignment** (predicting three tokens ahead),
not the action count.

### Text: one character per frame

`--env text:<path>` reads a bounded corpus slice and emits one character per
step (`core/legacy/env/text_corpus_env.py::make_text_corpus_factory`).  On a 400-char
slice with 23 distinct characters, seed 100, 3 episodes, `cap=400`:

| action lag | frames | matched characters | rate |
| --- | ---: | ---: | ---: |
| 3 (CLI default) | 400 | 0-1 | ~0% |
| **0** | 400 | **168-172** | **42-43%** |
| uniform random | - | 16.8 | 4.2% |

Again the same stack learns once the frame clock is aligned; the delayed
version is a harder task, not a broken adapter.  The text adapter is the
concrete demonstration that "one character = one frame" is enough to reuse the
control loop, `lag`, `horizon` and the stage windows without change.  A video
adapter would follow the same contract with one decoded frame per step; it is
not implemented yet.

## What this says about "general learning ability"

- **Structure: task-agnostic.**  One CLI, one trainer/evaluator, no task branch
  in the loop.  `policy_portfolio.py` now passes the identifier guard, and the
  stage modules were already clean.
- **Semantics: the selector can now take a task utility, but the default is
  still survival.**  The report rows now carry `episode_return`
  (`sum(dopamine - pain)`), and `--portfolio-reward return` makes
  `PolicyPortfolio.record_episode` rank arms by that value instead of
  `frames`.  The default stays `frames` for backward compatibility, and the
  adaptive controller's audit baseline still uses frames.
- **Frame alignment is first-order.**  Text and the 64-way sequence task were
  at chance under the default `--lag 3`; with `--lag 0` they reach 42-43% and
  7.4% against 4.2% and 1.6% random.  The frame clock is the right abstraction;
  a wrong lag setting can look like a modality failure.
- **Learning: MountainCar is still unsolved.**  Even with `--horizon 20` and
  `--lag 2`, the planner reaches zero goals; the 200-frame timeout is the only
  behaviour the utility can score.  This looks like a genuine long-horizon
  exploration problem (momentum accumulation), not a selector problem.
- **Static debt found by the wider scan.**  `core/legacy/planning/substrate_value.py`
  still contains Flappy event features (`pipe_dx`, `gap_dy`, `near_pipe`).  The
  guard now covers `policy_portfolio.py` only, with this file tracked as
  separate cross-task debt rather than silently excluded.

## Memory compression tree and long-range transitions: audit

The control runner fits both objects, but neither is in the decision loop.  The
audit (`probes/stage_memory_audit.py`, MountainCar, 5,000 rows, `cap=200`,
`stage_memory=True`) shows:

| object | built? | shape | read by planner? |
| --- | --- | --- | --- |
| `PredictiveStageTree` | only with `--stage-memory` | 5k rows: 5 types/5 roots, `max_level=0`; **20k rows: 6 types, 8 nodes, 2 merges, 4 roots, `max_level=1`, support 346** | **no** |
| `StageExperience` | with `--stage-memory` | 5k: 25 episodes/84 stages/59 transitions; **20k: 100 episodes/425 stages/325 transitions** | diagnostics only |
| `MultiViewTransitionModel` | every run | 5k: 199 edges; **20k: 386 edges, radius 0.76**; window 1 supported, windows 4/8/16 still `unknown=1.0` | **no** |
| `RegimeContinuation` (`survival_tree`) | `regime_value_weight > 0` | 14 regimes, 80/80 decisions active | yes, via `stage_value` |

The data threshold matters: the tree is flat at 5,000 rows and first merges at
20,000 rows (2 merges, one parent level).  The long-range kernel does **not**
improve with the same data: it remains a one-step kernel, and composed 4/8/16
queries are still all `UNKNOWN`.  Raw prototype states are too fine for
long-range composition.

A coarse root-level kernel was the next test (`node_map` from prototypes to
tree roots, 20k rows):

| kernel | rows covered | edges | window 1 | windows 4/8/16 |
| --- | ---: | ---: | --- | --- |
| prototype | 20,000 | 386 | supported | `unknown=1.0` |
| root | 6,602 | 4 | supported, 4 targets | **`unknown=0.975`** |

The root abstraction only covers a third of the rows and produces four edges;
97.5% of the composed mass is still unsupported.  The empirical kernel is not
a viable long-range substrate on this task, even after coarsening.

The tree's own successor profiles are different.  Composing
`_Profile.outcomes` from a keyed stage, 1,000 rows:

| horizon (stages) | unknown | terminal | support | paths |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.000 | 0.333 | 6.0 | 2 |
| 4 | 0.292 | 0.625 | 11.2 | 2 |
| 8 | 0.331 | 0.664 | 12.0 | 2 |
| 16 | 0.333 | 0.667 | 12.0 | 2 |

At 20,000 rows the same composition is fully supported:

| horizon (stages) | unknown | terminal | support | paths |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.000 | 0.068 | 118.0 | 4 |
| 4 | 0.000 | 0.326 | 355.8 | 5 |
| 8 | 0.000 | 0.558 | 561.7 | 5 |
| 16 | 0.000 | 0.808 | 785.6 | 5 |

The stage chain keeps **100% of its mass supported** at 8-16 stages and the
terminal probability rises monotonically to 0.808, whereas the prototype
kernel has 0% support at the same horizons.  The tree is the first substrate
that actually composes over long horizons.

### First wiring: static root feedback is inert

`--stage-tree-value-weight` now maps a final plan state through the resolver
to its tree root and uses `1 - dopamine/(dopamine+pain)` as a penalty.  On
20k MountainCar rows, 10 episodes, the static root value made no difference:

| weight | goals | frames | return |
| ---: | ---: | ---: | ---: |
| 0.0 | 0/10 | 200.0 | -2.99 |
| 0.5 | 0/10 | 200.0 | -2.99 |

The root feedback is a one-stage, coarse signal; it does not carry the
long-range success probability.  The wiring has therefore moved to the
**stage-chain** value, composed from the tree's successor profiles.

One correctness detail: `profile.outcomes` stores **counts**, not
probabilities.  The first implementation used the counts directly, so the
frontier mass exploded (sampled values reached `1e13`).  Dividing by
`sum(outcomes.values())` and applying a per-stage discount (`gamma=0.8`) gives
a graded expected feedback: over sampled states the value ranges
`0.55 / 1.08 / 9.79` (min/mean/max) with three distinct levels.

The 20k paired test still shows **no behavioural change**: weight `0` and
weight `0.5` both give `0/10` goals, `200` frames and `-2.99` return.  A
callback audit explains why: over one 200-frame episode the stage value is
called 1,000 times, but only 90 calls see more than one value; most candidate
sets resolve to the same stage (a constant `2.53`).  The stage abstraction is
constant **within** a stage, while the planner ranks candidates **within** a
10-frame plan.  The two granularities are misaligned.

The tree is a stage-level object.  Making it effective needs a stage-level
decision point: choose the next stage/root as a macro-action (option) and let
the low-level planner execute inside it, or apply the stage value only when
the plan endpoint crosses a stage boundary.  Re-weighting the same frame-level
callback cannot fix the constant-value problem.

Two concrete gaps:

1. **The compression tree needs data, then wiring.**  At 5,000 rows it is flat
   (`max_level=0`, `merges=0`); at 20,000 rows it reaches `max_level=1` with
   two merges.  So the tree *does* start compressing, but only above a data
   threshold, and it is still off by default (`stage_memory=False`) and not
   read by the planner.
2. **The long-range kernel is one-step only, even at 20k rows.**
   `MultiViewTransitionModel` is fitted on every run, but the planner does not
   consume it (the trainer says so explicitly), and composed queries at 4/8/16
   frames return `UNKNOWN=1.0` on MountainCar.  More raw transitions do not fix
   this; the states are too fine.  A root-level kernel is the next test.

The only stage-level signal actually in the plan is the regime continuation
(`survival_tree`), and it is a survival prior, not a goal-progress or
long-range transition.  This is why the hierarchical and long-range experiments
have not moved MountainCar.

Next:

1. use the 20k-row tree (`max_level=1`) as the first real compression object;
   wire its root-level value/macro-transition into the planner instead of
   leaving it as a diagnostic;
2. replace the prototype/root kernel with a **stage-level successor model**
   over the tree's 325 realized stage transitions (or a learned latent model),
   and check support at 4/8/16 before wiring;
3. connect it to the planner with explicit `UNKNOWN` gates, and measure on
   MountainCar and Flappy.

## Generic utility (implemented behind a flag)

Every environment already emits the valence channels the learner consumes:

```text
utility(episode) = sum_t (dopamine_t - pain_t)
```

- Flappy / CartPole: `1` per alive step and `-1` on death, so utility ~ frames.
- MountainCar: `10` on the goal, `-1` on timeout, so utility is a goal indicator.
- Sequence / text: `1` per match, `0.25` per miss, so utility ranks match quality.

Wiring, with the Flappy default kept bit-identical:

1. `evaluate()` accumulates the episode utility and writes `episode_return` into
   each report row next to `frames` and `passes`;
2. `--portfolio-reward {frames,return}` (default `frames`) chooses the value
   passed to `PolicyPortfolio.record_episode`;
3. block events now report `mean_frames` and `mean_reward` separately, so the
   diagnostics do not confuse utility with survival;
4. the adaptive controller's audit baseline still uses frames; moving it to the
   utility is a separate, paired change;
5. the environment label stays out of the learner: only the evaluator/probe
   chooses which column to report.

Smoke with `--portfolio-reward return`, seed 100, 20 episodes (two 10-episode
blocks):

| task | frames | passes | episode return | reading |
| --- | ---: | ---: | ---: | --- |
| MountainCar (`horizon 20`, `lag 2`) | 200.0 | 0 | -2.99 | every episode times out; a goal would have been ~+10 |
| Sequence (`lag 3`) | 120.0 | 2.0 | -28.25 | chance matches; utility varies with match count |
| Sequence (`lag 0`) | 120.0 | 8.9 | -19.48 | learns once the frame clock is aligned |
| Text (`lag 0`) | 400.0 | 170.7 | +112.8 | 42.7% next-character accuracy |

The utility is recorded correctly and is no longer constant for the sequence
and text tasks.  With `--lag 0` both learn; MountainCar still never reaches the
goal even at `horizon 20`, so the utility is **necessary but not sufficient**.
The remaining blocker is long-horizon momentum exploration, not the action
count.

Acceptance per task: CartPole keeps its `frames` level; MountainCar reaches the
goal at least once and beats the random goal rate; the sequence task beats
`1.93` matches (it does with aligned lag: `8.9`); text beats `16.8` matches (it
does: `170.7`).  If `return` selection still leaves MountainCar at zero goals,
the next work is horizon/exploration, not another selector.

## Reproduce

```powershell
# CartPole screen (3 seeds x 4 configs x 50 episodes)
& C:\Users\HX370\AppData\Local\Temp\opencode\run_cross_cartpole.ps1

# Summarise any task with its own score
python probes/cross_task_summary.py --task cartpole --cap 500 \
    --reports results/xcart_base065_s*.json ...
python probes/cross_task_summary.py --task mountaincar --cap 200 \
    --reports results/xmc_h20_return.json
python probes/cross_task_summary.py --task seq --cap 120 \
    --reports results/xseq_lag0_s100.json
```

## Commands for a single run

```powershell
python run_algo_cli.py --env mountaincar --seed 100 --seeds 1 --jobs 1 `
  --steps 5000 --epochs 5 --max-nodes 5000 --coverage 0.1 `
  --cap 200 --horizon 20 --lag 2 --eval-seeds 200-219 --eval-episodes 1 `
  --decision chained --chain-chunk-size 2 --chain-hops 3 `
  --chain-beam-width 4 --chain-max-hops 5 --chain-wide-beam-width 6 `
  --chain-portfolio --portfolio-block 10 --portfolio-reward return `
  --report results/xmc_h20_return.json
```

Text is the same loop with the input clock set to characters:

```powershell
python run_algo_cli.py --env text:results/text_smoke.txt --lag 0 --fast `
  --seed 100 --seeds 1 --jobs 1 --eval-seeds 200-202 --eval-episodes 1 `
  --decision chained --chain-chunk-size 2 --chain-hops 3 `
  --chain-beam-width 4 --chain-max-hops 5 --chain-wide-beam-width 6 `
  --report results/xtext_smoke_lag0.json
```

## Unified cross-task benchmark

`probes/cross_task_benchmark.py` runs the same stack on every validated task,
reports each task's own metric next to a random-policy baseline, writes a JSON
baseline and can compare a fresh run against it (`--check`, with a per-task
tolerance).  Three seeds (100/101/103); ten worlds for CartPole, seq64, text
and pendulum, five for memory and MountainCar:

| task | metric | random | benchmark | per-seed |
| --- | --- | ---: | ---: | --- |
| CartPole | survival frames | 15.4 | **126.5** | 93.5 / 123.0 / 162.9 |
| seq64 | matched tokens | 1.5 | **8.7** | 8.9 / 8.1 / 9.0 |
| text | matched characters | 17.1 | **211.7** | 214.3 / 250.9 / 169.9 |
| pendulum | upright frames | 58.0 | **371.2** | 342.7 / 400.0 / 370.8 |
| memory | matched cues | 4.4 | 4.9 | 7.0 / 3.4 / 4.4 |
| MountainCar | goal rate | 0.00 | **1.00** | 1.0 / 1.0 / 1.0 |

The memory row uses the online stage memory and the outcome term; MountainCar
uses the task-adapter demonstration potential.  Memory stays at the random
level, matching the readout diagnosis above; the other four are far above
their baselines.  `results/cross_task_benchmark.json` is the stored baseline
for the regression gate.

### Partially observed CartPole

`cartpole_pomdp` hides the two velocity channels with identical dynamics,
actions and delay, so the current observation alone cannot determine the next
state.  Three seeds x ten worlds, 5000 steps, `search`, `cap=500`:

| variant | frames |
| --- | ---: |
| random | 15.4 |
| no memory | 12.6 (12.6 / 12.3 / 13.0) |
| live memory, 2 nodes | 11.5 (10.1 / 10.4 / 13.9) |
| live memory, 4 nodes | 11.5 (10.1 / 10.4 / 13.9) |

Without the velocities the planner is worse than random, and the online stage
memory does not recover it; two and four memory nodes produce the identical
frame lists, so the extra channels carry no decision weight.  This is a second,
independent instance of the same finding as the memory task: the memory
mechanism can put recent information into the state, but the current
value/decision layer does not use it.

### Why the stage memory does nothing on smooth control

Two probes dissect the mechanism (`probes/live_memory_diagnosis.py` and
`probes/live_memory_causal.py`).

**The boundary detector never fires.**  A stage closes only when one coordinate
moves ``threshold`` long-run standard deviations in a single frame
(`live_stage_memory.py`).  On a stable 500-frame CartPole stream fed as
``[x, theta, clock]`` there are two boundaries, both in the startup transient
(steps 0-1, where the unit clock step meets a zero-variance reference), and the
90th percentile surprise score is 0.12 against a threshold of 2.0.  The memory
vector therefore degrades to ``[entry of the current stage, running mean, two
start-up closed nodes, zero padding]``: the entry is frozen near frame 2 and the
mean is a slow episode average.  There is no recent-frame component.  On the
memory task the same detector fires about 92 times per episode because the cue
is a one-hot flip, so it is an event detector, not a continuous-state memory.

**The vector carries no velocity.**  A ridge readout from the observation to the
hidden ``(x_dot, theta_dot)`` (nine episodes, fitted on two thirds and scored on
the held-out third):

| input | R^2 |
| --- | ---: |
| base ``[x, theta, clock]`` | -0.25 / -0.10 |
| base + memory | -184 / -75 |
| base + delta | 0.74 / 0.67 |
| delta alone | 0.72 / 0.64 |

The memory block adds no single-dimension correlation beyond the base (both peak
at 0.666, the clock trend) and is collinear enough to destabilise the fit.

**The decision layer ignores the block.**  The same trained model, scored with
the memory block zeroed or overwritten with the true velocities (three seeds x
ten worlds): live 11.3, zeroed 11.5, oracle-write 10.0 - no positive use.  On
the memory task the same check gives live 5.07 and zeroed 6.13: removing the
block is, if anything, better.

**Appending the current velocity does work.**  Training with the true
velocities appended to the partial observation reaches 100.2 frames (103.5 /
129.2 / 68.0), against 11.3 for the stage memory and 15.4 for random.  So the
learner can exploit an appended velocity coordinate; the stage memory simply
never supplies one.

**History-derived channels are one frame stale, and the learner cannot
absorb that.**  Three seeds x ten worlds, 5000 steps, every adapter trained and
scored on its own stream:

| adapter | frames |
| --- | ---: |
| online stage memory | 11.3 |
| raw difference | 14.9 |
| scale-normalised difference | 13.6 |
| linearly extrapolated difference | 15.3 |
| aligned ``[obs_{t-1}, obs_t - obs_{t-1}]`` | 15.9 |
| true velocity, one frame old | 20.2 |
| true current velocity | **100.2** |

The reason is visible directly: at 50 Hz the difference ``obs_t - obs_{t-1}`` is
the velocity of frame ``t-1``.  Training on that one-frame-old velocity gives
20.2 while training on the current velocity gives 100.2, and a model trained on
the current velocity and evaluated with the lagged value still gives 86.5 - the
lag is tolerable at execution but fatal during learning.  The learner is also
extremely sensitive to *error* in the coordinate: adding Gaussian noise with
the scale of a one-frame drift (sigma 0.2) to the true velocity drops the score
to 19 (single seed, 500 steps), the same range as the stale signal.  A two-pass
linear observer (fit a world model, then train on its one-step prediction of the
temporal block) gives 16.4, and patching the collected rows with the smoothed
look-ahead change gives 14-26 depending on how the terminal transition is
handled.  Every causal estimate is one frame late, noisy, or both, and the
decision layer rejects all of them.

The practical requirement is therefore a *near-exact current-frame* state
estimate, which an observation-history adapter cannot provide: it needs an
explicit belief/state estimator (a forward model plus observation correction)
and a decision layer that tolerates the residual error.  The terminal transition
is a separate edge case - the change leaving the last state is unobservable, and
including a one-frame-old value in the training target measurably corrupts the
world model.

### Temporal memory: causal deployment, smoothed training

`core/legacy/memory/temporal_memory.py` (opt-in `--temporal-memory`) implements the
first half of that idea.  It appends the frame difference to every observation;
the deployed block is causal (`obs_t - obs_{t-1}`), while the *collected rows*
are rewritten to the change leaving the frame (`obs_{t+1} - obs_t`), which the
offline stream already holds.  The policy still runs causally; only the training
data is smoothed.  The one-step world model additionally skips terminal rows
(`world_drop_terminal`, opt-in), because the change leaving an absorbing state
has no observable target.

Ten evaluation worlds; the protocol is noted per row:

| training signal | deployment | protocol | frames |
| --- | --- | --- | ---: |
| online stage memory | causal | 3 seeds, 5000 steps | 11.3 |
| temporal memory, coverage 0.02 | causal | 3 seeds, 5000 steps | 28.1 |
| temporal memory, coverage 0.1 | causal | 3 seeds, 5000 steps | 34.1 |
| privileged current velocity | causal | 3 seeds, 5000 steps | 63.3 |
| smoothed rows + true terminal targets (diagnostic) | causal | 1 seed, 500 steps | 91.7 |

A 500-step sweep suggested a strong coverage interaction (83.7 at 0.02 vs
17.6 at 0.1), but it does not survive the full budget: at 5000 steps the two
rates land at 28.1 and 34.1.  The temporal block is a real gain over the stage
memory (about three times), and the privileged current velocity is still worth
another factor of two.

Doubling the budget answers the "not enough adaptation time" hypothesis:
at 10,000 steps the same seeds give no memory `13.1`, stage memory `10.8`,
temporal `20.6`, teacher natural `91.2` and teacher causal `58.7` - flat or
slightly lower than 5,000.  The 5,000-step budget was already past the
adaptation point; the temporal variant's drop points to overfitting or
instability, not under-training.

The smoothed signal is real - with the terminal targets supplied from the
simulator it reaches 91.7 - but the terminal transition is exactly the part the
observation stream cannot label, and the remaining mismatch keeps the component
at 28-34 frames, well below the privileged teacher.  The remaining gap is
therefore a labelling/state-estimation problem, not a search problem.

**Observation delay is worse than action delay.**  A one-frame action delay on
the current state keeps `86.5` frames (single seed, 500 steps), while the
aligned one-frame-old observation representation - which is what consuming the
look-ahead change at decision time would require - stays at `15.9` (three
seeds, full budget).  The learner can absorb a late action; it cannot absorb a
late observation.  The look-ahead value therefore cannot be obtained by waiting
one frame: the memory has to *predict* the current latent state from causal
inputs.  The valid terminal comparison points the same way: with the rows
smoothed and the terminal targets taken from the same stream (coverage 0), the
causal score is `38.9`, essentially the privileged teacher's `40.1` there; the
earlier terminal-oracle numbers at coverage 0.1 were invalid because the two
collection streams diverge.

**What the learned decision looks like.**  Replaying the executed actions on
the raw adapter (seed 100, five worlds) shows a qualitative split:

| config | frames | left push | mean run | P(push right \| pole right) | dies at |
| --- | ---: | ---: | ---: | ---: | --- |
| no memory | 12.6 | 0.73 | 2.1 | 0.25 | pole |
| stage memory | 10.2 | 0.88 | 3.6 | 0.13 | pole |
| temporal | 41.0 | 0.28 | 2.7 | n/a | pole |
| teacher (current) | 104.2 | 0.42 | 1.4 | 0.59 | cart |

Without a current velocity the policy is a near-constant push: the action has
little relation to the pole angle and the episode ends when the pole falls.
The stage-memory block makes the bias stronger, not the control better.  The
temporal block flips the bias and lengthens the episode without turning it into
a feedback law.  The current-velocity teacher switches almost every frame and
balances the pole, but it never centres the cart: its 104 frames end at the
cart boundary, so the score is a cart-drift limit rather than a balancing
failure.  This is the clearest read of the numbers: the memory comparison is
mostly measuring how long a bias keeps the pole up, and even the successful
policy solves only half of the task.

### Base CartPole without delay

The same learner, full observation, three seeds x ten worlds, 5000 steps:

| lag | frames | per seed |
| --- | ---: | --- |
| 0 | 56.1 | 110.3 / 26.5 / 31.4 |
| 1 | 66.7 | 42.2 / 77.0 / 80.8 |
| 2 | 126.5 | 93.5 / 123.0 / 162.9 |

Replaying the lag-zero actions shows a bimodal outcome.  Seed 100 keeps the
pole up for 111 frames and dies at the cart boundary (mean ``|x|`` 0.70, mean
``|theta|`` 0.124); seed 101 drops the pole at 27 frames (mean ``|x|`` 0.05).
Doubling the budget does not change the modes (10k steps: 107.7 / 30.7 / 24.3,
mean 54.2).  The base learner therefore learns pole balancing only in some
seeds, and even then never centres the cart.  The delay is not the primary
limiter - the 126.5 at lag 2 is a favourable seed set, not an effect of the
delay - and the partially observed task adds a second, independent limiter:
with no delay at all it still only reaches 26.7.

### What the model knows about the pole

`probes/cartpole_dynamics_probe.py` reads the fitted world model and the
hazard/valence readouts without changing them (full observation, lag 0).

The one-step angular acceleration has a theta slope of **+0.297 per rad**:
all 16 scan points move in the gravity direction and the correlation between
``theta`` and ``dtheta_dot`` is 1.000.  The per-action offset (about +-0.29) is
the action torque, so the model has learned both the passive one-way fall and
the action effect.  A rollout from ``theta=+0.05`` crosses the 0.209 threshold
at step 8, i.e. the predicted pole falls in the right direction.

The learned signals differ in shape:

| readout | near vertical | at the edge | shape |
| --- | ---: | ---: | --- |
| hazard (`pain_signal_batch`) | 0.000 | 1.000 at ``|theta|`` 0.15-0.19 | step |
| valence pain | ~0.90 | ~0.99 | graded, uncalibrated |

So the system does predict the pole's direction and does fire pain before the
0.209 boundary, but the *hazard* is a step rather than a gradient: the planner
gets a near-binary danger signal only close to the edge, and "the further it
leans the worse" exists only in the valence readout, not in the hazard it uses
to avoid the boundary.  The synthetic static scan (zero velocities, zero cart)
has no cell support and returns the prior (hazard 0, valence ~0.70), so the
readouts are keyed to the visited trajectory rather than to an absolute angle.

**Prediction-time chain.**  Rolling the fitted world model from ``theta=0.02``
with a fixed action tracks the real pole with RMSE 1e-4 to 2e-4 over nine to
ten steps: both go 0.020 -> 0.190, then the real episode dies at 0.240.  On
those *predicted* states the valence pain rises monotonically (0.870 -> 1.008),
so the system does predict that the further it leans the more pain.  But the
hazard readout stays 0.000 until the last predicted step and then jumps to
1.000, and the value-cell support is 0 on **every predicted state**.  The
failure is therefore neither the dynamics nor the graded valence: the planner's
predicted states fall outside the value cells and the hazard is a step, so the
approach to the boundary is not priced.  That is the concrete readout gap to
close: give the predicted states support (or smooth the value/hazard over
prototypes) and make the hazard graded in the distance to the boundary.

**Readout-shape experiments (negative).**  Full observation, lag 0, seed 100,
ten worlds:

| readout | frames |
| --- | ---: |
| cells + calibrated (base) | 110.3 |
| value = soft-neighbour dopamine | 110.3 |
| hazard = valence pain | 59.6 |
| hazard = raw composition | 113.7 |
| precursor labels, pain horizon 5 | 48.7 |
| precursor labels, pain horizon 10 | 110.3 |

The graded readout is real but it does not move the search.  The value
replacement is inert because the search trusts a value by
``support / (support + 150)`` and weights it ``0.02``: the cells have zero
support on predicted states, and the soft replacement reports support 1, so
its trust is 0.007.  Replacing the hazard with the valence loses the edge
signal (the valence is high across the whole trajectory) and precursor labels
do not help.  The seed-100 policy is already balanced by the step hazard; the
unpriced cart drift is a separate term, outside the ten-step horizon.

**Horizon and beam.**  The exhaustive search is exponential in the horizon:
20 steps needs a ``2^19 x 892`` matrix at one decision and dies with an
allocation error.  A 12-step exhaustive plan scores 109.2 (base 110.3); the
beam variant at 40 steps and width 8 collapses to 14.0 (80 steps, width 4:
13.5), because intermediate beam pruning discards the balancing plans.
Opening the value term (soft dopamine, support 150, weight 0.5) gives 105.4.
None of the local readout or horizon changes lifts the cart-drift ceiling: the
base policy already balances the pole, and a centering signal has to come from
a return value at predicted states (soft-kNN over the return cells, or
Dyna-style labels on the world model's rollouts), not from the immediate
valence.

**Soft-kNN value and the empty lag-zero readout.**  The feature-value cell is
keyed by ``(feature, pending[0])``.  With ``lag=0`` there is no pending action,
so the cells are empty everywhere - support 0 on 20/20 real rows and on all
prototypes - and the value term is identically zero.  At ``lag=2`` the cells
are populated (prototype support mean 3.3) and the channel is live.  Every
value-readout experiment at lag 0 (valence, soft, weight) was therefore a
no-op.  A soft-kNN interpolation of the return cells (``value_readout="soft"``)
was implemented and tested at lag 2: 51.5 at seed 100 against 115.9 for the
cells at the same weight, so averaging the neighbouring cells mixes
incompatible neighbourhoods and hurts.  Raising ``feature_value_weight`` from
0.02 to 0.5 gives 132.7 over three seeds (115.9 / 82.1 / 200.1) against 126.5
(93.5 / 123.0 / 162.9): a small, mixed change, not a confirmed gain.  The
useful find is structural: at lag 0 the value channel is empty, so the
cart-centering question cannot be answered there.

## Open questions

- Was the archived `369.3` produced with a different chain depth, a different
  evaluation cap, or a `phase12` world that predates the current decision
  layer?  `meta_lcb=0.0` gives `45.6`, so it is not the missing switch.
- Does episode utility change the planner's *behaviour* (not just the ranking),
  or only the arm selection?  MountainCar needs a horizon long enough to build
  momentum; the selector cannot fix that.
- Should the utility be normalised per task (MountainCar `10` vs CartPole `1`)?
  A per-adapter scale is cleaner than a global constant.
