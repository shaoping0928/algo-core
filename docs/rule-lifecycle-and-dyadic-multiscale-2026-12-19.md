# Rule Lifecycle, Localized Event Guard & Dyadic Multi-Scale Verification (2026-12-19)

All additions in this milestone are strictly task-agnostic (no task names, no hardcoded column semantics, no seed branching), factual-only, and default-OFF opt-in flags on `build_sequence_system`.

## 1. Stage 1 — Rule Lifecycle Hardening

- **Carried structure without credit inheritance** (`core/arch/event_scenes.py`):
  `EventScenes.fit()` carries previously `supported` scene structures (up to `limit // 4`, never overwriting discovery leader `proposals[0]`) into the new `SceneCompetition` pool by exact feature name with **zero inherited votes** (`status="pending"`).
  Verified on `Flappy 118701` (9 rounds): v9 retains v8's two-sided collision rule `abs(arrival.x2) <= 0.065 AND abs(arrival.x3) > 0.1667` inside competition (`carried=2, pending`) rather than losing it to discovery tie-break jitter.
- **Episode-balanced quick-screen voting & sparse-opportunity windows** (`core/arch/rule_quick_screen.py`, `core/arch/residual_search.py`, `core/arch/world_rules.py`):
  - `RuleQuickScreen.band()` averages within each episode first before voting when episode IDs are present.
  - Opt-in `world_rule_opportunity_windows=True` (`_OpportunityTrial`) closes two validation windows for `guarded` conditional rules on real trigger opportunities across distinct episodes while still charging all quiet ordinary frames (bounded TTL `4 * 2 * window`).
  - Verified on `Flappy 22101` (6 rounds): identical trajectory hash, coord-4 quick-screen failures dropped from `returned=2, expired=2, guard_worsened=4` to `0 / 0 / 0`.

## 2. Stage 2 — Controlled-Variable Active Inquiry & Localized Event Guard

- **Controlled-variable exploration** (`active_inquiry_explore=True`, `core/arch/event_scenes.py`, `core/arch/transition_shadow.py`, `core/arch/reference.py`, `core/arch/loop.py`):
  Substitutes ONLY blind random exploration steps (`behavior.last_explored=True`) with safe controlled-variable discriminating actions from `EventScenes.propose_query`, never overriding greedy steps.
- **Localized event-rule risk guard** (`event_rule_control_review=True`, `core/arch/event_control.py`, `core/arch/sequence_planner.py`, `core/arch/control_review.py`):
  Only prospectively verified `pain` rules (`>= 0.5`), zero-counterexample `EventScope` (`H1`), and `supported` `EventScenes` (`H2`) can raise risk; unmatched safe paths (`A ∧ ¬B`) receive **strictly `0.0`** added risk. Version bumps on `TransitionShadow.fit()` immediately revoke control authority.
- **6-Stage Flappy theory monitor** (`probes/flappy_theory_monitor.py`, `results/feedback_integrity/rule_context/flappy_theory_monitor.json`):
  - `H1` confirmed / counterexamples / outside-terminal across 3 seeds (`18701, 22101, 118701`): `41/0/14`, `19/0/17`, `31/0/18` (**0 counterexamples**).
  - `EventRiskGuard` on last round (1,152 frames across 3 seeds): **0 / 1,134 false positives (0.00%)** on safe frames, **18 / 18 true positives (100%)** on terminal frames.

## 3. Stage 3 — Dyadic Multi-Scale Preview & Stage Boundaries

### 3-A. Dyadic Predictability Stage Boundaries (`stage_dyadic_view=True`, `core/arch/dyadic_stages.py`, `core/arch/stage_bridge.py`)
- `DyadicStageObserver` measures longest reliable dyadic horizon `L*` and detects non-terminal predictability breaks (`dyadic_break`) using an adaptive threshold derived from online median 1-step dyadic error.
  - Frozen shadow verification (`probes/dyadic_stage3_probe.py`, 72 Flappy worlds / 7,294 non-terminal frames): **27/27 exact pipe-switch detection, 0 false breaks**; DelayedCartPole `21101` (11,789 frames): `mean_reliable_span = 26.07`, **0 false breaks**.
- `DyadicStageView` attaches as a parallel read-only `StageBridge` partition view using `admit_signals`, `build_passage_memory`, and `factor_lift` without mutating active cuts or credit.
  - Training-stream verification (`probes/dyadic_stage_view_probe.py`): online real-time detection matched **8/8** Flappy pipe crossings (`4/4, 2/2, 2/2`), formally admitted `dyadic_break` on `Flappy 22101` (`train_sep=2.1333, holdout_sep=1.9898`, chaining `start -> dyadic_break -> dyadic_break`) where active `StageBridge` had only `['done', 'regime_enter']`, and produced **0** offline/online breaks on DelayedCartPole `21101`.

### 3-B. 4-Step Dyadic Macro Long-Horizon Preview (`event_rule_dyadic_preview=True`, `core/arch/dyadic_preview.py`, `core/arch/event_control.py`, `core/arch/sequence_planner.py`)
- Extracts top 6 task-agnostic 4-step action primitives from `ExperienceTree`, extends fine-search frontier leaves by `+16` steps (22-step total horizon) in vectorized NumPy (`_roll_word_batch` matches `DyadicTransition.path` bit-for-bit), and penalizes macro-doomed leaves ONLY when at least one frontier leaf has a verified-safe continuation (abstaining cleanly when no escape exists).
- Shadow verification (`probes/dyadic_stage3_probe.py`, 72 Flappy worlds):
  - `reachable_contrast` rose from `47` (6-step) to `108` (22-step, `90` beyond fine horizon, **2.3x**).
  - Real 22-step termination rate: **`92.3%` (952/1,031) when doomed vs `10.0%` (632/6,335) when survivable**; **`69.4%` (75/108)** on `long_contrast`.
- Two-window frozen control review (`probes/dyadic_control_review_probe.py`, `pairs_per_window=24, confidence=2.0`, 100% disjoint unpaired worlds):
  - **Flappy 6/6 windows positive** (`+19.3` to `+85.7` frames), **3/6 windows individually passing `lower_bound > 0`**, and **`Flappy 118701` formally approved (`approved=True`, `w0: +57.13 lb=+13.08`, `w1: +80.17 lb=+23.42`)** with held-out 24-world gain **`101.88 -> 135.79` (`+33.92`, `+33.3%`)**.
  - Across all 3 Flappy seeds (72 held-out worlds), mean survival with `EventRiskGuard + DyadicMacroPreview` rose from **`113.38` to `176.35` (`+62.97`, `+55.5%`)**: `18701: 88.79 -> 117.67 (+32.5%)`, `118701: 101.88 -> 135.79 (+33.3%)`, `22101: 149.46 -> 275.58 (+84.4%)`.
  - **DelayedCartPole 2/2 seeds cleanly denied & zero regression**: `22101: 244.08 -> 244.08 (+0.00)`, `21101: 442.25 -> 442.25 (+0.00)` (even `forced_on = 452.50`).

## 4. Breakpoint 1–3 Fixes & Full Closed-Loop Verification (`probes/flappy_closed_loop_verify.py`)

Forensic Flappy Bird autopsy revealed why earlier single-primitive macro preview plateaued around `135–222` frames:
1. Repeating one 4-step primitive (`prim * hops`) could only express flap rates `0.00` (crashes floor) or `>= 0.25` (3.1× hover equilibrium `0.08`, crashes ceiling), collapsing longer horizons (`H=38/54`).
2. Rare pipe-switch jump outliers contaminated `DyadicTransition`'s OLS 1-step map (`x2` bias drifted from `-0.010` to `+0.0048`, 20-step error `0.021`).
3. `active = max_pain < 0.50` skipped leaves where the slow forest emitted uncertain `0.50`; `active_inquiry_explore` only triggered on random exploration frames (`0–3` times in 9 rounds); and training rounds never ran `review_event_rule_control`.

### Fixes Implemented (All Task-Agnostic, Opt-In)
- **Multi-hop 4-step dyadic macro beam search + stage-internal clean 1-step map** (`core/arch/event_control.py`, `core/arch/sequence_planner.py`):
  Allows switching among learned 4-step primitives at every hop (`macro_hops=10` -> 46-step total horizon), prunes per-action survivors via standardized farthest-point diversity pruning, adds a fast-path `pre_best` survivability check, refits a clean stage-internal 1-step map excluding sharp `dyadic_break` outliers (`max(0.05, 25 * median_err_1)`), and uses `max_pain < macro_penalty (0.90)`.
- **Bounded proactive controlled-variable inquiry** (`active_inquiry_budget`, `core/arch/transition_shadow.py`, `core/arch/loop.py`, `core/arch/factory.py`):
  Reuses `behavior.act()`'s already-computed plan on safe (`max_pain < 0.25`) training steps to test unresolved `open_rivals` up to a per-episode cap (default `0` for backward compatibility).
- **Closed-loop per-round disjoint two-window review** (`event_rule_online_review`, `ReviewWorlds.next_free`, `System.maybe_review_event_control`, `core/arch/control_review.py`, `core/arch/loop.py`, `core/arch/event_control.py`):
  Allocates non-overlapping validation blocks and authorizes verified guards for subsequent training rounds only when both disjoint windows pass.

### Closed-Loop Results (`results/feedback_integrity/rule_context/flappy_closed_loop_verify.json`, 24 held-out worlds)
- **Flappy `18701`**: Formally approved in Rounds `6` & `9` (`final_approved=True`); held-out survival **`152.33 -> 491.21` (`median 542.5`, `max 1112`, 3.22×)**; `DyadicStageView` formally admitted (`train_sep=2.295, holdout_sep=2.122`, online `5/5`).
- **Flappy `118701`**: Formally approved in Rounds `6` (`+139/+179`) & `7` (`+227/+236`); closed-loop training boosted Rounds 8–9 review gains to **`+643/+705` (`lb +392/+488`)** and **`+607/+760` (`lb +410/+570`)** (denied only by hitting the 1200-step cap where `done=False`); held-out survival **`130.17 -> 758.21` (5.82×, `8/24` full 1200-frame runs)**; proactive inquiry (`22` tests) resolved 71% of open rivals (`unresolved: 55/56 -> 11/38`).
- **Flappy `22101`**: Proactive inquiry (`15` tests) eliminated earlier one-sided H2 bias -> converged to exact two-sided `abs(arrival.x2) <= 0.065 AND abs(arrival.x3) > 0.1707`; `DyadicStageView` formally admitted (`train_sep=2.094, holdout_sep=1.962`, online `5/5`); held-out survival **`107.58 -> 218.67` (2.03×)**.
- **Flappy 3-seed aggregate (72 held-out worlds)**: `130.03 -> 489.36` (**3.76×**, **3/3 seeds** exact H1 with `0` counterexamples across `57` pipe hits, **3/3 seeds** exact two-sided H2, **3/3 seeds** `clean_map_active=True`).
- **DelayedCartPole `21101` & `22101`**: `0` approvals, `0` false breaks, `clean_map_active=False`, zero regression (`457.33 -> 457.33`, `forced_on=474.17`; `233.88 -> 233.88`).

## 5. Flappy Bird Concrete Mechanism Capture (`probes/flappy_mechanism_capture.py`)

Output saved to `results/feedback_integrity/rule_context/flappy_mechanism_capture.json` (`Flappy 18701` & `118701`, 12 held-out worlds each: mean `540.33` / `515.33` frames, max `1200` / `1200`, mean `5.83` / `5.50` pipes passed):

- **Physics & stage-internal clean dyadic map (`18701`)**:
  Raw OLS bias `[-0.0016, -0.016, +0.004676, +0.000451, +0.004676, +0.001166]` (16-step max error `0.01957`) -> clean stage-internal bias **`[-0.0016, -0.016, -0.01, +0.0016, -0.01, +0.0016]`** (16-step max error **`9e-8`**, exact recovery of Flappy physics constants).
- **H1 non-doubt across pipe collisions (`18701`)**:
  Learned `abs(arrival.x0) > 0.5012` in Round 1 (`20` boundary deaths). Across Rounds 3–9 (`outside_terminal: 0 -> 2 -> 4 -> 6 -> 8 -> 13 -> 14`), `counterexamples` stayed strictly **`0`**, `confirmed` rose `12 -> 35`, and `rate` remained fixed at `0.9712`.
- **H2 scene differentiation & relational feature evolution (`18701`)**:
  R3 coarse `abs(arrival.x2) <= 0.065` -> R4 `abs(arrival.x2) <= 0.065 AND arrival.x1 <= -0.124` -> R5 relational two-sided `abs(arrival.x2) <= 0.065 AND abs(arrival.x3) > 0.1812` -> R7–R9 refined `abs(arrival.x2) <= 0.065 AND abs(arrival.x3) > 0.1659`. At R8, `_carry_supported` carried v7's two-sided rule into v8 (`carried_from=7`) while noisy rivals (`abs(before.x2) > 0.065`, `abs(arrival.x4) > 0.855`) accumulated `counter=2` votes.
- **Safe passable corridor `A ∧ ¬B`**:
  4 captured pipe entries (e.g. `World 0 step 71: dx=0.06, dy=+0.02`; `World 3 step 151: dx=0.06, dy=-0.035`) all received `event_guard_risk = 0.0` and passed safely.
- **Controlled-variable active inquiry**:
  Captured concrete splits such as R4 Ep 47 (`[1,0,0,0,0,0]` -> `[0,0,0,0,0,0]`, `split_pairs: 0 -> 15` against spurious `delta.x1+delta.x3` / `delta.x0-delta.x1` rivals) and R6 Ep 53 (`dx=0.12`, splitting `abs(arrival.x3) > 0.181` vs velocity rival `abs(before.x1) > 0.10`, `split_pairs: 7 -> 15`).
- **WorldRuleBank QuickScreen lifecycle**:
  On `coord 2` & `coord 4`, conditional rules parked at `clock=1256`, matched the real pipe switch at `clock=1300` (`gain=+0.6399 / +0.2147`), and woke at `clock=1312`; on `coord 3` & `coord 5`, false-firing parked rules (`gain=-0.1687..-0.1220`) were cleanly released (`released=2 / 1`).
- **Multi-hop 4-step dyadic rescues**:
  Captured both downward ("drop then catch") and upward ("climb then glide") 30–36 step rescues where 6-step search saw `max_pain=0.0`: e.g. `World 0 step 122` (`dx=0.36, dy=-0.458`, rescued `1 -> 0` with `[0,0,0,0] x 5 -> [1,0,0,0]`), `World 2 step 55` (`dx=0.23, dy=-0.411`, `[0,0,0,0] x 4 -> [1,1,1,1] -> [0,0,0,0]`), and `World 1 step 36` (`dx=0.42, dy=+0.146`, rescued `0 -> 1` with `[1,0,0,0] x 2 -> [0,0,0,0] x 4`).
- **Dyadic predictability stage boundaries**:
  On 1200-frame multi-pipe episodes (`18701 World 4` and `118701`), `DyadicStageObserver` detected **14 / 14** exact pipe-switch steps (`119, 199, ..., 1159`, `err_1 ~ 0.79`) with **0** false breaks (`28/28` across both seeds).

## 6. Final Boundary Refinements & Verification

1. **Conservative treatment-cap completion (`allow_horizon_complete=True` on `review_event_rule_control` / `maybe_review_event_control`)**:
   A treatment rollout surviving to `max_episode_steps` with strictly positive net return counts as conservatively complete (true uncensored gain is strictly larger), while any control rollout hitting the cap remains `complete=False` so gain can never be overestimated.
2. **Zero-credit guarded rule syntax carry across `WorldRuleBank.refit()` (`opportunity_windows=True`)**:
   Stale-revision `_opp_windows` candidates are retired cleanly on refit (with `screen_returned=True` to avoid cooldown pollution), all pre-refit outcomes/votes are wiped, and pure guarded syntax is re-parked into `RuleQuickScreen.waiting` under the new revision to earn fresh post-refit evidence.

### Final Closed-Loop Results (`results/feedback_integrity/rule_context/flappy_closed_loop_verify.json`, 3,456 training frames, 24 held-out worlds)
- **Flappy `18701`**: Formally approved in Rounds **`[6, 7, 8, 9]`** (`final=True`); **`182.25 -> 522.67`** (`median 472.0`, `2/24` at `1200`, **2.87×**).
- **Flappy `22101`**: Formally approved in Rounds **`[3, 4, 5, 6, 7, 8, 9]`** (`final=True`); **`110.58 -> 520.00`** (`median 473.0`, `2/24` at `1200`, **4.70×**).
- **Flappy `118701`**: Formally approved in Rounds **`[6, 7, 8, 9]`** (`final=True`); **`111.04 -> 996.21`** (**`median 1200.0`**, **`13/24` at `1200`**, **8.97×**).
- **Flappy 3-seed aggregate (72 held-out worlds)**: **`134.62 -> 679.63` (+545.01 frames, 5.05×; 3/3 `final=True`, `17/72` full 1200-frame runs)**.
- **DelayedCartPole `21101` & `22101`**: **`0` approvals, `0` false breaks, `clean_map=False`, `0.00` regression** (`457.33 -> 457.33`; `233.88 -> 233.88`).

## 7. 5000-Step Continuous-Stream Scale Verification (`probes/online_stream_closed_loop_compare.py`)

Paired benchmark under the repository's 5000-step continuous-world stream spec (`probes/online_stream.py` + `probes/architecture_oscillation_50r.py`: `total_steps=5000, fit_every=500, replay_size=4000, failure_replay_fraction=0.25, horizon=12, step_stride=2, beam_width=64, n_trees=24, max_depth=6, ensemble_rounds=3, feature_readout="node", fast_value=True`, `flappy cap=2000 lag=3` seeds `0, 1, 2` and `cartpole_lag2 cap=500 lag=2` seeds `0, 1`; saved in `results/feedback_integrity/rule_context/online_stream_closed_loop_compare.json`).

### Results (`baseline` vs `closed_loop`)
- **`flappy` (`cap=2000`, 3 seeds, 24 held-out worlds each = 72 worlds)**:
  - `s=0`: `r5–r10` `677.87 -> 747.47`, **final 24w `411.58 -> 756.42` (1.84×)**, median `392 -> 592`, max `872 -> 2000` (`4.2%` full `2000`-frame), approved mid-run `[7]`, `final=False`.
  - `s=1`: `r5–r10` `676.20 -> 683.73`, **final 24w `572.17 -> 1424.71` (2.49×)**, median `392 -> 1752`, max `1992 -> 2000` (**`41.7%` = 10/24 full `2000`-frame**), approved mid-run `[3, 4, 8, 9]`, `final=False`.
  - `s=2`: `r5–r10` `771.83 -> 606.93`, **final 24w `422.00 -> 454.96` (1.08×)**, median `392 -> 392`, max `792 -> 1832`, approved mid-run `[5]`, `final=False` (`H2` only learned bottom pipe half `arrival.x3 <= -0.171`).
  - **3-seed aggregate (72 held-out worlds)**: **`468.58 -> 878.70` (1.88×)**, `0/72 -> 11/72` (`15.3%`) full `2000`-frame runs.
- **`cartpole_lag2` (`cap=500`, 2 seeds)**:
  - `s=0`: `r5–r10` `360.20 -> 360.20`, final 24w `210.58 -> 210.58` (`+0.00`), `0` approvals, `dyadic_view.admitted=False`, `inq=0`.
  - `s=1`: `r5–r10` `453.00 -> 453.00`, final 24w `386.96 -> 386.96` (`+0.00`), `0` approvals, `dyadic_view.admitted=False`, `inq=0`.

### Key Diagnostic Findings at 5000-Step Scale
1. **Closed-loop skill consolidation into the base policy**: Even with `event_guard` turned OFF at `r10` (`final=False` on all 3 seeds), mid-run rule-guided training (`ga=1` in earlier fits) + bounded proactive inquiry (`16–23` steps) fed richer deep-survival trajectories into replay, lifting the base forest policy alone from `468.58` to **`878.70`** (with `s=1` jumping to **`1424.71`** and `41.7%` full `2000`-frame episodes).
2. **Why `r08–r10` frequently rejected `event_guard` despite large positive review gains**:
   - `s=0` had `review_gains = [+1163/+492]` (`r08`), `[+524/+1263]` (`r09`), `[+774/+1083]` (`r10`), and `s=2` had `[+418/+469]` (`r07`), `[+480/+188]` (`r08`), `[+349/+655]` (`r10`) — yet all were rejected (`ga=0`).
   - Two structural causes: (a) `review_control` compares unpaired random worlds (`seed 2k` vs `seed 2k+1`) with `pairs_per_window=6`, so on a high-variance `0..2000` scale `2 * SE` easily exceeds `+500..+800` frames; (b) once the improved base policy itself starts hitting `cap=2000` on control worlds, conservative censoring (`control` hitting cap -> `complete=False`) invalidates the whole window.
3. **Why current 5000-step `baseline` (`676–772`) is below 2026-12-11 historical `1818–1929`**:
   - Historical `f34bb40` had `LocalForestValue`'s legacy internal `use_boundary_rules=True` enabled by default (plus annealed curiosity in `1818.0`); later refactors (`aa128f2` / `4084956`) set `use_boundary_rules=False` by default so boundary/event rules must come from the external rule system.
   - Minor probe caveat noted for future cleanups: `online_stream_closed_loop_compare.py` ran in-loop `system.evaluate(worlds=5)` at `r2..r9` without snapshotting/restoring live `memory` and `circuit_field` (affecting `baseline` and `closed_loop` symmetrically).

### Second-Pass Verified Results with Live-Stream Isolation & `pairs=12` (`online_stream_closed_loop_compare_p12.json`, 48 fresh worlds/review, `max_workers=4`)
- Fixed mid-stream checkpoint evaluation isolation (evaluating on `system._stage_review_view()` + saving/restoring `encoder` around `fit`) and added deterministic bit-for-bit identical `max_workers` support in `review_control` / `review_event_rule_control` (verified by unit test `test_review_event_rule_control_parallel_matches_sequential_exactly`, full suite **545 / 545 passed**).
- **`flappy` (`cap=2000`, 3 seeds, 72 held-out worlds)**:
  - **All 3/3 seeds learned the exact symmetric pipe rule** (`abs(arrival.x2) <= 0.065 AND abs(arrival.x3) > 0.168–0.172`) and admitted `dyadic_view` (`holdout_sep = 1.85–1.95`); `r5–r10` 5-world mean rose **`640.87 -> 754.17`** (`s=1 r03 = 1630.4`, `s=2 r08 = 1710.4` when approved), and final 24-world mean rose **`448.65 -> 803.86` (1.79×)** (`s=0: 411.58 -> 756.42`, `s=1: 591.79 -> 548.67`, `s=2: 342.58 -> 1106.50` / median `1153.5` / `12.5%` full 2000).
  - **Exact `r10` two-window power diagnosis (48 independent worlds per seed)**: all 3/3 seeds delivered large positive gains in **both** windows and passed 1 of 2 windows decisively, missing the second window solely due to unpaired-world `SE ≈ 205–296` under simultaneous `t >= 2.0` (`p < 0.025²`):
    - `s=0`: W0 `+1246.0 (se=115.1, lb=+1015.8 ✅)` / W1 `+340.4 (se=294.7, lb=-249.1)` (combined **`+793.2`** -> treatment `~1550`)
    - `s=1`: W0 `+380.9 (se=204.9, lb=-28.8)` / W1 `+714.0 (se=217.9, lb=+278.2 ✅)` (combined **`+547.5`** -> treatment `~1100`)
    - `s=2`: W0 `+436.0 (se=296.3, lb=-156.6)` / W1 `+836.7 (se=241.5, lb=+353.7 ✅)` (combined **`+636.4`** -> treatment `~1742`)
- **`cartpole_lag2` (`cap=500`, 2 seeds)**: live-stream isolation lifted baseline (`s=0: 348.54`, `s=1: 500.00 / 100% cap`), and `closed_loop` remained strictly **`+0.00` zero regression, `0` false approvals**.

## 8. Regression Verification

- Full `tests/test_arch*.py` suite: **545 / 545 passed** (`35.89s`).
- Targeted Stage 1–3 suites: **20 / 20 passed** (`0.36s`).
