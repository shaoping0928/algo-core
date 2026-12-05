"""Phase B probe: learn macro features from history, then learn macro rules.

The agent only observes ``[position, cue]``.  The hidden macro state
(phase / active goal / alignment) is not an input.  A multi-horizon linear
predictor is fit on history windows:

    z_t = predicted future position / success / done at horizons 1,2,4

The standardized prediction vector is clustered into discrete macro symbols;
a persistence filter smooths the symbol sequence.  Frame rules learn only the
position delta.  Macro rules are learned from real **learned-symbol** jumps:

    condition: pre-jump macro symbol
    effect:    post-jump macro features (z + symbol)
    requirement: micro position at the jump
    children:  frame-rule evidence

The probe reports cluster purity against the hidden phase/goal labels and
compares the rule planner with Q on raw observations + memory and Q on the
same learned macro state.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    ContextCondition,
    Rule,
    RuleBank,
    RuleEffect,
    RuleExecutor,
    RuleLearner,
    RuleOutcome,
    RulePlanner,
    RuleSelector,
    RuleSelection,
    ScalarObjective,
    Signal,
    State,
    SystemConfig,
    TransitionRequest,
    VectorCondition,
    WindowMemory,
    build_reference_q_system,
    state_distance,
)

EVAL_SEED_BASE = 1_000_000


class CueGatePOMDP:
    """Only [position, cue] is observed; phase/goal/alignment are hidden."""

    action_space = (0, 1)
    obs_dim = 2

    def __init__(
        self, seed: int = 0, gate: float = 0.5, step_size: float = 0.25,
    ):
        self.gate = float(gate)
        self.step_size = float(step_size)
        self.rng = np.random.RandomState(int(seed))
        self.reset()

    def reset(self) -> np.ndarray:
        self.position = 0.0
        self.phase = 0
        self.goal_id = 0
        self.alignment = 0.0
        self.cue = int(self.rng.randint(2))
        self.step_count = 0
        return self.obs()

    def obs(self) -> np.ndarray:
        return np.asarray([self.position, float(self.cue)])

    def step(self, action: int):
        direction = 1.0 if int(action) == 1 else -1.0
        self.position = float(np.clip(
            self.position + direction * self.step_size, 0.0, 1.0,
        ))
        signal = Signal()
        done = False
        if self.phase == 0:
            self.alignment = float(np.clip(
                self.position / self.gate, 0.0, 1.0,
            ))
            if self.position >= self.gate - 1e-9:
                self.phase = 1
                self.goal_id = 1 if self.cue == 0 else 2
                self.alignment = 0.0
        elif self.phase == 1:
            target = 0.0 if self.cue == 0 else 1.0
            self.alignment = float(np.clip(
                1.0 - abs(self.position - target), 0.0, 1.0,
            ))
            if abs(self.position - target) <= 1e-9:
                self.phase = 2
                self.goal_id = 3
                self.alignment = 1.0
                done = True
                signal = Signal(dopamine=1.0, done=True)
        self.step_count += 1
        return self.obs(), signal, done


def collect_sequences(
    episodes: int = 200, seed: int = 0, max_steps: int = 16,
):
    rng = np.random.RandomState(int(seed))
    sequences = []
    for episode in range(int(episodes)):
        world_seed = seed * 1000 + episode
        env = CueGatePOMDP(seed=world_seed)
        obs = env.reset()
        signal = Signal()
        rows = []
        for _ in range(int(max_steps)):
            action = int(rng.randint(2))
            rows.append({
                "obs": np.asarray(obs, dtype=float),
                "phase": int(env.phase),
                "goal_id": int(env.goal_id),
                "alignment": float(env.alignment),
                "action": action,
                "signal": signal,
                "world_seed": world_seed,
            })
            obs, signal, done = env.step(action)
            if done:
                break
        rows.append({
            "obs": np.asarray(obs, dtype=float),
            "phase": int(env.phase),
            "goal_id": int(env.goal_id),
            "alignment": float(env.alignment),
            "action": None,
            "signal": signal,
            "world_seed": world_seed,
        })
        sequences.append(rows)
    return sequences


def _history_features(history, window: int = 4, quadratic: bool = True):
    """Features from the last observations; generic history statistics."""
    history = list(history)
    if not history:
        raise ValueError("history cannot be empty")
    first = history[0]
    padded = [first] * max(window - len(history), 0) + history[-window:]
    window_values = np.concatenate([np.asarray(item) for item in padded])
    positions = np.asarray([item[0] for item in padded])
    cue = float(history[-1][1])
    base = np.concatenate([
        window_values,
        [positions.min(), positions.max(), positions.mean(), cue],
    ])
    if not quadratic:
        return base
    parts = [base]
    for first_index in range(base.size):
        for second_index in range(first_index, base.size):
            parts.append(
                base[first_index] * base[second_index] * np.ones(1)
            )
    return np.concatenate(parts)


def _build_dataset(sequences, window: int = 4):
    features = []
    targets = []
    labels = []
    for rows in sequences:
        count = len(rows)
        for index in range(count):
            features.append(_history_features(
                [row["obs"] for row in rows[max(0, index - window + 1):index + 1]],
                window=window,
            ))
            target = []
            for horizon in (1, 2, 4):
                future = rows[min(count - 1, index + horizon)]
                target.append(float(future["obs"][0]))
            for horizon in (1, 2, 4):
                success = any(
                    rows[min(count - 1, index + offset)]["phase"] == 2
                    for offset in range(1, horizon + 1)
                )
                target.append(1.0 if success else 0.0)
            for horizon in (1, 2, 4):
                future = rows[min(count - 1, index + horizon)]
                target.append(1.0 if future["phase"] == 2 else 0.0)
            targets.append(target)
            labels.append((
                int(rows[index]["phase"]), int(rows[index]["goal_id"]),
            ))
    return np.asarray(features), np.asarray(targets), labels


class MacroEncoder:
    """Multi-horizon linear predictor over history features."""

    def __init__(self, window: int = 4, ridge: float = 1e-2):
        self.window = int(window)
        self.ridge = float(ridge)
        self.mean = None
        self.std = None
        self.weights = None
        self.z_mean = None
        self.z_std = None

    def fit(self, sequences) -> "MacroEncoder":
        features, targets, _labels = _build_dataset(
            sequences, self.window,
        )
        self.mean = features.mean(axis=0)
        self.std = features.std(axis=0) + 1e-9
        design = (features - self.mean) / self.std
        gram = (
            design.T @ design
            + self.ridge * np.eye(design.shape[1])
        )
        self.weights = np.linalg.solve(gram, design.T @ targets)
        prediction = design @ self.weights
        z = np.column_stack([
            prediction[:, 1], prediction[:, 2],
            prediction[:, 3], prediction[:, 4], prediction[:, 8],
        ])
        self.z_mean = z.mean(axis=0)
        self.z_std = z.std(axis=0) + 1e-9
        return self

    def encode(self, history) -> np.ndarray:
        features = _history_features(history, self.window)
        design = (features - self.mean) / self.std
        prediction = design @ self.weights
        z = np.asarray([
            prediction[1], prediction[2],
            prediction[3], prediction[4], prediction[8],
        ])
        return (z - self.z_mean) / self.z_std


class KMeansModel:
    def __init__(self, clusters: int = 8, seed: int = 0, iterations: int = 60):
        self.clusters = int(clusters)
        self.seed = int(seed)
        self.iterations = int(iterations)
        self.centers = None

    def fit(self, values: np.ndarray) -> "KMeansModel":
        rng = np.random.RandomState(self.seed)
        count = len(values)
        chosen = rng.choice(count, self.clusters, replace=False)
        centers = values[chosen].copy()
        for _ in range(self.iterations):
            distance = (
                (values[:, None, :] - centers[None, :, :]) ** 2
            ).sum(axis=2)
            assignment = distance.argmin(axis=1)
            updated = centers.copy()
            for index in range(self.clusters):
                mask = assignment == index
                if mask.any():
                    updated[index] = values[mask].mean(axis=0)
            if np.allclose(updated, centers):
                break
            centers = updated
        self.centers = centers
        return self

    def predict(self, value: np.ndarray) -> int:
        distance = ((self.centers - value[None, :]) ** 2).sum(axis=1)
        return int(distance.argmin())


class ClusterSmoother:
    def __init__(self, persistence: int = 2):
        self.persistence = max(int(persistence), 1)
        self.current = None
        self.pending = None
        self.count = 0

    def reset(self) -> None:
        self.current = None
        self.pending = None
        self.count = 0

    def update(self, cluster: int) -> int:
        cluster = int(cluster)
        if self.current is None:
            self.current = cluster
            return cluster
        if cluster == self.current:
            self.pending = None
            self.count = 0
            return self.current
        if cluster == self.pending:
            self.count += 1
        else:
            self.pending = cluster
            self.count = 1
        if self.count >= self.persistence:
            self.current = cluster
            self.pending = None
            self.count = 0
        return int(self.current)


class GaussianHMM:
    """Sticky diagonal-Gaussian HMM for macro-state segmentation."""

    def __init__(
        self, n_states: int = 6, sticky: float = 5.0,
        iterations: int = 30, seed: int = 0, var_floor: float = 1e-3,
    ):
        self.n_states = int(n_states)
        self.sticky = float(sticky)
        self.iterations = int(iterations)
        self.seed = int(seed)
        self.var_floor = float(var_floor)
        self.pi = None
        self.A = None
        self.means = None
        self.vars = None
        self.belief = None

    @staticmethod
    def _logsumexp(values, axis=None):
        maximum = np.max(values, axis=axis, keepdims=True)
        result = maximum + np.log(np.sum(
            np.exp(values - maximum), axis=axis, keepdims=True,
        ))
        return np.squeeze(result, axis=axis)

    def _log_emission(self, values: np.ndarray) -> np.ndarray:
        return -0.5 * np.sum(
            np.log(2.0 * np.pi * self.vars)
            + (values[None, :] - self.means) ** 2 / self.vars,
            axis=1,
        )

    def fit(self, sequences) -> "GaussianHMM":
        rng = np.random.RandomState(self.seed)
        flat = np.concatenate(sequences, axis=0)
        chosen = rng.choice(len(flat), self.n_states, replace=False)
        self.means = flat[chosen].copy()
        self.vars = np.tile(
            flat.var(axis=0) + self.var_floor,
            (self.n_states, 1),
        )
        self.pi = np.ones(self.n_states) / self.n_states
        self.A = np.full(
            (self.n_states, self.n_states),
            0.1 / max(self.n_states - 1, 1),
        )
        np.fill_diagonal(self.A, 0.9)
        previous = -np.inf
        for _ in range(self.iterations):
            gammas = []
            xis = []
            total = 0.0
            for values in sequences:
                length = len(values)
                emission = np.vstack([
                    self._log_emission(values[index])
                    for index in range(length)
                ])
                log_a = np.log(self.A + 1e-12)
                log_pi = np.log(self.pi + 1e-12)
                alpha = np.zeros((length, self.n_states))
                alpha[0] = log_pi + emission[0]
                for step in range(1, length):
                    alpha[step] = self._logsumexp(
                        alpha[step - 1][:, None] + log_a, axis=0,
                    ) + emission[step]
                loglik = self._logsumexp(alpha[-1])
                total += loglik
                beta = np.zeros((length, self.n_states))
                for step in range(length - 2, -1, -1):
                    beta[step] = self._logsumexp(
                        log_a + (
                            emission[step + 1] + beta[step + 1]
                        )[None, :],
                        axis=1,
                    )
                gamma = np.exp(alpha + beta - loglik)
                gammas.append(gamma)
                xi = np.zeros((length - 1, self.n_states, self.n_states))
                for step in range(length - 1):
                    xi[step] = np.exp(
                        alpha[step][:, None] + log_a
                        + (emission[step + 1] + beta[step + 1])[None, :]
                        - loglik
                    )
                xis.append(xi)
            self.pi = np.mean([gamma[0] for gamma in gammas], axis=0)
            self.pi = np.maximum(self.pi, 1e-6)
            self.pi /= self.pi.sum()
            counts = np.sum([xi.sum(axis=0) for xi in xis], axis=0)
            counts += np.eye(self.n_states) * self.sticky
            self.A = counts / counts.sum(axis=1, keepdims=True)
            flat = np.concatenate(sequences, axis=0)
            for state in range(self.n_states):
                weights = np.concatenate([
                    gamma[:, state] for gamma in gammas
                ])
                mass = weights.sum()
                if mass <= 0.0:
                    continue
                self.means[state] = (
                    weights[:, None] * flat
                ).sum(axis=0) / mass
                self.vars[state] = (
                    weights[:, None] * (flat - self.means[state]) ** 2
                ).sum(axis=0) / mass
                self.vars[state] = np.maximum(
                    self.vars[state], self.var_floor,
                )
            if abs(total - previous) < 1e-4:
                break
            previous = total
        self.belief = self.pi.copy()
        return self

    def reset(self) -> None:
        self.belief = self.pi.copy()

    def update(self, values: np.ndarray) -> int:
        emission = self._log_emission(values)
        log_a = np.log(self.A + 1e-12)
        log_belief = np.log(self.belief + 1e-12)
        posterior = self._logsumexp(
            log_belief[:, None] + log_a, axis=0,
        ) + emission
        posterior -= self._logsumexp(posterior)
        self.belief = np.exp(posterior)
        return int(np.argmax(self.belief))

    def filter_beliefs(self, sequences) -> np.ndarray:
        beliefs = []
        for values in sequences:
            self.reset()
            for step in range(len(values)):
                self.update(values[step])
                beliefs.append(self.belief.copy())
        return np.asarray(beliefs)


class KMeansSegmenter:
    def __init__(self, model: KMeansModel, persistence: int = 2):
        self.model = model
        self.smoother = ClusterSmoother(persistence)
        self.belief_cluster = 0
        self.cluster = 0

    def reset(self) -> None:
        self.smoother.reset()
        self.belief_cluster = 0
        self.cluster = 0

    def update(self, value: np.ndarray) -> int:
        self.cluster = self.smoother.update(self.model.predict(value))
        self.belief_cluster = int(self.cluster)
        return int(self.cluster)


class HMMSegmenter:
    def __init__(
        self, model: GaussianHMM, persistence: int = 2,
        belief_model: KMeansModel | None = None,
        belief_persistence: int = 2,
    ):
        self.model = model
        self.smoother = ClusterSmoother(persistence)
        self.belief_model = belief_model
        self.belief_smoother = ClusterSmoother(belief_persistence)
        self.belief_cluster = 0
        self.cluster = 0

    def reset(self) -> None:
        self.model.reset()
        self.smoother.reset()
        self.belief_smoother.reset()
        self.belief_cluster = 0
        self.cluster = 0

    def update(self, value: np.ndarray) -> int:
        raw_state = self.model.update(value)
        self.cluster = self.smoother.update(raw_state)
        if self.belief_model is not None:
            raw_belief = self.belief_model.predict(self.model.belief)
            self.belief_cluster = self.belief_smoother.update(raw_belief)
        else:
            self.belief_cluster = self.cluster
        return int(self.cluster)


def _encode_sequence(encoder, segmenter, sequence):
    segmenter.reset()
    history = []
    rows = []
    max_pos = 0.0
    for row in sequence:
        max_pos = max(max_pos, float(row["obs"][0]))
        history.append(np.asarray(row["obs"], dtype=float))
        z = encoder.encode(history)
        state = segmenter.update(z)
        rows.append({
            **row,
            "z": z,
            "cluster": int(state),
            "belief_cluster": int(getattr(
                segmenter, "belief_cluster", state,
            )),
            "max_pos": float(max_pos),
        })
    return rows


def _rule_state(row) -> np.ndarray:
    return np.concatenate([
        [float(row["obs"][0])],
        np.asarray(row["z"], dtype=float),
        [
            float(row["cluster"]),
            float(row.get("max_pos", row["obs"][0])),
            float(row.get("belief_cluster", row["cluster"])),
            float(row["obs"][1]),
        ],
    ])


MICRO = np.asarray([0], dtype=int)
# state = [position, z0..z4, cluster, max_pos, belief_cluster, cue]
MACRO = np.asarray([1, 2, 3, 4, 5, 6, 7, 8], dtype=int)
# Frame conditions must stay stable across a requirement execution: no
# max_pos/belief (which change) and no cluster (which may flicker).
FRAME_CONDITION = np.asarray([0, 9], dtype=int)


def _macro_key(row):
    return (
        int(round(float(row["cluster"]))),
        int(round(float(row["obs"][1]))),
        int(round(float(row.get("belief_cluster", row["cluster"])))),
    )


def _state_macro_key(state: State):
    values = state.as_array()
    return (
        int(round(float(values[6]))),
        int(round(float(values[9]))),
        int(round(float(values[8]))),
    )


class LearnedMacroGoal:
    level = 1

    def __init__(self, goal_macro):
        self.goal_macro = goal_macro

    def request(self, state: State) -> TransitionRequest:
        values = state.as_array()
        cue = int(round(float(values[9])))
        goal = np.asarray(self.goal_macro[cue], dtype=float)
        desired = np.zeros(10, dtype=float)
        desired[MACRO] = goal
        mask = np.zeros(10, dtype=bool)
        mask[MACRO] = True
        return TransitionRequest(
            level=1, desired=desired, desired_mask=mask,
            context={"macro_key": _state_macro_key(state)},
        )

    def distance(self, state: State) -> float:
        request = self.request(state)
        return state_distance(
            state, request.desired, mask=request.desired_mask,
        )

    def satisfied(self, state: State) -> bool:
        return self.distance(state) <= 0.1


class MacroSelector(RuleSelector):
    """Filter no-op and unchanged-cluster macro rules before scoring."""

    def select(
        self, bank, level, state, request, top_k=1,
    ):
        base = super().select(
            bank, level, state, request, top_k=max(int(top_k) * 8, 8),
        )
        if level != 1:
            return base
        current_pos = float(state.as_array()[0])
        current_cluster = int(round(float(state.as_array()[6])))
        filtered = []
        for score, rule in base.candidates:
            if rule.requirement is not None:
                target_pos = float(rule.requirement.target[0])
                if abs(target_pos - current_pos) <= 0.02:
                    continue
                if (
                    rule.effect.target is not None
                    and rule.effect.target.size >= 6
                    and not rule.effect.terminal
                ):
                    target_cluster = int(round(float(
                        rule.effect.target[5]
                    )))
                    if target_cluster == current_cluster:
                        continue
            filtered.append((score, rule))
        filtered = filtered[:max(int(top_k), 1)]
        selected = (
            filtered[0][1]
            if filtered and filtered[0][0] >= self.min_score
            else None
        )
        return RuleSelection(
            rule=selected,
            score=float(filtered[0][0]) if filtered else 0.0,
            candidates=tuple(filtered),
        )


def _frame_condition(state: State, context):
    return VectorCondition(
        state.as_array()[FRAME_CONDITION].copy(),
        radius=0.02,
        indices=FRAME_CONDITION,
    )


def _frame_rule(bank, state, action):
    matches = [
        rule for rule in bank.match(0, state, {})
        if rule.action is not None and int(rule.action) == int(action)
    ]
    if not matches:
        return None
    return max(matches, key=lambda item: (item.reliability, item.support))


def learn_frame_rules(encoded_rows, seed=0):
    rng = np.random.RandomState(seed)
    bank = RuleBank()
    learner = RuleLearner(
        bank, error_threshold=0.05, effect_rate=0.5,
        condition_factory=_frame_condition,
    )
    for rows in encoded_rows:
        for index in range(len(rows) - 1):
            row = rows[index]
            next_row = rows[index + 1]
            action = row.get("action")
            if action is None:
                continue
            action = int(action)
            state = State(_rule_state(row))
            next_state = State(_rule_state(next_row))
            rule = _frame_rule(bank, state, action)
            if rule is None:
                error = float("inf")
            else:
                predicted = rule.effect.outcome(state)
                error = abs(
                    next_state.as_array()[0] - predicted[0]
                )
            learner.observe(
                0, state, action, next_state, Signal(),
                prediction_error=error,
                effect_indices=MICRO,
            )
    return bank


def collect_macro_segments(encoded_rows, bank, seed=0):
    segments = {}
    for rows in encoded_rows:
        index = 0
        while index < len(rows) - 1:
            start = rows[index]
            start_cluster = int(start["cluster"])
            start_key = _macro_key(start)
            rule_ids = []
            used = 0
            end_index = index
            terminal = False
            while end_index < len(rows) - 1:
                row = rows[end_index]
                next_row = rows[end_index + 1]
                action = row.get("action")
                if action is not None:
                    rule = _frame_rule(
                        bank, State(_rule_state(row)), int(action),
                    )
                    if rule is not None:
                        rule_ids.append(rule.id)
                used += 1
                end_index += 1
                terminal = bool(next_row["signal"].done)
                if int(next_row["cluster"]) != start_cluster:
                    break
                if terminal:
                    break
            if rule_ids and end_index < len(rows):
                end = rows[end_index]
                end_key = _macro_key(end)
                if int(end["cluster"]) != start_cluster or terminal:
                    segments.setdefault(start_key, []).append({
                        "start": State(_rule_state(start)),
                        "end": State(_rule_state(end)),
                        "start_key": start_key,
                        "end_key": end_key,
                        "rule_ids": tuple(rule_ids),
                        "duration": used,
                        "terminal": bool(terminal),
                        "goal": terminal and float(end["signal"].dopamine) > 0.5,
                        "world_seed": int(start["world_seed"]),
                        "prefix_actions": tuple(row["action"] for row in rows[:index]),
                        "micro_path": tuple(
                            float(row["obs"][0]) for row in rows[index:end_index + 1]
                        ),
                    })
            index = max(end_index, index + 1)
    return segments


def _replay_macro_candidate(bank, rule, segment, encoder, segmenter):
    env = MacroStateEnv(segment["world_seed"], encoder, segmenter)
    state = State(env.reset())
    for action in segment["prefix_actions"]:
        values, _, done = env.step(action)
        if done:
            return "prefix_terminated"
        state = State(values)
    if not np.allclose(state.as_array(), segment["start"].as_array()):
        raise ValueError("held-out replay did not reproduce the segment start")

    def step_env(current, frame_rule, _request):
        if frame_rule.action is None:
            return RuleOutcome(state=current, success=False, steps=0)
        values, signal, _done = env.step(frame_rule.action)
        return RuleOutcome(state=State(values), signal=signal)

    executor = RuleExecutor(
        bank, RuleSelector(), primitive=step_env, learn=False, tolerance=0.02,
    )
    outcome = executor.execute(
        state, TransitionRequest(level=1, context={"macro_key": segment["start_key"]}),
        rule=rule,
    )
    if not outcome.success or not outcome.states:
        return "requirement_unreached"
    actual_end = outcome.states[-1]
    if bool(outcome.signal.done) != rule.effect.terminal or (
        bool(outcome.signal.done and outcome.signal.dopamine > 0.5) != rule.effect.goal
    ):
        return "terminal_or_goal_mismatch"
    if _state_macro_key(actual_end) != segment["end_key"]:
        return "stage_mismatch"
    return "reached"


def _macro_candidate(start_key, segment):
    end = segment["end"].as_array()
    return Rule(
        level=1,
        condition=ContextCondition("macro_key", start_key),
        effect=RuleEffect(
            target=end[MACRO].copy(), indices=MACRO,
            duration=segment["duration"], terminal=segment["terminal"],
            goal=segment["goal"],
        ),
        requirement=RuleEffect(target=end[MICRO].copy(), indices=MICRO),
        children=segment["rule_ids"],
    )


def _select_macro_candidate(bank, start_key, group, encoder, segmenter):
    """Choose a requirement and deadline on training replays before admission."""
    prototypes = {}
    for segment in group:
        position = tuple(segment["end"].as_array()[MICRO])
        prototypes.setdefault((position, segment["duration"]), []).append(segment)
    shortest = min(group, key=lambda segment: segment["duration"])
    shortest_key = (tuple(shortest["end"].as_array()[MICRO]), shortest["duration"])
    ranked = sorted(prototypes, key=lambda key: (-len(prototypes[key]), key[1], key[0]))
    keys = [shortest_key] + [key for key in ranked if key != shortest_key][:7]

    # Give each training world one vote for this transition group.
    by_world = {}
    for segment in group:
        by_world.setdefault(segment["world_seed"], segment)
    samples = list(by_world.values())
    if len(samples) > 24:
        indices = np.linspace(0, len(samples) - 1, 24, dtype=int)
        samples = [samples[index] for index in indices]

    trials = []
    for key in keys:
        candidate = _macro_candidate(start_key, prototypes[key][0])
        reached = sum(
            _replay_macro_candidate(bank, candidate, sample, encoder, segmenter) == "reached"
            for sample in samples
        )
        trials.append((candidate, {
            "requirement": float(candidate.requirement.target[0]),
            "duration": candidate.effect.duration,
            "training_worlds": len(samples), "reached": reached,
            "support": len(prototypes[key]),
        }))
    # Preserve the original prototype when replay yields no improvement.
    best, _ = max(trials, key=lambda trial: trial[1]["reached"])
    return best, [stats for _, stats in trials]


def learn_macro_rules(bank, train, heldout, encoder, segmenter, *, replay_selection=False):
    learner = RuleLearner(bank)
    accepted = {}
    rejected = {}
    validation = {}
    for start_key, candidates in train.items():
        by_end = {}
        for candidate in candidates:
            group_key = (
                candidate["end_key"], candidate["terminal"], candidate["goal"],
            )
            by_end.setdefault(group_key, []).append(candidate)
        for (end_key, terminal, goal), group in by_end.items():
            trials = []
            if replay_selection:
                candidate, trials = _select_macro_candidate(
                    bank, start_key, group, encoder, segmenter,
                )
            else:
                shortest = min(group, key=lambda item: item["duration"])
                candidate = _macro_candidate(start_key, shortest)
            stats = Counter()

            def validate(
                rule, start_key=start_key, end_key=end_key,
                terminal=terminal, goal=goal, stats=stats,
            ):
                segments = [
                    segment for segment in heldout.get(start_key, [])
                    if segment["end_key"] == end_key
                    and segment["terminal"] == terminal
                    and segment["goal"] == goal
                ]
                if not segments:
                    return False
                stats.update(
                    _replay_macro_candidate(bank, rule, probe, encoder, segmenter)
                    for probe in segments
                )
                required = max(1, int(np.ceil(0.5 * len(segments))))
                return stats["reached"] >= required

            rule = learner.compose_if_better(
                candidate.children, 1, candidate.condition, candidate.effect,
                validate=validate, requirement=candidate.requirement,
            )
            key = (start_key, end_key, terminal, goal)
            validation[key] = {
                "training_segments": len(group), "duration": candidate.effect.duration,
                "requirement": float(candidate.requirement.target[0]),
                "heldout": dict(stats),
            }
            if trials:
                validation[key]["training_trials"] = trials
            if rule is None:
                rejected[key] = candidate.effect.duration
            else:
                # Write held-out validation back into reliability/support.
                for _ in range(stats["reached"]):
                    bank.update(rule.id, True, 0.0)
                for _ in range(
                    sum(stats.values()) - stats["reached"]
                ):
                    bank.update(rule.id, False, 1.0)
                accepted[key] = int(rule.id)
    return {
        "accepted": accepted,
        "rejected": rejected,
        "validation": validation,
        "macro_rules": len(bank.rules(1)),
    }


def _purity(labels, clusters):
    from collections import defaultdict
    counts = defaultdict(lambda: defaultdict(int))
    for cluster, label in zip(clusters, labels):
        counts[int(cluster)][label] += 1
    correct = sum(max(item.values()) for item in counts.values())
    return float(correct) / float(max(len(labels), 1))


def _goal_features(encoded_rows):
    by_cue = {0: [], 1: []}
    for rows in encoded_rows:
        for row in rows:
            if int(row["phase"]) == 2:
                cue = int(round(row["obs"][1]))
                by_cue[cue].append(np.concatenate([
                    np.asarray(row["z"]),
                    [
                        float(row["cluster"]),
                        float(row["max_pos"]),
                        float(row.get("belief_cluster", row["cluster"])),
                    ],
                ]))
    goal_macro = {}
    for cue, values in by_cue.items():
        if values:
            goal_macro[cue] = np.mean(np.asarray(values), axis=0)
        else:
            goal_macro[cue] = np.zeros(8)
    return goal_macro


class MacroStateEnv:
    """Expose the learned rule state as the environment observation."""

    action_space = (0, 1)

    def __init__(self, seed, encoder, segmenter, window=4):
        self.env = CueGatePOMDP(seed=seed)
        self.encoder = encoder
        self.segmenter = segmenter
        self.window = int(window)
        self.history = []
        self.obs_dim = 10

    def reset(self):
        obs = self.env.reset()
        self.segmenter.reset()
        self.history = [np.asarray(obs, dtype=float)]
        self.max_pos = float(obs[0])
        z = self.encoder.encode(self.history)
        self._z = z
        self._cluster = self.segmenter.update(z)
        self._belief_cluster = int(getattr(
            self.segmenter, "belief_cluster", self._cluster,
        ))
        return np.concatenate([
            [obs[0]], z,
            [
                float(self._cluster), self.max_pos,
                float(self._belief_cluster), obs[1],
            ],
        ])

    def step(self, action):
        obs, signal, done = self.env.step(int(action))
        self.max_pos = max(self.max_pos, float(obs[0]))
        self.history.append(np.asarray(obs, dtype=float))
        z = self.encoder.encode(self.history)
        self._z = z
        self._cluster = self.segmenter.update(z)
        self._belief_cluster = int(getattr(
            self.segmenter, "belief_cluster", self._cluster,
        ))
        state = np.concatenate([
            [obs[0]], z,
            [
                float(self._cluster), self.max_pos,
                float(self._belief_cluster), obs[1],
            ],
        ])
        return state, signal, done


def evaluate_rule(
    bank, encoder, segmenter, goal_macro,
    episodes=20, seed_base=EVAL_SEED_BASE,
):
    planner = RulePlanner(
        LearnedMacroGoal(goal_macro), bank, MacroSelector(),
        fallback=None, tolerance=0.02,
    )
    successes = 0
    steps = []
    for episode in range(int(episodes)):
        macro_env = MacroStateEnv(
            seed_base + episode, encoder=encoder, segmenter=segmenter,
        )
        state = State(macro_env.reset())
        used = 0
        for _ in range(16):
            plan = planner.plan(
                state, None, None, ScalarObjective(0.9), (0, 1),
                np.zeros(0),
            )
            if not plan.actions:
                break
            next_state, signal, done = macro_env.step(int(plan.actions[0]))
            used += 1
            state = State(next_state)
            if done:
                if signal.dopamine > 0.5:
                    successes += 1
                break
        steps.append(used)
    return {
        "success_rate": successes / float(max(episodes, 1)),
        "mean_steps": float(np.mean(steps)) if steps else 0.0,
    }


def evaluate_q(mode, encoder, segmenter, seed=0, episodes=20,
               seed_base=EVAL_SEED_BASE):
    config = SystemConfig(
        rounds=3, steps_per_round=300, max_episode_steps=16,
        horizon=2, epsilon=0.3, epsilon_decay=0.5, seed=seed,
    )
    kwargs = dict(
        quadratic=True, ridge=1e-2, inner_iters=4, tau=0.3,
        feature_map="quadratic", replay_size=1200,
    )
    if mode == "raw":
        system = build_reference_q_system(
            lambda value: CueGatePOMDP(seed=value), config,
            memory=WindowMemory(2, history=4), **kwargs,
        )
    else:
        system = build_reference_q_system(
            lambda value: MacroStateEnv(
                value, encoder, segmenter,
            ), config, **kwargs,
        )
    system.run()
    metrics = system.evaluate(
        worlds=int(episodes), seed_base=seed_base,
    )
    return {
        "success_rate": float(metrics["success_rate"]),
        "mean_steps": float(metrics["mean_steps"]),
        "mean_return": float(metrics["mean_return"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--clusters", type=int, default=6)
    parser.add_argument(
        "--segmenter", choices=("kmeans", "hmm"), default="hmm",
    )
    parser.add_argument("--sticky", type=float, default=5.0)
    parser.add_argument("--persistence", type=int, default=2)
    parser.add_argument("--hmm-iters", type=int, default=30)
    parser.add_argument("--belief-clusters", type=int, default=4)
    parser.add_argument("--belief-persistence", type=int, default=2)
    parser.add_argument(
        "--output", type=Path,
        default=_ROOT / "results" / "architecture_learned_macro.json",
    )
    args = parser.parse_args()

    report = {
        "task": "cue_gate_pomdp",
        "seeds": int(args.seeds),
        "episodes": int(args.episodes),
        "clusters": int(args.clusters),
        "segmenter": str(args.segmenter),
        "sticky": float(args.sticky),
        "persistence": int(args.persistence),
        "belief_clusters": int(args.belief_clusters),
        "belief_persistence": int(args.belief_persistence),
        "rule": [],
        "q_raw": [],
        "q_macro": [],
    }
    for seed in range(int(args.seeds)):
        eval_seed_base = EVAL_SEED_BASE + seed * args.eval_episodes
        sequences = collect_sequences(
            episodes=args.episodes, seed=seed,
        )
        encoder = MacroEncoder().fit(sequences)
        features, _targets, labels = _build_dataset(sequences)
        design = (features - encoder.mean) / encoder.std
        prediction = design @ encoder.weights
        z_all = np.column_stack([
            prediction[:, 1], prediction[:, 2],
            prediction[:, 3], prediction[:, 4], prediction[:, 8],
        ])
        z_all = (z_all - encoder.z_mean) / encoder.z_std
        if args.segmenter == "hmm":
            z_sequences = []
            for sequence in sequences:
                history = []
                values = []
                for row in sequence:
                    history.append(row["obs"])
                    values.append(encoder.encode(history))
                z_sequences.append(np.asarray(values))
            hmm = GaussianHMM(
                n_states=args.clusters, sticky=args.sticky,
                iterations=args.hmm_iters, seed=seed,
            ).fit(z_sequences)
            belief_model = None
            if args.belief_clusters > 0:
                belief_model = KMeansModel(
                    clusters=args.belief_clusters, seed=seed,
                ).fit(hmm.filter_beliefs(z_sequences))
            segmenter = HMMSegmenter(
                hmm, persistence=args.persistence,
                belief_model=belief_model,
                belief_persistence=args.belief_persistence,
            )
        else:
            kmeans = KMeansModel(
                clusters=args.clusters, seed=seed,
            ).fit(z_all)
            segmenter = KMeansSegmenter(
                kmeans, persistence=args.persistence,
            )
        encoded = [
            _encode_sequence(encoder, segmenter, sequence)
            for sequence in sequences
        ]
        clusters = [
            row["cluster"] for rows in encoded for row in rows
        ]
        purity = _purity(labels, clusters)
        bank = learn_frame_rules(encoded, seed=seed)
        segments = collect_macro_segments(encoded, bank, seed=seed)
        heldout_sequences = collect_sequences(
            episodes=max(args.episodes // 3, 20), seed=seed + 100,
        )
        heldout_encoded = [
            _encode_sequence(encoder, segmenter, sequence)
            for sequence in heldout_sequences
        ]
        heldout_segments = collect_macro_segments(
            heldout_encoded, bank, seed=seed + 100,
        )
        macro = learn_macro_rules(bank, segments, heldout_segments, encoder, segmenter)
        goal_macro = _goal_features(encoded)
        rule_metrics = evaluate_rule(
            bank, encoder, segmenter, goal_macro,
            episodes=args.eval_episodes, seed_base=eval_seed_base,
        )
        rule_metrics.update({
            "training_seed": seed,
            "eval_seed_base": eval_seed_base,
            "purity": float(purity),
            "frame_rules": len(bank.rules(0)),
            "macro_rules": int(macro["macro_rules"]),
            "accepted": {
                str(key): value for key, value in macro["accepted"].items()
            },
        })
        report["rule"].append(rule_metrics)
        q_raw = evaluate_q(
            "raw", encoder, segmenter, seed=seed,
            episodes=args.eval_episodes, seed_base=eval_seed_base,
        )
        q_raw["training_seed"] = seed
        report["q_raw"].append(q_raw)
        q_macro = evaluate_q(
            "macro", encoder, segmenter, seed=seed,
            episodes=args.eval_episodes, seed_base=eval_seed_base,
        )
        q_macro["training_seed"] = seed
        report["q_macro"].append(q_macro)
        print(
            "seed=%d purity=%.3f rule=%.2f q_raw=%.2f q_macro=%.2f "
            "frame=%d macro=%d accepted=%d"
            % (
                seed, purity, rule_metrics["success_rate"],
                q_raw["success_rate"], q_macro["success_rate"],
                rule_metrics["frame_rules"], rule_metrics["macro_rules"],
                len(rule_metrics["accepted"]),
            ),
            flush=True,
        )

    for name in ("rule", "q_raw", "q_macro"):
        rows = report[name]
        report[name] = {
            "rows": rows,
            "mean_success_rate": float(np.mean([
                row["success_rate"] for row in rows
            ])),
            "mean_steps": float(np.mean([
                row["mean_steps"] for row in rows
            ])),
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    for name in ("rule", "q_raw", "q_macro"):
        values = report[name]
        print(
            "%s success=%.3f steps=%.2f"
            % (
                name, values["mean_success_rate"],
                values["mean_steps"],
            )
        )
    print("report=%s" % args.output)


if __name__ == "__main__":
    main()
