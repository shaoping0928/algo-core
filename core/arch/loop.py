"""The closed loop: collect -> fit -> plan -> evaluate.

The orchestrator is intentionally thin.  It owns the state composition
(encoder + memory), the episode boundaries and the order of the component
updates; it owns no learning rule of its own.  Swapping any component for a
different implementation is therefore a constructor change, not a rewrite of
the loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence

import numpy as np

from .interfaces import BehaviorPolicy, Environment
from .reference import EpsilonGreedy, PlannerPolicy
from .types import Plan, State, StateTransition, Transition


@dataclass
class SystemConfig:
    rounds: int = 3
    steps_per_round: int = 300
    max_episode_steps: int = 50
    horizon: int = 3
    gamma: float = 0.99
    epsilon: float = 0.2
    epsilon_decay: float = 0.5
    min_epsilon: float = 0.05
    seed: int = 0
    max_history: int = 4


class System:
    """Wire a task adapter, a state abstraction, a model, a value field and a planner."""

    def __init__(
        self,
        env_factory: Callable[[int], Environment],
        encoder,
        memory,
        world,
        value,
        planner,
        objective,
        config: SystemConfig | None = None,
    ):
        self.env_factory = env_factory
        self.encoder = encoder
        self.memory = memory
        self.world = world
        self.value = value
        self.planner = planner
        self.objective = objective
        self.config = config or SystemConfig()
        env = env_factory(self.config.seed)
        self.action_space = tuple(int(a) for a in env.action_space)
        self.policy = PlannerPolicy(
            planner, world, value, objective, self.action_space,
        )
        self.behavior: BehaviorPolicy = EpsilonGreedy(
            self.policy, self.action_space,
            self.config.epsilon, seed=self.config.seed,
        )

    # ---- state composition -------------------------------------------------
    def state(self, obs: np.ndarray, history: np.ndarray) -> State:
        encoded = self.encoder.encode(obs, history)
        belief = np.asarray(self.memory.vector(), dtype=float).reshape(-1)
        vector = encoded.as_array()
        if belief.size:
            vector = np.concatenate([vector, belief])
        return State(vector)

    # ---- collection --------------------------------------------------------
    def collect_round(self, steps: int | None = None) -> List[Transition]:
        budget = int(steps if steps is not None else self.config.steps_per_round)
        transitions: List[Transition] = []
        episode = 0
        while len(transitions) < budget:
            env = self.env_factory(self.config.seed + episode)
            obs = np.asarray(env.reset(), dtype=float)
            self.encoder.reset()
            self.memory.reset()
            self.memory.update(obs)
            history = np.zeros(0, dtype=float)
            for step in range(self.config.max_episode_steps):
                state = self.state(obs, history)
                action = int(self.behavior.act(state))
                next_obs, signal, done = env.step(action)
                next_obs = np.asarray(next_obs, dtype=float)
                transitions.append(Transition(
                    obs=obs.copy(),
                    action=action,
                    next_obs=next_obs.copy(),
                    signal=signal,
                    episode=episode,
                    step=step,
                    history=history.copy(),
                ))
                self.encoder.observe(transitions[-1])
                history = np.concatenate(
                    [[float(action)], history]
                )[:self.config.max_history]
                self.memory.update(next_obs, signal)
                obs = next_obs
                if done or len(transitions) >= budget:
                    break
            episode += 1
        return transitions

    # ---- abstraction of collected rows ------------------------------------
    def encode_transitions(
        self, transitions: Sequence[Transition],
    ) -> List[StateTransition]:
        grouped: Dict[int, List[Transition]] = {}
        for row in transitions:
            grouped.setdefault(int(row.episode), []).append(row)
        encoded: List[StateTransition] = []
        for episode in sorted(grouped):
            rows = grouped[episode]
            self.encoder.reset()
            self.memory.reset()
            self.memory.update(rows[0].obs)
            for row in rows:
                state = self.state(row.obs, row.history)
                self.memory.update(row.next_obs, row.signal)
                next_state = self.state(row.next_obs, row.history)
                encoded.append(StateTransition(
                    state=state,
                    action=int(row.action),
                    next_state=next_state,
                    signal=row.signal,
                    episode=int(row.episode),
                    step=int(row.step),
                ))
        return encoded

    # ---- learning ----------------------------------------------------------
    def fit(self, transitions: Sequence[Transition]) -> List[StateTransition]:
        encoded = self.encode_transitions(transitions)
        self.world.fit(encoded)
        self.value.fit(encoded)
        return encoded

    # ---- evaluation --------------------------------------------------------
    def evaluate(self, worlds: int = 20, seed_base: int = 10_000) -> Dict[str, float]:
        success = 0
        pain = 0
        timeout = 0
        lengths = []
        returns = []
        for world in range(int(worlds)):
            env = self.env_factory(seed_base + world)
            obs = np.asarray(env.reset(), dtype=float)
            self.encoder.reset()
            self.memory.reset()
            self.memory.update(obs)
            history = np.zeros(0, dtype=float)
            steps = 0
            episode_return = 0.0
            for _ in range(self.config.max_episode_steps):
                state = self.state(obs, history)
                action = int(self.policy.act(state))
                next_obs, signal, done = env.step(action)
                next_obs = np.asarray(next_obs, dtype=float)
                steps += 1
                episode_return += float(signal.dopamine)
                if signal.pain > 0.5:
                    pain += 1
                    break
                if done and signal.dopamine > 0.5:
                    success += 1
                    break
                history = np.concatenate(
                    [[float(action)], history]
                )[:self.config.max_history]
                self.memory.update(next_obs, signal)
                obs = next_obs
                if done:
                    break
            else:
                timeout += 1
            lengths.append(steps)
            returns.append(episode_return)
        total = max(int(worlds), 1)
        return dict(
            success_rate=success / total,
            pain_rate=pain / total,
            timeout_rate=timeout / total,
            mean_steps=float(np.mean(lengths)),
            mean_return=float(np.mean(returns)),
        )

    # ---- the loop ----------------------------------------------------------
    def run(self) -> List[Dict[str, float]]:
        history: List[Dict[str, float]] = []
        for round_index in range(int(self.config.rounds)):
            if round_index > 0:
                self.behavior.epsilon = max(
                    self.config.min_epsilon,
                    self.config.epsilon
                    * (self.config.epsilon_decay ** round_index),
                )
            transitions = self.collect_round()
            self.fit(transitions)
            metrics = self.evaluate()
            metrics["round"] = round_index
            metrics["transitions"] = len(transitions)
            history.append(metrics)
        return history
