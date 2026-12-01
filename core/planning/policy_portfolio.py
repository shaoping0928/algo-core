"""Block-level portfolio selection over chained-search depths.

The stable shallow policy remains one arm of the portfolio.  At each block
boundary every arm is scored on the current state (a short shadow rollout), the
arms' win rates are updated, and one arm is selected by an upper confidence
bound.  The arm then runs for a whole block of episodes, and the block's mean
survival provides a strong win/loss update.  Block-level selection is what lets
a conservative arm show its post-refit trajectory; per-episode selection can
only see the immediate episode.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Mapping, Optional


class PolicyPortfolio:
    """Task-agnostic block portfolio with shadow scores and UCB selection."""

    def __init__(
        self,
        policies: List[Mapping],
        exploration: float = 1.0,
        feedback_weight: float = 3.0,
        recent_window: int = 10,
        success_margin: float = 1.0,
        rollout_steps: int = 16,
        block_size: int = 10,
    ):
        if not policies:
            raise ValueError("policies must not be empty")
        if float(exploration) < 0.0:
            raise ValueError("exploration must be non-negative")
        if float(feedback_weight) < 0.0:
            raise ValueError("feedback_weight must be non-negative")
        if int(recent_window) < 1:
            raise ValueError("recent_window must be positive")
        if int(rollout_steps) < 1:
            raise ValueError("rollout_steps must be positive")
        if int(block_size) < 1:
            raise ValueError("block_size must be positive")

        self.policies = [dict(policy) for policy in policies]
        self.exploration = float(exploration)
        self.feedback_weight = float(feedback_weight)
        self.success_margin = float(success_margin)
        self.rollout_steps = int(rollout_steps)
        self.block_size = int(block_size)
        self._recent: deque = deque(maxlen=int(recent_window))
        self.stats: Dict[str, dict] = {}
        for policy in self.policies:
            name = str(policy["name"])
            self.stats[name] = dict(
                wins=1.0,
                trials=2.0,
                score_sum=0.0,
                score_n=0,
                best_score=None,
                survival_sum=0.0,
                survival_n=0,
            )
        self.rounds = 0
        self.selected: Optional[str] = None
        self.last_scores: Dict[str, float] = {}
        self.events: List[dict] = []
        self.block_events: List[dict] = []
        self.current_episode: Optional[dict] = None
        self.episode_index = 0
        self.block_index = 0
        self.block_arm: Optional[str] = None
        self.block_frames: List[float] = []
        self.block_rewards: List[float] = []
        self.needs_select = False

    def begin_episode(self, eval_seed: int, episode: int) -> bool:
        """Advance the episode counter and report whether a block starts here."""
        self.episode_index += 1
        if (self.episode_index - 1) % self.block_size == 0:
            self.block_index += 1
            self.block_frames = []
            self.block_rewards = []
            self.block_arm = None
            self.selected = None
            self.last_scores = {}
            self.needs_select = True
        else:
            self.needs_select = False
        self.current_episode = dict(
            eval_seed=int(eval_seed),
            episode=int(episode),
            block=int(self.block_index),
        )
        return self.needs_select

    def observe_scores(self, scores: Mapping[str, float]) -> None:
        """Record one shadow comparison: the best-scoring arm gets a win."""
        if len(scores) < 2:
            return
        best = max(scores, key=lambda name: float(scores[name]))
        for name, value in scores.items():
            if name not in self.stats:
                continue
            stats = self.stats[name]
            stats["trials"] += 1.0
            stats["wins"] += 1.0 if name == best else 0.0
            stats["score_sum"] += float(value)
            stats["score_n"] += 1
            if stats["best_score"] is None or float(value) > stats["best_score"]:
                stats["best_score"] = float(value)
        self.last_scores = {name: float(value) for name, value in scores.items()}
        self.rounds += 1

    def select(self) -> str:
        """Upper-confidence-bound choice over the win-rate posterior."""
        total = sum(stats["trials"] for stats in self.stats.values()) + 1.0
        best_name = self.policies[0]["name"]
        best_ucb = -float("inf")
        for policy in self.policies:
            name = str(policy["name"])
            stats = self.stats[name]
            mean = stats["wins"] / stats["trials"]
            bonus = self.exploration * math.sqrt(
                2.0 * math.log(total) / stats["trials"]
            )
            ucb = mean + bonus
            if ucb > best_ucb:
                best_ucb = ucb
                best_name = name
        self.selected = best_name
        self.block_arm = best_name
        return best_name

    def record_episode(self, name: str, frames: float,
                       reward: Optional[float] = None) -> None:
        """Record one episode and apply block-level feedback at block end.

        ``reward`` is the task-supplied episode utility.  When omitted the
        portfolio keeps the historical survival score (``frames``); callers on
        a non-survival task pass the utility so the selector does not rank arms
        by a quantity the task never asked to maximise.
        """
        value = float(frames) if reward is None else float(reward)
        frame_value = float(frames)
        arm = self.block_arm or name
        stats = self.stats.get(arm)
        if stats is not None:
            stats["survival_sum"] += value
            stats["survival_n"] += 1
        self.block_frames.append(frame_value)
        self.block_rewards.append(value)
        if self.current_episode is not None:
            self.events.append(dict(
                **self.current_episode,
                selected=arm,
                scores=dict(self.last_scores),
                frames=int(frame_value),
                reward=None if reward is None else round(value, 6),
            ))
        if len(self.block_frames) < self.block_size:
            return
        block_mean = (
            float(sum(self.block_rewards)) / float(len(self.block_rewards))
        )
        frame_mean = (
            float(sum(self.block_frames)) / float(len(self.block_frames))
        )
        baseline = self.recent_mean()
        win = None
        if stats is not None and baseline > 0.0 and self.feedback_weight > 0.0:
            win = block_mean >= self.success_margin * baseline
            weight = self.feedback_weight
            stats["trials"] += weight
            stats["wins"] += weight if win else 0.0
        self.block_events.append(dict(
            block=int(self.block_index),
            arm=arm,
            episodes=len(self.block_rewards),
            mean_frames=round(frame_mean, 2),
            mean_reward=round(block_mean, 2),
            baseline=round(float(baseline), 2),
            win=win,
        ))
        self._recent.append(block_mean)
        self.block_frames = []
        self.block_rewards = []

    def recent_mean(self) -> float:
        if not self._recent:
            return 0.0
        return float(sum(self._recent)) / float(len(self._recent))

    def policy(self, name: str) -> dict:
        for policy in self.policies:
            if str(policy["name"]) == str(name):
                return policy
        raise KeyError(name)

    def snapshot(self) -> dict:
        return dict(
            selected=self.selected,
            block_arm=self.block_arm,
            block_size=int(self.block_size),
            block_index=int(self.block_index),
            episode_index=int(self.episode_index),
            rounds=int(self.rounds),
            recent_mean=round(self.recent_mean(), 3),
            last_scores=dict(self.last_scores),
            blocks=list(self.block_events),
            arms={
                name: dict(
                    wins=round(stats["wins"], 3),
                    trials=round(stats["trials"], 3),
                    mean=round(stats["wins"] / stats["trials"], 4),
                    best_score=(
                        None if stats["best_score"] is None
                        else round(stats["best_score"], 4)
                    ),
                    survival_mean=(
                        round(stats["survival_sum"] / stats["survival_n"], 2)
                        if stats["survival_n"] else None
                    ),
                    survival_n=int(stats["survival_n"]),
                )
                for name, stats in self.stats.items()
            },
        )
