"""Episode-level portfolio selection over chained-search depths.

The stable shallow policy remains one arm of the portfolio.  At the start of
each episode every arm is scored on the current state (a shadow evaluation),
the arms' win rates are updated, and one arm is selected by an upper confidence
bound.  The realized survival then provides a strong win/loss update for the
selected arm, so success is reinforced and failure decays that arm without
retiring it from the pool.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Mapping, Optional


class PolicyPortfolio:
    """Task-agnostic win-rate portfolio with shadow scores and UCB selection."""

    def __init__(
        self,
        policies: List[Mapping],
        exploration: float = 1.0,
        feedback_weight: float = 3.0,
        recent_window: int = 10,
        success_margin: float = 1.0,
        rollout_steps: int = 16,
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

        self.policies = [dict(policy) for policy in policies]
        self.exploration = float(exploration)
        self.feedback_weight = float(feedback_weight)
        self.success_margin = float(success_margin)
        self.rollout_steps = int(rollout_steps)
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
        self.current_episode: Optional[dict] = None

    def begin_episode(self, eval_seed: int, episode: int) -> None:
        self.current_episode = dict(
            eval_seed=int(eval_seed), episode=int(episode)
        )
        self.selected = None
        self.last_scores = {}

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
        return best_name

    def record_episode(self, name: str, frames: float) -> None:
        """Strong realized feedback for the executed arm."""
        value = float(max(int(frames), 0))
        baseline = self.recent_mean()
        self._recent.append(value)
        stats = self.stats.get(name)
        if stats is None:
            return
        stats["survival_sum"] += value
        stats["survival_n"] += 1
        win = None
        if baseline > 0.0 and self.feedback_weight > 0.0:
            win = value >= self.success_margin * baseline
            weight = self.feedback_weight
            stats["trials"] += weight
            stats["wins"] += weight if win else 0.0
        if self.current_episode is not None:
            self.events.append(dict(
                **self.current_episode,
                selected=name,
                scores=dict(self.last_scores),
                frames=int(value),
                baseline=round(float(baseline), 2),
                win=win,
            ))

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
            rounds=int(self.rounds),
            recent_mean=round(self.recent_mean(), 3),
            last_scores=dict(self.last_scores),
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
