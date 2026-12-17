"""Opt-in session wrapper around ``TransitionKernel``.

A session keeps the current ``TransitionState`` and the last episode id so a
caller can run transitions, inspect feedback and continue from the produced
state without re-implementing episode bookkeeping in every probe.
"""
from __future__ import annotations

from .transition_kernel import (
    TransitionKernel,
    TransitionResult,
    TransitionState,
)


class TransitionSession:
    def __init__(self, *, state=None, kernel=None):
        if state is not None and not isinstance(state, TransitionState):
            raise TypeError("state must be TransitionState or None")
        if kernel is not None and not isinstance(kernel, TransitionKernel):
            raise TypeError("kernel must be TransitionKernel or None")
        self.kernel = kernel if kernel is not None else TransitionKernel()
        self.state = state if state is not None else TransitionState()
        self.last_episode_id: int | None = None

    def run(
        self, transition, state: TransitionState | None = None, *,
        advance: bool = True, version: int | None = None,
        metadata=None,
    ) -> TransitionResult:
        if state is not None and not isinstance(state, TransitionState):
            raise TypeError("state must be TransitionState or None")
        if type(advance) is not bool:
            raise ValueError("advance must be a bool")
        target = self.state if state is None else state
        result = self.kernel.run(
            transition, target, version=version, metadata=metadata,
        )
        episode = self.kernel.episodes[-1] if self.kernel.episodes else None
        self.last_episode_id = (
            episode.episode_id if episode is not None else None
        )
        if advance:
            self.state = result.state
        return result

    def feedback(self, gain: float, *, metadata=None):
        if self.last_episode_id is None:
            raise RuntimeError("no episode has been run in this session")
        return self.kernel.observe_feedback(
            self.last_episode_id, gain, metadata=metadata,
        )

    def reset(self, state: TransitionState | None = None):
        if state is not None and not isinstance(state, TransitionState):
            raise TypeError("state must be TransitionState or None")
        self.state = state if state is not None else TransitionState()
        self.last_episode_id = None
        return self

    def compose(self, steps, **kwargs):
        return self.kernel.compose(steps, **kwargs)

    def register(self, transition, **kwargs):
        return self.kernel.register(transition, **kwargs)

    def stats(self, transition_id: str, version: int | None = None):
        return self.kernel.stats(transition_id, version=version)
