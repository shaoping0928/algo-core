"""Self-supervised target construction for value and risk readouts.

Separates episode-level target computation (discounted returns, TD risk
labels, horizon pain, doom/ignore masks) from the regression field so
``LocalForestValue`` only fits predictors over pre-extracted features and
targets.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .types import StateTransition


def chronological(rows):
    """Order real frame addresses, keeping the most recent copy on overlap."""
    by_address = {(int(r.episode), int(r.step)): r for r in rows}
    return [by_address[key] for key in sorted(by_address)]


def contiguous_spans(rows):
    """A replay gap is a censoring boundary, never an observed transition."""
    span = []
    for row in sorted(rows, key=lambda r: (int(r.episode), int(r.step))):
        if span and (span[-1].episode != row.episode or span[-1].signal.done
                     or span[-1].step + 1 != row.step):
            yield span
            span = []
        span.append(row)
    if span:
        yield span


@dataclass
class TransitionTargets:
    """Array-packed transition inputs and supervised targets."""

    xs: np.ndarray
    current_xs: np.ndarray
    next_xs: np.ndarray
    actions: np.ndarray
    pains: np.ndarray
    doom: np.ndarray
    doom_ignore: np.ndarray
    precursor: np.ndarray
    discounted: np.ndarray
    done: np.ndarray
    has_next: np.ndarray
    dopamines: np.ndarray
    values: np.ndarray

    def bootstrap_open_mc(self, gamma, prior=None):
        """Use an earlier arrival estimate at each censored boundary.

        V at the last observed arrival already includes its incoming reward.
        Without a frozen model use only the mean *remaining* return of
        previously completed spans. Never cross a gap to take a successor.
        """
        report = dict(frozen=0, empirical=0, unresolved=0)
        start = 0
        remaining = 0.
        count = 0
        for stop in np.flatnonzero(~self.has_next):
            if self.done[stop]:
                # Only nonterminal arrivals have remaining continuation.
                remaining += float(self.values[start+1:stop+1].sum())
                count += stop-start
            elif prior is not None:
                value = float(prior[stop])
                if not np.isfinite(value):
                    raise ValueError("nonfinite MC boundary estimate")
                self.values[stop] = value
                report["frozen"] += 1
            elif count:
                self.values[stop] += gamma * remaining / count
                report["empirical"] += 1
            else:
                report["unresolved"] += 1
            if not self.done[stop]:
                for i in range(stop-1, start-1, -1):
                    self.values[i] = self.dopamines[i] + gamma*self.values[i+1]
            start = stop+1
        return report


class TargetBuilder:
    """Build episode-consistent value and risk targets from transitions."""

    def __init__(
        self,
        *,
        value_gamma: float = 0.98,
        pain_gamma: float = 0.80,
        pain_horizon: int = 1,
        risk_target: str = "horizon",
    ) -> None:
        self.value_gamma = float(value_gamma)
        self.pain_gamma = float(pain_gamma)
        self.pain_horizon = max(int(pain_horizon), 1)
        self.risk_target = str(risk_target)

    def build(self, rows: Sequence[StateTransition]) -> TransitionTargets:
        """Compute packed transition arrays and targets for ``rows``."""
        discounted_pain = self.risk_target == "discounted_pain"
        td_risk = self.risk_target == "td"

        xs: list[np.ndarray] = []
        current_xs: list[np.ndarray] = []
        next_xs: list[np.ndarray] = []
        actions_out: list[int] = []
        pains_out: list[float] = []
        doom_out: list[float] = []
        doom_ignore_out: list[bool] = []
        precursor_out: list[float] = []
        discounted_out: list[float] = []
        done_out: list[bool] = []
        has_next_out: list[bool] = []
        dops_out: list[float] = []
        vals_out: list[float] = []

        for items in contiguous_spans(rows):
            n = len(items)
            pains = [float(r.signal.pain) for r in items]
            dops = [float(r.signal.dopamine) for r in items]
            done_ep = [bool(r.signal.done) for r in items]
            ep_died_pain = bool(done_ep[-1] and pains[-1] > 0.5)
            ep_doom = np.zeros(n, dtype=float)
            ep_ignore = np.zeros(n, dtype=bool)
            if ep_died_pain:
                # Confirm trailing states where planner foresaw all actions doomed
                # (do not break if an intermediate step took an epsilon-random action).
                saw_doom = False
                first_doom = n
                for idx in range(n - 1, 0, -1):
                    if bool(items[idx].state.info.get("predicted_doomed", False)):
                        ep_doom[idx - 1] = 1.0
                        first_doom = idx - 1
                        saw_doom = True
                    elif saw_doom:
                        break
                if saw_doom:
                    # Exclude narrow horizon-cutoff band right before first_doom
                    ep_ignore[max(0, first_doom - 4):first_doom] = True
                else:
                    # Dying episode without predicted_doomed: exclude last 4 steps
                    ep_ignore[max(0, n - 4):n] = True

            returns = np.zeros(n, dtype=float)
            running = 0.0
            for idx in range(n - 1, -1, -1):
                running = dops[idx] + self.value_gamma * running
                returns[idx] = running

            precursor = np.zeros(n, dtype=float)
            running_pain = 0.0
            for idx in range(n - 1, -1, -1):
                running_pain = max(pains[idx], self.pain_gamma * running_pain)
                precursor[idx] = running_pain

            discounted = np.zeros(n, dtype=float)
            running_discounted = 0.0
            for idx in range(n - 1, -1, -1):
                running_discounted = (
                    pains[idx] + self.pain_gamma * running_discounted
                )
                discounted[idx] = running_discounted

            for idx, row in enumerate(items):
                xs.append(row.next_state.as_array())
                current_xs.append(row.state.as_array())
                if idx + 1 < n:
                    next_xs.append(items[idx + 1].next_state.as_array())
                    has_next_out.append(True)
                else:
                    next_xs.append(xs[-1])
                    has_next_out.append(False)
                actions_out.append(int(row.action))
                discounted_out.append(float(discounted[idx]))
                done_out.append(bool(done_ep[idx]))
                dops_out.append(float(dops[idx]))
                if td_risk:
                    pains_out.append(float(pains[idx]))
                    doom_out.append(0.0)
                    doom_ignore_out.append(False)
                    precursor_out.append(0.0)
                elif discounted_pain:
                    pains_out.append(float(discounted[idx]))
                    doom_out.append(0.0)
                    doom_ignore_out.append(False)
                    precursor_out.append(0.0)
                else:
                    end = min(n, idx + self.pain_horizon)
                    pains_out.append(max(pains[idx:end]))
                    doom_out.append(float(ep_doom[idx]))
                    doom_ignore_out.append(bool(ep_ignore[idx]))
                    precursor_out.append(float(precursor[idx]))
                vals_out.append(float(returns[idx]))

        return TransitionTargets(
            xs=np.asarray(xs, dtype=float),
            current_xs=np.asarray(current_xs, dtype=float),
            next_xs=np.asarray(next_xs, dtype=float),
            actions=np.asarray(actions_out, dtype=int),
            pains=np.asarray(pains_out, dtype=float),
            doom=np.asarray(doom_out, dtype=float),
            doom_ignore=np.asarray(doom_ignore_out, dtype=bool),
            precursor=np.asarray(precursor_out, dtype=float),
            discounted=np.asarray(discounted_out, dtype=float),
            done=np.asarray(done_out, dtype=bool).astype(float),
            has_next=np.asarray(has_next_out, dtype=bool),
            dopamines=np.asarray(dops_out, dtype=float),
            values=np.asarray(vals_out, dtype=float),
        )
