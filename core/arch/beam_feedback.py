"""Audit only simulated prefixes subsequently executed in a real episode."""
from collections import Counter, defaultdict
from copy import deepcopy

import numpy as np

from .transition_kernel import FunctionTransition, TransitionResult, TransitionSpec, TransitionState


def _advance(state):
    # Reuse the frozen output of search. The current model may have changed.
    child = state.values["forecast"]
    return TransitionResult(True, state.with_values({"state": child}), outputs={"state": child})


class BeamFeedback:
    """A matched prefix may be a sibling the planner originally discarded.

    Matching measures the error of that forecast, never the benefit of
    executing a different action. Only the remaining planning horizon is
    kept open. Monte Carlo labels use compact per-episode scalar records.
    """
    def __init__(self, kernel):
        self.kernel = kernel
        self.kernel.register(FunctionTransition(
            TransitionSpec("operation.beam", inputs=("state", "forecast"), outputs=("state",)),
            _advance))
        self._last = None
        self._scores = defaultdict(Counter)
        self._issued = Counter()
        self._examples = {}
        self.cancel()

    def cancel(self):
        self._open = {}
        self._episode = []

    def match(self, episode, step, action, trace, before, after, planned):
        """Pure pre-commit lookup so the tree can store the evidence on arrival."""
        pending = self._open if self._last == (episode, step - 1) else {}
        sources = list(pending.items())
        if trace is not None:
            sources.append((step, (trace, (), True)))
        matches = []
        y = np.asarray(after, dtype=float).reshape(-1)
        for start, (plan, prefix, on_policy) in sources:
            path = (*prefix, int(action))
            child = plan.forecasts.get(path)
            if child is None:
                # A stride mismatch or an absorbing branch has no forecast.
                continue
            parent = plan.forecasts[prefix].state if prefix else before
            parent = np.asarray(parent)[:y.size]
            forecast = np.asarray(child.state)[:y.size]
            if parent.shape != y.shape or forecast.shape != y.shape:
                raise ValueError("beam and observed state widths differ")
            mse = float(np.mean((y - forecast)**2))
            matches.append(dict(
                start=int(start), depth=len(path), status=child.status, rank=child.rank,
                ties=child.ties, selected=path == plan.selected[:len(path)],
                planned=bool(planned and on_policy), value=child.value,
                state=forecast.tolist(), parent=parent.tolist(), actual=y.tolist(), mse=mse,
                gain=float(np.mean((y - parent)**2)) - mse,
            ))
        return matches

    def commit(self, episode, step, action, trace, matches, signal, *, close):
        position = (int(episode), int(step))
        if self._last is not None and position <= self._last:
            return False
        if self._last != (episode, step - 1):
            self.cancel()
        self._last = position
        if trace is not None:
            self._open[step] = (trace, (), True)
            self._issued.update((len(path), p.status) for path, p in trace.forecasts.items())
        following = {}
        arrivals = []
        for row in matches:
            start, depth = row["start"], row["depth"]
            plan, prefix, _ = self._open[start]
            path = (*prefix, int(action))
            if not close and not row["status"].startswith("cut") and depth < plan.max_depth:
                following[start] = (plan, path, row["planned"])
            key = (depth, row["status"])
            counts = self._scores[key]
            counts["matched"] += 1
            counts["selected"] += int(row["selected"])
            counts["planned"] += int(row["planned"])
            counts["mse"] += row["mse"]
            counts["state_gain"] += row["gain"]
            # Record only the actually followed child. A sibling that never
            # matched cannot get a zero or negative training label.
            self.kernel.run("operation.beam",
                            TransitionState(dict(state=tuple(row["parent"]), forecast=tuple(row["state"]))),
                            metadata=dict(episode=int(episode), start=start, step=int(step),
                                          path=path, status=key[1], selected=row["selected"],
                                          planned=row["planned"]))
            self.kernel.observe_feedback(self.kernel.episodes[-1].episode_id, row["gain"],
                                         metadata=dict(mse=row["mse"]))
            ex = (*key, row["planned"])
            arrivals.append((key, row["value"], plan.gamma, start, ex))
            if ex not in self._examples:
                self._examples[ex] = dict(episode=int(episode), step=int(step), path=list(path),
                                          selected_path=list(plan.selected), **deepcopy(row), target=None)
        self._open = following
        self._episode.append((float(signal.dopamine), arrivals))
        if close:
            if signal.done:
                self._finish(episode)
            self.cancel()
        return True

    def examples(self):
        return [deepcopy(self._examples[key]) for key in sorted(self._examples)]

    def _finish(self, episode):
        # V at an arrival already includes its incoming reward. Never insert
        # a terminal zero at a budget boundary. Never mix pain into this target.
        gammas = {g for _, rows in self._episode for _, _, g, _, _ in rows}
        returns = dict.fromkeys(gammas, 0.)
        for reward, rows in reversed(self._episode):
            for g in gammas:
                returns[g] = reward + g * returns[g]
            for key, value, gamma, start, ex in rows:
                target = returns[gamma]
                residual = target - value
                counts = self._scores[key]
                counts["labeled"] += 1
                counts["residual"] += residual
                counts["abs_residual"] += abs(residual)
                example = self._examples[ex]
                if example["episode"] == episode and example["start"] == start:
                    example["target"] = target

    def report(self):
        result = []
        for (depth, status), issued in sorted(self._issued.items()):
            c = self._scores.get((depth, status), Counter())
            n, labels = c["matched"], c["labeled"]
            result.append(dict(depth=depth, status=status, issued=issued, matched=n,
                               selected=c["selected"], planned=c["planned"], labeled=labels,
                               mse=c["mse"] / n if n else None,
                               gain=c["state_gain"] / n if n else None,
                               residual=c["residual"] / labels if labels else None,
                               mae=c["abs_residual"] / labels if labels else None))
        return result
