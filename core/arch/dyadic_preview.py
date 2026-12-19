"""Read-only long-horizon shadow preview via 4-step dyadic action primitives.

Instead of recalling brittle 16/32-step exact action strings (which diverge >85%
under replanning), this observer projects short observed 4-step action macros
from the endpoints of the fine search using the fitted DyadicTransition model
and checks prospectively verified EventRiskGuard rules along each continuation.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from itertools import groupby
import numpy as np

from .types import advance_action_history


@dataclass
class _PendingPreview:
    episode: int
    step: int
    horizon: int
    chosen_survivable: bool
    alt_survivable: bool
    long_contrast: bool
    earliest_hazard: int | None
    elapsed: int = 0
    terminated: bool = False


class DyadicMacroPreview:
    """Shadow long-horizon survivability preview using 4-step dyadic macros."""

    def __init__(self, *, macro_len: int = 4, hops: int = 4, max_primitives: int = 6,
                 risk_threshold: float = 0.5) -> None:
        self.macro_len = max(int(macro_len), 1)
        self.hops = max(int(hops), 1)
        self.max_primitives = max(int(max_primitives), 1)
        self.risk_threshold = float(risk_threshold)
        self.primitives: list[tuple[int, ...]] = []
        self.counts = Counter()
        self.examples: dict[str, dict] = {}
        self._pending: list[_PendingPreview] = []
        self._open_episode: int | None = None

    @property
    def extension_steps(self) -> int:
        return self.macro_len * self.hops

    def fit_primitives(self, dyadic, frames) -> list[tuple[int, ...]]:
        """Extract task-agnostic 4-step action primitives from observed frames."""
        if dyadic is None or 1 not in getattr(dyadic, "_maps", {}):
            self.primitives = []
            return self.primitives
        actions = sorted(dyadic._codes.keys())
        words: list[tuple[int, ...]] = [(a,) * self.macro_len for a in actions]
        seen = set(words)
        freq = Counter()
        for _, grp in groupby(frames, key=lambda f: f.episode):
            ep = list(grp)
            if not all(not a.done and b.step == a.step + 1 for a, b in zip(ep, ep[1:])):
                continue
            acts = [int(f.action) for f in ep if not f.done]
            for i in range(0, len(acts) - self.macro_len + 1):
                w = tuple(acts[i:i + self.macro_len])
                if all(a in dyadic._codes for a in w):
                    freq[w] += 1
        for w, _ in freq.most_common():
            if len(words) >= self.max_primitives:
                break
            if w not in seen:
                words.append(w)
                seen.add(w)
        self.primitives = words[:self.max_primitives]
        return self.primitives

    def _branch_survivable(self, dyadic, guard, before, history, branch) -> tuple[bool, int | None]:
        """Check whether a fine-search branch has at least one verified-safe macro continuation."""
        if not branch:
            return True, None
        width = dyadic._dim
        hist_size = dyadic.history_size
        # 1) Check the fine-search prefix itself with the localized guard.
        fine_len = len(branch)
        prev_obs = np.asarray(before[:width], dtype=float)
        h_vec = np.asarray(history, dtype=float).copy()
        fine_bef = np.empty((fine_len, width), dtype=float)
        fine_aft = np.empty((fine_len, width), dtype=float)
        fine_act = np.empty(fine_len, dtype=float)
        fine_prev = np.empty(fine_len, dtype=float)
        for k, item in enumerate(branch):
            act = int(item[0])
            aft = np.asarray(item[1][:width], dtype=float)
            fine_bef[k] = prev_obs
            fine_aft[k] = aft
            fine_act[k] = act
            fine_prev[k] = h_vec[0] if len(h_vec) else 0.0
            prev_obs = aft
            h_vec = advance_action_history(h_vec, act, hist_size)
        fine_risk = guard.score_batch(fine_bef, fine_aft, fine_act, fine_prev)
        bad_fine = np.flatnonzero(fine_risk >= self.risk_threshold)
        if bad_fine.size:
            return False, int(bad_fine[0]) + 1

        # 2) Project each 4-step macro repeated `hops` times from the fine-search endpoint.
        if not self.primitives:
            return True, None
        best_hazard: int | None = None
        ext = self.extension_steps
        for prim in self.primitives:
            word = prim * self.hops
            traj = dyadic.path(prev_obs, h_vec, word)
            if traj is None or len(traj) < ext:
                continue
            bef = np.vstack((prev_obs[None, :], traj[:-1]))
            act_arr = np.asarray(word, dtype=float)
            prev_arr = np.empty(ext, dtype=float)
            prev_arr[0] = h_vec[0] if len(h_vec) else 0.0
            if ext > 1:
                prev_arr[1:] = act_arr[:-1]
            risks = guard.score_batch(bef, traj, act_arr, prev_arr)
            hits = np.flatnonzero(risks >= self.risk_threshold)
            if not hits.size:
                return True, None
            first_h = fine_len + int(hits[0]) + 1
            if best_hazard is None or first_h > best_hazard:
                best_hazard = first_h
        return False, best_hazard

    def preview(self, dyadic, guard, episode: int, step: int, before: np.ndarray,
                history: np.ndarray, action: int, branches) -> dict | None:
        """Issue a read-only long-horizon preview for the retained planner branches."""
        if (dyadic is None or guard is None or not self.primitives
                or not guard.has_verified_rules() or not branches or not branches[0]):
            return None
        if int(branches[0][0][0]) != int(action):
            return None
        chosen_ok, chosen_haz = self._branch_survivable(dyadic, guard, before, history, branches[0])
        alt_ok = False
        alt_action = None
        for alt in branches[1:]:
            if not alt or int(alt[0][0]) == int(action):
                continue
            ok, _ = self._branch_survivable(dyadic, guard, before, history, alt)
            if ok:
                alt_ok = True
                alt_action = int(alt[0][0])
                break
        long_contrast = (not chosen_ok) and alt_ok
        horizon = len(branches[0]) + self.extension_steps
        self.counts["issued"] += 1
        if not chosen_ok:
            self.counts["chosen_doomed"] += 1
            if chosen_haz is not None and chosen_haz > len(branches[0]):
                self.counts["beyond_fine_horizon"] += 1
        if long_contrast:
            self.counts["long_contrast"] += 1
            if chosen_haz is not None and chosen_haz > len(branches[0]):
                self.counts["long_contrast_beyond_fine"] += 1
            self.examples.setdefault("long_contrast", dict(
                episode=int(episode), step=int(step), action=int(action),
                alt_action=alt_action, horizon=horizon, earliest_hazard=chosen_haz,
            ))
        self._open_episode = int(episode)
        self._pending.append(_PendingPreview(
            episode=int(episode), step=int(step), horizon=horizon,
            chosen_survivable=chosen_ok, alt_survivable=alt_ok,
            long_contrast=long_contrast, earliest_hazard=chosen_haz,
        ))
        return dict(chosen_survivable=chosen_ok, alt_survivable=alt_ok,
                    long_contrast=long_contrast, earliest_hazard=chosen_haz)

    def observe(self, done: bool) -> None:
        """Advance and settle pending previews against real episode outcomes."""
        still = []
        for item in self._pending:
            item.elapsed += 1
            if done:
                item.terminated = True
                self._settle(item)
            elif item.elapsed >= item.horizon:
                item.terminated = False
                self._settle(item)
            else:
                still.append(item)
        self._pending = still

    def close(self) -> None:
        """Truncate unresolved previews at episode end without fabricating outcomes."""
        self.counts["truncated"] += len(self._pending)
        self._pending.clear()
        self._open_episode = None

    def _settle(self, item: _PendingPreview) -> None:
        self.counts["settled"] += 1
        predicted_danger = not item.chosen_survivable
        if predicted_danger and item.terminated:
            self.counts["tp"] += 1
        elif predicted_danger and not item.terminated:
            self.counts["fp"] += 1
        elif not predicted_danger and item.terminated:
            self.counts["fn"] += 1
        else:
            self.counts["tn"] += 1
        if item.long_contrast:
            self.counts["contrast_settled"] += 1
            self.counts["contrast_terminated" if item.terminated else "contrast_survived"] += 1

    def report(self) -> dict:
        c = self.counts
        pred_pos = c["tp"] + c["fp"]
        pred_neg = c["tn"] + c["fn"]
        return dict(
            primitives=[list(p) for p in self.primitives],
            extension_steps=self.extension_steps,
            counts=dict(c),
            term_rate_when_doomed=(c["tp"] / pred_pos) if pred_pos else None,
            term_rate_when_survivable=(c["fn"] / pred_neg) if pred_neg else None,
            contrast_term_rate=(c["contrast_terminated"] / c["contrast_settled"])
            if c["contrast_settled"] else None,
            examples=dict(self.examples),
        )
