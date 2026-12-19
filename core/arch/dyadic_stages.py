"""Read-only stage boundary observer based on dyadic predictability availability.

Intervals where multi-step dyadic composition remains accurate share consistent
local transition dynamics (same stage). Sharp drops in dyadic predictability on
non-terminal transitions mark candidate stage boundaries without task labels.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
import numpy as np

from .types import advance_action_history


@dataclass(frozen=True)
class DyadicSegment:
    episode: int
    start: int
    stop: int
    ended_by: str  # "dyadic_break" | "terminal" | "truncated"
    mean_span: float


class DyadicStageObserver:
    """Measure longest reliable dyadic horizon and detect predictability breaks."""

    def __init__(self, *, abs_floor: float = 1e-3, break_floor: float = 0.05,
                 tol_mult: float = 10.0, break_mult: float = 25.0) -> None:
        self.abs_floor = float(abs_floor)
        self.break_floor = float(break_floor)
        self.tol_mult = float(tol_mult)
        self.break_mult = float(break_mult)

    def analyze(self, dyadic, frames) -> dict:
        """Analyze committed ExperienceTree frames strictly read-only."""
        if dyadic is None or 1 not in getattr(dyadic, "_maps", {}):
            return dict(ready=False, episodes=0, frames=0, breaks=[], segments=[])
        horizons = tuple(dyadic.horizons)
        hist_size = int(dyadic.history_size)

        # Group intact contiguous episodes from frames.
        episodes = []
        for ep_id, grp in groupby(frames, key=lambda f: f.episode):
            ep = list(grp)
            if not ep:
                continue
            if all(not a.done and b.step == a.step + 1 and np.array_equal(a.after, b.before)
                   for a, b in zip(ep, ep[1:])):
                episodes.append((int(ep_id), ep))

        # First pass: compute 1-step composed errors on non-terminal transitions to set adaptive floor.
        step1_errs = []
        ep_step1 = []
        for ep_id, ep in episodes:
            hist = np.zeros(hist_size, dtype=float)
            errs = []
            hists = []
            for f in ep:
                hists.append(hist.copy())
                if not f.done:
                    pred = dyadic.predict(f.before, hist, (f.action,))
                    if "composed" in pred:
                        e1 = float(np.max(np.abs(pred["composed"] - np.asarray(f.after, dtype=float))))
                        errs.append(e1)
                        step1_errs.append(e1)
                    else:
                        errs.append(None)
                else:
                    errs.append(None)
                hist = advance_action_history(hist, f.action, hist_size)
            ep_step1.append((ep_id, ep, hists, errs))

        if not step1_errs:
            return dict(ready=False, episodes=len(episodes), frames=0, breaks=[], segments=[])
        med1 = float(np.median(step1_errs))
        tol = max(self.abs_floor, self.tol_mult * med1)
        break_tol = max(self.break_floor, self.break_mult * med1)

        breaks = []
        segments = []
        all_spans = []
        total_frames = 0
        for ep_id, ep, hists, errs in ep_step1:
            n = len(ep)
            nonterm_n = n - int(ep[-1].done)
            spans = []
            seg_start = 0
            for t in range(nonterm_n):
                total_frames += 1
                best_h = 0
                for h in horizons:
                    if t + h > nonterm_n:
                        break
                    word = tuple(ep[t + k].action for k in range(h))
                    pred = dyadic.predict(ep[t].before, hists[t], word)
                    if "composed" not in pred:
                        break
                    err_h = float(np.max(np.abs(
                        pred["composed"] - np.asarray(ep[t + h - 1].after, dtype=float)
                    )))
                    if err_h <= tol:
                        best_h = h
                    else:
                        break
                spans.append(best_h)
                all_spans.append(best_h)

                e1 = errs[t]
                is_break = e1 is not None and e1 > break_tol
                if is_break:
                    breaks.append(dict(
                        episode=ep_id, step=int(ep[t].step),
                        err_1=round(e1, 6), span_before=spans[t - 1] if t > 0 else 0,
                    ))
                    seg_spans = spans[seg_start:t + 1]
                    segments.append(DyadicSegment(
                        ep_id, int(ep[seg_start].step), int(ep[t].step),
                        "dyadic_break", float(np.mean(seg_spans)) if seg_spans else 0.0,
                    ))
                    seg_start = t + 1

            if seg_start < n:
                seg_spans = spans[seg_start:nonterm_n]
                end_kind = "terminal" if ep[-1].done else "truncated"
                segments.append(DyadicSegment(
                    ep_id, int(ep[seg_start].step), int(ep[-1].step),
                    end_kind, float(np.mean(seg_spans)) if seg_spans else 0.0,
                ))

        return dict(
            ready=True,
            episodes=len(episodes),
            frames=total_frames,
            median_err_1=med1,
            tol=tol,
            break_tol=break_tol,
            mean_reliable_span=float(np.mean(all_spans)) if all_spans else 0.0,
            median_reliable_span=float(np.median(all_spans)) if all_spans else 0.0,
            frac_span_ge_8=float(np.mean([s >= 8 for s in all_spans])) if all_spans else 0.0,
            frac_span_ge_16=float(np.mean([s >= 16 for s in all_spans])) if all_spans else 0.0,
            breaks=breaks,
            n_breaks=len(breaks),
            n_segments=len(segments),
        )


class DyadicStageView:
    """Parallel read-only StageBridge view partitioned by dyadic predictability breaks.

    Never alters StageBridge active cuts, demands, credit, or planner actions.
    Uses the same holdout admission (`admit_signals`), passage memory
    (`build_passage_memory`), and factor-lift (`factor_lift`) abstractions as
    StageBridge, with strict version-isolated online counters.
    """

    def __init__(self, *, abs_floor: float = 1e-3, break_floor: float = 0.05,
                 tol_mult: float = 10.0, break_mult: float = 25.0) -> None:
        self.observer = DyadicStageObserver(
            abs_floor=abs_floor, break_floor=break_floor,
            tol_mult=tol_mult, break_mult=break_mult,
        )
        self.reset()

    def reset(self) -> None:
        self.version = 0
        self.ready = False
        self._dyadic = None
        self.break_tol = float("inf")
        self.tol = float("inf")
        self.median_err_1: float | None = None
        self.mean_reliable_span = 0.0
        self.frac_span_ge_8 = 0.0
        self.frac_span_ge_16 = 0.0
        self.admitted = False
        self.train_separation = 0.0
        self.holdout_separation = 0.0
        self.n_breaks = 0
        self.break_episodes = 0
        self.n_passages = 0
        self.transition_counts: dict[str, dict[str, int]] = {}
        self.mean_post_break_steps: float | None = None
        self.mean_start_steps: float | None = None
        self.top_lift_factor: dict | None = None
        self._current_stage = "start"
        self._online_breaks = 0
        self._online_transitions: dict[str, dict[str, int]] = {}

    def begin_episode(self) -> None:
        self._current_stage = "start"

    def fit(self, dyadic, frames, *, min_separation: float = 0.2,
            min_support: int = 3) -> dict:
        """Fit read-only dyadic stage partition and passage statistics from committed frames."""
        from .stage_memory import StageStep, Trajectory, admit_signals, build_passage_memory
        from .stage_rank import TransitionCase, factor_lift

        rep = self.observer.analyze(dyadic, frames)
        self.version += 1
        self._current_stage = "start"
        self._online_breaks = 0
        self._online_transitions = {}
        if not rep.get("ready"):
            self.ready = False
            self._dyadic = None
            return self.report()

        self.ready = True
        self._dyadic = dyadic.frozen()
        self.break_tol = float(rep["break_tol"])
        self.tol = float(rep["tol"])
        self.median_err_1 = float(rep["median_err_1"])
        self.mean_reliable_span = float(rep["mean_reliable_span"])
        self.frac_span_ge_8 = float(rep["frac_span_ge_8"])
        self.frac_span_ge_16 = float(rep["frac_span_ge_16"])
        self.n_breaks = int(rep["n_breaks"])

        break_addrs = {(int(b["episode"]), int(b["step"])) for b in rep["breaks"]}
        self.break_episodes = len({ep for ep, _ in break_addrs})

        # Group intact contiguous episodes and construct StageMemory trajectories.
        trajs: list[Trajectory] = []
        ep_lengths: list[int] = []
        post_break_remaining: list[int] = []
        all_obs_rows: list[np.ndarray] = []
        for ep_id, grp in groupby(frames, key=lambda f: f.episode):
            ep = list(grp)
            if not ep:
                continue
            if not all(not a.done and b.step == a.step + 1 and np.array_equal(a.after, b.before)
                       for a, b in zip(ep, ep[1:])):
                continue
            steps: list[StageStep] = []
            ep_len = len(ep)
            ep_lengths.append(ep_len)
            for idx, f in enumerate(ep):
                bef = np.asarray(f.before, dtype=float)
                aft = np.asarray(f.after, dtype=float)
                all_obs_rows.append(bef)
                if f.done:
                    sigs: tuple[str, ...] = ("done",)
                    role = "terminal"
                elif (int(ep_id), int(f.step)) in break_addrs:
                    sigs = ("dyadic_break",)
                    role = "commit"
                    post_break_remaining.append(ep_len - idx - 1)
                else:
                    sigs = ()
                    role = "commit"
                steps.append(StageStep(
                    readings=tuple((i, float(v)) for i, v in enumerate(bef)),
                    next_readings=tuple((i, float(v)) for i, v in enumerate(aft)),
                    signals=sigs,
                    role=role,
                    dopamine=float(f.reward),
                    pain=float(f.pain),
                ))
            trajs.append(Trajectory(tuple(steps), (int(ep_id), int(ep[0].step))))

        if not trajs:
            self.n_passages = 0
            self.transition_counts = {}
            self.admitted = False
            self.train_separation = self.holdout_separation = 0.0
            self.mean_post_break_steps = self.mean_start_steps = None
            self.top_lift_factor = None
            return self.report()

        obs_dim = len(trajs[0].steps[0].readings)
        ids = tuple(range(obs_dim))
        nonterm_paths = tuple(
            Trajectory(t.steps[:-1] if t.steps and t.steps[-1].role == "terminal" else t.steps, t.origin)
            for t in trajs
        )
        nonterm_paths = tuple(t for t in nonterm_paths if t.steps)
        self.admitted = False
        self.train_separation = 0.0
        self.holdout_separation = 0.0
        if len(nonterm_paths) >= 2:
            cut_idx = max(1, int(0.7 * len(nonterm_paths)))
            cuts = admit_signals(
                nonterm_paths[:cut_idx], nonterm_paths[cut_idx:], ids,
                min_separation=float(min_separation),
            )
            for c in cuts:
                if c.key_signal == "dyadic_break":
                    self.train_separation = float(c.train_separation)
                    self.holdout_separation = float(c.holdout_separation)
                    self.admitted = bool(c.admitted)
                    break

        mem = build_passage_memory(tuple(trajs), {"done": 1.0, "dyadic_break": 1.0}, ids)
        self.n_passages = len(mem.segments)
        tcounts: dict[str, dict[str, int]] = {}
        for seg in mem.segments:
            row = tcounts.setdefault(seg.source, {})
            row[seg.key_signal] = row.get(seg.key_signal, 0) + 1
        self.transition_counts = tcounts
        self.mean_start_steps = float(np.mean(ep_lengths)) if ep_lengths else None
        self.mean_post_break_steps = (
            float(np.mean(post_break_remaining)) if post_break_remaining else None
        )

        # Factor-lift check on passages leaving "start": which observable feature
        # (above/below median) best lifts reaching "dyadic_break" vs "done"?
        self.top_lift_factor = None
        start_segs = [s for s in mem.segments if s.source == "start"]
        if len(start_segs) >= max(2 * int(min_support), 4) and all_obs_rows:
            medians = np.median(np.vstack(all_obs_rows), axis=0)
            cases = []
            for seg in start_segs:
                summ = np.asarray(seg.summary, dtype=float)
                fids = tuple(
                    col if summ[col] >= medians[col] else (col + obs_dim)
                    for col in range(obs_dim)
                )
                cases.append(TransitionCase(fids, seg.key_signal == "dyadic_break"))
            case_tuple = tuple(cases)
            best_gap = 0.0
            for fid in range(2 * obs_dim):
                lift = factor_lift(case_tuple, fid, max(int(min_support), 1))
                if not lift.lifts:
                    continue
                gap = float(lift.with_rate - lift.without_rate)
                if gap > best_gap:
                    best_gap = gap
                    col = fid % obs_dim
                    self.top_lift_factor = dict(
                        col=int(col),
                        above=bool(fid < obs_dim),
                        threshold=float(medians[col]),
                        with_rate=round(float(lift.with_rate), 4),
                        without_rate=round(float(lift.without_rate), 4),
                        gap=round(gap, 4),
                        with_support=int(lift.with_support),
                        without_support=int(lift.without_support),
                    )
        return self.report()

    def observe_step(self, before: np.ndarray, after: np.ndarray, action: int,
                     history: np.ndarray, done: bool) -> str | None:
        """Online read-only dyadic break detection on committed transitions."""
        if not self.ready or self._dyadic is None:
            return None
        hit: str | None = None
        if done:
            hit = "done"
        else:
            pred = self._dyadic.predict(before, history, (int(action),))
            if "composed" in pred:
                e1 = float(np.max(np.abs(pred["composed"] - np.asarray(after, dtype=float))))
                if e1 > self.break_tol:
                    hit = "dyadic_break"
                    self._online_breaks += 1
        if hit is not None:
            row = self._online_transitions.setdefault(self._current_stage, {})
            row[hit] = row.get(hit, 0) + 1
            self._current_stage = "start" if done else hit
        return hit

    def report(self) -> dict:
        return dict(
            version=int(self.version),
            ready=bool(self.ready),
            median_err_1=self.median_err_1,
            break_tol=self.break_tol if np.isfinite(self.break_tol) else None,
            mean_reliable_span=round(float(self.mean_reliable_span), 2),
            frac_span_ge_8=round(float(self.frac_span_ge_8), 4),
            frac_span_ge_16=round(float(self.frac_span_ge_16), 4),
            admitted=bool(self.admitted),
            train_separation=round(float(self.train_separation), 4),
            holdout_separation=round(float(self.holdout_separation), 4),
            n_breaks=int(self.n_breaks),
            break_episodes=int(self.break_episodes),
            n_passages=int(self.n_passages),
            transition_counts={k: dict(v) for k, v in self.transition_counts.items()},
            mean_start_steps=round(self.mean_start_steps, 2) if self.mean_start_steps is not None else None,
            mean_post_break_steps=(
                round(self.mean_post_break_steps, 2) if self.mean_post_break_steps is not None else None
            ),
            top_lift_factor=dict(self.top_lift_factor) if self.top_lift_factor is not None else None,
            online=dict(
                breaks=int(self._online_breaks),
                transitions={k: dict(v) for k, v in self._online_transitions.items()},
            ),
        )
