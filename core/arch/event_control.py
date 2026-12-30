"""Localized event-rule risk guard with two-window frozen control review.

Only prospectively verified localized rules can raise predicted risk, and only
where they actually fire. Unmatched safe branches receive strictly zero added
risk so ties between safe actions are never perturbed.
"""
from __future__ import annotations

from copy import deepcopy
import numpy as np

from .control_review import review_control, validate_review_args
from .event_inquiry import _probabilities
from .event_rules import _features


class EventRiskGuard:
    """Versioned, review-gated adapter from verified shadow event rules to planner risk."""

    def __init__(
        self,
        shadow,
        *,
        min_support: int = 2,
        threshold: float = 0.5,
        dyadic_preview: bool = False,
        macro_len: int = 4,
        macro_hops: int = 10,
        max_primitives: int = 6,
        macro_beam_width: int = 24,
        macro_penalty: float = 0.90,
    ) -> None:
        self.shadow = shadow
        self.min_support = max(int(min_support), 1)
        self.threshold = float(threshold)
        self.dyadic_preview = bool(dyadic_preview)
        self.macro_len = max(int(macro_len), 1)
        self.macro_hops = max(int(macro_hops), 1)
        self.max_primitives = max(int(max_primitives), 1)
        self.macro_beam_width = max(int(macro_beam_width), 4)
        self.macro_penalty = float(macro_penalty)
        self.primitives: list[tuple[int, ...]] = []
        self._clean_model = None
        self.version = 0
        self.approved_version = None
        self.trial_version = None
        self.intervened = False

    def refresh_primitives(self, frames) -> list[tuple[int, ...]]:
        """Refresh task-agnostic short action macros and stage-internal 1-step map."""
        self._clean_model = None
        if not self.dyadic_preview or self.shadow is None:
            self.primitives = []
            return self.primitives
        jumps = getattr(self.shadow, "jumps", None)
        dyadic = getattr(jumps, "model", None) if jumps is not None else None
        if dyadic is None:
            self.primitives = []
            return self.primitives
        from .dyadic_preview import DyadicMacroPreview
        preview = DyadicMacroPreview(
            macro_len=self.macro_len,
            hops=self.macro_hops,
            max_primitives=self.max_primitives,
            risk_threshold=self.threshold,
        )
        self.primitives = preview.fit_primitives(dyadic, frames)
        self._clean_model = self._fit_stage_internal_map(dyadic, frames)
        return self.primitives

    @staticmethod
    def _fit_stage_internal_map(dyadic, frames):
        """Refit 1-step dyadic map excluding sharp cross-stage discontinuity jumps.

        Uses the exact same adaptive break criterion as DyadicStageObserver
        (`max(0.05, 25 * median_err_1)`). On smooth tasks with zero breaks
        returns None so the original DyadicTransition map is used directly.
        """
        from .dyadic_transition import _fit_map_at_horizon, _starts

        if dyadic is None or 1 not in getattr(dyadic, "_maps", {}):
            return None
        stop = len(frames)
        start = max(0, stop - dyadic.max_frames)
        read = max(0, start - dyadic.history_size)
        rows = frames[read:stop]
        if not rows:
            return None
        ids, room = _starts(rows, start - read, dyadic.history_size)
        starts = ids[room >= 1]
        codes_map = dyadic._codes
        k = len(codes_map)
        dim = dyadic._dim
        h_size = dyadic.history_size
        width = dim + k * h_size
        if not k or len(starts) < max(8, 2 * (width + k)):
            return None
        acts = np.array([codes_map.get(r.action, -1) for r in rows], dtype=int)
        steps = np.array([r.step for r in rows])
        before = np.array([r.before for r in rows], dtype=float)
        after = np.array([r.after for r in rows], dtype=float)
        if not np.isfinite(before[starts]).all() or not np.isfinite(after[starts]).all():
            return None
        codes = np.eye(k)
        lag = np.arange(1, h_size + 1)
        prev = starts[:, None] - lag
        history = codes[acts[prev.clip(min=0)]] if h_size else np.zeros((len(starts), 0, k))
        if h_size:
            history[lag > steps[starts, None]] = 0.0
        controls = acts[starts[:, None]]
        if np.any(controls < 0):
            return None
        x = np.column_stack((before[starts], history.reshape(len(starts), -1)))
        y = after[starts]
        # Score 1-step residuals under the fitted map to isolate cross-stage breaks.
        m1 = dyadic._maps[1]
        pred = x @ m1.linear + m1.bias + m1.effects[0, controls[:, 0]]
        errs = np.max(np.abs(pred[:, :dim] - y), axis=1)
        med1 = float(np.median(errs))
        break_tol = max(0.05, 25.0 * med1)
        inliers = errs <= break_tol
        n_breaks = int(np.count_nonzero(~inliers))
        if n_breaks == 0 or n_breaks > int(0.10 * len(starts)):
            return None
        if int(np.count_nonzero(inliers)) < max(8, 2 * (width + k)):
            return None
        return _fit_map_at_horizon(x[inliers], y[inliers], controls[inliers], dim, codes)

    def advance_version(self) -> None:
        """Invalidate previous control authority whenever shadow rules refit."""
        self.version += 1
        self.approved_version = None
        self.trial_version = None
        self.intervened = False

    def control_allowed(self) -> bool:
        return (self.trial_version == self.version
                or self.approved_version == self.version)

    def _has_pain_termination(self) -> bool:
        events = getattr(self.shadow, "events", None)
        if events is None:
            return False
        pain_rule = events.rules.get("pain")
        if pain_rule is None:
            return False
        return bool(pain_rule.rates and max(pain_rule.rates) >= 0.5)

    def has_verified_rules(self) -> bool:
        events = getattr(self.shadow, "events", None)
        if events is not None:
            if any(t.status == "verified" for t in events.closed.get("pain", ())):
                return True
        scenes = getattr(self.shadow, "scenes", None)
        if scenes is not None and scenes.anchor is not None and self._has_pain_termination():
            for v in scenes.scope._versions:
                if (v.counts["confirmed"] >= self.min_support
                        and v.counts["counterexamples"] == 0 and v.rate >= 0.8):
                    return True
            for scene in reversed(scenes.scenes.get(False, ())):
                if any(p.status() == "supported" for p in scene.proposals):
                    return True
        return False

    def score_batch(
        self,
        before: np.ndarray,
        after: np.ndarray,
        actions: np.ndarray,
        previous: np.ndarray,
    ) -> np.ndarray:
        """Return localized risk in [0, 1]; strictly 0.0 where no verified rule fires."""
        n = len(after)
        out = np.zeros(n, dtype=float)
        if n == 0 or self.shadow is None:
            return out
        events = getattr(self.shadow, "events", None)
        if events is None or not events.names:
            return out
        width = (len(events.names) - 2) // 6
        if width <= 0 or before.shape[1] < width or after.shape[1] < width:
            return out
        prev_col = (np.asarray(previous, dtype=float).reshape(n, 1)
                    if events.use_previous else np.zeros((n, 1), dtype=float))
        act_col = np.asarray(actions, dtype=float).reshape(n, 1)
        x = _features(
            np.asarray(before[:, :width], dtype=float),
            np.asarray(after[:, :width], dtype=float),
            act_col,
            prev_col,
        )
        valid = np.isfinite(x).all(axis=1)
        if not np.any(valid):
            return out
        xv = x[valid]
        risk = np.zeros(len(xv), dtype=float)

        # 1) Prospectively two-window verified pain rules (hard-thresholded to avoid noise).
        verified_pain = [t for t in events.closed.get("pain", ()) if t.status == "verified"]
        if verified_pain:
            rule = verified_pain[-1].rule
            p = _probabilities(rule, xv)
            risk = np.maximum(risk, np.where(p >= self.threshold, p, 0.0))

        # 2) Differentiated scope (H1) and scene rules (H2) when termination carries pain.
        scenes = getattr(self.shadow, "scenes", None)
        if scenes is not None and scenes.anchor is not None and self._has_pain_termination():
            # Layer 1: one-sided verified scope (e.g. outer boundary bounds)
            for v in reversed(scenes.scope._versions):
                if (v.counts["confirmed"] >= self.min_support
                        and v.counts["counterexamples"] == 0 and v.rate >= 0.8):
                    hit = v.guard.match(xv)
                    risk = np.maximum(risk, np.where(hit, float(v.rate), 0.0))
                    break
            # Layer 2: differentiated out-of-scope scene rule (e.g. A & B collision; A & ~B stays 0.0)
            outside = ~scenes.anchor.match(xv)
            if np.any(outside):
                for scene in reversed(scenes.scenes.get(False, ())):
                    chosen = None
                    sel = scene.competition.selected
                    if 0 <= sel < len(scene.proposals) and scene.proposals[sel].status() == "supported":
                        chosen = scene.proposals[sel]
                    else:
                        supported = [p for p in scene.proposals if p.status() == "supported"]
                        if supported:
                            chosen = max(supported, key=lambda p: p.votes["support"] - p.votes["counter"])
                    if chosen is not None:
                        z = scene.relations.transform(xv[outside])
                        hit = np.ones(len(z), dtype=bool)
                        for test in chosen.tests:
                            hit &= test.match(z)
                        sub = risk[outside]
                        risk[outside] = np.maximum(sub, np.where(hit, 0.95, 0.0))
                        break

        out[valid] = np.clip(risk, 0.0, 1.0)
        return out

    @staticmethod
    def _roll_word_batch(
        dyadic,
        states: np.ndarray,
        histories: np.ndarray | None,
        word: tuple[int, ...],
    ) -> np.ndarray | None:
        """Vectorized DyadicTransition 1-step rollout of a fixed word for N states."""
        model = dyadic._maps.get(1)
        if model is None or not word:
            return None
        codes = dyadic._codes
        try:
            word_codes = [codes[a] for a in word]
        except KeyError:
            return None
        if not all(model.seen[0, c] for c in word_codes):
            return None
        n = len(states)
        dim = dyadic._dim
        if states.shape[1] < dim:
            return None
        k = len(codes)
        h_size = dyadic.history_size
        width = dim + k * h_size
        cur = np.zeros((n, width), dtype=float)
        cur[:, :dim] = states[:, :dim]
        if h_size > 0 and histories is not None and histories.shape[1] > 0:
            take = min(h_size, histories.shape[1])
            for pos in range(take):
                col = histories[:, pos]
                for act, code in codes.items():
                    mask = col == act
                    if np.any(mask):
                        cur[mask, dim + pos * k + code] = 1.0
        traj = np.empty((n, len(word_codes), dim), dtype=float)
        linear = model.linear
        bias = model.bias
        effects = model.effects[0]
        for t, c in enumerate(word_codes):
            cur = cur @ linear + (bias + effects[c])
            traj[:, t, :] = cur[:, :dim]
        return traj

    @staticmethod
    def _encode_dyadic_states(
        dyadic,
        states: np.ndarray,
        histories: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode (states, histories) into DyadicTransition augmented state rows."""
        n = len(states)
        dim = dyadic._dim
        codes = dyadic._codes
        k = len(codes)
        h_size = dyadic.history_size
        width = dim + k * h_size
        cur = np.zeros((n, width), dtype=float)
        cur[:, :dim] = states[:, :dim]
        hist_has_cols = histories is not None and histories.ndim == 2 and histories.shape[1] > 0
        if h_size > 0 and hist_has_cols:
            take = min(h_size, histories.shape[1])
            for pos in range(take):
                col = histories[:, pos]
                for act, code in codes.items():
                    mask = col == act
                    if np.any(mask):
                        cur[mask, dim + pos * k + code] = 1.0
        prev_act = histories[:, 0].astype(float).copy() if hist_has_cols else np.zeros(n, dtype=float)
        return cur, prev_act

    @staticmethod
    def _diverse_prune(obs_mat: np.ndarray, quota: int) -> np.ndarray:
        """Task-agnostic farthest-point pruning over standardized observable coordinates."""
        n = len(obs_mat)
        if n <= quota:
            return np.arange(n, dtype=int)
        mu = np.mean(obs_mat, axis=0)
        sd = np.std(obs_mat, axis=0)
        x = (obs_mat - mu) / np.where(sd > 1e-8, sd, 1.0)
        picked = np.empty(quota, dtype=int)
        picked[0] = 0
        min_d2 = np.sum((x - x[0]) ** 2, axis=1)
        min_d2[0] = -1.0
        for i in range(1, quota):
            idx = int(np.argmax(min_d2))
            picked[i] = idx
            d2 = np.sum((x - x[idx]) ** 2, axis=1)
            min_d2 = np.minimum(min_d2, d2)
            min_d2[idx] = -1.0
        return picked

    def _select_beam_primitives(self, dyadic) -> list[tuple[tuple[int, ...], list[int]]]:
        """Select up to 4 diverse task-agnostic primitives for multi-hop beam expansion."""
        model = dyadic._maps.get(1)
        if model is None:
            return []
        codes = dyadic._codes
        valid: list[tuple[tuple[int, ...], list[int]]] = []
        for prim in self.primitives:
            if not prim:
                continue
            try:
                wc = [codes[a] for a in prim]
            except KeyError:
                continue
            if all(model.seen[0, c] for c in wc):
                valid.append((prim, wc))
        if len(valid) <= 4:
            return valid
        chosen: list[tuple[tuple[int, ...], list[int]]] = []
        seen_sigs = set()
        # 1) Keep all constant primitives first (pure extremes of control).
        for item in valid:
            prim = item[0]
            if len(set(prim)) == 1:
                chosen.append(item)
                seen_sigs.add((tuple(sorted(prim)), prim[0]))
        # 2) Add non-constant primitives with distinct (multiset, leading action) signatures.
        for item in valid:
            if len(chosen) >= 4:
                break
            prim = item[0]
            sig = (tuple(sorted(prim)), prim[0])
            if sig not in seen_sigs:
                chosen.append(item)
                seen_sigs.add(sig)
        # 3) Fill remaining slots up to 4 if needed.
        for item in valid:
            if len(chosen) >= 4:
                break
            if item not in chosen:
                chosen.append(item)
        return chosen[:4]

    def _run_multihop_beam(
        self,
        dyadic,
        cur: np.ndarray,
        prev_act: np.ndarray,
        orig_leaf: np.ndarray,
        orig_act: np.ndarray,
        beam_prims: list[tuple[tuple[int, ...], list[int]]],
        quota_per_action: int,
    ) -> set[int]:
        """Run multi-hop dyadic macro beam search allowing primitive switching at each hop."""
        model = self._clean_model if self._clean_model is not None else dyadic._maps[1]
        linear = model.linear
        bias = model.bias
        effects = model.effects[0]
        dim = dyadic._dim
        p_count = len(beam_prims)
        for _ in range(self.macro_hops):
            m = len(cur)
            if m == 0:
                return set()
            next_curs = []
            next_prevs = []
            next_leaves = []
            next_acts = []
            for prim, wc in beam_prims:
                step_len = len(wc)
                c_mat = cur
                bef = np.empty((m, step_len, dim), dtype=float)
                aft = np.empty((m, step_len, dim), dtype=float)
                for t, code in enumerate(wc):
                    bef[:, t, :] = c_mat[:, :dim]
                    c_mat = c_mat @ linear + (bias + effects[code])
                    aft[:, t, :] = c_mat[:, :dim]
                act_mat = np.broadcast_to(np.asarray(prim, dtype=float)[None, :], (m, step_len))
                prev_mat = np.empty((m, step_len), dtype=float)
                prev_mat[:, 0] = prev_act
                if step_len > 1:
                    prev_mat[:, 1:] = act_mat[:, :-1]
                risks = self.score_batch(
                    bef.reshape(m * step_len, dim),
                    aft.reshape(m * step_len, dim),
                    act_mat.reshape(m * step_len),
                    prev_mat.reshape(m * step_len),
                ).reshape(m, step_len)
                finite = np.isfinite(aft).all(axis=(1, 2))
                ok = finite & np.all(risks < self.threshold, axis=1)
                if np.any(ok):
                    next_curs.append(c_mat[ok])
                    next_prevs.append(np.full(int(np.count_nonzero(ok)), float(prim[-1]), dtype=float))
                    next_leaves.append(orig_leaf[ok])
                    next_acts.append(orig_act[ok])
            if not next_curs:
                return set()
            cur = np.vstack(next_curs)
            prev_act = np.concatenate(next_prevs)
            orig_leaf = np.concatenate(next_leaves)
            orig_act = np.concatenate(next_acts)
            if p_count > 1 and len(cur) > quota_per_action:
                keep_parts = []
                for a in np.unique(orig_act):
                    idx_a = np.flatnonzero(orig_act == a)
                    if len(idx_a) <= quota_per_action:
                        keep_parts.append(idx_a)
                    else:
                        sub = self._diverse_prune(cur[idx_a, :dim], quota_per_action)
                        keep_parts.append(idx_a[sub])
                keep = np.concatenate(keep_parts)
                cur = cur[keep]
                prev_act = prev_act[keep]
                orig_leaf = orig_leaf[keep]
                orig_act = orig_act[keep]
        return set(int(x) for x in orig_leaf)

    def score_macro_frontier(
        self,
        states: np.ndarray,
        histories: np.ndarray | None,
        max_pain: np.ndarray,
        *,
        first_action: np.ndarray | None = None,
        pre_best: int | None = None,
    ) -> np.ndarray:
        """Score fine-search frontier leaves by multi-hop 4-step dyadic macro survivability.

        Allows switching between learned 4-step action primitives at every hop
        so non-periodic trajectories (e.g. drop then recover, or low-rate hover)
        are represented without hardcoding. Returns strictly 0.0 for every
        macro-survivable leaf, and abstains (all zeros) if no surviving beam
        leaf has a verified-safe continuation.
        """
        n = len(states)
        out = np.zeros(n, dtype=float)
        if not self.dyadic_preview or n == 0 or not self.primitives or not self.has_verified_rules():
            return out
        jumps = getattr(self.shadow, "jumps", None)
        dyadic = getattr(jumps, "model", None) if jumps is not None else None
        if dyadic is None or 1 not in getattr(dyadic, "_maps", {}):
            return out
        dim = dyadic._dim
        if states.shape[1] < dim:
            return out
        beam_prims = self._select_beam_primitives(dyadic)
        if not beam_prims:
            return out
        # Exclude only leaves already flagged as certain fine-horizon hazards
        # (>= macro_penalty), not uncertain slow-forest scores like 0.50.
        active = np.asarray(max_pain, dtype=float) < self.macro_penalty
        active_idx = np.flatnonzero(active)
        if not active_idx.size:
            return out
        fa = (np.asarray(first_action, dtype=int) if first_action is not None
              else np.zeros(n, dtype=int))

        # Fast-path: if the planner's would-be winner (pre_best) already has a
        # verified-safe multi-hop continuation, no non-negative penalty on other
        # leaves can flip the decision, so abstain immediately (~0.5ms).
        if pre_best is not None and 0 <= pre_best < n and active[pre_best]:
            sub_h = histories[pre_best:pre_best + 1] if (histories is not None and histories.ndim == 2 and histories.shape[1] > 0) else None
            c0, p0 = self._encode_dyadic_states(dyadic, states[pre_best:pre_best + 1], sub_h)
            ok_best = self._run_multihop_beam(
                dyadic, c0, p0,
                np.array([pre_best], dtype=int),
                np.array([fa[pre_best]], dtype=int),
                beam_prims,
                min(16, self.macro_beam_width),
            )
            if ok_best:
                return out

        sub_states = states[active_idx]
        sub_hist = (histories[active_idx]
                    if (histories is not None and histories.ndim == 2 and histories.shape[1] > 0)
                    else None)
        cur, prev_act = self._encode_dyadic_states(dyadic, sub_states, sub_hist)
        surviving = self._run_multihop_beam(
            dyadic, cur, prev_act, active_idx.copy(), fa[active_idx].copy(),
            beam_prims, self.macro_beam_width,
        )
        # Only penalize macro-doomed leaves when at least one frontier leaf has a
        # verified-safe multi-hop continuation; otherwise abstain cleanly.
        if not surviving or len(surviving) == len(active_idx):
            return out
        doomed = np.array([int(i) for i in active_idx if int(i) not in surviving], dtype=int)
        if doomed.size:
            out[doomed] = float(np.clip(self.macro_penalty, 0.0, 1.0))
        return out


def review_event_rule_control(system, seed_base: int, pairs_per_window: int = 8,
                              confidence: float = 2.0,
                              max_episode_steps: int | None = None,
                              allow_horizon_complete: bool = False,
                              max_workers: int = 1) -> dict:
    """Authorize frozen localized event-rule risk guard using two disjoint factual windows.

    When ``allow_horizon_complete=True`` (opt-in for survival caps), a treatment
    episode that survives the full ``max_episode_steps`` cap with strictly
    positive net return counts as conservatively complete (true uncensored
    treatment return is >= the cap). Control episodes hitting the cap remain
    incomplete so gain can never be overestimated.
    """
    guard = getattr(system, "event_guard", None)
    if guard is None:
        raise ValueError("requires event_rule_control_review=True")
    validate_review_args(seed_base, pairs_per_window, confidence)
    if type(max_workers) is not int or max_workers < 1:
        raise ValueError("max_workers must be a positive integer")
    version = guard.version
    if getattr(system, "_event_review_version", None) == version or guard.trial_version is not None:
        raise RuntimeError("this event rule guard version has already been reviewed")
    frozen = system._stage_review_view()
    if max_episode_steps is not None:
        from dataclasses import replace
        frozen.config = replace(frozen.config, max_episode_steps=max(int(max_episode_steps), 1))
    candidate = frozen.event_guard
    system._review_worlds.reserve(seed_base, 4 * pairs_per_window)
    system._event_review_version = version
    system.event_rule_review = dict(version=version, approved=False, reason="interrupted",
                                    seed_base=seed_base)
    if not candidate.has_verified_rules():
        report = dict(seed_base=seed_base, windows=[], ledger=[], approved=False,
                      reason="no_verified_event_rules", version=version)
        system.event_rule_review = deepcopy(report)
        return report

    def rollout(seed, enabled):
        if max_workers > 1:
            view = frozen._stage_review_view()
            if getattr(view, "stage_bridge", None) is not None:
                view.stage_bridge = deepcopy(view.stage_bridge)
            view_guard = view.event_guard
        else:
            view = frozen
            view_guard = candidate
        view_guard.trial_version = version if enabled else None
        try:
            net, done, controlled, interventions = view._evaluate(
                1, seed, False, review=True, event_review=True,
            )
            if allow_horizon_complete and enabled and not done and net > 0.0:
                done = True
            return net, done, controlled, interventions
        finally:
            view_guard.trial_version = None

    report = review_control(rollout, seed_base=seed_base, pairs_per_window=pairs_per_window,
                            confidence=confidence, max_workers=max_workers)
    report.update(version=version)
    collector = getattr(frozen, "_review_shadow_collector", None)
    if collector is not None and collector.has_activity:
        report["self_interface"] = collector.summary()
    if report["approved"]:
        guard.approved_version = version
    system.event_rule_review = deepcopy(report)
    return report
