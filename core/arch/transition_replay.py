"""Decide how much real history to use for each observation coordinate."""
from copy import copy

import numpy as np


def _position(row):
    return int(row.episode), int(row.step)


def _predictions(frames, baselines):
    """Restore overwritten coordinates before judging the underlying fit."""
    values = np.asarray([f.prediction for f in frames], dtype=float)
    if baselines is not None:
        for frame, row in zip(frames, values):
            for i, prediction in baselines[_position(frame)].items():
                row[i] = prediction
    return values


def _background(world, rows):
    # Compare like with like. Online offsets, patches and rules are downstream of
    # the ridge fit. Never update their evidence or reset the live model.
    model = copy(world)
    model.residual_bias = model.patches = model.rule_bank = None
    model.transition_patches = model.outcomes = False
    model.fit(rows)
    return model


def _combine(groups, history_dim):
    """Align different concept revisions without averaging their coefficients."""
    if len(groups) == 1:
        return groups[0]
    from .concepts import ConceptGraph, merge_roots

    tail = history_dim + 1
    offset = groups[0][2].shape[0] - len(groups[0][1].roots) - tail
    cols, graph = [], ConceptGraph()
    for ids, source, weights in groups:
        cols.extend(ids)
        active = [key for i, key in enumerate(source.roots) if weights[offset + i].any()]
        merge_roots(graph, ConceptGraph.restore(source.snapshot(active)))
    roots = {key: i for i, key in enumerate(graph.roots)}
    result = np.zeros((offset + len(roots) + tail, len(cols)))
    pos = 0
    for ids, source, weights in groups:
        target = result[:, pos:pos+len(ids)]
        target[:offset] = weights[:offset]
        target[-tail:] = weights[-tail:]
        for i, key in enumerate(source.roots):
            if key in roots:
                target[offset + roots[key]] = weights[offset + i]
        pos += len(ids)
    return cols, graph, result


class TransitionReplay:
    """Use a recent fit only where it wins on later, previously unseen frames.

    Review before growing concepts so the two fits use the same old graph.
    Normal batch selection stores episode positions. An optional online
    correction can also retain a validated output in its original basis.
    """
    def __init__(self, *, adaptive=True):
        self.adaptive = adaptive
        self.stop = 0
        self.starts = {}
        self.report = {}
        self.last_graph = None
        self.carry = None

    def review(self, tree, rows, world):
        stop = len(tree.frames)
        if stop <= self.stop or not rows:
            return
        start = self.stop
        self.report = dict(start=start, stop=stop, selected=sorted(self.starts))
        baselines = None
        if getattr(world, "rule_bank", None) is not None:
            boundary = _position(tree.frames[start])
            baselines = {_position(r): r.state.info.get("rule_baselines", {})
                         for r in rows if _position(r) >= boundary}
        if getattr(self, "adaptive", True):
            self._review_batch(tree, rows, world, baselines)
        online = getattr(self, "online", None)
        changes = online.refitting() if online is not None else {}
        self._preserve(tree, start, stop, world, changes, baselines)
        self.starts.update(changes)
        self.report.update(selected=sorted(self.starts), online=sorted(changes))
        self.stop = stop

    def _preserve(self, tree, start, stop, world, changes, baselines=None):
        """Judge deployed predictions on new real frames, even with tiny replay.

        A missing comparison supplies no new credit and cannot refute an
        existing mapping. No candidate is admitted by this check.
        """
        self.carry = None
        if world.weights is None or not (world.retained or (world.concepts and world.concepts.roots)):
            return
        width = len(tree.frames[start].after)
        matched = np.ones(width, dtype=bool)
        varied = np.zeros(width, dtype=bool)
        first = None
        count = 0
        for i in range(start, stop, 1024):
            # An evicted row may have been corrected by a rule. Its deployed
            # prediction alone cannot establish that the ridge fit was right.
            frames = [f for f in tree.frames[i:min(i+1024, stop)]
                      if f.prediction is not None and not (world.drop_terminal and f.done)
                      and (baselines is None or _position(f) in baselines)]
            if not frames:
                continue
            if first is None:
                first = np.asarray(frames[0].after)
            values = np.asarray([f.after for f in frames])
            varied |= (values != first).any(axis=0)
            matched &= np.isclose(_predictions(frames, baselines), values, atol=1e-5).all(axis=0)
            count += len(frames)
        # Constant feedback cannot distinguish a correct rule from a
        # constant fit. With varied evidence allow normal concept renewal.
        protected = set(np.flatnonzero(matched & ~varied).tolist())
        self.report.update(checked=count, uncontested=sorted(protected))
        wanted = set(changes) | set(np.flatnonzero(matched).tolist())
        groups = []
        if world.retained is not None:
            cols, graph, weights = world.retained
            take = [k for k, j in enumerate(cols) if j in wanted]
            if take:
                groups.append(([cols[k] for k in take], graph, weights[:, take]))
            wanted.difference_update(cols)
        if wanted and world.concepts is not None and world.concepts.roots:
            cols = sorted(wanted)
            groups.append((cols, world.concepts, world.weights[:, cols]))
        if groups:
            self.carry = _combine(groups, world.history_dim)

    def _review_batch(self, tree, rows, world, baselines=None):
        first = tree.frames[self.stop]
        boundary = _position(first)
        # Replayed transitions do not provide independent validation.
        by_key = {_position(r): r for r in rows if not (world.drop_terminal and r.signal.done)}
        ordered = sorted(by_key)
        past = [by_key[k] for k in ordered if k < boundary]
        fresh = [by_key[k] for k in ordered if k >= boundary]
        self.report["fresh"] = len(fresh)
        if not past or len(fresh) < 128 or world.weights is None:
            return

        cut = 3 * len(fresh) // 4
        train, check = fresh[:cut], fresh[cut:]
        # Verify that validation really refers to committed experience,
        # including when the bounded replay has dropped earlier episodes.
        frames = []
        for row in check:
            index = tree.frame_range(row.episode, row.step, row.step + 1).start
            f = tree.frames[index]
            if (f.action != row.action or
                    not np.array_equal(f.before, row.state.as_array()[:len(f.before)]) or
                    not np.array_equal(f.after, row.next_state.as_array()[:len(f.after)])):
                raise ValueError("replay disagrees with recorded experience")
            if f.prediction is None:
                return
            frames.append(f)
        states = np.stack([r.state.as_array() for r in check])
        actions = np.asarray([r.action for r in check])
        histories = [r.history for r in check]
        observed = np.array([f.after for f in frames])
        width = observed.shape[1]
        # A batch straddling a change can invalidate every concept. Keep a
        # single previously validated representation for the comparison.
        # It cannot be installed by apply(): deployment still uses the graph
        # accepted independently by the current concept learner.
        probe = world
        if world.concepts is not None and world.concepts.roots:
            self.last_graph = world.concepts
        elif self.last_graph is not None:
            probe = copy(world)
            probe.concepts = self.last_graph
        self.report["prior_graph"] = probe is not world

        def errors(sample):
            model = _background(probe, sample)
            forecast = model.predict_batch(states, actions, histories)
            return (forecast[:, :width] - observed) ** 2

        full = errors(past + train)
        recent = errors(train)
        actual = (_predictions(frames, baselines) - observed) ** 2
        # Require a material gain in both chronological halves. Ignore
        # roundoff and isolated large errors. Once active, the deployed
        # model may already be accurate: compare against full replay again.
        floor = 1e-10 * np.maximum(np.mean(observed**2, axis=0), 1e-12)

        def improves(candidate, reference):
            wins = np.ones(width, dtype=bool)
            for ix in np.array_split(np.arange(len(check)), 2):
                wins &= (candidate[ix].mean(0) + floor < .7 * reference[ix].mean(0))
                wins &= ((candidate[ix] + floor < reference[ix]).mean(0) > .5)
            return wins

        restart = improves(recent, full) & improves(recent, actual)
        # Preserve all compatible experience since the change, rather
        # than shrinking to one batch again on every fit.
        keep = improves(actual, full)
        self.starts = {j: key for j, key in self.starts.items() if keep[j]}
        self.starts.update({int(j): _position(train[0]) for j in np.flatnonzero(restart)})
        self.report.update(restarted=np.flatnonzero(restart).tolist(),
                           validation=len(check),
                           first_check=_position(check[0]), live_mse=actual.mean(0).tolist(),
                           full_mse=full.mean(0).tolist(), recent_mse=recent.mean(0).tolist())

    def apply(self, world, rows):
        """Refit selected columns with the new graph, before patch discovery."""
        for start in set(self.starts.values()):
            recent = [r for r in rows if _position(r) >= start]
            if not recent or len(recent) == len(rows):
                continue
            columns = [j for j, key in self.starts.items() if key == start]
            fitted = _background(world, recent)
            world.weights[:, columns] = fitted.weights[:, columns]
        carry = getattr(self, "carry", None)
        if carry:
            cols, graph, weights = carry
            keep = [k for k, j in enumerate(cols) if world.concepts is None or not world.concepts.roots
                    or j in self.report.get("uncontested", ())]
            if keep:
                world.retained = ([cols[k] for k in keep], graph, weights[:, keep].copy())
