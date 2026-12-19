"""Conditional event discovery on disjoint sides of an earlier hypothesis.

The discovery bank and the planner are read-only to this observer. A contrary
outcome outside a condition motivates a separate search. It cannot invalidate
a conditional statement whose premise was false.
"""
from collections import Counter, deque
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np

from .event_rules import _Test, _features, _forecast_support, _guards, _splits
from .scene_competition import SceneCompetition


def _mates(x, unexpected, keys, anchor, width, *, budget=48):
    """Match opposed historical facts, without supplying task coordinates.

    Hold the last and current action fixed. Prefer equality of the original
    signed feature behind the old test. Break ties by the distance of the
    before/arrival observations. Differences elsewhere remain possible.
    """
    episodes = np.asarray([k[0] for k in keys])
    j = anchor.col
    if j < 6 * width and (j // width) % 2 == 0:
        j += width
    raw = np.column_stack((x[:, width:2*width], x[:, 3*width:4*width]))
    scale = np.ptp(raw, axis=0)
    raw = raw / np.where(scale > 0, scale, 1.)
    chosen = {}
    controls = np.flatnonzero(~unexpected)
    for i in np.flatnonzero(unexpected)[::-1]:
        if episodes[i] in chosen:
            continue
        same = ((episodes[controls] != episodes[i]) &
                (x[controls, -1] == x[i, -1]) & (x[controls, -2] == x[i, -2]))
        pool = controls[same]
        if not len(pool):
            continue
        distance = np.abs(x[pool, j] - x[i, j])
        nearest = pool[distance == distance.min()]
        m = nearest[np.argmin(np.sum((raw[nearest]-raw[i])**2, axis=1))]
        chosen[episodes[i]] = (int(i), int(m), float(abs(x[m, j] - x[i, j])))
        if len(chosen) == budget:
            break
    return int(j), list(chosen.values())


@dataclass
class _Proposal:
    tests: tuple
    history: dict
    scores: Counter = field(default_factory=Counter)
    votes: Counter = field(default_factory=Counter)
    episode: Counter = field(default_factory=Counter)
    examples: dict = field(default_factory=dict)

    def match(self, x):
        return all(t.match(x) for t in self.tests)

    def status(self):
        # A long run in one episode cannot supply many independent votes.
        diff = self.votes["counter"] - self.votes["support"]
        if diff >= 2:
            return "deprioritized"
        if diff <= -2:
            return "supported"
        return "pending"

    def observe(self, issued, actual, unexpected, key, frozen):
        if issued is None:
            self.scores["unknown"] += 1
            return
        self.scores["scored"] += 1
        if issued:
            self.scores["hits" if unexpected else "false_alarms"] += 1
        elif unexpected:
            self.scores["misses"] += 1
        if issued != actual:
            self.scores["feature_mismatch"] += 1
            self.examples.setdefault("feature_mismatch", key)
        elif actual:
            kind = "support" if unexpected else "counter"
            self.examples.setdefault(kind, key)
            if not frozen:
                self.episode[kind] += 1

    def close(self):
        if self.episode:
            a, b = self.episode["counter"], self.episode["support"]
            self.votes["counter" if a > b else "support" if b > a else "tie"] += 1
            self.episode.clear()

    def report(self, names):
        return dict(condition=" AND ".join(t.describe(names) for t in self.tests),
                    historical=self.history, prospective=dict(self.scores),
                    votes=dict(self.votes), status=self.status(), examples=dict(self.examples))


def _local_relations(names, x, y, budget, contextual):
    """Reconsider weak marginal inputs under distinct, informative premises."""
    from .event_relations import EventRelations

    global_map = EventRelations.fit(names, x, y, max_pairs=budget)
    if not contextual:
        return global_map, []
    seen, contexts, local = set(), [], {}
    for cut in _splits(x, y):
        mask = cut.match(x)
        if y[mask].mean() < y[~mask].mean():
            cut = _Test(cut.col, cut.threshold, False)
            mask = ~mask
        signature = np.packbits(mask).tobytes()
        if signature in seen or np.ptp(y[mask]) == 0:
            continue
        seen.add(signature)
        contexts.append((cut, mask))
        candidate = EventRelations.fit(names, x[mask], y[mask], max_pairs=min(budget, 3))
        local.update(zip(candidate.terms, candidate.names[len(names):]))
        if len(contexts) >= 4:
            break
    # Local and global searches compete for the same number of slots.
    terms = dict(list(local.items())[:(budget+1)//2])
    terms.update(zip(global_map.terms, global_map.names[len(names):]))
    chosen = tuple(terms)[:budget]
    return EventRelations(tuple(names)+tuple(terms[t] for t in chosen), chosen), contexts


def _alternative(first, other, relations, width):
    """Change one test, preferring a different set of underlying inputs.

    A lag, a sign or a different cutoff can change a prediction. But in the
    single slot for observationally tied explanations, first try a different
    operand while holding the rest of the conjunction fixed.
    """
    def operands(test):
        j = test.col
        if j < 6 * width:
            return {j % width}
        if j < 6 * width + 2:
            return {j}
        a, b, _ = relations.terms[j - (6 * width + 2)]
        return {a % width, b % width}

    a, b = set(first) - set(other), set(other) - set(first)
    return len(a) == len(b) == 1 and operands(a.pop()) != operands(b.pop())


def _discover_scene(x, unexpected, keys, anchor, arm, names, available,
                    max_pairs, limit, contextual, diverse=True):
    """Rank tests by matched contrasts as well as global precision."""
    width = (len(names)-2)//6
    control, pairs = _mates(x, unexpected, keys, anchor, width)
    y = unexpected.astype(float)
    relations, contexts = _local_relations(names, x, y, max_pairs, contextual)
    extended = relations.transform(x)
    support = _forecast_support(None if available is None else
                                tuple(relations.transform(z) for z in available))
    scope = _Test(anchor.col, anchor.threshold, anchor.above == arm)
    tests = []
    for cut, mask in contexts:
        tests.append(cut)
        for n, child in enumerate(_splits(extended[mask], y[mask])):
            if n >= 4:
                break
            tests.extend((child, _Test(child.col, child.threshold, False)))
    tests.extend(_guards(extended, y))
    # Reserve cuts at the observed range of the unexplained cases. A single
    # one may have little marginal gain, yet be decisive inside a conjunction.
    low, high = extended[unexpected].min(axis=0), extended[unexpected].max(axis=0)
    for j in range(min(extended.shape[1], 96)):
        col = extended[:, j]
        if np.any(col < low[j]):
            tests.append(_Test(j, float((col[col < low[j]].max()+low[j])*.5), True))
        if np.any(col > high[j]):
            tests.append(_Test(j, float((col[col > high[j]].min()+high[j])*.5), False))
    tests = list(dict.fromkeys(tests))[:256]
    meta = dict(control=names[control], matched=len(pairs),
                contexts=[dict(guard=cut.describe(names), n=int(mask.sum()),
                               unexplained=int(unexpected[mask].sum()))
                          for cut, mask in contexts],
                exact=sum(gap == 0 for _, _, gap in pairs),
                examples=[dict(event=keys[i], contrast=keys[k], gap=gap)
                          for i, k, gap in sorted(pairs, key=lambda p: p[2])[:4]],
                proposed_tests=len(tests), derived=len(relations.names)-len(names))
    if not tests:
        return relations, [], meta
    masks = np.array([t.match(extended) for t in tests], dtype=float)
    positives = masks[:, unexpected]
    tp = positives @ positives.T
    total = masks @ masks.T
    valid = np.triu((tp > 0) & (total < len(x)) & (tp*len(x) > total*unexpected.sum()))
    # For each pair the event must trigger and its matched control must not.
    pair_score = np.zeros_like(tp)
    if pairs:
        a, b, _ = zip(*pairs)
        lhs = masks[:, list(a)]
        overlap = lhs * masks[:, list(b)]
        pair_score = lhs @ lhs.T - overlap @ overlap.T
    # Historical ranking only. No credit until fresh, pre-issued predictions.
    quality = 2*tp / (total + unexpected.sum())
    rank = quality * (1 + pair_score / max(1, len(pairs)))
    left, right = np.where(valid)
    order = np.lexsort((left != right, -rank[left, right]))
    pool, patterns, identities = [], {}, set()
    fallback = None
    for idx in order:
        i, j = left[idx], right[idx]
        guard = (tests[i],) if i == j else (tests[i], tests[j])
        columns = tuple(sorted(t.col for t in guard))
        if columns in identities:
            continue
        if i != j and total[i, j] in (total[i, i], total[j, j]):
            continue
        triggered = (masks[i]*masks[j]).astype(bool)
        # Preserve a small number of different explanations of the same rows.
        signature = np.packbits(triggered).tobytes()
        tied = signature in patterns
        if tied and any(item.history["tied"] for item in pool):
            continue
        alias = tied and diverse and not _alternative(patterns[signature], guard, relations, width)
        if alias and fallback is not None:
            continue
        if not support(guard, scope):
            continue
        history = dict(hits=int(tp[i, j]), false_alarms=int(total[i, j]-tp[i, j]),
                       separated=int(pair_score[i, j]), tied=tied,
                       examples=[keys[t] for t in np.flatnonzero(triggered & unexpected)[:3]])
        if alias:
            fallback = columns, _Proposal(guard, history)
            continue
        identities.add(columns)
        patterns.setdefault(signature, guard)
        pool.append(_Proposal(guard, history))
        if len(pool) >= limit:
            break
    if (len(pool) < limit and fallback and fallback[0] not in identities
            and not any(p.history["tied"] for p in pool)):
        pool.append(fallback[1])
    meta["proposed_combinations"] = int(len(order))
    return relations, pool, meta


@dataclass
class _Scene:
    version: int
    arm: bool
    relations: object
    proposals: list
    discovery: dict
    competition: SceneCompetition

    def report(self):
        return dict(version=self.version, inside=self.arm, discovery=self.discovery,
                    competition=self.competition.report(),
                    proposals=[p.report(self.relations.names) for p in self.proposals])


class EventScenes:
    """Side-specific discovery, frozen rival predictions and matched plan queries."""

    def __init__(self, *, use_previous=True, max_pairs=24, limit=8, capacity=4, contextual=True,
                 diverse=True):
        from .event_scope import EventScope
        if capacity < 1 or limit < 1 or max_pairs < 0:
            raise ValueError("invalid scene budget")
        self.scope = EventScope()
        self.anchor = None
        self.names = ()
        self.use_previous = use_previous
        self.contextual = contextual
        self.diverse = diverse
        self.max_pairs, self.limit = max_pairs, limit
        self.scenes = {side: deque(maxlen=capacity) for side in (False, True)}
        self._pending = None
        self._open = self._last_closed = None
        self._frozen = False
        self.queries = Counter()
        self.examples = {}

    def fit(self, version, through, names, x, y, keys, rule, *, available=None):
        from .event_scope import high_guard
        if self._frozen or self._pending is not None or self._open is not None:
            raise RuntimeError("cannot refit a frozen or unfinished scene")
        self.scope.fit(version, through, names, rule)
        if self.anchor is None:
            self.anchor = high_guard(rule)
            self.names = tuple(names)
        if self.anchor is None:
            return
        if tuple(names) != self.names:
            raise ValueError("scene input layout changed")
        for arm, bank in self.scenes.items():
            indices = np.flatnonzero(self.anchor.match(x) == arm)
            unexpected = y[indices].astype(bool) != arm
            if not unexpected.any() or unexpected.all():
                continue
            transform, proposals, meta = _discover_scene(
                x[indices], unexpected, [keys[i] for i in indices], self.anchor, arm,
                names, available, self.max_pairs, self.limit, self.contextual, self.diverse)
            if proposals:
                meta["carried"] = self._carry_supported(bank, transform, proposals)
                contest = SceneCompetition(version, proposals, transform.names,
                                           [scene.competition for scene in bank])
                bank.append(_Scene(version, arm, transform, proposals, meta, contest))

    def _carry_supported(self, bank, transform, proposals):
        """Retain previously supported structures in the new competition pool.

        Never copies votes or credit: carried proposals start pending in the
        new scene and compete prospectively against the fresh discovery leader.
        """
        if not bank or self.limit <= 1:
            return 0
        index_by_name = {name: idx for idx, name in enumerate(transform.names)}
        existing = {
            tuple(sorted((transform.names[t.col], t.threshold, t.above) for t in p.tests))
            for p in proposals
        }
        budget = max(1, min(self.limit - 1, self.limit // 4))
        carried = []
        seen = set(existing)
        for scene in reversed(bank):
            old_names = scene.relations.names
            ranked = [
                (p.votes["support"] - p.votes["counter"], -idx, p)
                for idx, p in enumerate(scene.proposals)
                if p.status() == "supported" and p.tests
            ]
            ranked.sort(reverse=True)
            for _, _, prop in ranked:
                if len(carried) >= budget:
                    break
                remapped = []
                ok = True
                for t in prop.tests:
                    col = index_by_name.get(old_names[t.col])
                    if col is None:
                        ok = False
                        break
                    remapped.append(_Test(col, t.threshold, t.above))
                if not ok:
                    continue
                key = tuple(sorted((transform.names[t.col], t.threshold, t.above) for t in remapped))
                if key in seen:
                    continue
                seen.add(key)
                carried.append(_Proposal(
                    tuple(remapped),
                    dict(hits=0, false_alarms=0, separated=0, tied=False,
                         carried_from=scene.version, examples=[]),
                ))
            if len(carried) >= budget:
                break
        if not carried:
            return 0
        # Keep the fresh discovery leader at index 0 and replace from the tail.
        keep = self.limit - len(carried)
        if len(proposals) > keep:
            del proposals[keep:]
        proposals.extend(carried)
        return len(carried)

    def frozen(self):
        view = deepcopy(self)
        view.scope = self.scope.frozen()
        view._pending = None
        view._open = view._last_closed = None
        view._frozen = True
        view.queries.clear()
        view.examples.clear()
        for bank in view.scenes.values():
            for scene in bank:
                scene.competition.scores.clear()
                for rule in scene.proposals:
                    rule.scores.clear()
                    rule.examples.clear()
                    rule.episode.clear()
        return view

    def issue(self, root, x, branches):
        if self._pending is not None:
            raise RuntimeError("previous scene not settled")
        if self._open is not None and self._open != root.episode:
            raise RuntimeError("close the current scene episode first")
        if self._last_closed is not None and root.episode <= self._last_closed:
            raise ValueError("cannot reopen a closed scene episode")
        self.scope.issue(root.episode, root.step, x)
        arm = bool(self.anchor.match(x)) if self.anchor and x is not None else None
        self._pending = []
        for side, bank in self.scenes.items():
            for scene in bank:
                if arm == side:
                    z = scene.relations.transform(x)
                    forecasts = [p.match(z) for p in scene.proposals]
                else:
                    forecasts = [None if arm is None else False] * len(scene.proposals)
                self._pending.append((scene, forecasts, arm))
        if (self.anchor and len(branches) >= 2 and branches[0]
                and root.action == branches[0][0][0] and x is not None):
            self._query(root, branches)

    def propose_query(self, before, history, branches, *, episode=-1, step=-1):
        """Read-only search for a safe, discriminating first action with matched suffix."""
        if not self.anchor or len(branches) < 2 or not branches[0]:
            return None
        width = len(before)
        actual = branches[0]
        actual_action = int(actual[0][0])
        best = None
        for alt in branches[1:]:
            if not alt or int(alt[0][0]) == actual_action:
                continue
            risk1 = risk2 = peak1 = peak2 = 0.
            for k, (a, b) in enumerate(zip(actual, alt)):
                if k and a[0] != b[0]:
                    break
                risk1, risk2 = risk1+a[2], risk2+b[2]
                peak1, peak2 = max(peak1, a[2]), max(peak2, b[2])
                if risk2 > risk1 or peak2 > peak1:
                    continue

                def inputs(path):
                    prev_obs = path[k-1][1][:width] if k else before
                    prev_act = path[k-1][0] if k else (history[0] if len(history) else 0.)
                    return _features(prev_obs, path[k][1][:width], [path[k][0]],
                                     [prev_act if self.use_previous else 0.])

                x1, x2 = inputs(actual), inputs(alt)
                if not np.isfinite(x1).all() or not np.isfinite(x2).all():
                    continue
                arm = bool(self.anchor.match(x1))
                bank = self.scenes[arm]
                if not bank or self.anchor.match(x2) != arm:
                    continue
                scene = bank[-1]
                proposals = [i for i, p in enumerate(scene.proposals)
                             if p.status() != "deprioritized"]
                if len(proposals) < 2:
                    continue
                z1, z2 = scene.relations.transform(np.stack((x1, x2)))
                a1 = [scene.proposals[i].match(z1) for i in proposals]
                a2 = [scene.proposals[i].match(z2) for i in proposals]
                # Number of pairs of hypotheses separated by the experiment.
                s1 = sum(a1)*(len(a1)-sum(a1))
                s2 = sum(a2)*(len(a2)-sum(a2))
                if s2 <= s1:
                    continue
                # Prefer an experiment which splits the current choice from
                # a direct rival, without giving either forecast credit.
                current = scene.competition.selected
                rivals = []
                if current in proposals:
                    q = proposals.index(current)
                    rivals = [i for i, u, v in zip(proposals, a1, a2)
                              if u == a1[q] and v != a2[q]]
                # Compare plausible alternatives directly before using the
                # broader split count to break a tie.
                open_pairs = [i for i in rivals
                              if not scene.competition.pairs[min(i, current), max(i, current)].winner()]
                rank = (bool(open_pairs), bool(rivals), s2-s1, -k)
                if best is None or rank > best[0]:
                    best = rank, dict(episode=episode, step=step, horizon=k+1,
                                      chosen=[int(t[0]) for t in actual[:k+1]],
                                      alternative=[int(t[0]) for t in alt[:k+1]],
                                      inside=arm, version=scene.version, rules=proposals,
                                      selected=current, separates=rivals, open_rivals=open_pairs,
                                      chosen_split=s1, alternative_split=s2)
        return None if best is None else best[1]

    def _query(self, root, branches):
        """Search for a discriminating first action with an identical suffix."""
        found = self.propose_query(root.before, root.history, branches,
                                   episode=root.episode, step=root.step)
        if found is not None:
            self.queries["matched"] += 1
            self.examples.setdefault("matched", found)
            if found["open_rivals"]:
                self.queries["unresolved"] += 1
                self.examples.setdefault("unresolved", found)

    def observe(self, frame, actual):
        if not self.scope.observe(frame, actual):
            return
        self._open = frame.episode
        if self.anchor is not None:
            arm = bool(self.anchor.match(actual))
            for scene, forecasts, issued_arm in self._pending:
                if arm != scene.arm:
                    for proposal, hit in zip(scene.proposals, forecasts):
                        if hit:
                            proposal.scores["wrong_scope"] += 1
                    continue
                z = scene.relations.transform(actual)
                if issued_arm is not None and issued_arm != arm:
                    for proposal in scene.proposals:
                        proposal.scores["scope_mismatch"] += 1
                    scene.competition.scores["scope_mismatch"] += 1
                    continue
                matches = [p.match(z) for p in scene.proposals]
                key = (frame.episode, frame.step)
                unexpected = bool(frame.done) != arm
                for proposal, hit, match in zip(scene.proposals, forecasts, matches):
                    proposal.observe(hit, match, unexpected, key, self._frozen)
                scene.competition.observe(forecasts, matches, unexpected, key, self._frozen)
        self._pending = None

    def close(self):
        self.cancel()
        if self._open is None:
            return
        self._last_closed, self._open = self._open, None
        if not self._frozen:
            for bank in self.scenes.values():
                for scene in bank:
                    scene.competition.close()
                    for proposal in scene.proposals:
                        proposal.close()

    def cancel(self):
        self.scope.cancel()
        self._pending = None

    def report(self):
        return dict(control=False, scope=self.scope.report(), queries=dict(self.queries),
                    examples=deepcopy(self.examples),
                    anchor=self.anchor.describe(self.names) if self.anchor else None,
                    scenes=[s.report() for bank in self.scenes.values() for s in bank])
