"""Out-of-fit agreement of two stage predicates, without action credit."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class PredicateTrial:
    """One candidate per pair of route revisions. Counts are observed passages."""

    prior: float
    minimum: int
    overlap: int = 0
    union: int = 0
    hits: int = 0
    arrivals: int = 0

    def observe(self, old, new, arrived):
        return replace(self, overlap=self.overlap + int(old and new),
                       union=self.union + int(old or new), hits=self.hits + int(new),
                       arrivals=self.arrivals + int(new and arrived))

    @property
    def supported(self):
        return (self.hits >= self.minimum and self.union > 0
                and 2 * self.overlap >= self.union
                and self.arrivals > self.prior * self.hits)


def segment_hit(bridge, segment, trajectories, terms, *, pre_exit):
    """Compare observable predicates only where the action could realize them."""
    steps = trajectories[segment.trajectory_index].steps[segment.start:segment.stop]
    if not steps:
        return None
    # Match the state at entry and the last state before the crossing for a
    # pre-exit condition. Ordinary goals can also be reached by the crossing.
    if pre_exit:
        if len(steps) < 2:
            return None
        rows = [steps[0].readings, steps[-1].readings]
    else:
        rows = [step.readings for step in steps]
        if steps[-1].role != "terminal":
            if not steps[-1].next_readings:
                return None
            rows.append(steps[-1].next_readings)
    if len(rows) < 2:
        return None
    # StageStep's extra columns are projections. A fitted condition can use
    # those same indices for shared concepts. Always rebuild from raw inputs.
    try:
        states = np.asarray([[obs[i] for i in range(bridge._obs_dim)]
                             for obs in map(dict, rows)], dtype=float)
    except KeyError:
        return None
    x = bridge._condition_inputs(states) if pre_exit else bridge._extend_obs(states)
    hit = np.ones(len(states), dtype=bool)
    for col, above, magnitude, threshold in terms:
        if not 0 <= col < x.shape[1]:
            return None
        values = np.abs(x[:, col]) if magnitude else x[:, col]
        hit &= values >= threshold if above else values <= threshold
    # An already satisfied entry never issues a local demand.
    return None if hit[0] else bool(hit[1:].any())


class StageCreditReview:
    """Propose at refit, measure on later episodes under the frozen identities.

    A hint is descriptive. It cannot synthesize an attempted action, become
    a donor of credit, or bypass the current route's independent settlement.
    """

    def __init__(self):
        self.last_episode = None
        self.trials = {}

    @property
    def hints(self):
        return {pair: trial for pair, trial in self.trials.items() if trial.supported}

    def review(self, bridge, trajectories):
        origins = Counter(t.origin[0] for t in trajectories if t.origin is not None)
        if not origins:
            return 0
        last = self.last_episode
        latest = max(origins)
        if last is not None and latest <= last:
            return 0
        fresh = {i for i, t in enumerate(trajectories)
                 if last is not None and t.origin is not None and t.origin[1] == 0
                 and t.origin[0] > last and origins[t.origin[0]] == 1}
        segments = defaultdict(list)
        for segment in bridge.memory.segments:
            if segment.trajectory_index in fresh:
                segments[segment.source].append(segment)

        donors = defaultdict(list)
        schema = bridge.cut_schema()
        for key, credit in bridge.passage_credit.items():
            # Only plain prior predicates can be reconstructed without
            # retaining the old projection and concept graph.
            if (key.schema != schema and not key.projection and not key.expression
                    and 0 <= key.factor < bridge._obs_dim
                    and credit.realized >= bridge.min_factor_support):
                donors[key.source, key.target].append((key, credit))
        current = {}
        passed = 0
        for src in set(bridge._stage_edges) | set(bridge._continuations):
            for edge in bridge._entry_edges(src, None):
                if edge.factor_id is None or (src, edge.dst_stage) not in donors:
                    continue
                new = bridge._route(src, edge.dst_stage, edge.factor_id, edge.above, edge.magnitude,
                                    edge.threshold, edge.pre_exit, edge.condition)
                terms = (edge.condition.terms if edge.condition else
                         ((new.factor, new.above, new.magnitude, new.threshold),))
                matches = None
                for old, credit in donors[src, edge.dst_stage]:
                    pair = old, new
                    trial = self.trials.get(pair)
                    if trial is None:
                        if credit.weight(edge.success_prob, bridge.min_factor_support) > 0.:
                            current[pair] = PredicateTrial(edge.success_prob, bridge.min_support)
                        continue
                    if matches is None:
                        matches = [(seg, segment_hit(bridge, seg, trajectories, terms,
                                                     pre_exit=new.pre_exit))
                                   for seg in segments[src]]
                    prior_terms = ((old.factor, old.above, old.magnitude, old.threshold),)
                    was_supported = trial.supported
                    for seg, hit in matches:
                        if hit is None:
                            continue
                        old_hit = segment_hit(bridge, seg, trajectories, prior_terms,
                                              pre_exit=old.pre_exit)
                        if old_hit is not None:
                            trial = trial.observe(old_hit, hit, seg.reached and seg.key_signal == new.target)
                    passed += int(trial.supported and not was_supported)
                    current[pair] = trial
        self.trials = current
        self.last_episode = latest
        return passed
