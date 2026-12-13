"""Bounded competition between stage predictors on new real episodes only."""
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from .stage_memory import build_passage_memory


@dataclass(frozen=True)
class Trial:
    source: str
    target: str
    samples: int
    positives: int
    gains: tuple[float, ...]
    winner: int | None


def compare(source, target, rules, x, labels, prior, minimum):
    """Score frozen forecasts against the same frozen source prior.

    Index zero wins ties. A one-sided sample cannot validate discrimination.
    """
    y = np.asarray([label == target for label in labels], dtype=float)
    gains = []
    best = 0.
    winner = None
    for i, rule in enumerate(rules):
        held = rule.match(x)
        prediction = np.where(held, rule.present_rate, rule.absent_rate)
        gain = float(np.mean((y - prior)**2 - (y - prediction)**2))
        gains.append(gain)
        if (len(y) >= minimum and held.any() and not held.all()
                and gain > best + 1e-12 and y[held].mean() > y[~held].mean()):
            best, winner = gain, i
    return Trial(source, target, len(y), int(y.sum()), tuple(gains), winner)


def boundaries(segments, episodes, fresh):
    result = defaultdict(list)
    for p in segments:
        ep = episodes[p.trajectory_index]
        if ep in fresh:
            result[p.source].append((ep, p.start, p.stop, p.key_signal))
    return result


def compatible(bridge, rule, old_key, blocked):
    """Never reinterpret a projected coordinate as a learned expression."""
    width = bridge._condition_width
    limit = width + (len(bridge._shared.roots) if bridge._shared else 0)
    if any(i in blocked or i >= limit for i in rule.members):
        return False
    current = bridge._route(old_key.source, old_key.target, rule.column, rule.above,
                            rule.magnitude, rule.threshold, True, rule)
    return current._replace(schema=old_key.schema) == old_key


class StageRuleMemory:
    """One incumbent and at most one shadow per (source, destination).

    The live bridge owns action credit. This bank observes only transitions.
    Episode IDs are monotone in System.collect_round. Truncated replay heads
    and episodes already present during fitting cannot supply new evidence.
    """
    def __init__(self):
        self.last_episode = None
        self.shadow = {}
        self.report = {}

    def before_fit(self, bridge, grouped):
        if self.last_episode is None:
            return {}, {}, {}, ()
        fresh = {ep: rows for ep, rows in grouped.items()
                 if ep > self.last_episode and
                 sorted(r.step for r in rows) == list(range(len(rows)))}
        if not fresh or any(len(r.obs) != bridge._obs_dim for rows in fresh.values() for r in rows):
            return {}, {}, {}, tuple(bridge.exit_conditions)
        ids = tuple(range(bridge._ext_dim))
        trajs = bridge._gated_trajectories(bridge._build_trajectories(fresh, ids))
        memory = build_passage_memory(trajs, bridge.admitted, ids)
        cuts = boundaries(memory.segments, sorted(fresh), fresh)
        observations = defaultdict(list)
        for p in memory.segments:
            step = trajs[p.trajectory_index].steps[p.stop - 1]
            observations[p.source].append([v for _, v in step.readings[:bridge._obs_dim]])
        trials = {}
        for (src, dst), live in bridge.exit_conditions.items():
            if not observations[src]:
                continue
            challenger = self.shadow.get((src, dst))
            rules = (live, challenger) if challenger else (live,)
            x = bridge._condition_inputs(np.asarray(observations[src]))
            labels = [row[-1] for row in cuts[src]]
            prior = bridge.exit_distribution(src)[dst]
            trial = compare(src, dst, rules, x, labels, prior, bridge.min_support)
            keys = tuple(bridge._route(src, dst, r.column, r.above, r.magnitude,
                                       r.threshold, True, r) for r in rules)
            trials[src, dst] = trial, rules, keys
        missing = tuple(edge for edge in bridge.exit_conditions if edge not in trials)
        return fresh, cuts, trials, missing

    def select(self, bridge, grouped, pending, proposals, blocked):
        fresh, old_cuts, trials, missing = pending
        self.last_episode = max(grouped)
        new_cuts = boundaries(bridge.memory.segments, sorted(grouped), fresh)
        selected = dict(proposals)
        shadows = {}
        events = [dict(source=src, target=dst, samples=0, status="unobserved")
                  for src, dst in missing]
        for edge, (trial, rules, keys) in trials.items():
            source, target = edge
            event = dict(vars(trial), same_schema=keys[0].schema == bridge.cut_schema())
            events.append(event)
            if old_cuts[source] != new_cuts[source]:
                event["status"] = "boundary_changed"
                continue
            if trial.winner is None:
                event["status"] = "insufficient" if (
                    trial.samples < bridge.min_support or trial.positives in (0, trial.samples)
                ) else "unconfirmed"
                # A one-sided batch cannot rank the rules. Keep the incumbent
                # only while both its source/target and exact inputs survive.
                if (event["status"] == "insufficient" and event["same_schema"]
                        and target in bridge.transition_counts.get(source, {})
                        and compatible(bridge, rules[0], keys[0], blocked)):
                    selected[edge] = rules[0]
                    proposal = proposals.get(edge)
                    if len(rules) > 1 and compatible(bridge, rules[1], keys[1], blocked):
                        shadows[edge] = rules[1]
                    elif proposal and proposal.terms != rules[0].terms:
                        shadows[edge] = proposal
                    event["held"] = True
                continue
            i = trial.winner
            winner = rules[i]
            if not compatible(bridge, winner, keys[i], blocked):
                event["status"] = "feature_changed"
                continue
            proposal = proposals.get(edge)
            # Keep the validated definition. A newly fitted competitor has
            # seen this batch and cannot win a comparison on it.
            selected[edge] = replace(winner, validation_gain=trial.gains[i],
                                     validation_size=trial.samples)
            if proposal and proposal.terms != winner.terms:
                shadows[edge] = proposal
            event.update(status="retained" if i == 0 else "promoted",
                         challenger=edge in shadows, terms=winner.terms)
        self.shadow = shadows
        self.report = dict(fresh_episodes=len(fresh), shadows=len(shadows), events=events)
        return selected
