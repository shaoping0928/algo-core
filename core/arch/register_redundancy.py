"""Conservative evidence for releasing variable raw register contents."""
from collections import defaultdict
from dataclasses import dataclass

from .register_feedback import _episodes


@dataclass(frozen=True)
class MatchedEvidence:
    variants: frozenset
    contexts: int
    protected: bool


def matched_redundancy(rows, minimum, protected, min_episodes):
    """Compare histories differing in a single observation.

    Use feedback at each step for the *executed* action, never a Q estimate.
    Only declare redundancy under deterministic, comparable observations.
    This is conditional evidence for storage, not a causal effect estimate.
    All temporary history indices are dropped after the fit.
    """
    histories = {}
    ids = {}
    changing = set()
    reference = None
    count = 0
    for _, episode in _episodes(rows):
        if not episode or any("register_step" not in r.state.info for r in episode):
            continue
        count += 1
        path = tuple(ids.setdefault(r.state.info["register_step"].query, len(ids))
                     for r in episode)
        if reference is None:
            reference = path
        if len(path) != len(reference):
            return {}
        table = histories.setdefault(path, {})
        for row, obs, first in zip(episode, path, reference):
            if obs != first:
                changing.add(row.step)
            key = row.step, row.action
            if table.setdefault(key, row.signal) != row.signal:
                # A noisy or aliased history needs another estimator.
                return {}
    if count < min_episodes or len(histories) < 2 * minimum:
        return {}
    # Drop constant columns before forming leave-one-out keys. Compress
    # repeated feedback profiles too, so idle stretches cost no extra scans.
    columns = sorted(changing)
    tables = list(histories.values())
    keys = set().union(*(table.keys() for table in tables))
    relevant = [key for key in keys
                if len({table.get(key) for table in tables}) > 1]
    compact = {tuple(path[t] for t in columns): {k: table[k] for k in relevant if k in table}
               for path, table in histories.items()}
    bindings = list(ids)
    result = {}
    for i, t in enumerate(columns):
        variants = {bindings[path[i]] for path in compact}
        if not all(variants) or len(histories) < minimum * len(variants):
            continue
        groups = defaultdict(list)
        for path, table in compact.items():
            groups[path[:i], path[i+1:]].append(table)
        matched = 0
        observed = {}
        informative = False
        for tables in groups.values():
            if len(tables) < 2:
                continue
            # Missing action coverage cannot count for or against a match.
            # A disagreement on any comparable pair vetoes the whole step.
            union = {}
            conflict = False
            for table in tables:
                for key, signal in table.items():
                    if key[0] >= t and union.setdefault(key, signal) != signal:
                        conflict = True
                        break
                if conflict:
                    break
            if conflict:
                break
            if len(tables) != len(variants) or any(
                    not union.keys() <= table.keys() for table in tables):
                continue
            matched += 1
            for key, signal in union.items():
                if key[0] > t and observed.setdefault(key, signal) != signal:
                    informative = True
        else:
            if matched >= minimum and informative:
                result[t] = MatchedEvidence(frozenset(variants), matched,
                                            not variants.isdisjoint(protected))
    return result
