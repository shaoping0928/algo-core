"""Derived addresses for exact rule versions in committed experience."""
from array import array
from bisect import bisect_left
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
from heapq import nlargest


def _add(index, key, frame):
    values = index.get(key)
    if values is None:
        values = index[key] = array("Q")
    # Multiple outputs can borrow the same source on the same step.
    if not values or values[-1] != frame:
        values.append(frame)


def _key(use):
    return use.get("coord"), use.get("rule_id"), use.get("version")


def _valid(key):
    coord, name, version = key
    return isinstance(coord, int) and isinstance(name, str) and isinstance(version, int)


def _end(values, before):
    return len(values) if before is None else bisect_left(values, before)


@dataclass
class RuleHistory:
    """Retain frame numbers and issue steps. The tree owns the evidence."""

    hits: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    properties: dict = field(default_factory=dict)
    terms: OrderedDict = field(default_factory=OrderedDict)
    issued: dict = field(default_factory=dict)
    unordered: set = field(default_factory=set)

    def add(self, frame, uses):
        for use in uses or ():
            key = _key(use)
            if not _valid(key):
                continue
            # Normally a version either always records a formula or never does.
            # Split its postings only when loading a mixed history.
            if use.get("term") is not None:
                if key not in self.hits:
                    self.terms[key] = self.hits[key] = array("Q")
                _add(self.terms, key, frame)
                self.terms.move_to_end(key)
                step = use.get("issued_step")
                step = step if type(step) is int and 0 < step < 2**64 else 0
                if key not in self.issued:
                    self.issued[key] = array("Q")
                times = self.issued[key]
                if times and step < times[-1]:
                    self.unordered.add(key)
                times.append(step)
            elif key in self.terms and self.terms[key] is self.hits[key]:
                self.terms[key] = self.hits[key][:]
            _add(self.hits, key, frame)
            prop = use.get("property") or {}
            for field in ("key", "concept"):
                if isinstance(prop.get(field), str):
                    _add(self.properties, (field, prop[field]), frame)
            # Source ids from a different library may exactly match a local
            # id. Cross-library provenance must use the stable link key.
            if prop.get("imported") is False:
                source = prop.get("source")
                if isinstance(source, (list, tuple)) and len(source) == 2:
                    parent = (prop.get("coord"), *source)
                    if _valid(parent):
                        _add(self.sources, parent, frame)
            for field in ("recall", "specialization"):
                origin = use.get(field) or {}
                source = origin.get("source")
                if isinstance(source, (list, tuple)) and len(source) == 2:
                    target = origin.get("source_target")
                    parent = (key[0] if target is None else target, *source)
                    if _valid(parent):
                        _add(self.sources, parent, frame)

    def addresses(self, key, as_source, before, limit, *, properties=False):
        if not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        index = self.properties if properties else self.sources if as_source else self.hits
        values = index.get(key, ())
        stop = _end(values, before)
        return tuple(reversed(values[max(0, stop - limit):stop]))

    def _candidates(self, before, limit, exclude, issued_before):
        # Newest last-use first. Earlier postings are needed only when a
        # historical cutoff excludes the latest use of a version.
        floor = None
        for key in reversed(self.terms):
            values = self.terms[key]
            if floor is not None and values[-1] < floor:
                break
            if key in exclude:
                continue
            stop = _end(values, before)
            if issued_before is not None:
                times = self.issued[key]
                if key in self.unordered:
                    # Mixed legacy records can lack timestamps between valid uses.
                    while stop and not 0 < times[stop - 1] < issued_before:
                        stop -= 1
                else:
                    if stop and times[stop - 1] >= issued_before:
                        stop = bisect_left(times, issued_before, 0, stop)
                    if stop and not times[stop - 1]:
                        continue
            if stop:
                yield values[stop - 1], key
            if stop == len(values):
                limit -= 1
                if not limit:
                    floor = values[-1]

    def recent(self, frames, before, limit, exclude=(), issued_before=None):
        if not isinstance(limit, int) or limit < 0:
            raise ValueError("limit must be a non-negative integer")
        if not limit or before == 0:
            return []
        # Break same-frame ties by identity, independent of later uses.
        matches = nlargest(limit, self._candidates(before, limit, frozenset(exclude), issued_before))
        result = []
        last = None
        for frame, key in matches:
            if frame != last:
                uses = {_key(use): use for use in frames[frame].rule_uses}
                last = frame
            result.append((frame, deepcopy(uses[key])))
        return result
