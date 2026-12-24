"""Bounded, passive links between a committed fact and its internal operations.

The host names a stream. Tree positions are absolute frame offsets, while a
standalone controller uses its own settled query clock. Addresses, unlike
operation payloads, remain meaningful when the history window slides.
"""
from dataclasses import asdict, dataclass, field
import json
from math import isfinite


def _position(n):
    return type(n) is int and n >= 0


def _name(s):
    return isinstance(s, str) and bool(s.strip())


@dataclass(frozen=True)
class FactRef:
    stream: str
    index: int

    def __post_init__(self):
        if not _name(self.stream) or not _position(self.index):
            raise ValueError("expected a named stream and nonnegative fact position")

    def op(self, lane, index):
        return OperationRef(self, lane, index)


@dataclass(frozen=True)
class OperationRef:
    fact: FactRef
    lane: str
    index: int

    def __post_init__(self):
        if not isinstance(self.fact, FactRef) or not _name(self.lane) or not _position(self.index):
            raise ValueError("invalid operation address")


@dataclass(frozen=True)
class OperationRecord:
    """A receipt, never an instruction or another unit of training support.

    Parents name earlier operations. Reads name half-open ranges of earlier
    facts in the same stream. None means an unmeasured cost or amount of work.
    """
    ref: OperationRef
    kind: str
    phase: str = "decision"
    status: str = "executed"
    parents: tuple[OperationRef, ...] = ()
    reads: tuple[tuple[int, int], ...] = ()
    layout: str | None = None
    target: str | int | None = None
    version: str | int | None = None
    reason: str | None = None
    work: int | None = None
    cost: float | None = None
    details: dict = field(default_factory=dict)

    def __post_init__(self):
        if (not isinstance(self.ref, OperationRef)
                or not all(map(_name, (self.kind, self.phase, self.status)))
                or not isinstance(self.details, dict)):
            raise ValueError("invalid operation record")
        if self.work is not None and not _position(self.work):
            raise ValueError("expected nonnegative work")
        if self.cost is not None and (type(self.cost) not in (float, int)
                                      or not isfinite(self.cost) or self.cost < 0):
            raise ValueError("expected finite nonnegative cost")
        for p in self.parents:
            if (not isinstance(p, OperationRef) or p.fact.stream != self.ref.fact.stream
                    or p.fact.index > self.ref.fact.index):
                raise ValueError("foreign or future operation source")
        for start, stop in self.reads:
            if not (_position(start) and _position(stop) and start < stop <= self.ref.fact.index):
                raise ValueError("reads must refer to an earlier committed prefix")


def _decode(row):
    def address(data):
        return FactRef(**data["fact"]).op(data["lane"], data["index"])
    return OperationRecord(**dict(row, ref=address(row["ref"]),
                                  parents=tuple(map(address, row["parents"])),
                                  reads=tuple(map(tuple, row["reads"]))))


class OperationCollector:
    """Build a private batch. A cancelled operation leaves no published links."""

    def __init__(self, fact, *, log=None):
        self.fact = fact
        self._log = log
        self._records = {}
        self.addresses = {}
        self.symbol = None
        self.clock = None

    def bind(self, clock):
        if not _position(clock) or self.clock is not None:
            raise ValueError("expected a single query clock per fact")
        self.clock = clock

    def resolve(self, clock):
        if clock == self.clock and clock is not None:
            return self.fact
        if self._log is not None:
            return self._log.resolve(clock)
        return None

    def add(self, record):
        if (not isinstance(record, OperationRecord) or record.ref.fact != self.fact
                or record.ref in self._records):
            raise ValueError("foreign or duplicate operation")
        if any(p.fact == self.fact and p not in self._records for p in record.parents):
            raise ValueError("unresolved same-fact operation source")
        self._records[record.ref] = record

    @property
    def operations(self):
        return tuple(self._records.values())


class ProvenanceLog:
    """One bounded side table per stream. Reads return detached receipts."""

    def __init__(self, stream, capacity=256):
        if not _name(stream) or not _position(capacity) or not capacity:
            raise ValueError("expected stream name and positive fact capacity")
        self.stream = stream
        self.capacity = capacity
        self._rows = {}
        self._clocks = {}
        self._first = None
        self._expired = -1
        self._expired_clock = -1

    def fact(self, index):
        return FactRef(self.stream, index)

    def resolve(self, clock):
        index = self._clocks.get(clock)
        return None if index is None else self.fact(index)

    def collect(self, index):
        return OperationCollector(self.fact(index), log=self)

    def _insert(self, index, operations, clock=None):
        if not _position(index) or index <= next(reversed(self._rows), self._expired):
            raise ValueError("expected a new fact in increasing order")
        if clock is not None and (not _position(clock)
                                  or clock <= next(reversed(self._clocks), self._expired_clock)):
            raise ValueError("invalid or reused query clock")
        batch = self.collect(index)
        for op in operations:
            batch.add(op)
        # Canonical JSON makes tree restore identical to live lookup. Check the
        # entire batch before publishing, and never retain mutable host objects.
        payload = json.dumps([asdict(op) for op in batch.operations], allow_nan=False,
                             separators=(",", ":"))
        if self._first is None:
            self._first = index
        self._rows[index] = (clock, payload)
        if clock is not None:
            self._clocks[clock] = index
        if len(self._rows) > self.capacity:
            self._expired = next(iter(self._rows))
            old_clock, _ = self._rows.pop(self._expired)
            if old_clock is not None:
                self._expired_clock = old_clock
                del self._clocks[old_clock]

    def commit(self, batch):
        if batch._log is not self or batch.fact.stream != self.stream:
            raise ValueError("expected this stream's private batch")
        self._insert(batch.fact.index, batch.operations, batch.clock)

    def appended(self, index, operations):
        """Copy on write for controllers which stage a whole settlement."""
        other = ProvenanceLog(self.stream, self.capacity)
        other._rows = self._rows.copy()
        other._clocks = self._clocks.copy()
        other._first = self._first
        other._expired = self._expired
        other._expired_clock = self._expired_clock
        other._insert(index, operations, index)
        return other

    def events(self, index):
        if not _position(index):
            raise ValueError("invalid fact position")
        if index not in self._rows:
            return ()
        return tuple(_decode(x) for x in json.loads(self._rows[index][1]))

    def get(self, ref):
        if ref.fact.stream != self.stream:
            return None
        return next((r for r in self.events(ref.fact.index) if r.ref == ref), None)

    def status(self, ref):
        fact = ref if isinstance(ref, FactRef) else ref.fact
        if fact.stream != self.stream:
            return "foreign"
        if self._first is not None and self._first <= fact.index <= self._expired:
            return "expired"
        if fact.index not in self._rows or (ref != fact and self.get(ref) is None):
            return "unobserved"
        return "recorded"

    def users(self, ref):
        """Retained direct consumers of an operation or readers of a fact."""
        fact = ref if isinstance(ref, FactRef) else ref.fact
        if fact.stream != self.stream:
            return ()
        return tuple(r for i in self._rows if i >= fact.index for r in self.events(i)
                     if (any(a <= fact.index < b for a, b in r.reads)
                         if ref == fact else ref in r.parents))

    def dump(self):
        return dict(stream=self.stream, capacity=self.capacity, first=self._first,
                    expired=self._expired, expired_clock=self._expired_clock,
                    rows=[(i, clock, json.loads(payload)) for i, (clock, payload) in self._rows.items()])

    @classmethod
    def restore(cls, data, *, stop):
        result = cls(data["stream"], data["capacity"])
        expired = data["expired"]
        first, expired_clock = data["first"], data["expired_clock"]
        rows = data["rows"]
        if (not _position(stop) or type(expired) is not int or not -1 <= expired < stop
                or type(expired_clock) is not int or expired_clock < -1
                or len(rows) > result.capacity
                or (expired >= 0 and (not _position(first) or first > expired
                                      or len(rows) != result.capacity))
                or (expired < 0 and (expired_clock >= 0 or first != (rows[0][0] if rows else None)))):
            raise ValueError("invalid provenance window")
        result._first = first
        result._expired = expired
        result._expired_clock = expired_clock
        for index, clock, entries in rows:
            if not _position(index) or index >= stop:
                raise ValueError("operation has no committed fact")
            result._insert(index, map(_decode, entries), clock)
        return result
