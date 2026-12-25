"""Find a scalar observation of settled histories for a binary decision.

The history reader knows neither the task nor the candidate operation. Each
program maps a row to a scalar using existing atomic expressions. It can
compare that scalar with the same expression at an earlier address. Only
the resulting summary, not the labels or the addresses, reaches the gate.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from math import fsum
from typing import Mapping

import numpy as np

from core.arch.rule_selection import propose_selection

from .operators import ExprNode, default_atomic_seed


def nearest_earlier(keys):
    """For each late key, find its closest early key using early scales only."""
    split = len(keys) // 2
    ref = keys[:split]
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            scale = ref.std(axis=0)
            scale[scale == 0] = 1.
            values = (keys - ref.mean(axis=0)) / scale
            ref = values[:split]
            # The missing squared query norm is constant across its candidates.
            distances = (ref ** 2).sum(axis=1) - 2 * (values[split:] @ ref.T)
    except FloatingPointError as exc:
        raise ValueError("input scale exceeds the supported range") from exc
    if not np.isfinite(distances).all():
        raise ValueError("nonfinite distances")
    return distances.argmin(axis=1)


@dataclass(frozen=True)
class History:
    keys: np.ndarray
    columns: Mapping[str, np.ndarray]

    def __post_init__(self):
        object.__setattr__(self, "keys", np.asarray(self.keys, dtype=float))
        object.__setattr__(self, "columns", {k: np.asarray(v, dtype=float) for k, v in self.columns.items()})
        if (self.keys.ndim != 2 or len(self.keys) < 2 or not self.keys.shape[1]
                or not self.columns or not np.isfinite(self.keys).all()):
            raise ValueError("expected at least two finite, ordered memory keys")
        for name, col in self.columns.items():
            if (not isinstance(name, str) or not name or col.shape != (len(self.keys),)
                    or not np.isfinite(col).all()):
                raise ValueError("expected finite scalar columns aligned with the keys")

    def addresses(self, mode):
        """Queries in the last half can only refer to earlier facts."""
        split = len(self.keys) // 2
        now = np.arange(split, len(self.keys))
        if mode == "current":
            return now, None
        if mode == "previous":
            return now, now - 1
        if mode != "nearest":
            raise ValueError("unknown memory access mode")
        return now, nearest_earlier(self.keys)


@dataclass(frozen=True)
class Observation:
    mode: str
    expr: ExprNode

    def format(self):
        return f"{self.mode}: mean({self.expr.format()})"

    def read(self, history):
        fields = self.expr.referenced_vars()
        if any(k.split(".", 1)[-1] not in history.columns for k in fields):
            return None
        values = _batch(self, _matrix([history], self.mode, fields))
        return None if values is None else float(values[0])


def _matrix(histories, mode, fields):
    rows = {k: [] for k in fields}
    for history in histories:
        now, earlier = history.addresses(mode)
        for key in rows:
            side, field = key.split(".", 1)
            if side not in ("now", "past") or (side == "past" and earlier is None):
                raise ValueError("invalid memory address for the observation")
            rows[key].append(history.columns[field][now if side == "now" else earlier])
    return {k: np.stack(v) for k, v in rows.items()}


def _batch(observation, matrix):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        values = observation.expr.eval_batch(matrix)
        if values is None:
            return None
        result = values.mean(axis=1)
    return result if np.isfinite(result).all() else None


def _row_terms(fields):
    atoms = default_atomic_seed()
    variables = [ExprNode("var", k) for k in fields]
    yield from variables
    for op in atoms.values():
        for i, a in enumerate(variables):
            if op.arity == 1:
                yield ExprNode("call", op.name, (a,))
            if op.arity == 2:
                for j, b in enumerate(variables):
                    if i != j and (i < j or not op.commutative):
                        yield ExprNode("call", op.name, (a, b))


def _bind(term, side):
    if term.kind == "var":
        return ExprNode("var", side + "." + term.value)
    return ExprNode("call", term.value, tuple(_bind(t, side) for t in term.args))


def observations(fields, modes):
    """Enumerate shallow compositions, interleaving access modes per row term."""
    atoms = default_atomic_seed()
    for term in _row_terms(fields):
        now, earlier = _bind(term, "now"), _bind(term, "past")
        if "current" in modes:
            yield Observation("current", now)
        for op in atoms.values():
            if op.arity != 2:
                continue
            pair = ExprNode("call", op.name, (now, earlier))
            for expr in (pair, ExprNode("call", "abs", (pair,)), ExprNode("call", "sq", (pair,))):
                for mode in modes:
                    if mode != "current":
                        yield Observation(mode, expr)


@dataclass(frozen=True)
class Cut:
    threshold: float
    lower: bool

    def choose(self, values):
        return (values <= self.threshold) == self.lower


def propose_cut(values, gains):
    """Reuse the existing selector with skip as zero and act as the paired gain."""
    term = propose_selection({"value": values}, {"act": gains}, width=1,
                             minimum=2, incumbent=0., prefer_baseline=True)
    if term is None:
        return None
    _, (_, _, threshold), left, _ = term
    return Cut(float(threshold), left == "act")


@dataclass(frozen=True)
class Choice:
    observation: Observation | None
    cut: Cut | None
    fallback: bool
    improvements: tuple[float, ...]

    def decide(self, history):
        if self.observation is None:
            return self.fallback, None
        value = self.observation.read(history)
        if value is None:
            return self.fallback, None
        return bool(self.cut.choose(value)), value


@dataclass(frozen=True)
class Discovery:
    choice: Choice
    tried: int
    scored: int
    passed: int
    tied_best: int
    truncated: bool


def discover(histories, gains, *, boundaries, limit=4096,
             modes=("current", "previous", "nearest"), raw_only=False):
    """Fit on the first block and compare frozen cuts on two later blocks.

    The caller must group correlated examples before choosing boundaries.
    Keep an unconditional decision when no observable beats it in both blocks.
    Use an independent stream for evaluating the selected program.
    """
    a, b = boundaries
    gains = np.asarray(gains, dtype=float)
    if (gains.shape != (len(histories),) or not np.isfinite(gains).all()
            or type(a) is not int or type(b) is not int
            or not 4 <= a < b < len(histories) or type(limit) is not int or limit < 1):
        raise ValueError("expected paired gains, three ordered blocks and a positive limit")
    modes = tuple(modes)
    if not modes or len(set(modes)) != len(modes) or set(modes) - {"current", "previous", "nearest"}:
        raise ValueError("expected distinct memory access modes")
    fields = tuple(histories[0].columns)
    if any(h.columns.keys() != histories[0].columns.keys() or h.keys.shape != histories[0].keys.shape
           for h in histories):
        raise ValueError("history layouts must match")
    fallback = bool(gains[:a].sum() > 0)
    choice = Choice(None, None, fallback, ())
    best = 0.
    tried = scored = passed = tied_best = 0
    matrices = {}
    if raw_only:
        if modes != ("current",):
            raise ValueError("raw columns use current addresses only")
        candidates = (Observation("current", ExprNode("var", "now." + k)) for k in fields)
    else:
        candidates = observations(fields, modes)
    for obs in islice(candidates, limit):
        tried += 1
        if obs.mode not in matrices:
            sides = ("now",) if obs.mode == "current" else ("now", "past")
            matrices[obs.mode] = _matrix(histories, obs.mode,
                                         [f"{side}.{k}" for side in sides for k in fields])
        values = _batch(obs, matrices[obs.mode])
        if values is None:
            continue
        scored += 1
        cut = propose_cut(values[:a], gains[:a])
        if cut is None:
            continue
        delta = (cut.choose(values).astype(float) - float(fallback)) * gains
        checks = (fsum(delta[a:b]), fsum(delta[b:]))
        if min(checks) <= 0.:
            continue
        passed += 1
        score = fsum(checks)
        if score > best:
            best = score
            tied_best = 1
            choice = Choice(obs, cut, fallback, checks)
        elif score == best:
            tied_best += 1
    return Discovery(choice, tried, scored, passed, tied_best, next(candidates, None) is not None)
