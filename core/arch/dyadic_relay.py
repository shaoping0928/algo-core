"""Read-only dyadic relay for observable motion, a window and an RC field.

Only channel values that propagate linearly are advanced across the span.
This is an endpoint diagnostic, never a planner state: path events, rules,
phase cursors and the value/risk aggregates are deliberately absent.
"""
from collections import OrderedDict

import numpy as np

from .dyadic_transition import DyadicTransition
from .node_circuit import NodeCircuitField
from .reference import WindowMemory


class DyadicRelay:
    """Compile one fixed model, window layout, circuit and coupling matrix."""

    def __init__(self, model, memory, circuit, nodes, coupling=None, *, max_width=256):
        self._model = model
        self._memory = memory
        self._circuit = circuit
        self._nodes = nodes
        self._coupling = None if coupling is None else np.asarray(coupling)
        self._cache = OrderedDict()
        self._hits = self._misses = 0
        self._version = getattr(model, "version", None)
        self._width = 0
        self._reason = self._build(max_width)

    def _signature(self):
        # The actual potentials and memory deque belong to the caller. Neither
        # is read here: every invocation supplies its own branch snapshots.
        c = self._circuit
        return (self._model.version, self._memory.obs_dim, self._memory.history,
                c.n_nodes, c.dt, c.alpha_int, c.w_cap, c.w_int, c.w_diff,
                c.R.shape, c.R.tobytes(), c.C.shape, c.C.tobytes(),
                tuple((n.id, n.start, n.stop, n.active) for n in self._nodes),
                None if self._coupling is None else (self._coupling.shape,
                                                     self._coupling.tobytes()))

    def _build(self, max_width):
        model, memory, c = self._model, self._memory, self._circuit
        if not isinstance(model, DyadicTransition) or 1 not in model._maps:
            return "unfitted"
        if type(memory) is not WindowMemory or memory.obs_dim != model._dim:
            return "window"
        if type(c) is not NodeCircuitField or self._nodes is None or len(self._nodes) != c.n_nodes:
            return "circuit"
        step = model._maps[1]
        n, m = c.n_nodes, len(step.linear)
        if (c.R.shape != (n,) or c.C.shape != (n,)
                or not np.isfinite([c.w_cap, c.w_int, c.w_diff]).all()):
            return "circuit"
        width = m + memory.dim + 2*n
        if width > max_width or len(step.seen[0]) > max_width:
            return "capacity"
        state_dim = model._dim + memory.dim
        # Accept arbitrary node ordering and multi-coordinate slices, with
        # no additional hidden slots, gaps or overlaps in the physical state.
        covered = np.zeros(state_dim, dtype=bool)
        for node in self._nodes:
            if (not hasattr(node, "slice") or not 0 <= node.start < node.stop <= state_dim
                    or covered[node.slice].any()):
                return "layout"
            covered[node.slice] = True
        if not covered.all():
            return "layout"
        if self._coupling is not None and (self._coupling.shape != (n, n)
                                           or not np.isfinite(self._coupling).all()):
            return "coupling"

        self._width, self._state_dim = width, state_dim
        self._signature_at_fit = self._signature()
        # Row basis for [motion with action history, window, vc, vi] followed
        # by one origin per action. advance_window and the vc/vi components
        # of advance_batch are linear in their inputs (including coupling).
        lifted = np.zeros((width + len(step.seen[0]), width))
        lifted[:m, :m] = step.linear
        lifted[width:, :m] = step.bias + step.effects[0]
        previous = np.zeros((len(lifted), memory.dim))
        previous[m:m+memory.dim] = np.eye(memory.dim)
        obs = lifted[:, :model._dim]
        window = memory.advance_window(previous, obs)
        lifted[:, m:m+memory.dim] = window
        rc = np.zeros((len(lifted), 4*n))
        rc[width-2*n:width-n, 0::4] = np.eye(n)
        rc[width-n:width, 1::4] = np.eye(n)
        result = c.advance_batch(np.column_stack((obs, window)), self._nodes, rc, self._coupling)
        lifted[:, -2*n:-n] = result[:, 0::4]
        lifted[:, -n:] = result[:, 1::4]
        self._effects = lifted[width:]
        self._powers = {1: lifted[:width]}
        h = 1
        while h < model.horizons[-1]:
            self._powers[2*h] = self._powers[h] @ self._powers[h]
            h *= 2
        if not np.isfinite(lifted).all() or not np.isfinite(self._powers[h]).all():
            return "nonfinite"
        return None

    def _offset(self, word):
        # Compose child operators in chronological order. Equal-length
        # words have a common linear part but different offsets.
        if len(word) == 1:
            return self._effects[word[0]]
        if word in self._cache:
            self._hits += 1
            self._cache.move_to_end(word)
            return self._cache[word]
        self._misses += 1
        mid = len(word)//2
        offset = self._offset(word[:mid]) @ self._powers[mid] + self._offset(word[mid:])
        if self._model.cache_size:
            self._cache[word] = offset
            if len(self._cache) > self._model.cache_size:
                self._cache.popitem(last=False)
        return offset

    def _invalid(self):
        if self._reason:
            return self._reason
        if self._signature_at_fit != self._signature():
            return "version_changed"
        return None

    def report(self):
        reason = self._invalid()
        return dict(version=self._version, supported=reason is None, reason=reason,
                    width=self._width, cached=len(self._cache), hits=self._hits,
                    misses=self._misses, control=False)

    def predict(self, state, history, actions, rc):
        """Return a detached windowed state and interleaved RC snapshot."""
        if self._invalid():
            return None
        model, c = self._model, self._circuit
        state = np.asarray(state, dtype=float)
        rc = np.asarray(rc, dtype=float)
        if (state.shape != (self._state_dim,) or rc.shape != (4*c.n_nodes,)
                or not np.isfinite(state).all() or not np.isfinite(rc).all()
                or np.ndim(history) != 1 or np.ndim(actions) != 1
                or not 0 < len(actions) <= model.horizons[-1]):
            return None
        inputs = model._inputs(state[:model._dim], history, actions)
        if inputs is None:
            return None
        motion, word = inputs
        z = np.concatenate((motion, state[model._dim:], rc[0::4], rc[1::4]))
        # Also permit a shorter, non-dyadic prefix of a proposed plan.
        while word:
            h = 1 << (len(word).bit_length()-1)
            z = z @ self._powers[h] + self._offset(word[:h])
            word = word[h:]
        if not np.isfinite(z).all():
            return None
        state = np.concatenate((z[:model._dim], z[len(motion):-2*c.n_nodes]))
        vc, vi = z[-2*c.n_nodes:-c.n_nodes], z[-c.n_nodes:]
        vd = vc - vi
        vo = np.tanh(c.w_cap * vc + c.w_int * vi + c.w_diff * vd)
        return state, np.column_stack((vc, vi, vd, vo)).ravel()
