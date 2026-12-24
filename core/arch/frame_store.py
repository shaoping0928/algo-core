"""Indexed real frames and the training-only metadata for a replay window."""
from collections import OrderedDict
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import astuple
import json
import sqlite3
from weakref import finalize

import numpy as np

from .types import Signal, Transition


class FrameStore(Sequence):
    """Keep recent frames in RAM. Old indices address a private temporary database."""

    def __init__(self, record, limit):
        self.record = record
        self.limit = limit
        self.hot = OrderedDict()
        self._size = 0
        self._disk = None

    def append(self, frame):
        if len(self.hot) >= self.limit:
            if self._disk is None:
                self._disk = sqlite3.connect("")
                finalize(self, self._disk.close)
                self._disk.execute("CREATE TABLE frames (idx INTEGER PRIMARY KEY, data TEXT)")
            index, old = next(iter(self.hot.items()))
            self._disk.execute("INSERT INTO frames VALUES (?, ?)",
                               (index, json.dumps(astuple(old), allow_nan=False)))
            del self.hot[index]
        self.hot[self._size] = frame
        self._size += 1

    def __len__(self):
        return self._size

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self._size))]
        if index < 0:
            index += self._size
        if not 0 <= index < self._size:
            raise IndexError(index)
        if index in self.hot:
            return self.hot[index]
        data, = self._disk.execute("SELECT data FROM frames WHERE idx=?", (int(index),)).fetchone()
        return self.record(*json.loads(data))

    def __deepcopy__(self, memo):
        result = type(self)(self.record, self.limit)
        memo[id(self)] = result
        for frame in self:
            result.append(deepcopy(frame, memo))
        return result


class TreeReplay(Sequence):
    """A run-local view. The tree owns observations, actions, outcomes and positions.

    Preserve the encoder's extra inputs only for the active replay window.
    Expose detached rows so consumers cannot rewrite a stored experience.
    """

    def __init__(self, tree, limit):
        if limit <= 0:
            raise ValueError("positive replay size required")
        self.tree = tree
        self.limit = limit
        self.start = len(tree.frames)
        self._details = []

    def extend(self, rows):
        frames = self.tree.frames
        offset = self.start + len(self)
        if offset + len(rows) != len(frames):
            raise ValueError("expected exactly the newly committed frames")
        pending = []
        for index, row in enumerate(rows, offset):
            frame = frames[index]
            log = self.tree.provenance
            if log is not None and "fact_ref" in row.info and row.info["fact_ref"] != log.fact(index):
                raise ValueError("training row belongs to a different fact")
            if ((frame.episode, frame.step, frame.action) != (row.episode, row.step, row.action)
                    or (frame.reward, frame.pain, frame.done) !=
                    (row.signal.dopamine, row.signal.pain, row.signal.done)):
                raise ValueError("training row disagrees with committed frame")
            # An encoder may project the environment observation before storage.
            before = None if np.array_equal(row.obs, frame.before) else row.obs.copy()
            after = None if np.array_equal(row.next_obs, frame.after) else row.next_obs.copy()
            pending.append((before, after, row.prediction_error, row.history.copy(), deepcopy(row.info)))
        self._details.extend(pending)
        # Match System.run: discard only whole episodes, keep an oversized last one.
        first = self.start
        while len(frames) - first > self.limit:
            episode = frames[first].episode
            if episode == frames[-1].episode:
                break
            first += 1
            while frames[first].episode == episode:
                first += 1
        del self._details[:first-self.start]
        self.start = first

    def __len__(self):
        return len(self._details)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        before, after, error, history, info = self._details[index]
        if index < 0:
            index += len(self)
        f = self.tree.frames[self.start + index]
        return Transition(np.array(f.before if before is None else before), f.action,
                          np.array(f.after if after is None else after),
                          Signal(f.reward, f.pain, f.done), f.episode, f.step,
                          error, history.copy(), deepcopy(info))
