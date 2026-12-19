"""Strictly task-agnostic unsupervised symbol chunking (causal BPE / pair merge).

Learns frequent symbol-pair merges purely from training-set integer streams
without any language, punctuation, or word-boundary hardcoding.  Compresses
long raw symbol streams (e.g. characters) into compact multi-symbol chunks
(e.g. morphemes / words / phrases) so downstream ``MemoryTreeQKV`` passages
cover longer semantic spans per node.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class ChunkerConfig:
    """Configuration for :class:`UnsupervisedSymbolChunker`."""

    max_merges: int = 256
    min_pair_count: int = 8
    max_chunk_len: int = 4
    stop_ids: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if type(self.max_merges) is not int or self.max_merges < 0:
            raise ValueError("max_merges must be a non-negative integer")
        if type(self.min_pair_count) is not int or self.min_pair_count < 2:
            raise ValueError("min_pair_count must be >= 2")
        if type(self.max_chunk_len) is not int or self.max_chunk_len < 2:
            raise ValueError("max_chunk_len must be >= 2")
        object.__setattr__(
            self, "stop_ids", tuple(sorted(set(int(s) for s in self.stop_ids))),
        )


class UnsupervisedSymbolChunker:
    """Deterministic greedy pair-merge chunker learned from training streams."""

    def __init__(
        self, base_vocab_size: int, config: Optional[ChunkerConfig] = None,
    ) -> None:
        if type(base_vocab_size) is not int or base_vocab_size < 2:
            raise ValueError("base_vocab_size must be >= 2")
        self.base_vocab_size = int(base_vocab_size)
        self.config = config or ChunkerConfig()
        self.merges: List[Tuple[int, int, int]] = []  # (left, right, new_id)
        self.pair_to_id: Dict[Tuple[int, int], int] = {}
        self.id_to_atoms: List[Tuple[int, ...]] = [(i,) for i in range(self.base_vocab_size)]
        self._frozen: bool = False

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_atoms)

    def fit(self, streams: Sequence[Sequence[int]]) -> "UnsupervisedSymbolChunker":
        """Learn merge rules strictly on training streams (never on val/test)."""
        if self._frozen:
            raise RuntimeError("cannot refit a frozen UnsupervisedSymbolChunker")
        stop = set(self.config.stop_ids) | {0}
        seqs: List[List[int]] = []
        for s in streams:
            arr = [int(x) for x in np.asarray(s, dtype=np.int64).reshape(-1)]
            if len(arr) >= 2:
                seqs.append(arr)
        if not seqs or self.config.max_merges == 0:
            return self

        for _ in range(self.config.max_merges):
            counts: Counter[Tuple[int, int]] = Counter()
            for seq in seqs:
                for i in range(len(seq) - 1):
                    a, b = seq[i], seq[i + 1]
                    if a in stop or b in stop:
                        continue
                    if len(self.id_to_atoms[a]) + len(self.id_to_atoms[b]) > self.config.max_chunk_len:
                        continue
                    counts[(a, b)] += 1
            if not counts:
                break
            best_pair, best_cnt = counts.most_common(1)[0]
            if best_cnt < self.config.min_pair_count:
                break
            new_id = len(self.id_to_atoms)
            self.merges.append((best_pair[0], best_pair[1], new_id))
            self.pair_to_id[best_pair] = new_id
            self.id_to_atoms.append(
                self.id_to_atoms[best_pair[0]] + self.id_to_atoms[best_pair[1]]
            )
            # Apply merge greedily across training working copies
            a_t, b_t = best_pair
            new_seqs: List[List[int]] = []
            for seq in seqs:
                merged: List[int] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i + 1 < n and seq[i] == a_t and seq[i + 1] == b_t:
                        merged.append(new_id)
                        i += 2
                    else:
                        merged.append(seq[i])
                        i += 1
                new_seqs.append(merged)
            seqs = new_seqs
        return self

    def freeze(self) -> "UnsupervisedSymbolChunker":
        self._frozen = True
        return self

    def encode(self, stream: Sequence[int]) -> np.ndarray:
        """Encode an atomic symbol stream into merged chunk IDs."""
        seq = [int(x) for x in np.asarray(stream, dtype=np.int64).reshape(-1)]
        if len(seq) <= 1 or not self.merges:
            return np.asarray(seq, dtype=np.int64)
        # Apply learned merges in exact learned order (standard BPE encoding)
        for a_t, b_t, new_id in self.merges:
            if len(seq) < 2:
                break
            merged: List[int] = []
            i = 0
            n = len(seq)
            changed = False
            while i < n:
                if i + 1 < n and seq[i] == a_t and seq[i + 1] == b_t:
                    merged.append(new_id)
                    i += 2
                    changed = True
                else:
                    merged.append(seq[i])
                    i += 1
            if changed:
                seq = merged
        return np.asarray(seq, dtype=np.int64)

    def decode(self, chunk_stream: Sequence[int]) -> np.ndarray:
        """Expand chunk IDs losslessly back to the original atomic symbol stream."""
        out: List[int] = []
        for cid in np.asarray(chunk_stream, dtype=np.int64).reshape(-1):
            c = int(cid)
            if 0 <= c < len(self.id_to_atoms):
                out.extend(self.id_to_atoms[c])
            else:
                out.append(0)
        return np.asarray(out, dtype=np.int64)

    def chunk_span_starts(self, chunk_stream: Sequence[int]) -> np.ndarray:
        """Return atomic start offset of each chunk (for exact causal alignment)."""
        starts = []
        pos = 0
        for cid in np.asarray(chunk_stream, dtype=np.int64).reshape(-1):
            starts.append(pos)
            c = int(cid)
            pos += len(self.id_to_atoms[c]) if 0 <= c < len(self.id_to_atoms) else 1
        return np.asarray(starts, dtype=np.int64)

    def describe_top_chunks(
        self, base_vocab: Sequence[str], limit: int = 20,
    ) -> List[str]:
        """Readable list of learned multi-symbol chunks for diagnostics."""
        out: List[str] = []
        for _, _, cid in self.merges[:limit]:
            atoms = self.id_to_atoms[cid]
            out.append("".join(str(base_vocab[a]) if 0 <= a < len(base_vocab) else "?" for a in atoms))
        return out

    def causal_suffix_chunks(self, stream: Sequence[int]) -> np.ndarray:
        """Strictly causal longest learned multi-symbol chunk ending at each position ``t``.

        Never reads any token beyond ``t``.  Returns an integer array of the
        same length as ``stream`` with values in ``[0, len(self.merges)]``
        where ``0`` indicates no learned multi-symbol chunk ends at ``t``, and
        ``k >= 1`` corresponds to merge ``k - 1``.
        """
        arr = np.asarray(stream, dtype=np.int64).reshape(-1)
        n = len(arr)
        out = np.zeros(n, dtype=np.int64)
        if n < 2 or not self.merges:
            return out
        lookup: Dict[Tuple[int, ...], int] = {}
        max_len = 2
        for m_idx, (_, _, cid) in enumerate(self.merges):
            atoms = self.id_to_atoms[cid]
            lookup[atoms] = m_idx + 1
            if len(atoms) > max_len:
                max_len = len(atoms)
        seq = arr.tolist()
        for t in range(1, n):
            hi = min(max_len, t + 1)
            for length in range(hi, 1, -1):
                cid = lookup.get(tuple(seq[t - length + 1 : t + 1]))
                if cid is not None:
                    out[t] = cid
                    break
        return out
