"""Task-agnostic count/exists/top_k/argmax_by primitives for V4."""
from __future__ import annotations

from typing import Callable, Iterable, List, Optional, Sequence, TypeVar

T = TypeVar("T")


def count(items: Iterable[T], predicate: Optional[Callable[[T], bool]] = None) -> int:
    if predicate is None:
        return sum(1 for _ in items)
    return sum(1 for item in items if predicate(item))


def exists(items: Iterable[T], predicate: Optional[Callable[[T], bool]] = None) -> bool:
    if predicate is None:
        return any(True for _ in items)
    return any(predicate(item) for item in items)


def top_k(
    items: Iterable[T],
    k: int,
    *,
    score: Callable[[T], float],
    reverse: bool = True,
) -> List[T]:
    """Stable top-k selection; ties keep input order."""
    if k <= 0:
        return []
    rows = list(items)
    indexed = list(enumerate(rows))
    indexed.sort(key=lambda pair: score(pair[1]), reverse=reverse)
    # Python sort is stable, so equal scores preserve input order even when reverse=True.
    return [item for _, item in indexed[:k]]


def argmax_by(
    items: Iterable[T],
    score: Callable[[T], float],
    *,
    default: Optional[T] = None,
) -> Optional[T]:
    """Return the first item with maximal score, or ``default`` for empty input."""
    best: Optional[T] = None
    best_score = float("-inf")
    seen = False
    for item in items:
        value = float(score(item))
        if not seen or value > best_score:
            best, best_score, seen = item, value, True
    return best if seen else default
