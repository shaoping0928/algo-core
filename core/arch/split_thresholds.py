"""Stable cuts for features with exactly two observed levels."""
import math

import numpy as np


def binary_midpoint(column):
    """Return a threshold for <= vs >, or None for other distributions.

    Use the entire fitting column, not a leaf or a bootstrap sample. Never
    change side for either endpoint, even for adjacent floating-point values.
    """
    lo, hi = float(column.min()), float(column.max())
    if not lo < hi or not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    if not np.all((column == lo) | (column == hi)):
        return None
    mid = lo * .5 + hi * .5
    return mid if lo <= mid < hi else lo
