"""Numeric execution shared by rule planning and archived proposal screening."""
import json

import numpy as np

from .rule_meeting import MAX_RATIO


def numeric_values(term, columns, baseline):
    """Vectorized execution of the numeric subset of the macro language."""
    if isinstance(term, float):
        return term
    if isinstance(term, str):
        if term.startswith("$"):
            return json.loads(term[1:])
        return baseline if term == "baseline" else columns[int(term[1:])]
    op, *children = term
    args = [numeric_values(child, columns, baseline) for child in children]
    if op == "copy":
        return args[0]
    if op == "div":
        with np.errstate(all="ignore"):
            values = np.divide(*args, dtype=float)
        valid = np.isfinite(args[0]) & np.isfinite(args[1]) & (np.abs(values) <= MAX_RATIO)
        return np.where(valid, values, np.nan)
    if op in ("select", "le", "eq", "not", "and", "or", "xor"):
        values = {"select": np.where, "le": np.less_equal, "eq": np.equal,
                  "not": np.logical_not, "and": np.logical_and, "or": np.logical_or,
                  "xor": np.logical_xor}[op](*args)
        # Scalar macros require every intermediate to resolve. Comparisons
        # and np.where can hide overflow in the guard or an unused arm.
        for child, arg in zip(children, args):
            if isinstance(child, tuple) and np.asarray(arg).dtype.kind == "f":
                valid = np.isfinite(arg)
                if not valid.all():
                    values = np.where(valid, values, np.nan)
        return values
    return {"add": np.add, "sub": np.subtract, "mul": np.multiply}[op](*args)
