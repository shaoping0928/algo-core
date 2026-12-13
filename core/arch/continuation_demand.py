"""Translate learned outcome predicates into temporary motion preferences.

Only raw coordinates with independently validated displacement forecasts
can participate. A conjunction is never silently reduced to a subset.
"""
from __future__ import annotations

import numpy as np

from .trajectory_feedback import validated


def compile_demands(memory, schema, value):
    field = getattr(value, "field", None)
    bank = getattr(field, "_boundary_rules", None)
    provider = getattr(value, "feature_provider", None)
    if not bank or not provider or provider.normalize:
        return ()
    # Resolve selected columns -> physical slots, not projected or latent nodes.
    slots = [i if node.active and node.observed else None for node in provider.feature_nodes
             for i in range(node.start, node.stop)]
    mapping = dict(zip(provider.core_feature_indices, slots))
    cols = field.keep_cols
    margins = bank._coord_margins
    directions = []
    for level, depth, slopes, confidence in validated(memory, schema):
        head = memory[level + "s"][str(depth)]
        error = np.sqrt(np.asarray(head["loss"]) / head["count"])
        for rule in bank.rules_:
            terms = []
            weight = rule.credit
            for lit in rule.literals:
                slot = mapping.get(cols[lit.dim] if cols is not None else lit.dim)
                if slot is None or slot >= len(slopes) or confidence[slot] <= 0:
                    break
                weight = min(weight, rule.credit * confidence[slot])
                margin = float(margins[lit.dim]) if margins is not None else 0.
                terms.append((slot, slopes[slot], lit, margin, error[slot]))
            else:
                if terms and weight > 0:
                    directions.append((level, depth, weight, terms))
    return tuple(directions)


def continuation_cost(directions, states, previous):
    """Pull each boundary back through the learned transition to this frontier.

    A monotone displacement can move a candidate into a predicate before
    the local beam reaches it. Only charge the additional exposure. Max
    avoids adding the same evidence multiple times across nested horizons.
    """
    cost = np.zeros(len(states))
    stages = np.zeros_like(cost)
    for level, depth, weight, terms in directions:
        current = future = 1.
        for slot, slope, lit, margin, error in terms:
            x = states[:, slot]
            y = x + slope * (x - previous[:, slot])
            if lit.magnitude:
                x, y = np.abs(x), np.abs(y)
            sign = 1. if lit.op == ">" else -1.
            current = np.minimum(current, sign * (x - lit.threshold) > 0.)
            # Directional agreement alone cannot resolve a crossing. Require
            # its margin to exceed the measured RMS forecast error.
            distance = sign * (y - lit.threshold) - error
            width = max(error, margin)
            strength = np.clip(distance / width, 0., 1.) if width else (distance > 0.)
            future = np.minimum(future, strength)
        contribution = weight * (future - current)
        np.maximum(cost, contribution, out=cost)
        if level == "stage":
            np.maximum(stages, contribution, out=stages)
    return cost, stages
