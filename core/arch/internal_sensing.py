"""Fixed, frame-local input circuit for completed internal operations.

The host binds stable operand slots before any reads. Only completion pulses
populate those slots. The circuit has no access to the world or experience tree.
"""
from math import fsum, isfinite, tanh

from .residual_search import _supported_gain
from .types import State


def _sign(value):
    return int(value > 0) - int(value < 0)


def select_sensing(features, samples, split):
    """Only specialize the table if continuing helped and hurt predictably.

    Each sample is a pre-compute reading and the measured incremental utility
    of computing instead of stopping there. Require the same contrast on both
    validation windows. No value estimate is initialized from this screen.
    """
    def stable(i, value, direction):
        groups = [[direction * gain for readings, gain in window
                   if readings and readings[i] == value]
                  for window in (samples[:split], samples[split:])]
        return (all(len(g) >= 2 and fsum(g) > 0 for g in groups)
                and _supported_gain(groups[0] + groups[1]))

    # Prefer a single operand to a joint trace if it already suffices.
    for i, name in enumerate(features):
        if not name.endswith(".sign"):
            continue
        if (any(stable(i, s, 1) for s in (-1, 0, 1))
                and any(stable(i, s, -1) for s in (-1, 0, 1))):
            return tuple(k for k in features if not k.endswith(".sign") or k == name)
    return ()


class InternalSensing:
    """One independent clock per internal decision sequence.

    Keep raw observations in the internal bank. Use only a finite projection
    as a tabular policy key, never addresses, handles or absolute frame numbers.
    """

    @staticmethod
    def features(slots):
        return tuple(f"slot.{i}.{k}" for i in range(slots)
                     for k in ("seen", "valid", "sign")) + ("trace.sign", "change.sign")

    @staticmethod
    def inputs(slots):
        return ("clock", "cost", "pulse.read", "pulse.compute", "valid", "value",
                "trace", "change") + tuple(f"read.{i}.{k}" for i in range(slots)
                                            for k in ("seen", "value"))

    def __init__(self, slots, cost):
        self.slots, self.cost = slots, cost
        self.tick = 0
        self.values = {"clock": 0., "cost": 0., "pulse.read": 0., "pulse.compute": 0.}

    def complete(self, value, *, slot=None):
        """A read latches its operand. A compute only updates the response."""
        valid = value is not None
        if valid and not isfinite(value):
            raise ValueError("non-finite internal observation")
        if slot is not None:
            if not 0 <= slot < self.slots or f"read.{slot}.seen" in self.values:
                raise ValueError("invalid or already completed operand")
            self.values[f"read.{slot}.seen"] = 1.
            if valid:
                self.values[f"read.{slot}.value"] = float(value)
        self.tick += 1
        self.values.update({"clock": self.tick, "cost": self.tick * self.cost,
                            "pulse.read": float(slot is not None),
                            "pulse.compute": float(slot is None), "valid": float(valid)})
        if valid:
            # Bounded low-pass and fast deviation on the internal clock only.
            drive = tanh(value)
            slow = .5 * (self.values.get("trace", drive) + drive)
            self.values.update(value=float(value), trace=slow, change=drive - slow)
        else:
            # Missing is neither a zero observation nor a second pulse of
            # the preceding value. The slow trace can persist.
            self.values.pop("value", None)
            self.values.pop("change", None)

    def project(self, inputs):
        features = []
        for i in range(self.slots):
            value = inputs.get(f"read.{i}.value")
            features.extend((f"read.{i}.seen" in inputs, value is not None,
                             _sign(value) if value is not None else 0))
        features.extend(_sign(inputs.get(k, 0.)) for k in ("trace", "change"))
        return tuple(features)

    def observe(self, readings, bank, selected):
        state = bank.annotate_inputs(State(readings), self.values)
        if not selected:
            return state
        features = dict(zip(self.features(self.slots), self.project(bank.input_values(state))))
        return State((*readings, *(features[k] for k in selected)), node_values=state.node_values)
