"""Learn the effects of committed tape calls on the host's internal nodes."""
from __future__ import annotations

from math import asinh
from types import MappingProxyType

from core.arch.internal_transitions import InternalTransitions
from core.arch.loop import SystemConfig
from core.arch.nodes import NodeBank
from core.arch.types import State

from .tape import ALWAYS, OPCODES, PC, Run, Step


_ARGS = ("a", "b", "c")
_FIELDS = ("pc", "value", "bias", "jump", "neg_previous", *_ARGS, "neg_a", "neg_b", "neg_c")
_CONTEXT = ("pc", "next_pc", "target", "before", "after", "guard", *_ARGS)


class InstructionMemory:
    """Replay a settled transaction in fetch order, predicting before each write."""

    def __init__(self, bank: NodeBank):
        self.transitions = InternalTransitions(
            bank, SystemConfig(), prefix="vm", fields=_FIELDS,
            actions=OPCODES, proposals=(), context=_CONTEXT)

    @property
    def latest(self):
        return MappingProxyType(self.transitions.latest.copy())

    def operands(self) -> tuple[str, ...]:
        """Offer raw instruction events and learned effects to bounded search.

        The sign-split projections are aliases for the local learner. All its
        nodes remain addressable by explicit programs.
        """
        return tuple("vm.context." + k for k in _CONTEXT) + tuple(
            "vm.executed." + op for op in OPCODES
        ) + ("vm.prediction.value", "vm.prediction.pc", "vm.error", "vm.corrected")

    def advance(self, state: State, runs: tuple[Run, ...]) -> tuple[dict, ...]:
        """The caller supplies only live phases that committed together."""
        if any(run.status != "end" for run in runs):
            runs = ()
        if any(run.cost and not run.steps for run in runs):
            raise ValueError("committed instructions require a recorded trace")
        records = tuple(self._observe(state, step) for run in runs for step in run.steps
                        if step.target is not None)
        if not records:
            self.transitions.advance(None)
        return records

    def _observe(self, state: State, step: Step) -> dict:
        action = OPCODES[int(step.word[0])]
        guarded = step.word[-1] != ALWAYS
        reads = step.reads[1:] if guarded else step.reads
        context = dict(pc=step.pc, target=step.target, before=step.before,
                       guard=step.reads[0][1] if guarded else 0.)
        # The local learner activates sources by magnitude. Split operand signs
        # and compress large tape values without using any post-write scale.
        previous = asinh(step.before)
        inputs = dict(bias=1., jump=float(step.target == PC), neg_previous=max(-previous, 0.))
        for i, key in enumerate(_ARGS):
            context[key] = reads[i][1] if i < len(reads) else 0.
            value = asinh(context[key])
            inputs[key] = max(value, 0.)
            inputs["neg_" + key] = max(-value, 0.)
        frame = self.transitions.frame(state)
        frame.begin(dict(inputs, pc=asinh(step.pc), value=previous),
                    action=action, proposal=action, review=False, shadow=False,
                    expected=0., reason="tape", context=context)
        # Keep the operand snapshot fixed, even if the destination aliases a read.
        frame.finish(dict(inputs, pc=asinh(step.next_pc), value=asinh(step.after)))
        record = self.transitions.advance(frame)
        written = dict(next_pc=step.next_pc, after=step.after)
        record["context"] = {**context, **written}
        self.transitions.latest.update(("vm.context." + k, float(v)) for k, v in written.items())
        return record
