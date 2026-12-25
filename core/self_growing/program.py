"""Named node bindings and bounded compilation of expressions to the numeric tape."""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import Mapping

from .operators import ExprNode, LiftedOperator, default_atomic_seed
from .tape import Run, Tape, _number, execute, instruction


_ACTUAL = "feedback.actual"
_ARITY = {name: op.arity for name, op in default_atomic_seed().items()}
# Count visits, including inlined parameters and calls that emit no instructions.
_MAX_VISITS = 16_384


def _scalar(value) -> float:
    if type(value) not in (int, float, bool) and isinstance(value, Real):
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError("numeric node out of range") from exc
    if _number(value):
        return float(value)
    raise ValueError("expected a bounded numeric node")


@dataclass(frozen=True, slots=True)
class RuleProgram:
    """A fixed interface to a private, possibly self-modifying program image."""

    tape: Tape
    inputs: tuple[tuple[str, int], ...]
    output: int
    split: int
    limit: int = 256

    def __post_init__(self):
        if (type(self.tape) is not Tape or type(self.inputs) is not tuple
                or type(self.output) is not int or not 2 <= self.output < self.tape.base
                or type(self.split) is not int or not 0 <= self.split <= self.tape.size
                or type(self.limit) is not int or not 0 < self.limit <= 1e12):
            raise ValueError("invalid program layout or execution bounds")
        names, ports = set(), set()
        for pair in self.inputs:
            if type(pair) is not tuple or len(pair) != 2:
                raise ValueError("expected (node, address)")
            name, pos = pair
            if (type(name) is not str or not name.strip() or name in names
                    or type(pos) is not int or not 2 <= pos < self.tape.base or pos in ports):
                raise ValueError("invalid or duplicate input binding")
            names.add(name)
            ports.add(pos)

    def key(self) -> tuple:
        return (tuple(sorted(self.inputs)), self.output, self.split, self.limit,
                self.tape.base, self.tape.cells)

    def format(self) -> str:
        names = ", ".join(name for name, _ in self.inputs)
        return f"tape[{self.split}+{self.tape.size - self.split}]({names}) -> @{self.output}"

    def run(self, nodes: Mapping[str, float], *, image: Tape | None = None,
            feedback: bool = False, trace: bool = True) -> Run:
        """Run one phase. Only feedback can bind the current outcome."""
        if image is None:
            image = self.tape
        if type(image) is not Tape or image.base != self.tape.base or image.size != self.tape.size:
            raise ValueError("incompatible program image")
        if type(feedback) is not bool:
            raise ValueError("expected a boolean feedback flag")
        ports = {}
        try:
            for name, pos in self.inputs:
                # Keep the previous value protected even during prediction.
                if name == _ACTUAL and not feedback:
                    ports[pos] = image.cells[pos]
                else:
                    ports[pos] = _scalar(nodes.get(name))
        except (ValueError, OverflowError, TypeError):
            return Run(image, "fault", (), 0)
        start, end = (self.split, image.size) if feedback else (0, self.split)
        return execute(image, limit=self.limit, inputs=ports, start=start, end=end, trace=trace)

    @classmethod
    def compile(cls, expr: ExprNode, *, lifted_ops: Mapping[str, LiftedOperator] | None = None,
                scale: float = 1., bias: float = 0., limit: int = 256) -> RuleProgram:
        """Lower calls in evaluation order. Each lifted argument is computed once."""
        data, words, ports = [], [], {}
        remaining = _MAX_VISITS
        scale, bias = _scalar(scale), _scalar(bias)

        def cell(value=0.):
            pos = 2 + len(data)
            data.append(value)
            return pos

        def emit(op, *sources):
            dst = cell()
            words.append(instruction(op, dst, *sources))
            return dst

        def visit(node, params=(), active=frozenset()):
            nonlocal remaining
            remaining -= 1
            if remaining < 0:
                raise ValueError("expression expansion limit exceeded")
            if (type(node) is not ExprNode or type(node.kind) is not str or type(node.args) is not tuple
                    or (node.kind != "call" and node.args)):
                raise ValueError("malformed expression")
            name = node.value
            if node.kind == "const":
                return cell(_scalar(name))
            if node.kind == "param":
                if type(name) is not int or not 0 <= name < len(params):
                    raise ValueError("unbound parameter")
                return params[name]
            if type(name) is not str:
                raise ValueError("expected node or operator name")
            if node.kind == "var" and not active:
                if name not in ports:
                    ports[name] = cell()
                return ports[name]
            if node.kind != "call" or name in active:
                raise ValueError("invalid expression or recursive lifted call")
            lifted = None
            if name in _ARITY:
                arity = _ARITY[name]
            else:
                lifted = lifted_ops.get(name) if lifted_ops is not None else None
                if type(lifted) is not LiftedOperator:
                    raise ValueError("unknown operator")
                arity = lifted.arity
            if type(arity) is not int or len(node.args) != arity:
                raise ValueError("wrong arity")
            args = tuple(visit(arg, params, active) for arg in node.args)
            if lifted is not None:
                return visit(lifted.body, args, active | {name})
            return emit(name, *args)

        try:
            output = visit(expr)
        except RecursionError as exc:
            raise ValueError("expression nesting limit exceeded") from exc
        if scale != 1.:
            output = emit("mul", output, cell(scale))
        if bias != 0.:
            output = emit("add", output, cell(bias))
        if not words or words[-1][1] != output:
            output = emit("copy", output)
        return cls(Tape.assemble(data, words), tuple(ports.items()), output, len(words), limit)
