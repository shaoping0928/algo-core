"""Initial 6-Family Atomic Seed +去标识 Parameterized ``LiftedOperator`` + ``RuntimeRoutine``.

Key design principle:
  - Concrete expressions (e.g. ``add(mul(x0, x1), x2)``) can be **lifted** by stripping
    concrete node names into positional parameter slots ``($0, $1, ...)`` via ``lift_expression``.
  - Once verified in shadow mode and admitted into the active operator pool, a
    ``LiftedOperator`` becomes a **first-class callable operator** for future rounds of
    expression search — enabling genuine recursive composition (``g(f(c, d), e)``) with
    exponentially fewer trials!
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from core.arch.provenance import OperationRef


def _safe_num(val: float) -> Optional[float]:
    if val is None or not isfinite(val) or abs(val) > 1e12:
        return None
    return float(val)


# =============================================================================
# 1. Initial Atomic Operator Seed (Strictly Task-Agnostic)
# =============================================================================
@dataclass(frozen=True)
class AtomicOp:
    """One immutable initial atomic operator in the seed."""

    name: str
    arity: int
    fn: Callable[..., Optional[float]]
    cost: float = 1.0
    commutative: bool = False
    family: str = "transform"  # "transform" | "compare" | "aggregate" | "control"


def _op_add(a: float, b: float) -> Optional[float]:
    return _safe_num(a + b)


def _op_sub(a: float, b: float) -> Optional[float]:
    return _safe_num(a - b)


def _op_mul(a: float, b: float) -> Optional[float]:
    return _safe_num(a * b)


def _op_div(a: float, b: float) -> Optional[float]:
    if abs(b) < 1e-8:
        return None
    return _safe_num(a / b)


def _op_neg(a: float) -> Optional[float]:
    return _safe_num(-a)


def _op_abs(a: float) -> Optional[float]:
    return _safe_num(abs(a))


def _op_sq(a: float) -> Optional[float]:
    return _safe_num(a * a)


def _op_gt(a: float, b: float) -> Optional[float]:
    return 1.0 if a > b else 0.0


def _op_lt(a: float, b: float) -> Optional[float]:
    return 1.0 if a < b else 0.0


def _op_max(a: float, b: float) -> Optional[float]:
    return _safe_num(a if a >= b else b)


def _op_min(a: float, b: float) -> Optional[float]:
    return _safe_num(a if a <= b else b)


def _op_select(cond: float, a: float, b: float) -> Optional[float]:
    return _safe_num(a if cond > 0.5 else b)


def default_atomic_seed() -> Dict[str, AtomicOp]:
    """Minimal task-agnostic atomic operator seed."""
    ops = [
        AtomicOp("add", 2, _op_add, cost=1.0, commutative=True, family="transform"),
        AtomicOp("sub", 2, _op_sub, cost=1.0, commutative=False, family="transform"),
        AtomicOp("mul", 2, _op_mul, cost=1.0, commutative=True, family="transform"),
        AtomicOp("div", 2, _op_div, cost=1.2, commutative=False, family="transform"),
        AtomicOp("neg", 1, _op_neg, cost=0.8, family="transform"),
        AtomicOp("abs", 1, _op_abs, cost=0.8, family="transform"),
        AtomicOp("sq", 1, _op_sq, cost=0.9, family="transform"),
        AtomicOp("gt", 2, _op_gt, cost=1.0, commutative=False, family="compare"),
        AtomicOp("lt", 2, _op_lt, cost=1.0, commutative=False, family="compare"),
        AtomicOp("max2", 2, _op_max, cost=1.0, commutative=True, family="aggregate"),
        AtomicOp("min2", 2, _op_min, cost=1.0, commutative=True, family="aggregate"),
        AtomicOp("select", 3, _op_select, cost=1.2, commutative=False, family="control"),
    ]
    return {op.name: op for op in ops}


# =============================================================================
# 2. Composable Expression AST (supports both AtomicOp & LiftedOperator!)
# =============================================================================
@dataclass(frozen=True)
class ExprNode:
    """Immutable expression tree over node references, param slots ($0..), atomic ops, or lifted ops."""

    kind: str  # "var" | "param" | "const" | "call"
    value: Any  # var name (str), param index (int), float const, or op name (str)
    args: Tuple["ExprNode", ...] = ()

    def canonical_key(self, commutative_ops: set[str] = frozenset({"add", "mul", "max2", "min2"})) -> Tuple[Any, ...]:
        if self.kind != "call":
            return (self.kind, self.value)
        cargs = tuple(a.canonical_key(commutative_ops) for a in self.args)
        if self.value in commutative_ops:
            cargs = tuple(sorted(cargs, key=repr))
        return ("call", self.value, cargs)

    def depth(self) -> int:
        if self.kind != "call" or not self.args:
            return 0
        return 1 + max(a.depth() for a in self.args)

    def size(self) -> int:
        if self.kind != "call":
            return 1
        return 1 + sum(a.size() for a in self.args)

    def called_ops(self) -> Tuple[str, ...]:
        """Distinct calls in expression order, including atomics and lifted names."""
        names = {}
        pending = [self]
        while pending:
            node = pending.pop()
            if node.kind == "call":
                names[node.value] = None
                pending.extend(reversed(node.args))
        return tuple(names)

    def referenced_vars(self) -> Tuple[str, ...]:
        seen: List[str] = []

        def _walk(node: "ExprNode") -> None:
            if node.kind == "var":
                if node.value not in seen:
                    seen.append(str(node.value))
            elif node.kind == "call":
                for ch in node.args:
                    _walk(ch)

        _walk(self)
        return tuple(seen)

    def eval_dict(
        self,
        env: Mapping[str, float],
        *,
        atomic_ops: Optional[Mapping[str, AtomicOp]] = None,
        lifted_ops: Optional[Mapping[str, "LiftedOperator"]] = None,
        params: Sequence[float] = (),
    ) -> Optional[float]:
        if self.kind == "var":
            v = env.get(str(self.value))
            return _safe_num(float(v)) if v is not None else None
        if self.kind == "param":
            idx = int(self.value)
            if 0 <= idx < len(params):
                return _safe_num(float(params[idx]))
            return None
        if self.kind == "const":
            return _safe_num(float(self.value))
        if self.kind == "call":
            eval_args: List[float] = []
            for ch in self.args:
                v = ch.eval_dict(env, atomic_ops=atomic_ops, lifted_ops=lifted_ops, params=params)
                if v is None:
                    return None
                eval_args.append(v)
            aops = atomic_ops if atomic_ops is not None else _DEFAULT_ATOMICS
            if self.value in aops:
                return aops[self.value].fn(*eval_args)
            if lifted_ops is not None and self.value in lifted_ops:
                return lifted_ops[self.value].eval_args(eval_args, atomic_ops=aops, lifted_ops=lifted_ops)
        return None

    def eval_batch(
        self,
        matrix: Mapping[str, np.ndarray],
        *,
        atomic_ops: Optional[Mapping[str, AtomicOp]] = None,
        lifted_ops: Optional[Mapping[str, "LiftedOperator"]] = None,
        param_arrays: Sequence[np.ndarray] = (),
    ) -> Optional[np.ndarray]:
        """Vectorized evaluation over a batch of committed facts for fast shadow/holdout scoring."""
        if self.kind == "var":
            arr = matrix.get(str(self.value))
            return arr if arr is not None else None
        if self.kind == "param":
            idx = int(self.value)
            return param_arrays[idx] if 0 <= idx < len(param_arrays) else None
        if self.kind == "const":
            if matrix:
                n = len(next(iter(matrix.values())))
                return np.full(n, float(self.value), dtype=np.float64)
            if param_arrays:
                return np.full(len(param_arrays[0]), float(self.value), dtype=np.float64)
            return None
        if self.kind == "call":
            bargs: List[np.ndarray] = []
            for ch in self.args:
                arr = ch.eval_batch(matrix, atomic_ops=atomic_ops, lifted_ops=lifted_ops, param_arrays=param_arrays)
                if arr is None:
                    return None
                bargs.append(arr)
            name = str(self.value)
            if name == "add":
                out = bargs[0] + bargs[1]
            elif name == "sub":
                out = bargs[0] - bargs[1]
            elif name == "mul":
                out = bargs[0] * bargs[1]
            elif name == "div":
                if np.any(np.abs(bargs[1]) < 1e-8):
                    return None
                out = bargs[0] / bargs[1]
            elif name == "neg":
                out = -bargs[0]
            elif name == "abs":
                out = np.abs(bargs[0])
            elif name == "sq":
                out = bargs[0] * bargs[0]
            elif name == "gt":
                out = (bargs[0] > bargs[1]).astype(np.float64)
            elif name == "lt":
                out = (bargs[0] < bargs[1]).astype(np.float64)
            elif name == "max2":
                out = np.maximum(bargs[0], bargs[1])
            elif name == "min2":
                out = np.minimum(bargs[0], bargs[1])
            elif name == "select":
                out = np.where(bargs[0] > 0.5, bargs[1], bargs[2])
            elif lifted_ops is not None and name in lifted_ops:
                return lifted_ops[name].eval_batch(bargs, atomic_ops=atomic_ops, lifted_ops=lifted_ops)
            else:
                return None
            if not np.all(np.isfinite(out)) or np.any(np.abs(out) > 1e12):
                return None
            return out
        return None

    def format(self) -> str:
        if self.kind == "var":
            return str(self.value)
        if self.kind == "param":
            return f"${self.value}"
        if self.kind == "const":
            return f"{float(self.value):.3g}"
        return f"{self.value}({', '.join(a.format() for a in self.args)})"


_DEFAULT_ATOMICS = default_atomic_seed()


# =============================================================================
# 3. LiftedOperator (去标识封装：把具体表达式抽象为可递归复用的算子)
# =============================================================================
@dataclass
class LiftedOperator:
    """Parameterized composite operator grown from a verified concrete expression."""

    op_id: str
    arity: int
    body: ExprNode
    origin_ref: OperationRef
    cost: float = 1.2
    mdl_gain: float = 0.0
    status: str = "shadow"  # "shadow" | "active" | "archived"
    # Newborn trial quota breaks the cold-start deadlock!
    newborn_trials_remaining: int = 8
    # Verification & lifetime empirical stats
    shadow_trials: int = 0
    shadow_wins: int = 0
    shadow_net_gain: float = 0.0
    live_uses: int = 0
    live_wins: int = 0
    live_net_gain: float = 0.0
    counterexamples: int = 0

    def canonical_signature(self) -> Tuple[Any, ...]:
        return (self.arity, self.body.canonical_key())

    def eval_args(
        self,
        args: Sequence[float],
        *,
        atomic_ops: Optional[Mapping[str, AtomicOp]] = None,
        lifted_ops: Optional[Mapping[str, "LiftedOperator"]] = None,
    ) -> Optional[float]:
        if len(args) != self.arity:
            return None
        return self.body.eval_dict({}, atomic_ops=atomic_ops, lifted_ops=lifted_ops, params=args)

    def eval_batch(
        self,
        param_arrays: Sequence[np.ndarray],
        *,
        atomic_ops: Optional[Mapping[str, AtomicOp]] = None,
        lifted_ops: Optional[Mapping[str, "LiftedOperator"]] = None,
    ) -> Optional[np.ndarray]:
        if len(param_arrays) != self.arity:
            return None
        return self.body.eval_batch({}, atomic_ops=atomic_ops, lifted_ops=lifted_ops, param_arrays=param_arrays)


def lift_expression(
    expr: ExprNode,
    op_id: str,
    origin_ref: OperationRef,
    *,
    mdl_gain: float = 0.0,
    newborn_trials: int = 8,
    status: str = "shadow",
) -> Optional[LiftedOperator]:
    """Strip concrete variable names from ``expr`` into positional param slots ``($0, $1, ...)``."""
    var_order: List[str] = []

    def _replace(node: ExprNode) -> ExprNode:
        if node.kind == "var":
            name = str(node.value)
            if name not in var_order:
                var_order.append(name)
            return ExprNode("param", var_order.index(name))
        if node.kind == "call":
            return ExprNode("call", node.value, tuple(_replace(a) for a in node.args))
        return node

    lifted_body = _replace(expr)
    arity = len(var_order)
    # Require genuine multi-op composition (depth >= 2): never lift trivial 1-op atomic or identity wrappers!
    if arity == 0 or arity > 4 or lifted_body.depth() < 2:
        return None
    if lifted_body.kind == "call" and all(a.kind == "param" for a in lifted_body.args):
        return None
    # Cost of calling a lifted operator is slightly higher than 1 atomic op but strictly cheaper than re-searching!
    call_cost = round(1.0 + 0.15 * max(lifted_body.size() - 1, 1), 3)
    return LiftedOperator(
        op_id=str(op_id),
        arity=arity,
        body=lifted_body,
        origin_ref=origin_ref,
        cost=call_cost,
        mdl_gain=float(mdl_gain),
        status=str(status),
        newborn_trials_remaining=int(newborn_trials),
    )


@dataclass
class RuntimeRoutine:
    """Folded multi-step internal trace compressed into a single callable macro-operation."""

    routine_id: str
    steps: Tuple[Tuple[str, Tuple[Any, ...]], ...]
    origin_ref: OperationRef
    folded_cost: float
    status: str = "shadow"
    uses: int = 0
    net_gain: float = 0.0


# =============================================================================
# 4. Bidirectional Backprojection (v3.3: Invertible Primitives for Backward Frontier)
# =============================================================================
def simplify_expr(expr: ExprNode) -> ExprNode:
    """Lossless algebraic cleanup for spliced/refined ASTs (eliminates double negation, etc.)."""
    if expr.kind != "call":
        return expr
    sargs = tuple(simplify_expr(a) for a in expr.args)
    op = str(expr.value)
    if op == "neg" and len(sargs) == 1 and sargs[0].kind == "call" and sargs[0].value == "neg":
        return sargs[0].args[0]
    if op == "add" and len(sargs) == 2:
        a, b = sargs
        if b.kind == "call" and b.value == "neg" and len(b.args) == 1:
            return ExprNode("call", "sub", (a, b.args[0]))
        if a.kind == "call" and a.value == "neg" and len(a.args) == 1:
            return ExprNode("call", "sub", (b, a.args[0]))
    if op == "sub" and len(sargs) == 2:
        a, b = sargs
        if b.kind == "call" and b.value == "neg" and len(b.args) == 1:
            return ExprNode("call", "add", (a, b.args[0]))
    return ExprNode("call", op, sargs)


@dataclass(frozen=True)
class BackwardSubgoal:
    """One needed intermediate signal produced by backprojecting a target through a primitive op."""

    op_name: str
    needed_vec: np.ndarray
    known_expr: Optional[ExprNode]
    known_pos: int  # 0 or 1 for binary ops, -1 for unary ops

    def splice(self, match_expr: ExprNode) -> ExprNode:
        """Splice a matching forward expression into this backward step to form a hypothesis."""
        if self.known_expr is None:
            return simplify_expr(ExprNode("call", self.op_name, (match_expr,)))
        if self.known_pos == 0:
            return simplify_expr(ExprNode("call", self.op_name, (self.known_expr, match_expr)))
        return simplify_expr(ExprNode("call", self.op_name, (match_expr, self.known_expr)))


def backproject_unary(target: np.ndarray) -> List[BackwardSubgoal]:
    """Backproject a target signal through invertible unary primitives (sq, neg)."""
    out: List[BackwardSubgoal] = []
    if len(target) == 0 or not np.all(np.isfinite(target)):
        return out
    # If target is non-negative, sq(m) == target => m == sqrt(target)
    if float(np.min(target)) >= -1e-6 and float(np.max(target)) > 1e-6:
        root = np.sqrt(np.maximum(target, 0.0))
        if np.all(np.isfinite(root)):
            out.append(BackwardSubgoal(op_name="sq", needed_vec=root, known_expr=None, known_pos=-1))
    out.append(BackwardSubgoal(op_name="neg", needed_vec=-target, known_expr=None, known_pos=-1))
    return out


def backproject_binary(
    target: np.ndarray,
    known_vec: np.ndarray,
    known_expr: ExprNode,
) -> List[BackwardSubgoal]:
    """Backproject a target signal against one known forward feature through add/sub/mul/div."""
    out: List[BackwardSubgoal] = []
    if len(target) == 0 or len(target) != len(known_vec):
        return out
    # 1. add(known, m) == target  =>  m == target - known
    diff = target - known_vec
    if np.all(np.isfinite(diff)) and float(np.std(diff)) > 1e-8:
        out.append(BackwardSubgoal("add", diff, known_expr, known_pos=0))
    # 2. sub(m, known) == target  =>  m == target + known
    summ = target + known_vec
    if np.all(np.isfinite(summ)) and float(np.std(summ)) > 1e-8:
        out.append(BackwardSubgoal("sub", summ, known_expr, known_pos=1))
    # 3. sub(known, m) == target  =>  m == known - target
    rev_diff = known_vec - target
    if np.all(np.isfinite(rev_diff)) and float(np.std(rev_diff)) > 1e-8:
        out.append(BackwardSubgoal("sub", rev_diff, known_expr, known_pos=0))
    # 4. mul(known, m) == target  =>  m == target / known (only when known is safely bounded away from 0)
    if float(np.min(np.abs(known_vec))) > 5e-2:
        quot = target / known_vec
        if np.all(np.isfinite(quot)) and float(np.max(np.abs(quot))) < 1e6 and float(np.std(quot)) > 1e-8:
            out.append(BackwardSubgoal("mul", quot, known_expr, known_pos=0))
    return out
