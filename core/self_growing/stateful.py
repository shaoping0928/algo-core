"""v3.13 Hidden-State Diagnostic Routing & Online Stateful ``RuleProgram`` Growth.

Enables ``SelfGrowingRuntime`` to autonomously:
  1. Diagnose whether unexplained prediction residuals are pure noise, stateless
     functions of current observations, or genuinely driven by an unobserved
     temporal/hidden state (``diagnose_hidden_state``).
  2. Only when hidden-state temporal structure is detected, synthesize bounded,
     native stateful ``RuleProgram`` candidates on ``Tape`` (accumulators, hidden
     bias/drift trackers, EMA noisy-drift trackers, guarded hidden-scale trackers,
     and velocity/ramp extrapolators), validate strictly on chronological causal
     train/holdout splits (zero future leakage, zero holdout peeking), and return
     the winning ``RuleProgram`` initialized to the end-of-history private state
     ready for standard F4 shadow-to-commit verification via ``RuleExecutor``.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .operators import ExprNode, LiftedOperator, default_atomic_seed
from .program import RuleProgram
from .tape import Tape, instruction as ins

_ARITY = {name: op.arity for name, op in default_atomic_seed().items()}
_ACTUAL = "feedback.actual"


@dataclass(frozen=True)
class HiddenStateReading:
    """Causal temporal self-diagnosis over settled short-term frames."""

    temporal_score: float
    resid_diff_gain: float
    outcome_diff_gain: float
    resid_lag1_corr: float
    outcome_lag1_corr: float
    is_stateful: bool
    n_frames: int


@dataclass(frozen=True)
class StatefulDiscoveryResult:
    """Result of one budgeted online stateful ``RuleProgram`` discovery pass."""

    program: Optional[RuleProgram]
    kind: Optional[str]
    description: Optional[str]
    val_mae: float
    train_mae: float
    trials_used: int


def _safe_lag1_corr(arr: np.ndarray) -> float:
    if len(arr) < 6:
        return 0.0
    a, b = arr[:-1], arr[1:]
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-8 or sb < 1e-8:
        return 0.0
    c = float(np.mean((a - float(np.mean(a))) * (b - float(np.mean(b)))) / (sa * sb))
    return abs(c) if isfinite(c) else 0.0


def diagnose_hidden_state(
    y_arr: np.ndarray,
    pred_arr: Optional[np.ndarray] = None,
    *,
    mat: Optional[Mapping[str, np.ndarray]] = None,
    threshold: float = 0.16,
) -> HiddenStateReading:
    """Distinguish hidden-state temporal structure from i.i.d. noise & stateless laws.

    Strictly causal: operates solely on already-settled ``(y_t, pred_t)`` sequences.
    Detects:
      1. Additive hidden-bias / residual drift (``resid_diff_gain``, ``resid_lag1_corr``)
      2. Accumulator / momentum outcomes (``outcome_diff_gain``, ``outcome_lag1_corr``)
      3. Multiplicative hidden-scale drift ``y_t = k_t * x_j`` (piecewise-constant ratio ``y_t / x_j``)
    On i.i.d. noise, all three signals stay near 0.0.
    """
    n = len(y_arr)
    if n < 10:
        return HiddenStateReading(0.0, 0.0, 0.0, 0.0, 0.0, False, n)
    y = np.asarray(y_arr, dtype=np.float64)
    r = y - np.asarray(pred_arr, dtype=np.float64) if pred_arr is not None else (y - float(np.mean(y)))
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(r))):
        return HiddenStateReading(0.0, 0.0, 0.0, 0.0, 0.0, False, n)

    r_mae = float(np.mean(np.abs(r[1:])))
    r_diff_mae = float(np.mean(np.abs(r[1:] - r[:-1])))
    resid_diff_gain = max(0.0, 1.0 - r_diff_mae / max(r_mae, 1e-8)) if r_mae > 1e-6 else 0.0

    y_cent = float(np.mean(np.abs(y[1:] - float(np.mean(y)))))
    y_diff_mae = float(np.mean(np.abs(y[1:] - y[:-1])))
    outcome_diff_gain = max(0.0, 1.0 - y_diff_mae / max(y_cent, 1e-8)) if y_cent > 1e-6 else 0.0

    # Multiplicative hidden-scale persistence: when k_t shifts in y_t = k_t * x_j,
    # the ratio y_t / x_{t,j} is piecewise-constant (tiny lag-1 diff vs spread), while on
    # i.i.d. noise the ratio is i.i.d. so lag-1 diff exceeds spread (gain == 0.0).
    ratio_gain = 0.0
    if mat is not None and r_mae > 1e-4:
        for col in mat.values():
            if len(col) != n:
                continue
            cs = float(np.std(col))
            if cs < 1e-6:
                continue
            valid = np.abs(col) >= 0.25 * cs
            if int(np.sum(valid)) < 8:
                continue
            rat = y[valid] / col[valid]
            if not np.all(np.isfinite(rat)):
                continue
            med = float(np.median(rat))
            spread = float(np.mean(np.abs(rat - med)))
            if spread > 1e-5:
                rdiff = float(np.mean(np.abs(rat[1:] - rat[:-1])))
                g = max(0.0, 1.0 - rdiff / spread)
                if g > ratio_gain:
                    ratio_gain = g
            elif abs(med) > 1e-4:
                # Exact constant y/x ratio while current predictor still has error -> hidden scale!
                ratio_gain = max(ratio_gain, 0.9)

    resid_lag1 = _safe_lag1_corr(r)
    outcome_lag1 = _safe_lag1_corr(y)
    # Require lag-1 correlation well above finite-sample random noise (~2/sqrt(n))
    corr_floor = max(0.32, 2.2 / float(np.sqrt(max(n, 1))))
    corr_signal = max(
        max(0.0, resid_lag1 - corr_floor),
        max(0.0, outcome_lag1 - corr_floor),
    )
    score = max(resid_diff_gain, outcome_diff_gain, ratio_gain, 0.85 * corr_signal)
    return HiddenStateReading(
        temporal_score=float(score),
        resid_diff_gain=float(resid_diff_gain),
        outcome_diff_gain=float(outcome_diff_gain),
        resid_lag1_corr=float(resid_lag1),
        outcome_lag1_corr=float(outcome_lag1),
        is_stateful=bool(score >= threshold),
        n_frames=n,
    )


class _TapeBuilder:
    """Minimal safe assembler for native stateful ``RuleProgram`` images."""

    def __init__(self, lifted_ops: Mapping[str, LiftedOperator] | None = None) -> None:
        self.data: List[float] = []
        self.words: List[Tuple[int, ...]] = []
        self.ports: Dict[str, int] = {}
        self.lifted_ops = lifted_ops or {}

    def cell(self, value: float = 0.0) -> int:
        pos = 2 + len(self.data)
        self.data.append(float(value))
        return pos

    def port(self, name: str) -> int:
        if name not in self.ports:
            self.ports[name] = self.cell(0.0)
        return self.ports[name]

    def emit(self, op: str, dst: int, *sources: int, when: int = -1) -> int:
        self.words.append(ins(op, dst, *sources, when=when))
        return dst

    def compile_expr(self, expr: ExprNode, params: Tuple[int, ...] = (), active: frozenset[str] = frozenset()) -> int:
        if expr.kind == "const":
            return self.cell(float(expr.value))
        if expr.kind == "param":
            return params[int(expr.value)]
        if expr.kind == "var":
            return self.port(str(expr.value))
        if expr.kind != "call" or str(expr.value) in active:
            raise ValueError("invalid expression for stateful tape compilation")
        name = str(expr.value)
        if name in _ARITY:
            args = tuple(self.compile_expr(a, params, active) for a in expr.args)
            dst = self.cell(0.0)
            return self.emit(name, dst, *args)
        lifted = self.lifted_ops.get(name)
        if lifted is None or len(expr.args) != lifted.arity:
            raise ValueError(f"unknown operator {name!r}")
        args = tuple(self.compile_expr(a, params, active) for a in expr.args)
        return self.compile_expr(lifted.body, args, active | {name})

    def finish(self, output: int, split: int, *, limit: int = 256) -> RuleProgram:
        tape = Tape.assemble(self.data, self.words)
        return RuleProgram(tape, tuple(self.ports.items()), output, split, limit=limit)


def build_accumulator_program(
    op: str,
    drive_expr: Optional[ExprNode],
    *,
    lifted_ops: Mapping[str, LiftedOperator] | None = None,
    init_state: float = 0.0,
    limit: int = 256,
) -> RuleProgram:
    """Build native Tape accumulator: ``out = op(STATE, drive(x))``, feedback: ``STATE = actual``."""
    b = _TapeBuilder(lifted_ops)
    state = b.cell(init_state)
    out = b.cell(0.0)
    fact = b.port(_ACTUAL)
    if drive_expr is None:
        b.emit("copy", out, state)
    else:
        drv = b.compile_expr(drive_expr)
        b.emit(op, out, state, drv)
    split = len(b.words)
    b.emit("copy", state, fact)
    return b.finish(out, split, limit=limit)


def build_bias_tracker_program(
    drive_expr: ExprNode,
    *,
    alpha: float = 1.0,
    lifted_ops: Mapping[str, LiftedOperator] | None = None,
    init_state: float = 0.0,
    limit: int = 256,
) -> RuleProgram:
    """Build hidden-bias / drift tracker: ``out = drive(x) + STATE``; feedback updates ``STATE``."""
    b = _TapeBuilder(lifted_ops)
    state = b.cell(init_state)
    out = b.cell(0.0)
    fact = b.port(_ACTUAL)
    drv = b.compile_expr(drive_expr)
    b.emit("add", out, drv, state)
    split = len(b.words)
    if abs(alpha - 1.0) < 1e-6:
        b.emit("sub", state, fact, drv)
    else:
        err = b.cell(0.0)
        step = b.cell(0.0)
        a_cell = b.cell(alpha)
        b.emit("sub", err, fact, out)
        b.emit("mul", step, a_cell, err)
        b.emit("add", state, state, step)
    return b.finish(out, split, limit=limit)


def build_scale_tracker_program(
    drive_expr: ExprNode,
    *,
    lifted_ops: Mapping[str, LiftedOperator] | None = None,
    init_scale: float = 1.0,
    min_abs_drive: float = 1e-3,
    limit: int = 256,
) -> RuleProgram:
    """Build guarded hidden-scale tracker: ``out = drive(x) * STATE``; feedback safely updates ``STATE = actual / drive``."""
    b = _TapeBuilder(lifted_ops)
    state = b.cell(init_scale)
    out = b.cell(0.0)
    tmp = b.cell(0.0)
    guard = b.cell(0.0)
    eps = b.cell(min_abs_drive)
    fact = b.port(_ACTUAL)
    drv = b.compile_expr(drive_expr)
    b.emit("mul", out, drv, state)
    split = len(b.words)
    b.emit("abs", tmp, drv)
    b.emit("lt", guard, eps, tmp)
    b.emit("div", state, fact, drv, when=guard)
    return b.finish(out, split, limit=limit)


def build_momentum_program(
    drive_expr: Optional[ExprNode] = None,
    *,
    lifted_ops: Mapping[str, LiftedOperator] | None = None,
    init_state: float = 0.0,
    init_vel: float = 0.0,
    limit: int = 256,
) -> RuleProgram:
    """Build velocity/ramp extrapolator: ``out = STATE + VEL (+ drive(x))``; feedback updates ``VEL`` & ``STATE``."""
    b = _TapeBuilder(lifted_ops)
    state = b.cell(init_state)
    vel = b.cell(init_vel)
    out = b.cell(0.0)
    fact = b.port(_ACTUAL)
    if drive_expr is None:
        b.emit("add", out, state, vel)
        split = len(b.words)
        b.emit("sub", vel, fact, state)
        b.emit("copy", state, fact)
    else:
        drv = b.compile_expr(drive_expr)
        pred_s = b.cell(0.0)
        cur_s = b.cell(0.0)
        b.emit("add", pred_s, state, vel)
        b.emit("add", out, pred_s, drv)
        split = len(b.words)
        b.emit("sub", cur_s, fact, drv)
        b.emit("sub", vel, cur_s, state)
        b.emit("copy", state, cur_s)
    return b.finish(out, split, limit=limit)


def _roll_causal(
    program: RuleProgram,
    rows: Sequence[Tuple[Mapping[str, float], float]],
    *,
    image: Tape | None = None,
    warmup: int = 0,
) -> Tuple[Optional[float], Optional[Tape]]:
    """Sequentially roll ``program`` over ``rows`` (predict -> score -> feedback); return ``(mae, final_image)``."""
    img = program.tape if image is None else image
    errs: List[float] = []
    for idx, (nmap, y) in enumerate(rows):
        pred = program.run(nmap, image=img, feedback=False, trace=False)
        if pred.status != "end":
            return None, None
        yhat = float(pred.image.cells[program.output])
        if not isfinite(yhat):
            return None, None
        if idx >= warmup:
            errs.append(abs(y - yhat))
        upd = program.run({**nmap, _ACTUAL: y}, image=pred.image, feedback=True, trace=False)
        if upd.status != "end":
            return None, None
        img = upd.image
    if not errs:
        return None, None
    return float(np.mean(errs)), img


def _with_image(program: RuleProgram, image: Tape) -> RuleProgram:
    return RuleProgram(image, program.inputs, program.output, program.split, limit=program.limit)


def discover_stateful_program(
    frames: Sequence[Tuple[Mapping[str, float], float]],
    *,
    operands: Sequence[str],
    extra_drive_exprs: Sequence[ExprNode] = (),
    lifted_ops: Mapping[str, LiftedOperator] | None = None,
    best_stateless_tr_mae: float,
    best_stateless_va_mae: float,
    budget_trials: int = 36,
    min_rel_gain: float = 0.20,
    max_program_steps: int = 256,
) -> StatefulDiscoveryResult:
    """Discover a native stateful ``RuleProgram`` on chronological train/val splits (zero holdout peeking)."""
    empty = StatefulDiscoveryResult(None, None, None, best_stateless_va_mae, best_stateless_tr_mae, 0)
    n = len(frames)
    if budget_trials < 4 or n < 16 or best_stateless_va_mae < 1e-3:
        return empty

    split = max(int(0.75 * n), 10)
    if n - split < 4:
        return empty
    tr_rows = frames[:split]
    va_rows = frames[split:]

    # Build a compact, deduplicated drive-expression pool strictly from nominated operands + discovered exprs
    drive_exprs: List[ExprNode] = []
    seen = set()

    def _add_drive(ex: ExprNode) -> None:
        ck = ex.canonical_key()
        if ck not in seen:
            seen.add(ck)
            drive_exprs.append(ex)

    for ex in extra_drive_exprs:
        if ex is not None:
            _add_drive(ex)
    for nm in operands[:6]:
        v = ExprNode("var", nm)
        _add_drive(v)
        _add_drive(ExprNode("call", "sq", (v,)))
        _add_drive(ExprNode("call", "abs", (v,)))
    # Pairwise products/sums over top-5 operands for composite drift tasks like y = x0*x1 + bias_t
    top_pair = list(operands[:5])
    for i in range(len(top_pair)):
        for j in range(i + 1, len(top_pair)):
            _add_drive(ExprNode("call", "mul", (ExprNode("var", top_pair[i]), ExprNode("var", top_pair[j]))))
            _add_drive(ExprNode("call", "add", (ExprNode("var", top_pair[i]), ExprNode("var", top_pair[j]))))

    # Rank drive candidates by lag-1 difference correlation on tr_rows ONLY (zero holdout peeking!):
    #   - Accumulators (y_t = y_{t-1} + e_t): corr(e_t, dy_t) ≈ 1.0
    #   - Bias/scale trackers (y_t = e_t + b_t or k_t*e_t): corr(de_t, dy_t) ≈ 1.0
    lops = lifted_ops or {}
    atomics = default_atomic_seed()
    tr_y = np.asarray([y for _, y in tr_rows], dtype=np.float64)
    dy = tr_y[1:] - tr_y[:-1]
    dy_c = dy - float(np.mean(dy))
    dy_n = float(np.linalg.norm(dy_c)) + 1e-8
    tr_mat = {
        nm: np.asarray([float(nm_map.get(nm, 0.0)) for nm_map, _ in tr_rows], dtype=np.float64)
        for nm in operands
    }
    scored_drives: List[Tuple[float, int, ExprNode]] = []
    for idx_e, ex in enumerate(drive_exprs):
        arr = ex.eval_batch(tr_mat, atomic_ops=atomics, lifted_ops=lops)
        if arr is None or len(arr) != len(tr_y) or not np.all(np.isfinite(arr)):
            continue
        e1 = arr[1:]
        e1_c = e1 - float(np.mean(e1))
        e1_n = float(np.linalg.norm(e1_c)) + 1e-8
        c_acc = abs(float(np.dot(e1_c, dy_c)) / (e1_n * dy_n)) if e1_n > 1e-7 else 0.0

        de = arr[1:] - arr[:-1]
        de_c = de - float(np.mean(de))
        de_n = float(np.linalg.norm(de_c)) + 1e-8
        c_diff = abs(float(np.dot(de_c, dy_c)) / (de_n * dy_n)) if de_n > 1e-7 else 0.0

        # Also check log-ratio or direct ratio correlation for multiplicative accumulators (y_t = y_{t-1} * e_t)
        c_mul = 0.0
        nz = np.abs(tr_y[:-1]) > 1e-4
        if int(np.sum(nz)) >= 5:
            rat = tr_y[1:][nz] / tr_y[:-1][nz]
            er = arr[1:][nz]
            rc, ec = rat - float(np.mean(rat)), er - float(np.mean(er))
            rn, en = float(np.linalg.norm(rc)) + 1e-8, float(np.linalg.norm(ec)) + 1e-8
            if rn > 1e-7 and en > 1e-7:
                c_mul = abs(float(np.dot(rc, ec)) / (rn * en))

        scored_drives.append((max(c_acc, c_diff, c_mul), -ex.size(), ex))
    scored_drives.sort(key=lambda item: (-item[0], -item[1]))
    drive_exprs = [ex for _, _, ex in scored_drives[:10]]

    # Candidate stateful programs ordered from simplest to richer
    candidates: List[Tuple[str, str, RuleProgram, int]] = []

    def _push(kind: str, desc: str, prog: RuleProgram, warmup: int = 1) -> None:
        if prog.split <= max_program_steps and prog.tape.size <= max_program_steps:
            candidates.append((kind, desc, prog, warmup))

    try:
        _push("persist", "state_persist()", build_accumulator_program("copy", None, lifted_ops=lops, limit=max_program_steps), warmup=1)
        _push("momentum", "state_momentum()", build_momentum_program(None, lifted_ops=lops, limit=max_program_steps), warmup=2)
    except ValueError:
        pass

    for ex in drive_exprs:
        fmt = ex.format()
        try:
            _push("accum_add", f"state_add({fmt})", build_accumulator_program("add", ex, lifted_ops=lops, limit=max_program_steps), warmup=1)
            _push("accum_sub", f"state_sub({fmt})", build_accumulator_program("sub", ex, lifted_ops=lops, limit=max_program_steps), warmup=1)
            _push("accum_mul", f"state_mul({fmt})", build_accumulator_program("mul", ex, init_state=1.0, lifted_ops=lops, limit=max_program_steps), warmup=1)
            _push("bias_exact", f"bias_track({fmt})", build_bias_tracker_program(ex, alpha=1.0, lifted_ops=lops, limit=max_program_steps), warmup=1)
            _push("bias_ema", f"bias_ema05({fmt})", build_bias_tracker_program(ex, alpha=0.5, lifted_ops=lops, limit=max_program_steps), warmup=2)
            _push("scale_track", f"scale_track({fmt})", build_scale_tracker_program(ex, lifted_ops=lops, limit=max_program_steps), warmup=1)
            if ex in drive_exprs[:5]:
                _push("momentum_drv", f"momentum_track({fmt})", build_momentum_program(ex, lifted_ops=lops, limit=max_program_steps), warmup=2)
        except ValueError:
            continue

    # Evaluate sequentially on train ONLY (strictly bounded by budget_trials; zero holdout peeking!)
    trials_used = 0
    best_tr: Optional[Tuple[float, str, str, RuleProgram, Tape]] = None
    req_tr = best_stateless_tr_mae * (1.0 - max(min_rel_gain, 0.0))
    req_va = best_stateless_va_mae * (1.0 - max(min_rel_gain, 0.0))

    for kind, desc, prog, warmup in candidates:
        if trials_used >= budget_trials:
            break
        trials_used += 1
        tr_mae, tr_end_img = _roll_causal(prog, tr_rows, warmup=warmup)
        if tr_mae is None or tr_end_img is None:
            continue
        if tr_mae <= req_tr + 1e-9 and (best_tr is None or tr_mae < best_tr[0] - 1e-6):
            best_tr = (tr_mae, kind, desc, prog, tr_end_img)
            if tr_mae < 1e-4:
                break

    if best_tr is None:
        return StatefulDiscoveryResult(None, None, None, best_stateless_va_mae, best_stateless_tr_mae, trials_used)

    tr_mae, kind, desc, prog, tr_end_img = best_tr
    # Validate the SINGLE train winner ONCE on chronological holdout va_rows!
    va_mae, va_end_img = _roll_causal(prog, va_rows, image=tr_end_img, warmup=0)
    if va_mae is None or va_end_img is None or va_mae > req_va + 1e-9:
        return StatefulDiscoveryResult(None, None, None, best_stateless_va_mae, tr_mae, trials_used)

    # Return program initialized to the end-of-history private state (all settled facts only!)
    initialized = _with_image(prog, va_end_img)
    return StatefulDiscoveryResult(
        program=initialized,
        kind=kind,
        description=desc,
        val_mae=va_mae,
        train_mae=tr_mae,
        trials_used=trials_used,
    )
