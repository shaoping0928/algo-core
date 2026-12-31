"""One prediction/settlement path for compiled expressions and stateful instructions."""
from __future__ import annotations

from dataclasses import dataclass
from math import fsum, isfinite
from typing import TYPE_CHECKING, Mapping, Sequence

from core.arch.provenance import OperationRef
from core.arch.types import State

from .instruction_memory import InstructionMemory
from .program import RuleProgram
from .tape import Run, Tape
from .trace_features import trace_features

if TYPE_CHECKING:
    from .kernel import BoundExpression, FrozenForecast, ImmutableKernel


def _available(program: RuleProgram, nodes: Mapping[str, float]) -> bool:
    return all(name == "feedback.actual" or name in nodes for name, _ in program.inputs)


def _feedback(program: RuleProgram, prediction: Run, nodes: Mapping[str, float],
              actual: float, *, trace: bool) -> Run | None:
    if prediction.status == "end" and program.split < program.tape.size:
        return program.run({**nodes, "feedback.actual": actual}, image=prediction.image,
                           feedback=True, trace=trace)
    return None


@dataclass(frozen=True)
class Replay:
    image: Tape
    ref: OperationRef
    mae: float
    baseline: float


def replay_archived(kernel: ImmutableKernel, index: int, exclude: Sequence[str],
                    window: int = 8) -> tuple[dict[str, Replay], float]:
    """Catch up a verified image on consecutive missed facts without publishing writes."""
    candidates = {}
    cost = 0.
    remaining = kernel.config.max_search_trials
    for eid, be in kernel.store.archived_exprs().items():
        if (eid in exclude or not isinstance(be.expr, RuleProgram) or not be.shadow_verified
                or be.image is None or be.image_ref is None):
            continue
        missing = index - be.image_ref.fact.index
        if not 3 <= missing <= remaining:
            continue
        history = kernel.store.settled_history(missing, stop=index + 1)
        if len(history) != missing:
            continue
        image = be.image
        errors = []
        bases = []
        units = 0
        complete = True
        start = index + 1 - min(window, kernel.store.current_regime_len())
        for row in history:
            remaining -= 1
            if not _available(be.expr, row.node_map):
                # Match the online abstention on absent optional nodes. Such a
                # row advances neither the private program nor its evidence.
                continue
            pred = be.expr.run(row.node_map, image=image, trace=False)
            units += pred.cost
            if pred.status != "end":
                complete = False
                break
            update = _feedback(be.expr, pred, row.node_map, row.actual_y, trace=False)
            if update:
                units += update.cost
                if update.status != "end":
                    complete = False
                    break
            if row.fact_index >= start:
                errors.append(abs(row.actual_y - pred.image.cells[be.expr.output]))
                bases.append(abs(row.actual_y - row.baseline_pred))
            image = (update or pred).image
        spent = units * kernel.config.eval_cost / 2
        cost += spent
        rec = kernel.ledger.record(
            index, "wake", "replay_program", parents=(be.image_ref,), target=eid, cost=spent,
            status="shadow" if complete else "rolled_back",
            details={"start": history[0].fact_index, "scored": len(errors), "units": units})
        n = len(errors)
        if complete and n >= 3:
            candidates[eid] = Replay(image, rec.ref, fsum(errors) / n, fsum(bases) / n)
    return candidates, cost


@dataclass
class ExecutionBatch:
    """Private to one frozen receipt. No trace or new image is public before settlement."""

    state: State
    memory: InstructionMemory
    runs: dict[str, Run]
    rejected: dict[str, str]
    price: float

    def commit(self, kernel: ImmutableKernel, receipt: FrozenForecast, actual: float) -> dict:
        feedback_cost = live_cost = 0.
        failed = self.rejected.copy()
        live_ref = None
        live = ()
        for eid, prediction in self.runs.items():
            be = kernel.store.bound_exprs[eid]
            program = be.expr if isinstance(be.expr, RuleProgram) else None
            phases = [prediction]
            feedback = _feedback(program, prediction, receipt.node_map, actual, trace=True) if program else None
            if feedback:
                feedback_cost += self.price * feedback.cost
                phases.append(feedback)

            committed = phases[-1].status == "end"
            selected = eid == receipt.chosen_expr_id
            status = "executed" if selected else "shadow"
            if not committed:
                status = "rolled_back"
                # A numeric expression may simply be outside its domain on this row.
                if program or prediction.status == "limit":
                    failed[eid] = phases[-1].status
            elif program:
                # Trials and alternatives carry only their own state between facts.
                be.image = phases[-1].image

            ref = be.image_ref or be.origin_ref
            for phase, run in zip(("predict", "feedback"), phases):
                ref = run.record(kernel.ledger, receipt.fact_index, parent=ref, status=status,
                                 price=self.price, phase=phase, version=eid)
            if committed and program:
                be.image_ref = ref
            if committed and selected:
                live = tuple(phases)
                be.trace_features = trace_features(live)
                live_ref = ref
                live_cost = self.price * sum(run.cost for run in live)

        return dict(failed=failed, feedback_cost=feedback_cost, live_cost=live_cost,
                    live_ref=live_ref, transitions=self.memory.advance(self.state, live))


class RuleExecutor:
    """The same bounded machine handles forecasts, independent trials and control previews."""

    def __init__(self, kernel: ImmutableKernel):
        self.kernel = kernel
        cfg = kernel.config
        if (not isfinite(cfg.eval_cost) or cfg.eval_cost < 0
                or type(cfg.max_program_steps) is not int or not 0 < cfg.max_program_steps <= 1e12
                or type(cfg.max_program_cells) is not int or cfg.max_program_cells < 3):
            raise ValueError("invalid program budget")
        if any(name.startswith("vm.") or name == "feedback.actual" for name in kernel.store.obs_names):
            raise ValueError("reserved program input name")
        self.memory = InstructionMemory(kernel.store.bank)

    def check(self, program: RuleProgram) -> None:
        cfg = self.kernel.config
        if (type(program) is not RuleProgram or program.limit > cfg.max_program_steps
                or len(program.tape.cells) > cfg.max_program_cells):
            raise ValueError("program exceeds kernel budget")

    def prepare(self, be: BoundExpression) -> RuleProgram:
        """Preflight lowered code before installation and after a binding changes."""
        if isinstance(be.expr, RuleProgram):
            program = be.expr
        else:
            key = (be.expr, be.scale, be.bias)
            if be.compiled is None or be.compiled[0] != key:
                lowered = RuleProgram.compile(
                    be.expr, lifted_ops=self.kernel.pool.operators, scale=be.scale,
                    bias=be.bias, limit=self.kernel.config.max_program_steps)
                if lowered.split > lowered.limit:
                    raise ValueError("expression exceeds kernel step budget")
                be.compiled = (key, lowered)
            program = be.compiled[1]
        self.check(program)
        return program

    def _evaluate(self, nodes: Mapping[str, float], *, preview: bool):
        runs = {}
        rejected = {}
        predictions = {}
        chosen = None
        best_score = -float("inf")
        for eid, be in self.kernel.store.bound_exprs.items():
            if be.status != "active" and (preview or be.status != "shadow"):
                continue
            try:
                program = self.prepare(be)
            except ValueError as exc:
                rejected[eid] = str(exc)
                continue
            if not _available(program, nodes):
                continue
            run = program.run(nodes, image=be.image, trace=not preview)
            runs[eid] = run
            if run.status != "end":
                continue
            predictions[eid] = float(run.image.cells[program.output])
            score = -be.recent_err_ema + 0.05 * be.mean_shadow_gain
            if be.status == "active" and score > best_score:
                chosen = eid
                best_score = score
        return chosen, predictions, runs, rejected

    def readings(self) -> Mapping[str, float]:
        # A previous instruction is an event. Repeating the last write across
        # idle facts would turn one observation into many training examples.
        latest = self.memory.latest
        return {"vm.age": latest["vm.age"]} if latest.get("vm.age", 0.) else latest

    def preview(self, nodes: Mapping[str, float]) -> float | None:
        chosen, predictions, _, _ = self._evaluate({**nodes, **self.readings()}, preview=True)
        return predictions.get(chosen)

    def predict(self, state: State, nodes: dict[str, float]) -> FrozenForecast:
        latest = self.readings()
        if latest:
            state = self.kernel.store.bank.annotate_inputs(state, latest)
            nodes.update(latest)
        chosen, predictions, runs, rejected = self._evaluate(nodes, preview=False)
        vec = state.as_array()
        value = predictions[chosen] if chosen else self.kernel.predict_v2_baseline(vec)
        # A fetch plus one atomic call has the price of the old single evaluation.
        price = self.kernel.config.eval_cost / 2
        return self.kernel.freeze_forecast(
            vec, nodes, value, chosen or "v2_ridge", chosen, predictions,
            price * sum(run.cost for run in runs.values()),
            execution=ExecutionBatch(state, self.memory, runs, rejected, price))
