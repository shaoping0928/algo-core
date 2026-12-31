"""Bounded one-field revisions of a stateful program on settled facts."""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import islice
from math import fsum, isfinite

from .execution import _feedback
from .program import RuleProgram
from .tape import ALWAYS, Tape


@dataclass(frozen=True, slots=True)
class ProgramRevision:
    program: RuleProgram | None = None
    trials: int = 0
    units: int = 0
    before: float | None = None
    after: float | None = None
    edit: str = ""


def _edits(program):
    """Rebind one source or guard to a declared input, or remove a guard."""
    ports = tuple(pos for _, pos in program.inputs)
    tape = program.tape
    for pc in range(tape.size):
        for field in (2, 3, 4, 5):
            slot = tape.address(pc) + field
            old = tape.cells[slot]
            if field != 5 and old == -1:  # Unused operand of a lower-arity word.
                continue
            for new in ((ALWAYS, *ports) if field == 5 else ports):
                if new != old:
                    cells = (*tape.cells[:slot], new, *tape.cells[slot + 1:])
                    yield ("guard" if field == 5 else "source"), replace(
                        program, tape=Tape(cells, tape.base))


def _replay(program, rows, image):
    units = 0
    errors = []
    for row in rows:
        prediction = program.run(row.node_map, image=image, trace=False)
        units += prediction.cost
        if prediction.status != "end":
            return None, None, units
        # Score the locked output even if feedback subsequently rewrites it.
        errors.append(abs(row.actual_y - prediction.image.cells[program.output]))
        feedback = _feedback(program, prediction, row.node_map, row.actual_y, trace=False)
        if feedback is not None:
            units += feedback.cost
            if feedback.status != "end":
                return None, None, units
        image = (feedback or prediction).image
    return fsum(errors) / len(errors), image, units


def search_revision(program: RuleProgram, rows, *, budget: int, min_gain: float) -> ProgramRevision:
    """Select on a prefix, continue only the winner and anchor on the suffix.

    The returned program contains its edited initial image. Neither replayed
    state nor holdout results count as future shadow verification.
    """
    if (type(budget) is not int or budget < 0 or not isfinite(min_gain) or min_gain < 0):
        raise ValueError("invalid program revision budget or minimum gain")
    rows = tuple(rows)
    split = max(int(.75 * len(rows)), 6)
    if (not budget or len(rows) - split < 3
            or any(b.fact_index != a.fact_index + 1 for a, b in zip(rows, rows[1:]))):
        return ProgramRevision()
    train, holdout = rows[:split], rows[split:]
    best, anchor_image, units = _replay(program, train, program.tape)
    if best is None or best == 0:
        return ProgramRevision(units=units)
    winner = None
    trials = 0
    for edit, candidate in islice(_edits(program), budget):
        trials += 1
        error, image, cost = _replay(candidate, train, candidate.tape)
        units += cost
        if error is not None and error < best:
            winner = edit, candidate, image
            best = error
            if best == 0:
                break
    if winner is None:
        return ProgramRevision(trials=trials, units=units)

    edit, candidate, image = winner
    before, _, cost = _replay(program, holdout, anchor_image)
    units += cost
    after, _, cost = _replay(candidate, holdout, image)
    units += cost
    accepted = None
    if before is not None and after is not None:
        constant = fsum(r.actual_y for r in train) / len(train)
        reference = min(before,
                        fsum(abs(r.actual_y - r.baseline_pred) for r in holdout) / len(holdout),
                        fsum(abs(r.actual_y - constant) for r in holdout) / len(holdout))
        if after < reference and (reference - after) / reference >= min_gain:
            accepted = candidate
    return ProgramRevision(accepted, trials, units, before, after, edit)
