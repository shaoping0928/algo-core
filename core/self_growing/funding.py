"""Learn how much work to start, before building a proposal frontier.

Each forecast is issued on settled readings. Exposure (what the incumbent
lost) is observable even without a trial. The gain of a set of challengers
is observable only when it was actually run. Keep the two clocks separate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import fsum, isfinite

from core.arch.provenance import OperationRef

from .frontier import frontier
from .operators import ExprNode
from .rule_choice import valid_program


# A prior for a censored estimate, not an instruction to launch periodically.
# With an exact incumbent the unobserved portion contributes nothing.
RESERVE = ExprNode("call", "max2", (
    ExprNode("var", "value"),
    ExprNode("call", "mul", (ExprNode("var", "mean_error"), ExprNode("var", "uncertainty")))))
FUNDING_FIELDS = ("value", "mean_error", "uncertainty", "cost", "exposure")


@dataclass(frozen=True)
class FundingConfig:
    """Physical limits on the optional forecasters and their own trials."""
    evidence: int = 3
    edits: int = 1
    learn: bool = True
    reserve: ExprNode = RESERVE
    evolve: bool = True

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in (self.evidence, self.edits)):
            raise ValueError("expected positive trial counts")
        if type(self.learn) is not bool or type(self.evolve) is not bool:
            raise ValueError("expected a boolean learning switch")
        if not valid_program(self.reserve, FUNDING_FIELDS):
            raise ValueError("invalid reserve expression")


@dataclass
class Estimate:
    """A live expression and frozen, prequential challengers for one target."""
    seed: ExprNode
    current: ExprNode = field(init=False)
    challengers: tuple = ()
    turn: int = 0
    count: int = 0
    losses: list = field(default_factory=list)
    issued: tuple = ()

    def __post_init__(self):
        self.current = self.seed

    def issue(self, nodes, cfg, max_size):
        if self.issued:
            raise RuntimeError("forecast already issued")
        edits = 0
        if cfg.learn and not self.challengers:
            self.challengers = frontier(tuple(nodes), self.current, limit=cfg.edits,
                                        turn=self.turn, max_size=max_size)
            edits = len(self.challengers)
            self.turn += 1
        bodies = (self.current, *self.challengers)
        values = tuple(body.eval_dict(nodes) for body in bodies)
        self.issued = tuple(max(0., v) if v is not None else None for v in values)
        units = sum(body.size() for body in bodies)
        forecast = self.issued[0]
        if forecast is None:
            forecast = max(0., self.seed.eval_dict(nodes) or 0.)
            units += self.seed.size()
        return forecast, units, edits

    def snapshot(self):
        """Keep the actual forecasts, including abstentions, before feedback."""
        return dict(support=self.count, forecasts=self.issued,
                    challengers=tuple(body.format() for body in self.challengers))

    def settle(self, target, cfg):
        if not self.issued:
            raise RuntimeError("no outstanding forecast")
        values, self.issued = self.issued, ()
        if target is None or not cfg.learn:
            return False
        if not self.count:
            self.losses = [0.] * len(values)
        for i, v in enumerate(values):
            self.losses[i] += abs(v - target) if v is not None else float("inf")
        self.count += 1
        if self.count < cfg.evidence:
            return False
        best = min(range(len(values)), key=self.losses.__getitem__)
        if best:
            self.current = self.challengers[best - 1]
        self.count = 0
        self.challengers = ()
        self.losses.clear()
        return bool(best)


@dataclass(frozen=True)
class Grant:
    ref: OperationRef
    slots: int
    start_cost: float


@dataclass
class Funding:
    """Per learner, per opportunity. Numbers are in loss units per fact."""
    risk: Estimate = field(default_factory=lambda: Estimate(ExprNode("var", "mean_error")))
    value: Estimate = field(default_factory=lambda: Estimate(ExprNode("var", "exposure")))
    paid: int = 0
    idle: int = 0
    missing: int = 0
    last_gain: float = 0.
    unit_cost: float = 0.
    pending: Grant | None = None
    origin: OperationRef | None = None

    def issue(self, errors, reference, *, capacity, prior, price, cfg, max_size, reserve):
        if self.pending is not None:
            raise RuntimeError("work already allocated")
        # The initial quote comes from the cost of a primitive batch. Subsequent
        # quotes are the actual expense per requested slot of the last batch.
        quote = self.unit_cost if self.paid else prior
        nodes = dict(error=errors[-1], mean_error=fsum(errors) / len(errors),
                     reference=reference, last_gain=self.last_gain, cost=quote,
                     idle=float(self.idle), attempts=float(self.paid),
                     change=abs(errors[0] - errors[-1]))
        risk, a, b = self.risk.issue(nodes, cfg, max_size)
        nodes["exposure"] = risk
        nodes["uncertainty"] = self.missing / (self.missing + cfg.evidence)
        value, c, d = self.value.issue(nodes, cfg, max_size)
        allowance = reserve.eval_dict({**nodes, "value": value})
        valid = allowance is not None
        if allowance is None:
            allowance = value
        # The cost of the kth slot is compared with the forecast, not charged
        # in advance. Execution is separately metered, including early STOP.
        slots = sum(allowance > price * quote * i for i in range(1, capacity + 1))
        return dict(nodes=nodes, slots=slots, limit=capacity, value=value, allowance=allowance,
                    reserve=reserve.format(), valid=valid, price=price,
                    risk_trial=self.risk.snapshot(), value_trial=self.value.snapshot(),
                    programs=(self.risk.current.format(), self.value.current.format()),
                    units=a+c+reserve.size(), edits=b+d)

    def settle(self, exposure, recovered, cost, slots, cfg):
        if not isfinite(exposure) or not isfinite(cost) or min(exposure, cost) < 0:
            raise ValueError("invalid work receipt")
        if recovered is not None and (not slots or not isfinite(recovered) or recovered < 0):
            raise ValueError("unmatched trial benefit")
        if slots:
            self.unit_cost = cost / slots
            self.paid += 1
        if recovered is not None:
            self.last_gain = recovered
        self.missing = self.missing + 1 if recovered is None else 0
        self.idle = 0 if slots else self.idle + 1
        changes = (self.risk.settle(exposure, cfg), self.value.settle(recovered, cfg))
        return dict(exposure=exposure, recovered=recovered, cost=cost, changed=changes,
                    programs=(self.risk.current.format(), self.value.current.format()))
