"""Score frame rules under a stage request and credit committed execution."""

from dataclasses import dataclass, field
from math import expm1

from .rules import Rule, RuleBank, RuleSelector, TransitionRequest, state_distance
from .types import State


@dataclass(frozen=True)
class FrameEstimate:
    rule: Rule
    local: float
    distance: float
    gain: float

    @property
    def guided(self) -> float:
        return self.local + self.gain


@dataclass
class StageAttempt:
    rule_id: int
    predicted_arrival: float
    remaining: int
    committed: list[int] = field(default_factory=list)
    closed: bool = False

    def __post_init__(self) -> None:
        if not 0.0 <= self.predicted_arrival <= 1.0 or self.remaining <= 0:
            raise ValueError("expected an arrival probability and positive deadline")

    def commit(self, rule_id: int) -> None:
        if self.closed or self.remaining <= 0:
            raise ValueError("stage attempt is no longer open for actions")
        self.committed.append(rule_id)
        self.remaining -= 1


class StageGuidance:
    """Keep delayed outcome credit separate from one-step effect accuracy."""

    def __init__(self, bank: RuleBank, *, gain: float = 1.0,
                 learning_rate: float = 0.1, decay: float = 0.9):
        if gain < 0 or not 0.0 <= learning_rate <= 1.0 or not 0.0 < decay <= 1.0:
            raise ValueError("invalid stage guidance parameters")
        self.bank = bank
        self.gain = gain
        self.learning_rate = learning_rate
        self.decay = decay
        self.selector = RuleSelector()
        self.stage_adjustments: dict[int, float] = {}
        self.frame_values: dict[int, float] = {}

    def forecast(self, rule_id: int, prior: float) -> float:
        value = prior + self.stage_adjustments.get(rule_id, 0.0)
        return min(1.0, max(0.0, value))

    def score(self, state: State, request: TransitionRequest,
              confidence: float) -> tuple[FrameEstimate, ...]:
        # Eligibility is decided once from local rule conditions. The demand
        # contributes only a potential over their predicted destinations.
        if request.desired is None or request.desired.size != state.dim:
            raise ValueError("a stage demand needs a target in the frame state space")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("stage confidence must be a probability")
        local = TransitionRequest(request.level, context=request.context)
        candidates = self.selector.select(
            self.bank, request.level, state, local,
            top_k=len(self.bank.rules(request.level)),
        )
        before = state_distance(state, request.desired, mask=request.desired_mask)
        estimates = []
        for score, rule in candidates.candidates:
            if rule.action is None:
                continue
            after = rule.effect.distance(state, request.desired, request.desired_mask)
            progress = (before - after) / max(before, after, 1e-12)
            estimates.append(FrameEstimate(
                rule, score + self.frame_values.get(rule.id, 0.0), after,
                self.gain * confidence * progress,
            ))
        return tuple(estimates)

    def settle(self, attempt: StageAttempt, reached: bool | None) -> dict:
        """Apply the observed arrival once, or close a censored attempt."""
        if attempt.closed:
            raise ValueError("stage attempt has already been settled")
        attempt.closed = True
        result = {"reached": reached, "prediction": attempt.predicted_arrival,
                  "surprise": None, "stage_change": 0.0, "frame_changes": []}
        if reached is None or not attempt.committed:
            return result
        surprise = float(reached) - attempt.predicted_arrival
        # Bounded signed exponential for an arrival event in [0, 1].
        signed = expm1(abs(surprise)) / expm1(1.0)
        update = self.learning_rate * (signed if surprise >= 0 else -signed)
        self.stage_adjustments[attempt.rule_id] = (
            self.stage_adjustments.get(attempt.rule_id, 0.0) + update
        )
        result["surprise"] = surprise
        result["stage_change"] = update
        for age, rule_id in enumerate(reversed(attempt.committed)):
            previous = self.frame_values.get(rule_id, 0.0)
            change = update * self.decay ** age
            current = min(1.0, max(-1.0, previous + change))
            self.frame_values[rule_id] = current
            result["frame_changes"].append({
                "rule_id": rule_id, "age": age,
                "before": previous, "after": current, "change": current - previous,
            })
        return result
