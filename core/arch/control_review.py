"""Two disjoint, randomized episode windows for one frozen search policy."""
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from math import fsum, isfinite, sqrt
from numbers import Integral, Real
from random import Random


class ReviewWorlds:
    """Validation ranges belong to a system, even across learner resets."""
    def __init__(self, seed):
        self.start = seed
        self.training_stop = seed
        self.validation = []
        self.evaluation = set()

    def training_seed(self, episode):
        # Preserve consecutive episode IDs while skipping reserved worlds.
        seed = self.start + episode
        for start, stop in self.validation:
            if seed < start:
                break
            seed += max(0, stop - max(self.start, start))
        self.training_stop = max(self.training_stop, seed + 1)
        return seed

    def evaluate(self, start, count):
        if any(start < b and a < start + count for a, b in self.validation):
            raise ValueError("seed range overlaps dedicated control validation")
        self.evaluation.add((start, start + count))

    def reserve(self, start, count):
        used = (*self.validation, *self.evaluation, (self.start, self.training_stop))
        if any(start < b and a < start + count for a, b in used):
            raise ValueError("validation seeds overlap training, evaluation or an earlier review")
        self.validation.append((start, start + count))
        self.validation.sort()

    def next_free(self, start_hint: int, count: int) -> int:
        """Return the smallest seed >= start_hint whose [s, s+count) is unused."""
        used = sorted((*self.validation, *self.evaluation, (self.start, self.training_stop)))
        cand = max(int(start_hint), 0)
        for a, b in used:
            if cand + count <= a:
                break
            if cand < b:
                cand = b
        return cand


def window_passed(window):
    return (window["complete"] and window["controlled_steps"] > 0
            and window["lower_bound"] is not None and window["lower_bound"] > 0.)


def reference_action(system, state, history, cursor, *, world_rule, fast_risk=False,
                     event_rule=False, signal=None):
    """Plan once with only the reviewed permission removed. Do not act or settle."""
    view = system._stage_review_view(planning_only=True)
    planner = view._search_planner()
    for key, value in cursor.items():
        setattr(planner, key, value)
    if event_rule:
        planner.event_guard.trial_version = planner.event_guard.approved_version = None
    elif fast_risk:
        view.value.fast_risk_trial_version = view.value.fast_risk_approved_version = None
    elif world_rule:
        world = view.world = view.policy.world = copy(system.world)
        bank = world.rule_bank = copy(world.rule_bank)
        gate = bank.control = copy(bank.control)
    else:
        monitor = planner.search_monitor = copy(planner.search_monitor)
        gate = monitor.reflection = copy(monitor.reflection)
    if not fast_risk and not event_rule:
        gate.trial_version = gate.approved_version = None
    root = copy(state)
    root.info = state.info.copy()
    if fast_risk:
        root.node_values = state.node_values.copy()
        root = view.value.annotate_state(root, signal=signal)
    query = root.info.get("stage_query")
    if query is not None:
        # The original beam may have cached or recorded a different recall.
        planner.stage_recall.prepare(query.tree, query.view.episode, root, query.demand)
    plan = view.planner.plan(root, view.world, view.value, view.policy.objective,
                             view.policy.action_space, history.copy())
    return int(plan.first_action)


def _episode(rollout, seed, enabled, window, pair):
    result = rollout(seed, enabled)
    if len(result) == 3:
        net, terminal, steps = result
        interventions = steps
    else:
        net, terminal, steps, interventions = result
    if isinstance(net, bool) or not isinstance(net, Real):
        raise ValueError("net return must be a real number")
    if type(terminal) is not bool:
        raise ValueError("terminal must be a bool")
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 0:
        raise ValueError("controlled_steps must be a nonnegative integer")
    if isinstance(interventions, bool) or not isinstance(interventions, Integral) or interventions < steps:
        raise ValueError("intervention_steps must be an integer at least as large as controlled_steps")
    net = float(net)
    return dict(window=window, pair=pair, seed=seed, role="treatment" if enabled else "control",
                net_return=net if isfinite(net) else None, terminal=terminal, controlled_steps=int(steps),
                intervention_steps=int(interventions))


def _bound(gains, confidence):
    if not all(map(isfinite, gains)):
        return None, None, None
    # Normalize before squaring so even large finite returns can be audited.
    scale = max(map(abs, gains)) or 1.
    values = [g / scale for g in gains]
    n = len(values)
    mean = fsum(values) / n
    se = sqrt(fsum((v - mean)**2 for v in values) / (n * (n - 1)))
    lower = (mean - confidence * se) * scale
    return mean * scale, se * scale, lower if isfinite(lower) else None


def validate_review_args(seed_base, pairs_per_window, confidence):
    if type(seed_base) is not int or seed_base < 0:
        raise ValueError("seed_base must be a nonnegative integer")
    if type(pairs_per_window) is not int or pairs_per_window < 2:
        raise ValueError("each window requires at least two pairs")
    if (isinstance(confidence, bool) or not isinstance(confidence, Real)
            or not isfinite(confidence) or confidence < 0):
        raise ValueError("confidence must be finite and nonnegative")


def review_control(rollout, *, seed_base: int, pairs_per_window: int = 8, confidence: float = 2.,
                   reserve=None, max_workers: int = 1) -> dict:
    """Compare complete episodes by assigned arm, including non-interventions.

    The caller supplies a frozen policy and fresh seeds. Each adjacent pair
    contains two different worlds, one per arm. Missing outcomes invalidate
    the entire window. No world is replayed or replaced.
    """
    if not callable(rollout):
        raise TypeError("rollout must be callable")
    validate_review_args(seed_base, pairs_per_window, confidence)
    if type(max_workers) is not int or max_workers < 1:
        raise ValueError("max_workers must be a positive integer")
    confidence = float(confidence)
    if reserve is not None:
        reserve(seed_base, 4 * pairs_per_window)
    # Keep assignment independent of environment and exploration RNG streams.
    rng = Random(f"control-review:{seed_base}")
    schedule = []
    for window in range(2):
        for pair in range(pairs_per_window):
            first = bool(rng.getrandbits(1))
            for enabled in (first, not first):
                schedule.append((window, pair, seed_base + len(schedule), enabled))
    if max_workers == 1:
        rows = [_episode(rollout, seed, enabled, window, pair)
                for window, pair, seed, enabled in schedule]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            rows = list(pool.map(
                lambda item: _episode(rollout, item[2], item[3], item[0], item[1]),
                schedule,
            ))
    windows, ledger = [], []
    offset = 0
    for window in range(2):
        gains = []
        complete = True
        controlled = interventions = 0
        for pair in range(pairs_per_window):
            returns = {}
            for _ in range(2):
                row = rows[offset]
                offset += 1
                ledger.append(row)
                complete &= row["terminal"]
                enabled = row["role"] == "treatment"
                if enabled:
                    controlled += row["controlled_steps"]
                    interventions += row["intervention_steps"]
                elif row["intervention_steps"]:
                    raise RuntimeError("control policy intervened in a baseline episode")
                returns[enabled] = row["net_return"]
            gains.append(returns[True] - returns[False] if None not in returns.values() else float("nan"))
        mean, se, lower = _bound(gains, confidence)
        summary = dict(window=window, pairs=len(gains), mean_gain=mean, se=se, lower_bound=lower,
                       complete=complete, controlled_steps=controlled, intervention_steps=interventions)
        windows.append(dict(summary, approved=window_passed(summary)))
    return dict(seed_base=seed_base, pairs_per_window=pairs_per_window, confidence=confidence,
                windows=windows, ledger=ledger, approved=all(w["approved"] for w in windows))
