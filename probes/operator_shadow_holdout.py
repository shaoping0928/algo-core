"""Score alternative one-step forecasts on the frozen policy's real actions."""
from copy import deepcopy
from math import fsum, isfinite
from unittest.mock import patch

from core.arch.residual_search import _Fact
from core.arch.rule_sharing import encode_term


class _Holdout:
    """A passive recorder for the standard evaluator's transition shadow hook."""

    def __init__(self, system, worlds):
        self.episodes = [[] for _ in range(worlds)]
        self.world = system.world
        self.predict = system._feedback_prediction
        self.pending = None

    def frozen(self):
        return self

    def feedback(self, state, action, history):
        # Only the chosen action reaches feedback. Observe the same concept
        # inputs and pre-rule prediction as training, never a planning branch.
        bank = self.world.rule_bank
        apply = bank.apply
        self.pending = None

        def capture(inputs, actions, result, *, learn=False):
            if learn or self.pending is not None:
                raise AssertionError("expected a single frozen forecast")
            x = (*map(float, inputs[0]), float(actions[0]))
            self.pending = x, tuple(map(float, result[0, :len(bank.learners)]))
            return apply(inputs, actions, result, learn=False)

        with patch.object(bank, "apply", capture):
            return self.predict(state, action, history)

    def issue(self, tree, episode, step, before, history, action, forecast, plan):
        self.episode = episode

    def observe_frozen(self, observed, signal):
        # The real predictor bypasses the bank during window warmup.
        if self.pending is not None and not (self.world.drop_terminal and signal.done):
            self.episodes[self.episode].append((*self.pending, tuple(map(float, observed))))
        self.pending = None

    def close(self):
        self.pending = None

    def report(self):
        return dict(samples=sum(map(len, self.episodes)))


def _errors(learner, target, terms, episodes):
    """Evaluate each distinct expression once per fact, without live credit."""
    for rows in episodes:
        errors = {key: [] for key in ("baseline", "active", *terms)}
        for inputs, background, observed in rows:
            baseline = background[target]
            fact = _Fact({f"x{i}": v for i, v in enumerate(inputs)}, baseline, {}, None, 0.)
            predictions = {"baseline": baseline, "active": learner.predict(inputs, baseline)}
            predictions.update((term, learner._evaluate(term, fact)) for term in terms)
            for key, value in predictions.items():
                # The formal trial charges the background loss for an
                # unresolved prediction. Keep the observation in every arm.
                prediction = baseline if value is None else value
                loss = (prediction - observed[target]) ** 2
                if not isfinite(loss):
                    raise ValueError("non-finite holdout error")
                errors[key].append((loss, prediction != baseline, value is None))
        yield errors


def _summary(groups, trial):
    def score(key):
        rows = [row for group in groups for row in group[key]]
        return (fsum(row[0] for row in rows) / len(rows) if rows else None,
                sum(row[1] for row in rows), sum(row[2] for row in rows))

    result = dict(samples=sum(len(g["baseline"]) for g in groups))
    for name, key in (("baseline", "baseline"), ("active", "active"),
                      ("candidate", trial["term"]), ("tail", trial["selected"][-1])):
        mse, changed, unresolved = score(key)
        result[name + "_mse"] = mse
        if name != "baseline":
            result[name + "_changed"] = changed
        if name in ("candidate", "tail"):
            result[name + "_unresolved"] = unresolved
    selected = [score(term) for term in trial["selected"]]
    result["selected_mse"] = [s[0] for s in selected]
    result["selected_changed"] = [s[1] for s in selected]
    result["selected_unresolved"] = [s[2] for s in selected]
    if "issuance_terms" in trial:
        # Freeze the active ranking at rejection too. A rule can be retired
        # long before the end-of-round pool is evaluated.
        losses = [next((group[expr][i][0] for expr in trial["issuance_terms"]
                        if not group[expr][i][2]), background[0])
                  for group in groups for i, background in enumerate(group["baseline"])]
        result["issuance_mse"] = fsum(losses) / len(losses) if losses else None
    if "operators" in trial:
        result["source_mse"] = [score(op["source_term"])[0] for op in trial["operators"]]
    return result


def evaluate_holdout(system, trials, *, worlds, base):
    """Compare the end-of-collection active pool with all trials on fresh seeds.

    Call after collection and before the next fit. The scores are paired on
    the same eligible transitions, pooled by sample and also given per seed.
    The original policy, world, training RNG and control ledger are untouched.
    """
    if not trials:
        return []
    bank = system.world.rule_bank
    if system.world.weights is None or bank is None or bank.baseline is not None:
        raise ValueError("expected a fitted world with a settled rule bank")
    if type(worlds) is not int or worlds < 1 or type(base) is not int or base < 0:
        raise ValueError("expected a positive world count and nonnegative seed")
    ledger = getattr(system, "_review_worlds", None)
    if ledger is not None and ledger.next_free(base, worlds) != base:
        raise ValueError("holdout seeds overlap existing worlds")
    terms = {}
    for trial in trials:
        target = trial["target"]
        if not 0 <= target < len(bank.learners) or not trial["selected"]:
            raise ValueError("expected a valid coordinate and a selected competitor")
        terms.setdefault(target, {}).update(dict.fromkeys((trial["term"], *trial["selected"])))
        terms[target].update(dict.fromkeys(trial.get("issuance_terms", ())))
        terms[target].update(dict.fromkeys(op["source_term"] for op in trial.get("operators", ())))

    frozen = deepcopy(system)
    recorder = _Holdout(frozen, worlds)
    with (patch.object(frozen, "_feedback_prediction", recorder.feedback),
          patch.object(frozen, "transition_shadow", recorder)):
        frozen.evaluate(worlds, seed_base=base, details=True)
    bank = frozen.world.rule_bank
    groups = {t: list(_errors(bank.learners[t], t, keys, recorder.episodes))
              for t, keys in terms.items()}
    results = []
    for trial in trials:
        target = trial["target"]
        episodes = groups[target]
        results.append(dict(
            **_summary(episodes, trial),
            world_version=bank.control.version if bank.control is not None else None,
            active_terms=[encode_term(expr) for expr in bank.learners[target].ranked_expressions()],
            episodes=[dict(seed=base+i, **_summary([ep], trial)) for i, ep in enumerate(episodes)]))
    return results
