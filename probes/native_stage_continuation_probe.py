"""Compare a shared native-feedback value estimator inside the historical planner."""

import json

from stage_regime_ab_probe import (
    LAG, _ROOT, _eval_one_episode, _load_or_fit_model, _warm_agent_readout_cache, np,
    CalibratedRegimeTransitionModel, RegimeContinuationEvaluator, StageRegimeSummarizer,
)
from stage_continuation_value import StageContinuationValue


def fit_native_value(episodes, count):
    terminal = count
    edges = np.zeros((count + 1, count + 1), dtype=int)
    rewards = np.zeros(count + 1)
    for episode in episodes:
        for i, span in enumerate(episode):
            if span.terminal:
                target = terminal
            elif i + 1 < len(episode):
                target = episode[i + 1].regime
            else:
                continue  # Last interval is right-censored.
            edges[span.regime, target] += 1
            rewards[span.regime] += float(span.feedback[0] - span.feedback[1]) / span.duration
    return StageContinuationValue().fit(np.arange(count + 1), edges, rewards,
                                        steps=8, shrinkage=12.0, terminal=terminal)


class NativeStageEvaluator:
    def __init__(self, summarizer, value):
        self.summarizer = summarizer
        self.value = value

    def as_stage_value_callback(self, stats=None):
        def penalties(states, _actions):
            estimates = []
            for state in states:
                result = self.summarizer.resolve(state)
                estimates.append(-float(self.value.centered(result["regime"]))
                                 if result["in_radius"] else 0.0)
            return np.asarray(estimates)
        return penalties


def main():
    report = {}
    for seed in (100, 101):
        world, agent = _load_or_fit_model(seed)
        _warm_agent_readout_cache(agent)
        rows = agent.milestone_training_rows
        summary = StageRegimeSummarizer(
            n_regimes=16, min_dwell=6, hysteresis=2, partition="survival_tree",
        ).fit_rows(rows, lag=LAG)
        episodes = summary.transform_rows(rows, lag=LAG)
        n_regimes = len(summary.centers_)
        model = CalibratedRegimeTransitionModel(max_depth=2, min_episodes=2).fit(episodes, use_action=True)
        historical = RegimeContinuationEvaluator(
            summary, model.continuation_values(n_regimes, horizon_stages=8, mode="lcb", min_action_episodes=4),
            min_regime_episodes=2, min_decision_coverage=0.80, ood_policy="neutral_mean",
            value_key="cum_survival", soft_top_k=4, kernel_tau=0.7,
        )
        native = NativeStageEvaluator(summary, fit_native_value(episodes, n_regimes))
        arms = {}
        for name, evaluator in (("baseline", None), ("historical_lcb", historical), ("native", native)):
            arms[name] = [
                _eval_one_episode(world, agent, env_seed, 6, 500, evaluator=evaluator,
                                  stage_value_weight=0.5 if evaluator is not None else 0.0,
                                  decision="chained", chain_chunk_size=2, chain_hops=3, chain_beam_width=4)[:2]
                for env_seed in range(260, 264)
            ]
        report[seed] = arms
        print(seed, arms, flush=True)
    path = (_ROOT / "results/ssm_training_check/multiscale_stage_16m/continuation_value"
            / "historical_control.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
