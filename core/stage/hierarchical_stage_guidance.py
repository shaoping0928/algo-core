"""Predict a future stage through a learned tree and score observed action outcomes."""

from collections import Counter, defaultdict

import numpy as np

from predictive_stage_tree import PredictiveStageTree
from stage_outcome_memory import StageOccurrence


def _key(regime):
    return (("regime", int(regime)),)


class HierarchicalStageGuidance:
    """High-level destination followed by a more specific stage within it.

    Action statistics describe outcomes of recorded actions. Unobserved actions
    receive no score adjustment. Episodes end at the data boundary.
    """

    def __init__(self, horizon=32, min_action_support=5, prior=12.0):
        if horizon < 2 or min_action_support < 1 or prior <= 0:
            raise ValueError("require horizon >= 2 and positive support and prior")
        self.horizon = int(horizon)
        self.min_action_support = int(min_action_support)
        self.prior = float(prior)

    def fit(self, train_stages, validation_stages, transitions, n_regimes):
        self.tree = PredictiveStageTree.fit(train_stages, validation_stages)
        self.roots = {}
        for regime in range(n_regimes):
            chain = self.tree.chain(_key(regime))
            if chain:
                self.roots[regime] = chain[-1]

        self.state_counts = np.zeros((n_regimes, n_regimes), dtype=np.int64)
        self.action_counts = {}
        for source, action, target in transitions:
            if source not in self.roots or target not in self.roots:
                continue
            self.state_counts[source, target] += 1
            key = (source, action)
            if key not in self.action_counts:
                self.action_counts[key] = np.zeros(n_regimes, dtype=np.int64)
            self.action_counts[key][target] += 1
        self.pool_parent_counts()
        return self

    def pool_parent_counts(self):
        """Build parent-to-parent counts from the learned fine transitions."""
        self.parent_counts = defaultdict(Counter)
        for source, src_parent in self.roots.items():
            for target, dst_parent in self.roots.items():
                self.parent_counts[src_parent][dst_parent] += int(self.state_counts[source, target])

    def goal(self, source):
        if source not in self.roots:
            return None
        current_root = self.roots[source]
        counts = self.state_counts[source]
        local_counts = defaultdict(int)
        for fine, root in self.roots.items():
            if root != current_root:
                local_counts[root] += int(counts[fine])
        supported = [root for root, count in local_counts.items()
                     if count >= self.min_action_support]
        if not supported:
            return None
        root = max(supported, key=self.parent_counts[current_root].get)
        children = tuple(fine for fine, parent in self.roots.items() if parent == root)
        fine = max(children, key=lambda i: counts[i])
        return root, fine, children

    def score(self, source, actions, *, fine_weight=0.5):
        selected = self.goal(source)
        if selected is None:
            return {}, None
        root, fine, children = selected
        counts = self.state_counts[source]
        coarse = float(counts[list(children)].sum() / counts.sum())
        specific = float(counts[fine] / counts.sum())
        scores = {}
        for action in actions:
            observed = self.action_counts.get((source, action))
            if observed is None or observed.sum() < self.min_action_support:
                continue
            denominator = float(observed.sum()) + self.prior
            learned_coarse = (observed[list(children)].sum() + self.prior * coarse) / denominator
            learned_specific = (observed[fine] + self.prior * specific) / denominator
            coarse_gain = np.log(learned_coarse / coarse)
            fine_gain = np.log((learned_specific / learned_coarse) / (specific / coarse))
            scores[action] = float(np.clip(coarse_gain + fine_weight * fine_gain, -2.0, 2.0))
        return scores, {"source": source, "target_parent": root, "target_stage": fine,
                        "target_children": children,
                        "horizon": self.horizon, "parent_probability": coarse}


class SequenceStageGuidance:
    """Adapter from a symbol prefix to the common stage/action model."""

    def __init__(self, stage_model, transitions, window=96):
        self.stage_model = stage_model
        self.transitions = transitions
        self.window = int(window)

    def observations(self, tokens):
        ids = np.asarray(tokens, dtype=np.int32)
        model = self.stage_model
        obs, _, _ = model.feature_map.encode_progression_stream(
            ids, surprises=model._compute_local_surprises(ids), alpha_slow=model.ema_alpha,
        )
        return obs

    def score(self, history, actions):
        if len(history) < self.window:
            return {}, None
        obs = self.observations(history[-self.window:])
        state = self.stage_model.summarizer.resolve(obs[-1])
        if not state["in_radius"]:
            return {}, None
        return self.transitions.score(state["regime"], actions)

    def training_episodes(self, blocks):
        """Yield realized stage spans and (source, next action, future state) rows."""
        model = self.stage_model
        summarizer = model.summarizer
        for episode, tokens in enumerate(blocks):
            obs = self.observations(tokens)
            # Segment without manufacturing actions, task feedback or terminal outcomes.
            stages = summarizer.segment_episode(
                episode=episode, observations=obs, actions=np.zeros(len(obs) - 1, dtype=int),
                feedback=np.zeros((len(obs) - 1, 2)), terminal=False,
            )
            spans = [
                StageOccurrence(episode, _key(stage.regime), stage.entry_state,
                                stage.entry_state + stage.delta_state, (), stage.duration,
                                np.empty(0), censored=i == len(stages) - 1)
                for i, stage in enumerate(stages)
            ]
            # Use the same per-observation resolver as at runtime, including its OOD gate.
            h = self.transitions.horizon
            resolved = [summarizer.resolve(row) for row in obs]
            samples = [(resolved[t]["regime"], int(tokens[t + 1]), resolved[t + h]["regime"])
                       for t in range(self.window - 1, len(tokens) - h)
                       if tokens[t + 1] and resolved[t]["in_radius"] and resolved[t + h]["in_radius"]]
            yield spans, samples
