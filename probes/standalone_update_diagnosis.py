"""Diagnose which change caused the per-frame online regression.

Variants on CartPole and Flappy seed 0:
  batch_current   : current batch ridge + MLP, episode hazard labels
  batch_linear    : batch ridge linear only, episode hazard labels
  online_episode  : per-frame RLS linear, episode hazard labels (delayed)
  online_td       : per-frame RLS linear, TD hazard target (current online)
  online_td_std   : per-frame RLS linear with standardized features, TD hazard
  online_mlp      : per-frame online MLP residual with MC episode labels
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

from core.legacy.env.cartpole_env import DelayedCartPole
from core.legacy.env.flappy import Flappy
from core.self_interface.standalone import (
    OnlineLinearModel,
    OnlineSelfController,
    OnlineTransitionModel,
    SelfInterfaceRuntime,
)

ROOT = Path(__file__).resolve().parents[1]


class BatchRidgeModel:
    """Batch ridge linear model with normalized features; no MLP residual."""

    def __init__(self, input_dim, output_dim, *, linear_ridge=0.5):
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.linear_ridge = float(linear_ridge)
        self.fitted = False
        self.mean_x = None
        self.scale_x = None
        self.mean_y = None
        self.weights = None

    @property
    def ready(self):
        return self.fitted

    def learn(self, features, targets):
        x = np.asarray(features, dtype=float)
        y = np.asarray(targets, dtype=float)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("non-finite training data")
        self.mean_x = x.mean(axis=0)
        std = x.std(axis=0)
        self.scale_x = np.where(std > 1e-6, std, 1.0)
        normalized = (x - self.mean_x) / self.scale_x
        self.mean_y = y.mean(axis=0)
        centered = y - self.mean_y
        gram = normalized.T @ normalized + self.linear_ridge * np.eye(x.shape[1])
        self.weights = np.linalg.solve(gram, normalized.T @ centered)
        self.fitted = True

    def predict(self, features):
        x = np.asarray(features, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        if not self.fitted:
            return np.zeros((len(x), self.output_dim))
        normalized = (x - self.mean_x) / self.scale_x
        return normalized @ self.weights + self.mean_y


class StandardizedOnlineLinearModel(OnlineLinearModel):
    """RLS on running-standardized features."""

    def __init__(self, input_dim, output_dim, **kwargs):
        super().__init__(input_dim, output_dim, **kwargs)
        self.mean = np.zeros(self.input_dim, dtype=float)
        self.m2 = np.ones(self.input_dim, dtype=float) * 1e-6
        self.samples = 0

    def _transform(self, features):
        x = np.asarray(features, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        scale = np.sqrt(np.maximum(self.m2 / max(self.samples, 1), 1e-6))
        return (x - self.mean) / scale

    def _observe_scale(self, x):
        self.samples += 1
        delta = x - self.mean
        self.mean += delta / self.samples
        self.m2 += delta * (x - self.mean)

    def update(self, feature, target):
        x = np.asarray(feature, dtype=float).reshape(-1)
        if x.size != self.input_dim:
            raise ValueError("update feature shape mismatch")
        self._observe_scale(x)
        hard = np.zeros(self.dimension, dtype=float)
        hard[0] = 1.0
        z = np.concatenate(([1.0], x))
        y = np.asarray(target, dtype=float).reshape(-1)
        if not (np.isfinite(z).all() and np.isfinite(y).all()):
            raise ValueError("non-finite online update")
        pred = z @ self.weights
        error = y - pred
        pz = self.covariance @ z
        denom = self.forgetting + float(z @ pz)
        gain = pz / denom
        candidate = self.weights + np.outer(gain, error)
        cov = (self.covariance - np.outer(gain, pz)) / self.forgetting
        if not (np.isfinite(candidate).all() and np.isfinite(cov).all()):
            return
        self.weights = candidate
        self.covariance = 0.5 * (cov + cov.T)
        self.updates += 1

    def predict(self, features):
        x = np.asarray(features, dtype=float)
        if x.ndim == 1:
            x = x[None, :]
        z = np.column_stack((np.ones(len(x)), (x - self.mean) / np.sqrt(
            np.maximum(self.m2 / max(self.samples, 1), 1e-6),
        )))
        return z @ self.weights


class LinearOnlineController(OnlineSelfController):
    """Legacy per-frame linear RLS controller used by the diagnosis variants."""

    def __init__(self, *, obs_dim, action_space, seed, forgetting=0.999):
        super().__init__(
            obs_dim=obs_dim, action_space=action_space, epochs=16,
            seed=seed, update_mode="batch",
        )
        self.update_mode = "online"
        self.model = OnlineLinearModel(
            self.input_dim, self.output_dim, forgetting=forgetting,
        )

    def end_episode(self, *, gamma=0.85):
        if not self.pending_episode:
            return
        running = 0.0
        for frame in reversed(self.pending_episode):
            running = max(frame.pain, gamma * running)
            frame.hazard = float(running)
        self.replay.extend(self.pending_episode)
        self.pending_episode = []
        self.episodes += 1

    def _online_update(
        self, obs, action, next_obs, *, pain, done, gamma,
    ):
        if done:
            hazard_target = float(pain)
        else:
            next_hazards = []
            for next_action in self.action_space:
                pred = self.model.predict(
                    self.features(next_obs, int(next_action))[None, :],
                )[0]
                next_hazards.append(float(pred[self.obs_dim]))
            hazard_target = float(pain) + gamma * min(next_hazards)
        target = np.concatenate((
            next_obs - obs,
            np.asarray([hazard_target]),
        ))
        self.model.update(self.features(obs, action), target)
        self.online_updates += 1


class EpisodeHazardOnlineController(LinearOnlineController):
    """Per-frame RLS updates using episode-end hazard labels."""

    def _online_update(self, *args, **kwargs):
        return

    def end_episode(self, *, gamma=0.85):
        frames = list(self.pending_episode)
        super().end_episode(gamma=gamma)
        for frame in frames:
            target = np.concatenate((
                frame.next_obs - frame.obs,
                np.asarray([frame.hazard]),
            ))
            self.model.update(
                self.features(frame.obs, frame.action), target,
            )
            self.online_updates += 1


def run_variant(task, variant, seed=0, frames=5000):
    if task == "cartpole":
        obs_dim, actions, cap = 5, (0, 1), 500
        factory = lambda s: DelayedCartPole(seed=s, lag=0, cap=500)
    else:
        obs_dim, actions, cap = 6, (0, 1), 500
        factory = lambda s: Flappy(seed=s, max_t=500)
    if variant == "batch_current":
        c = OnlineSelfController(obs_dim=obs_dim, action_space=actions, epochs=16, seed=seed)
    elif variant == "batch_linear":
        c = OnlineSelfController(obs_dim=obs_dim, action_space=actions, epochs=16, seed=seed)
        c.model = BatchRidgeModel(c.input_dim, c.output_dim)
    elif variant == "online_episode":
        c = EpisodeHazardOnlineController(obs_dim=obs_dim, action_space=actions, seed=seed)
    elif variant == "online_td":
        c = LinearOnlineController(obs_dim=obs_dim, action_space=actions, seed=seed)
    elif variant == "online_td_std":
        c = LinearOnlineController(obs_dim=obs_dim, action_space=actions, seed=seed)
        c.model = StandardizedOnlineLinearModel(c.input_dim, c.output_dim)
    elif variant == "online_td_no_forget":
        c = LinearOnlineController(
            obs_dim=obs_dim, action_space=actions, seed=seed, forgetting=1.0,
        )
    elif variant == "online_mlp":
        c = OnlineSelfController(obs_dim=obs_dim, action_space=actions, epochs=16, seed=seed, update_mode="online")
    else:
        raise ValueError(variant)
    rt = SelfInterfaceRuntime()
    result = c.train(factory(seed), total_frames=frames, runtime=rt, fit_every=500, max_episode_steps=cap, seed=seed)
    evaluation = c.evaluate(factory, seeds=tuple(range(9100, 9108)), max_steps=cap)
    print(
        "%-14s %-20s mean_steps=%7.2f median=%7.2f updates=%d elapsed_rows=%d"
        % (
            task, variant, evaluation["mean_steps"], evaluation["median_steps"],
            getattr(c.model, "updates", c.learn_updates), result["frames"],
        ),
        flush=True,
    )
    return {
        "task": task, "variant": variant, "seed": int(seed),
        "mean_steps": evaluation["mean_steps"],
        "median_steps": evaluation["median_steps"],
        "mean_passed": evaluation["mean_passed"],
        "rows": evaluation["rows"],
    }


def main():
    variants = [
        "batch_current", "batch_linear", "online_episode",
        "online_td", "online_td_std", "online_td_no_forget",
        "online_mlp",
    ]
    rows = []
    for task in ("cartpole", "flappy"):
        for variant in variants:
            rows.append(run_variant(task, variant))
    import json
    out = ROOT / "results/self_interface/standalone_update_diagnosis.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("report=%s" % out)


if __name__ == "__main__":
    main()
