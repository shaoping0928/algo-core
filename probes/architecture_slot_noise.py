"""Noise-slot rejection for the control-gated fixed-slot path.

The memory exposes two latent coordinates: the previous position (useful for
velocity) and a fresh random number (pure noise).  The node bank initially
activates the observed position and the previous-position slot; the noise slot
is inactive.  Candidate statistics will see high variance and high uniqueness
in the noise slot, but the control gate should reject it because it does not
improve held-out return or pain.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    PointMass,
    SlotNodeBank,
    SystemConfig,
    build_reference_q_system,
    build_slot_growth_system,
)


class NoiseMemory:
    """Two latents: previous observation and fresh Gaussian noise."""

    def __init__(self, obs_dim: int = 1, seed: int = 0):
        self.obs_dim = int(obs_dim)
        self.seed = int(seed)
        self.dim = self.obs_dim + 1
        self.reset()

    def reset(self) -> None:
        self.prev = np.zeros(self.obs_dim, dtype=float)
        self.current = None
        self.noise = 0.0
        self.rng = np.random.RandomState(self.seed & 0xFFFFFFFF)

    def update(self, obs: np.ndarray, signal=None) -> None:
        obs = np.asarray(obs, dtype=float).reshape(-1)
        if self.current is not None:
            self.prev = self.current.copy()
        self.current = obs.copy()
        self.noise = float(self.rng.normal())

    def vector(self) -> np.ndarray:
        return np.concatenate([
            self.prev, np.asarray([self.noise], dtype=float),
        ])


def make_bank():
    return SlotNodeBank(
        max_nodes=3,
        slot_dim=1,
        active=[0, 1],
        kinds=["observed", "latent", "latent"],
        names=["position", "previous", "noise"],
    )


def run(seed: int, grow: bool):
    config = SystemConfig(
        rounds=3, steps_per_round=300, max_episode_steps=30,
        horizon=3, epsilon=0.3, epsilon_decay=0.5, seed=seed,
        slot_control_worlds=10, slot_control_min_return=0.05,
    )
    bank = make_bank()
    builder = build_slot_growth_system if grow else build_reference_q_system
    kwargs = dict(
        memory=NoiseMemory(1, seed=seed),
        node_bank=bank,
        feature_map="rbf",
        replay_size=1500,
        quadratic=True,
        lookahead=True,
    )
    if grow:
        kwargs["config"] = config
        system = builder(
            lambda value: PointMass(seed=value), **kwargs,
        )
    else:
        system = builder(
            lambda value: PointMass(seed=value), config=config, **kwargs,
        )
    history = system.run()
    final = history[-1]
    return final, bank, system.last_growth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    rows = {"baseline": [], "gate": []}
    for seed in range(args.seeds):
        for name, grow in (("baseline", False), ("gate", True)):
            final, bank, growth = run(seed, grow)
            rows[name].append(final)
            print(
                "%s seed=%d return=%.2f pain=%.2f active=%s accepted=%s"
                % (
                    name, seed, final["mean_return"],
                    final["pain_rate"], [node.id for node in bank.nodes],
                    growth.get("accepted"),
                )
            )
    for name, values in rows.items():
        print(
            "%s mean return=%.3f pain=%.3f"
            % (
                name,
                float(np.mean([row["mean_return"] for row in values])),
                float(np.mean([row["pain_rate"] for row in values])),
            )
        )


if __name__ == "__main__":
    main()
