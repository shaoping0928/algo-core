"""Reference construction of the architecture layer."""
from __future__ import annotations

from typing import Callable

from .interfaces import Environment
from .loop import System, SystemConfig
from .reference import (
    FittedQ,
    IdentityEncoder,
    MonteCarloValue,
    NullMemory,
    QPlanner,
    RidgeWorldModel,
    RolloutPlanner,
    ScalarObjective,
)


def build_reference_system(
    env_factory: Callable[[int], Environment],
    config: SystemConfig | None = None,
    memory=None,
    quadratic: bool = False,
) -> System:
    """Build the minimal stack: identity state, ridge model, MC value, rollout."""
    config = config or SystemConfig()
    env = env_factory(config.seed)
    encoder = IdentityEncoder(env.obs_dim)
    memory = memory if memory is not None else NullMemory()
    state_dim = encoder.dim + memory.dim
    world = RidgeWorldModel(state_dim, env.action_space)
    value = MonteCarloValue(
        state_dim, gamma=config.gamma, quadratic=quadratic,
    )
    planner = RolloutPlanner(config.horizon)
    objective = ScalarObjective(config.gamma)
    return System(
        env_factory=env_factory,
        encoder=encoder,
        memory=memory,
        world=world,
        value=value,
        planner=planner,
        objective=objective,
        config=config,
    )


def build_reference_q_system(
    env_factory: Callable[[int], Environment],
    config: SystemConfig | None = None,
    memory=None,
    quadratic: bool = True,
    ridge: float = 1e-4,
    inner_iters: int = 8,
    tau: float = 0.5,
) -> System:
    """The fitted-Q stack: Bellman backups, greedy Q, same loop."""
    config = config or SystemConfig()
    env = env_factory(config.seed)
    encoder = IdentityEncoder(env.obs_dim)
    memory = memory if memory is not None else NullMemory()
    state_dim = encoder.dim + memory.dim
    world = RidgeWorldModel(state_dim, env.action_space)
    value = FittedQ(
        state_dim, env.action_space, gamma=config.gamma,
        quadratic=quadratic, ridge=ridge,
        inner_iters=inner_iters, tau=tau,
    )
    planner = QPlanner()
    objective = ScalarObjective(config.gamma)
    return System(
        env_factory=env_factory,
        encoder=encoder,
        memory=memory,
        world=world,
        value=value,
        planner=planner,
        objective=objective,
        config=config,
    )
