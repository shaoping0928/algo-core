"""Causal check: is the memory channel used by the decision layer at all?

Trains the same stack on a partially observed task and evaluates each model
with the adapter it was trained on, plus diagnostic perturbations of its
memory block:

  live          base obs + online stage memory               [the current stack]
  live_zeroed   the same model, memory block zeroed at eval
  live_oracle   the same model, memory block overwritten with the true
                velocities (CartPole only - proves the slots are readable)
  delta         base obs + (obs_t - obs_{t-1}), task-agnostic recent-change
                features, trained and evaluated end to end
  history       base obs + the previous observation, trained end to end
  scaled_delta  the change normalised by its own online scale
  delta_gain    the change multiplied by a fixed gain (scale diagnostic)
  oracle_append the true velocities appended (upper bound)

If ``live_zeroed`` matches ``live`` the trained policy never reads the memory
value.  If a recent-change adapter climbs toward the fully observed score the
missing ingredient is the recent change, not the decision layer.

The derived views cache the observation of the current frame.  The runner reads
``obs()`` at the top of a frame *and* ``obs()`` right after ``step`` as the next
frame, so a view that advances its internal history inside ``step`` would
report a zero change at every decision.  The cache makes ``obs()`` idempotent
and moves the history only when a genuinely new base observation arrives.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests  # noqa: F401,E402

from evaluator import evaluate  # noqa: E402
from live_stage_memory import LiveStageMemoryEnvWrapper  # noqa: E402
from trainer import fit  # noqa: E402

TASKS = {
    "cartpole_pomdp": dict(
        lag=2, cap=500, steps=5000, horizon=10, metric="frames",
        decision="search", fit_kwargs={}, eval_kwargs={}, oracle=True,
    ),
    "memory": dict(
        lag=0, cap=120, steps=3000, horizon=10, metric="passes",
        decision="chained", fit_kwargs={},
        eval_kwargs=dict(
            outcome_weight=5.0,
            chain_chunk_size=2, chain_hops=3, chain_beam_width=8,
            chain_max_hops=5, chain_wide_beam_width=8,
        ),
        oracle=False,
    ),
}


class _View:
    """Base observation plus a derived channel, with an idempotent cache."""

    def __init__(self, env):
        self.env = env
        self._previous = None
        self._last_base = None
        self._last_out = None

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _combine(self, base, previous):
        raise NotImplementedError

    def _after(self, base, previous):
        pass

    def _emit(self, base):
        if self._last_base is not None and np.array_equal(base, self._last_base):
            return self._last_out
        previous = self._previous
        out = self._combine(base, previous)
        self._after(base, previous)
        self._previous = base.copy()
        self._last_base = base.copy()
        self._last_out = out
        return out

    def reset(self):
        base = np.asarray(self.env.reset(), dtype=np.float64).reshape(-1)
        self._previous = base.copy()
        self._last_base = base.copy()
        self._last_out = self._combine(base, base)
        return self._last_out

    def obs(self):
        base = np.asarray(self.env.obs(), dtype=np.float64).reshape(-1)
        return self._emit(base)

    def step(self, action):
        result = self.env.step(action)
        base = np.asarray(self.env.obs(), dtype=np.float64).reshape(-1)
        out = self._emit(base)
        if isinstance(result, tuple) and len(result) == 3:
            return out, result[1], result[2]
        return out


class DeltaView(_View):
    """Append the frame-to-frame change of the base observation."""

    def _combine(self, base, previous):
        previous = base if previous is None else previous
        return np.concatenate([base, base - previous]).astype(np.float32)


class HistoryView(_View):
    """Append the previous observation (same information as a delta)."""

    def _combine(self, base, previous):
        previous = base if previous is None else previous
        return np.concatenate([base, previous]).astype(np.float32)


class GainDeltaView(_View):
    """Append ``gain * (obs_t - obs_{t-1})``; diagnostic for the scale."""

    def __init__(self, env, gain=50.0):
        super().__init__(env)
        self.gain = float(gain)

    def _combine(self, base, previous):
        previous = base if previous is None else previous
        return np.concatenate(
            [base, self.gain * (base - previous)]
        ).astype(np.float32)


class ScaledDeltaView(_View):
    """Append the recent change normalised by its own online scale.

    ``(obs_t - obs_{t-1}) / sd(delta)`` is an online, task-agnostic velocity
    estimate: the scale is an exponential moving average of the squared
    difference, so no task constant (dt, units) enters the adapter.
    """

    def __init__(self, env):
        super().__init__(env)
        self.var = None
        self.seen = 0

    def _combine(self, base, previous):
        previous = base if previous is None else previous
        delta = base - previous
        var = np.full_like(base, 1e-4) if self.var is None else self.var
        scale = np.maximum(np.sqrt(np.maximum(var, 0.0)), 1e-3)
        return np.concatenate([base, delta / scale]).astype(np.float32)

    def _after(self, base, previous):
        if previous is None:
            self.var = np.full_like(base, 1e-4)
            return
        delta = base - previous
        self.seen += 1
        alpha = max(0.02, 1.0 / float(self.seen))
        if self.var is None:
            self.var = np.full_like(base, 1e-4)
        self.var = (1.0 - alpha) * self.var + alpha * delta ** 2


class FilteredDeltaView(_View):
    """Append the recent change, dropping coordinates whose change is constant.

    A constant change (the unit clock, for instance) carries no motion
    information but would occupy a coordinate that still enters distances.
    The gate is learned online from the variance of the per-dimension change
    around its own mean; no dimension index or task constant is used.
    """

    def __init__(self, env, warmup=2):
        super().__init__(env)
        self.mean = None
        self.var = None
        self.seen = 0
        self.warmup = int(warmup)

    def _combine(self, base, previous):
        previous = base if previous is None else previous
        delta = base - previous
        if self.var is None or self.seen < self.warmup:
            gate = np.zeros_like(base)
        else:
            gate = (np.sqrt(np.maximum(self.var, 0.0)) > 1e-6).astype(float)
        return np.concatenate([base, delta * gate]).astype(np.float32)

    def _after(self, base, previous):
        if previous is None:
            self.mean = np.zeros_like(base)
            self.var = np.zeros_like(base)
            return
        delta = base - previous
        self.seen += 1
        alpha = max(0.1, 1.0 / float(self.seen))
        if self.mean is None:
            self.mean = np.zeros_like(base)
            self.var = np.zeros_like(base)
        self.var = (1.0 - alpha) * self.var + alpha * (delta - self.mean) ** 2
        self.mean = (1.0 - alpha) * self.mean + alpha * delta


class EmaVelocityView(_View):
    """Append an online EMA of the frame difference (a filtered velocity)."""

    def __init__(self, env, beta=0.5):
        super().__init__(env)
        self.beta = float(beta)
        self.velocity = None

    def _combine(self, base, previous):
        previous = base if previous is None else previous
        velocity = self.velocity if self.velocity is not None else base - previous
        return np.concatenate([base, velocity]).astype(np.float32)

    def _after(self, base, previous):
        if previous is None:
            self.velocity = np.zeros_like(base)
            return
        delta = base - previous
        if self.velocity is None:
            self.velocity = delta.copy()
        else:
            self.velocity = (
                (1.0 - self.beta) * self.velocity + self.beta * delta
            )


class OracleConstAppend(_View):
    """True velocities plus a large constant coordinate (control)."""

    def _combine(self, base, previous):
        state = np.asarray(getattr(self.env, "state", np.zeros(4)), dtype=float)
        return np.concatenate(
            [base, state[[1, 3]], np.asarray([50.0])]
        ).astype(np.float32)


class GainDeltaXY(_View):
    """Change of the non-clock coordinates only (positions, no clock)."""

    def __init__(self, env, gain=50.0):
        super().__init__(env)
        self.gain = float(gain)

    def _combine(self, base, previous):
        previous = base if previous is None else previous
        return np.concatenate(
            [base, self.gain * (base - previous)[:2]]
        ).astype(np.float32)


class LaggedOracleAppend(_View):
    """True velocities from one frame earlier (timing control)."""

    def __init__(self, env):
        super().__init__(env)
        self.stored = None

    def _combine(self, base, previous):
        state = self.stored if self.stored is not None else np.zeros(4)
        return np.concatenate([base, state[[1, 3]]]).astype(np.float32)

    def _after(self, base, previous):
        state = getattr(self.env, "state", None)
        if state is not None:
            self.stored = np.asarray(state, dtype=float).reshape(-1).copy()


class ExtrapolatedDeltaView(_View):
    """Append ``2*delta_t - delta_{t-1}``: a one-step-ahead change estimate.

    A plain difference is one frame old.  Linear extrapolation of the change
    recovers the current-frame velocity up to the acceleration term, with no
    task constant and no future observation.
    """

    def __init__(self, env):
        super().__init__(env)
        self.last_delta = None

    def _combine(self, base, previous):
        previous = base if previous is None else previous
        delta = base - previous
        earlier = self.last_delta if self.last_delta is not None else delta
        return np.concatenate(
            [base, 2.0 * delta - earlier]
        ).astype(np.float32)

    def _after(self, base, previous):
        if previous is None:
            self.last_delta = np.zeros_like(base)
            return
        self.last_delta = base - previous


class AlignedDeltaView(_View):
    """Feed the previous frame together with its own change.

    ``[obs_{t-1}, obs_t - obs_{t-1}]`` keeps position and change from the same
    instant; the decision is then one frame late, but internally consistent.
    Diagnostic for whether time alignment or mere staleness is the problem.
    """

    def _combine(self, base, previous):
        previous = base if previous is None else previous
        return np.concatenate([previous, base - previous]).astype(np.float32)


class ObserverView(_View):
    """Replace the lagged temporal block with the world model's one-step estimate.

    The state at ``t`` carries the change that produced it (``t-1 -> t``).  The
    world model, applied once to that state, predicts the *next* state; its
    temporal block is the change that will produce ``t+1``, i.e. the current
    velocity.  Copying that block back gives the planner a current-frame
    estimate without any task-specific dynamics.
    """

    def __init__(self, env, world, lag, base_dim):
        super().__init__(env)
        self.world = world
        self.lag = int(lag)
        self.base_dim = int(base_dim)
        self.recent = [0.0] * (self.lag + 1)

    def _combine(self, base, previous):
        history = np.asarray([0.0] + self.recent[:self.lag], dtype=float)[None]
        prediction = self.world.predict(
            np.asarray(base, dtype=float)[None], history,
        )[0]
        out = np.asarray(base, dtype=float).copy()
        out[self.base_dim:] = prediction[self.base_dim:]
        return out.astype(np.float32)

    def step(self, action):
        self.recent = [float(action)] + self.recent[:-1]
        return super().step(action)


class DelayedAction(_View):
    """Apply the action chosen one frame earlier (deployment pipeline delay)."""

    def __init__(self, env):
        super().__init__(env)
        self.pending = None

    def _combine(self, base, previous):
        return base

    def step(self, action):
        applied = 0 if self.pending is None else self.pending
        self.pending = int(action)
        return self.env.step(applied)


class LaggedOracleConst(_View):
    """Lagged true velocities plus the constant coordinate (timing control)."""

    def __init__(self, env):
        super().__init__(env)
        self.stored = None

    def _combine(self, base, previous):
        state = self.stored if self.stored is not None else np.zeros(4)
        state = np.asarray(state, dtype=float).reshape(-1)
        return np.concatenate(
            [base, state[[1, 3]], np.asarray([50.0])]
        ).astype(np.float32)

    def _after(self, base, previous):
        state = getattr(self.env, "state", None)
        if state is not None:
            self.stored = np.asarray(state, dtype=float).reshape(-1).copy()


class OracleNoisy(_View):
    """Current velocities plus Gaussian noise matched to one-frame drift."""

    def __init__(self, env, sigma=0.2, seed=0):
        super().__init__(env)
        self.sigma = float(sigma)
        self.rng = np.random.RandomState(int(seed))

    def _combine(self, base, previous):
        state = np.asarray(getattr(self.env, "state", np.zeros(4)), dtype=float)
        velocity = state[[1, 3]] + self.rng.normal(
            0.0, self.sigma, size=2,
        )
        return np.concatenate([base, velocity]).astype(np.float32)


class LaggedOracleInit(_View):
    """Lagged true velocities, but the current one on the first frame."""

    def __init__(self, env):
        super().__init__(env)
        self.stored = None

    def _combine(self, base, previous):
        state = self.stored
        if state is None:
            state = getattr(self.env, "state", np.zeros(4))
        state = np.asarray(state, dtype=float).reshape(-1)
        return np.concatenate([base, state[[1, 3]]]).astype(np.float32)

    def _after(self, base, previous):
        state = getattr(self.env, "state", None)
        if state is not None:
            self.stored = np.asarray(state, dtype=float).reshape(-1).copy()


class OracleAppend(_View):
    """Append the true velocities as extra observation dimensions (diagnostic)."""

    def _combine(self, base, previous):
        state = np.asarray(getattr(self.env, "state", np.zeros(4)), dtype=float)
        return np.concatenate([base, state[[1, 3]]]).astype(np.float32)


class ZeroMemory(_View):
    """Zero the trailing live-memory block, keep the base observation."""

    def __init__(self, env, base_dim):
        super().__init__(env)
        self.base_dim = int(base_dim)

    def _combine(self, base, previous):
        out = np.asarray(base, dtype=np.float32).copy()
        out[self.base_dim:] = 0.0
        return out


class OracleMemory(_View):
    """Write the true velocities into the trailing memory block (diagnostic)."""

    def __init__(self, env, base_dim, slots=(0, 1)):
        super().__init__(env)
        self.base_dim = int(base_dim)
        self.slots = slots

    def _combine(self, base, previous):
        out = np.asarray(base, dtype=np.float32).copy()
        out[self.base_dim:] = 0.0
        state = getattr(self.env, "state", None)
        if state is not None:
            state = np.asarray(state, dtype=np.float64).reshape(-1)
            for slot, value in zip(self.slots, (state[1], state[3])):
                out[self.base_dim + slot] = float(value)
        return out


def _make_base(name, lag, cap):
    if name == "cartpole_pomdp":
        from cartpole_env import make_cartpole_factory
        return make_cartpole_factory(lag=lag, cap=cap, partial=True)
    if name == "cartpole":
        from cartpole_env import make_cartpole_factory
        return make_cartpole_factory(lag=lag, cap=cap)
    if name == "memory":
        from memory_env import make_memory_factory
        return make_memory_factory(cues=4, delay=3, lag=lag, cap=cap)
    raise ValueError(name)


def _wrap(base, builder):
    def factory(seed, spacing=None, gravity=None, flap=None, speed=None):
        return builder(base(seed))
    return factory


def live_factory(base, nodes, threshold):
    return _wrap(base, lambda env: LiveStageMemoryEnvWrapper(
        env, recent_nodes=nodes, threshold=threshold,
    ))


def _evaluate(world, agent, factory, eval_seeds, lag, cap, horizon,
              decision, metric, kwargs):
    values = []
    for eval_seed in eval_seeds:
        metrics = {}
        value = evaluate(
            seed=0, world=world, agent=agent, cap=cap, horizon=horizon,
            lag=lag, env_seed=int(eval_seed) * 10000, decision=decision,
            metrics_out=metrics, env_factory=factory, **kwargs,
        )
        if metric == "frames":
            values.append(float(value[0] if isinstance(value, tuple) else value))
        else:
            values.append(float(metrics.get(metric, 0)))
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="cartpole_pomdp", choices=sorted(TASKS))
    parser.add_argument("--seeds", default="100,101,103")
    parser.add_argument("--eval-seeds", default="200-209")
    parser.add_argument("--steps", type=int, default=0)
    parser.add_argument("--cap", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=0)
    parser.add_argument("--lag", type=int, default=-1)
    parser.add_argument("--threshold", type=float, default=2.0)
    parser.add_argument("--nodes", type=int, default=2)
    parser.add_argument("--only", default="",
                        help="comma-separated adapters to run")
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    spec = TASKS[args.env]
    steps = args.steps or spec["steps"]
    cap = args.cap or spec["cap"]
    horizon = args.horizon or spec["horizon"]
    lag = spec["lag"] if args.lag < 0 else args.lag
    metric = spec["metric"]

    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if "-" in args.eval_seeds:
        low, high = args.eval_seeds.split("-")
        eval_seeds = list(range(int(low), int(high) + 1))
    else:
        eval_seeds = [int(v) for v in args.eval_seeds.split(",") if v.strip()]

    base = _make_base(args.env, lag, cap)
    live = live_factory(base, args.nodes, args.threshold)
    factories = {
        "live": live,
        "delta": _wrap(base, DeltaView),
        "history": _wrap(base, HistoryView),
        "scaled_delta": _wrap(base, ScaledDeltaView),
        "delta_gain": _wrap(base, GainDeltaView),
        "filtered_delta": _wrap(base, FilteredDeltaView),
        "ema_velocity": _wrap(base, EmaVelocityView),
        "extrap_delta": _wrap(base, ExtrapolatedDeltaView),
        "aligned_delta": _wrap(base, AlignedDeltaView),
    }
    if spec["oracle"]:
        factories["oracle_append"] = _wrap(base, OracleAppend)
        factories["oracle_lagged"] = _wrap(base, LaggedOracleAppend)
        factories["oracle_laginit"] = _wrap(base, LaggedOracleInit)
        factories["oracle_noisy"] = _wrap(base, OracleNoisy)
        factories["oracle_const"] = _wrap(base, OracleConstAppend)
        factories["delta_xy"] = _wrap(base, GainDeltaXY)
    if args.only:
        wanted = [name for name in args.only.split(",") if name.strip()]
        factories = {name: factories[name] for name in wanted}

    report = {}
    for name, factory in factories.items():
        rows = []
        for seed in seeds:
            world, agent = fit(
                int(seed), steps=steps, coverage=0.1, max_nodes=5000,
                epochs=5, lag=lag, env_factory=factory, **spec["fit_kwargs"],
            )
            variants = {"natural": factory}
            if name == "oracle_append":
                variants["lagged"] = _wrap(base, LaggedOracleAppend)
                def delayed(seed, spacing=None, gravity=None, flap=None,
                            speed=None, _factory=factory):
                    return DelayedAction(_factory(seed))

                variants["delayed"] = delayed
            if name == "oracle_const":
                variants["lagged_const"] = _wrap(base, LaggedOracleConst)
            if name == "delta":
                def observer(seed, spacing=None, gravity=None, flap=None,
                             speed=None, _factory=factory, _world=world,
                             _lag=lag):
                    inner = _factory(seed)
                    dim = int(np.asarray(inner.env.obs()).size)
                    return ObserverView(inner, _world, _lag, dim)

                variants["observer"] = observer
            if name == "live":
                def zeroed(seed, spacing=None, gravity=None, flap=None,
                           speed=None, _natural=live):
                    inner = _natural(seed)
                    return ZeroMemory(inner, inner._memory.obs_dim)

                variants = {"natural": live, "zeroed": zeroed}
                if spec["oracle"]:
                    def oracle(seed, spacing=None, gravity=None, flap=None,
                               speed=None, _natural=live):
                        inner = _natural(seed)
                        return OracleMemory(inner, inner._memory.obs_dim)

                    variants["oracle"] = oracle
            scores = {}
            for variant, eval_factory in variants.items():
                values = _evaluate(
                    world, agent, eval_factory, eval_seeds, lag, cap, horizon,
                    spec["decision"], metric, spec["eval_kwargs"],
                )
                scores[variant] = values
                print("%-12s seed=%d %-8s %s=%7.2f  %s"
                      % (name, seed, variant, metric,
                         float(np.mean(values)),
                         [round(v, 1) for v in values[:5]]), flush=True)
            rows.append(scores)
        report[name] = {
            variant: [round(float(np.mean(row[variant])), 2) for row in rows]
            for variant in rows[0]
        }
        report[name]["mean"] = {
            variant: round(
                float(np.mean([np.mean(row[variant]) for row in rows])), 2,
            )
            for variant in rows[0]
        }
        print("SUMMARY %s %s"
              % (name, json.dumps(report[name]["mean"])), flush=True)

    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("report -> %s" % args.json)


if __name__ == "__main__":
    main()
