"""Test shared fixed-origin observation forecasting on delayed control data."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from eval_future_observation_training import HORIZONS, ROOT, emit, np
from cartpole_env import DelayedCartPole
from learnable_ssm_policy import LearnableStateSpacePolicy, future_origin_interval, future_readout_gradient

STEPS = 16
STREAMS = 64
UPDATES = 400
ENVIRONMENTS = {
    "matched": {"lag": 2},
    "changed_physics": {"lag": 2, "gravity": 12.0, "masspole": 0.15},
    "changed_delay": {"lag": 4},
}


def collect(seed, count, **physics):
    """Collect action/observation windows without crossing episode boundaries."""
    rng = np.random.default_rng(seed)
    observations, actions = [], []
    width = STEPS + max(HORIZONS)
    episode = 0
    while len(observations) < count:
        env = DelayedCartPole(seed=seed + episode, **physics)
        episode += 1
        obs = [env.obs()]
        issued = []
        # Log behavior actions using only the original observation/action interface.
        for _ in range(80):
            action = int(rng.integers(2))
            ob, _, done = env.step(action)
            obs.append(ob)
            issued.append(action)
            if done:
                break
        for start in range(0, len(obs) - width + 1, width):
            observations.append(obs[start:start + width])
            actions.append(issued[start:start + STEPS])
            if len(observations) == count:
                break
    return np.asarray(observations, dtype=np.float32), np.asarray(actions, dtype=np.int32)


def prepare(data, center, scale):
    observations, actions = data
    normalized = ((observations - center) / scale).transpose(1, 0, 2)
    inputs = np.concatenate((normalized[:STEPS], np.eye(2, dtype=np.float32)[actions.T]), axis=-1)
    # The recurrent core uses a common minimum input width of eight.
    return np.pad(inputs, ((0, 0), (0, 0), (0, 8 - inputs.shape[-1]))), normalized


def new_model(width, seed, *, input_width=8, future_width=None):
    model = LearnableStateSpacePolicy(2, embed_dim=input_width, hidden_dim=48, num_layers=2,
                                     lr=0.002, use_gpu=False, seed=seed)
    model.init_params()
    model.W_out_ = np.zeros((model.hidden_dim, width), dtype=np.float32)
    model.W_future_ = np.zeros((model.hidden_dim, future_width or width * len(HORIZONS)), dtype=np.float32)
    return model


def forward(model, inputs):
    zeros = np.zeros((inputs.shape[1], model.hidden_dim), dtype=np.float32)
    layer = model._cpu_gru_layer_fwd
    first, _, c1 = layer(inputs, model.W_x_, model.b_x_, model.U_s_, model.b_s_, zeros)
    second, _, c2 = layer(first, model.W_x2_, model.b_x2_, model.U_s2_, model.b_s2_, zeros)
    return first + second, first, c1, c2


def fit(inputs, targets, update_state, updates, weight, seed, *, future_targets=None):
    steps, streams, input_width = inputs.shape
    batch = min(streams, STREAMS)
    future_width = future_targets.shape[-1] if future_targets is not None else None
    model = new_model(targets.shape[-1], seed, input_width=input_width, future_width=future_width)
    rng = np.random.default_rng(27)
    for step in range(updates):
        subset = rng.choice(streams, size=batch, replace=False)
        x = inputs[:, subset]
        states, first, c1, c2 = forward(model, x)
        observed = targets[:, subset]
        flat = states.reshape(-1, model.hidden_dim)
        one = observed[1:steps + 1].reshape(len(flat), -1)
        d_main, d_flat = future_readout_gradient(flat, model.W_out_, one, 1.0, update_state=True)
        start, count = future_origin_interval(steps, 8, step)
        if future_targets is None:
            future = np.concatenate([observed[start + h:start + h + count] for h in HORIZONS], axis=-1)
        else:
            future = future_targets[start:start + count, subset]
        future = future.reshape(count * batch, -1)
        section = slice(start * batch, (start + count) * batch)
        d_future, d_memory = future_readout_gradient(
            flat[section], model.W_future_, future, weight, update_state=update_state,
        )
        if d_memory is not None:
            d_flat[section] += d_memory
        d_state = d_flat.reshape(states.shape)
        layer_bwd = model._cpu_gru_layer_bwd
        d_first, *d_layer2 = layer_bwd(first, d_state, model.W_x2_, model.U_s2_, model.b_s2_, c2)
        _, *d_layer1 = layer_bwd(x, d_state + d_first, model.W_x_, model.U_s_, model.b_s_, c1)
        names = ("W_x", "b_x", "U_s", "b_s", "W_x2", "b_x2", "U_s2", "b_s2", "W_out", "W_future")
        model._adam_t += 1
        lr = model._lr_for_step(model._adam_t, updates)
        for name, grad in zip(names, (*d_layer1, *d_layer2, d_main, d_future)):
            model._adam_step_cpu(name, getattr(model, f"{name}_"), grad, lr)
    return model


def evaluate(model, inputs, targets):
    states, *_ = forward(model, inputs)
    preds = states @ model.W_out_
    errors = (preds - targets[1:STEPS + 1]) ** 2
    result = {"one_step_mse": float(errors.mean()), "one_step_mse_by_obs": errors.mean(axis=(0, 1)).tolist()}
    shifted = (states @ model.W_future_).reshape(*states.shape[:2], len(HORIZONS), targets.shape[-1])
    for i, h in enumerate(HORIZONS):
        errors = (shifted[:, :, i] - targets[h:STEPS + h]) ** 2
        result[f"mse_h{h}"] = float(errors.mean())
        result[f"mse_h{h}_by_obs"] = errors.mean(axis=(0, 1)).tolist()
    lengths = {"full": STEPS, "last4": 4, "last1": 1}
    result["same_origin_next_mse"] = {
        key: float(((forward(model, inputs[-length:])[0][-1] @ model.W_out_ - targets[STEPS]) ** 2).mean())
        for key, length in lengths.items()
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/ssm_training_check/future_observation_control.json")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--weight", type=float, default=0.2)
    parser.add_argument("--model-seed", type=int, default=514)
    args = parser.parse_args()
    if not np.isfinite(args.weight) or args.weight <= 0:
        parser.error("--weight must be finite and positive")
    train = collect(613, 128 if args.smoke else 2048, **ENVIRONMENTS["matched"])
    center = train[0].mean(axis=(0, 1))
    scale = train[0].std(axis=(0, 1)).clip(1e-5)
    x, y = prepare(train, center, scale)
    dev = {name: prepare(collect(100_613, 16 if args.smoke else 384, **physics), center, scale)
           for name, physics in ENVIRONMENTS.items()}
    result = {"train_windows": len(train[0]), "updates": 4 if args.smoke else UPDATES,
              "weight": args.weight, "model_seed": args.model_seed, "arms": {}}
    for name, update_state in (("probe", False), ("state", True)):
        start = perf_counter()
        model = fit(x, y, update_state, result["updates"], args.weight, args.model_seed)
        metrics = {name: evaluate(model, *data) for name, data in dev.items()}
        result["arms"][name] = metrics
        emit("CONTROL", {"arm": name, "seconds": round(perf_counter() - start, 2), **metrics})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
