"""Train one next-token arm and one layer-2 interval arm on the same 4M tokens.

The shared 0.5 interval checkpoint is the existing full-state run. Next-token
gradients update every group in all three arms. Only the interval gradient is
restricted, and only to the second recurrent layer.
"""

import gzip
import json
import pickle

from diagnose_future_observation_history import (
    DIMENSION, HORIZONS, PENALTY, STEPS, SUMMARY, fit_logits, load_pickle, projection, split_inputs,
)
from diagnose_stage_baselines import block_interval, np
from diagnose_stage_residual import log_loss
from eval_future_observation_targets import LENGTH, TRAIN_OFFSET, normalization
from eval_future_observation_training import (
    CHECKPOINT, ROOT, SOURCE, StructuralSubstrateBundle,
    encode, frozen_features, readout_states, run_fit,
)
from eval_multiscale_stage_16m import BASE


OUT = BASE / "future_gradient_scope"
SHARED = BASE / "future_observation_target_weights_4m/window_w05.pkl.gz"
WINDOWS = {"early": 247_400_000, "later": 249_200_000}
BLOCKS = 128
TOP = 8


def parity():
    """One tiny step must agree on CPU and GPU when the interval gradient stays in layer 2."""
    from learnable_ssm_policy import LearnableStateSpacePolicy
    rng = np.random.default_rng(3)
    features = rng.normal(size=(12, 3)).astype(np.float32)
    tokens = rng.integers(1, 12, size=(4, 18), dtype=np.int32)
    common = dict(vocab_size=12, embed_dim=6, hidden_dim=8, num_layers=2, fw_dim=8, fw_heads=2,
                  fw_slow_heads=1, seed=5)
    cpu = LearnableStateSpacePolicy(**common, use_gpu=False)
    gpu = LearnableStateSpacePolicy(**common, use_gpu=True)
    for model in (cpu, gpu):
        model.init_params()
        model.configure_future_observation_loss(
            features, horizons=(4,), span_starts=(1,), weight=0.5, positions_per_window=2,
            update_state=True, state_scope="layer2",
        )
    head = np.random.default_rng(9).normal(size=cpu.W_future_.shape).astype(np.float32) * np.float32(0.1)
    cpu.W_future_ = head.copy()
    gpu.W_future_ = head.copy()
    before = {name: getattr(cpu, f"{name}_").copy() for name in ("W_x", "W_x2", "W_k")}
    incoming = np.ascontiguousarray(tokens[:, :8].T)
    target = np.ascontiguousarray(tokens[:, 1:9].T)
    future = cpu._future_targets(tokens, 0, 8, 0)
    token_only = LearnableStateSpacePolicy(**common, use_gpu=False)
    token_only.init_params()
    for name in before:
        getattr(token_only, f"{name}_")[...] = before[name]
    token_only._cpu_bptt_step(incoming, target, future=None)
    cpu._cpu_bptt_step(incoming, target, future=future)
    np.testing.assert_allclose(cpu.W_x_, token_only.W_x_, atol=1e-6, rtol=0)
    np.testing.assert_allclose(cpu.W_k_, token_only.W_k_, atol=1e-6, rtol=0)
    if np.allclose(cpu.W_x2_, token_only.W_x2_):
        raise RuntimeError("interval gradient did not reach layer 2")
    if gpu._ensure_gpu_trainer(4, 8):
        gpu._gpu_bptt_step(incoming, target, reset_hidden=True, future=future)
        gpu._sync_weights_from_gpu()
        for name in before:
            np.testing.assert_allclose(getattr(cpu, f"{name}_"), getattr(gpu, f"{name}_"), atol=5e-4, rtol=0)
        gpu.close_gpu()
    if np.array_equal(cpu.W_x2_, before["W_x2"]):
        raise RuntimeError("layer2 did not receive the combined update")


def score(model, states, ids):
    valid = np.flatnonzero(ids > 0)
    losses = np.empty(len(valid))
    hits = np.empty(len(valid))
    for low in range(0, len(valid), 256):
        part = valid[low:low + 256]
        logits = states[part] @ model.W_out_ + model.b_out_
        logits[:, 0] = -np.inf
        chosen = ids[part]
        losses[low:low + len(part)] = log_loss(logits, chosen)
        target_logit = logits[np.arange(len(part)), chosen]
        hits[low:low + len(part)] = (logits > target_logit[:, None]).sum(axis=1) < TOP
    return losses, hits


def main():
    print("PARITY", flush=True)
    parity()
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    corpus = ROOT.parent / "data/wiki_zhihu/corpus.txt"
    tokens = encode(corpus, bundle, TRAIN_OFFSET, LENGTH)
    chunks = bundle.chunk_memory.match_stream_chunks(tokens)
    with gzip.open(SOURCE, "rb") as stream:
        features = frozen_features(pickle.load(stream).E_)
    spans = ((1, 16), (17, 32))
    center, scale = normalization(tokens, features, spans)
    OUT.mkdir(parents=True, exist_ok=True)
    print("FIT next", flush=True)
    with gzip.open(SOURCE, "rb") as stream:
        token_model = pickle.load(stream)
    token_model.close_gpu()
    trained_before = int(token_model.total_tokens_trained)
    token_model._adam_t = 0
    token_model.bptt_len, token_model.batch_streams = 96, 256
    token_model.lr, token_model.min_lr_ratio = 0.0004, 0.25
    if not token_model._ensure_gpu_trainer(token_model.batch_streams, token_model.bptt_len):
        raise RuntimeError("next-token training requires the OpenCL backend")
    token_model.ingest_chunk(tokens, chunk_ids=chunks, log_every=50)
    token_model.close_gpu()
    token_fit = {"steps": token_model._adam_t,
                 "positions": int(token_model.total_tokens_trained) - trained_before,
                 "last_next_loss": token_model.last_loss_, "backend": token_model.train_backend}
    print("FIT layer2", flush=True)
    layer_model, layer_fit = run_fit(
        SOURCE, tokens, chunks, features, True, False, 0.5,
        horizons=(16, 32), span_starts=(1, 17), target_normalization=(center, scale),
        state_scope="layer2",
    )
    with gzip.open(SHARED, "rb") as stream:
        shared_model = pickle.load(stream)
    models = {"next": token_model, "shared": shared_model, "layer2": layer_model}
    for name, model in models.items():
        with gzip.open(OUT / f"{name}.pkl.gz", "wb", compresslevel=1) as stream:
            pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
    summary = load_pickle(SUMMARY)
    embeddings = bundle.stage_model.feature_map.embeddings_
    splits = {name: split_inputs(bundle, offset, embeddings, summary[0]) for name, offset in WINDOWS.items()}
    report = {
        "train_offset": TRAIN_OFFSET, "train_chars": LENGTH, "weight": 0.5,
        "interval_scope": "second recurrent layer; confirmed by the frozen second-layer history readout",
        "windows": WINDOWS, "next_fit": token_fit, "layer2_fit": layer_fit,
        "shared_checkpoint": str(SHARED), "evaluation": {},
    }
    stored = {arm: {} for arm in models}
    for arm, model in models.items():
        model.close_gpu()
        model.reset_state()
        for window, data in splits.items():
            stored[arm][window] = {}
            for history in ("full", "short"):
                print("STATE", arm, window, history, flush=True)
                rows = []
                tokens_in, chunk_in, ends = data[history]
                for low in range(0, len(tokens_in), 32):
                    part = slice(low, low + 32)
                    states = readout_states(model, tokens_in[part], chunk_in[part])[:, ends]
                    rows.append(states.reshape(-1, model.hidden_dim).copy())
                stored[arm][window][history] = np.concatenate(rows)
    for window, data in splits.items():
        valid = data["next"] > 0
        blocks = data["block"][valid]
        entry = {}
        for arm, histories in stored.items():
            full_nll, full_hit = score(models[arm], histories[window]["full"], data["next"])
            short_nll, short_hit = score(models[arm], histories[window]["short"], data["next"])
            entry[arm] = {
                "full_nll": block_interval(full_nll, blocks),
                "short_nll": block_interval(short_nll, blocks),
                "full_top8": block_interval(full_hit, blocks),
                "short_top8": block_interval(short_hit, blocks),
                "full_minus_short_nll": block_interval(full_nll - short_nll, blocks),
                "full_minus_short_top8": block_interval(full_hit - short_hit, blocks),
            }
        for trial in ("shared", "layer2"):
            for history in ("full", "short"):
                base_nll, base_hit = score(models["next"], stored["next"][window][history], data["next"])
                trial_nll, trial_hit = score(models[trial], stored[trial][window][history], data["next"])
                entry[f"next_minus_{trial}_{history}_nll"] = block_interval(base_nll - trial_nll, blocks)
                entry[f"{trial}_minus_next_{history}_top8"] = block_interval(trial_hit - base_hit, blocks)
        report["evaluation"][window] = entry
        print(window, json.dumps(entry), flush=True)
    readout = summary[1]["leaf"]
    fields, strength = summary[2]["leaf"]
    horizon = HORIZONS[1]
    priors, targets = {}, {}
    for name, data in splits.items():
        raw = data["target"][("exit", horizon)]
        targets[name] = np.where(raw == summary[0].n_leaves, readout.stay, raw)
        priors[name] = np.log(np.maximum(readout.probabilities(
            data["key"], horizon, fields=fields, strength=strength), 1e-12))
    report["stage_exit_32"] = {"fit": "early", "held": "later", "dimension": DIMENSION,
                               "penalty": PENALTY, "steps": STEPS}
    for arm, histories in stored.items():
        report["stage_exit_32"][arm] = {}
        for history in ("full", "short"):
            projected = projection(histories["early"][history], {
                "fit": histories["early"][history], "held": histories["later"][history],
            })
            loss = fit_logits(
                projected,
                {"fit": priors["early"], "held": priors["later"]},
                {"fit": targets["early"], "held": targets["later"]},
            )["held"]
            report["stage_exit_32"][arm][history] = block_interval(loss, splits["later"]["block"])
    OUT.joinpath("summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("WROTE", OUT / "summary.json", flush=True)


if __name__ == "__main__":
    main()
