"""Check frozen 16-step exit distributions on matched text candidates."""

import gzip
import json
import pickle

from diagnose_rollout_context import start_episode
from diagnose_stage_baselines import (
    CHECKPOINT, CORPUS, COUNT, MODEL_160, OUT, SUMMARY, WIDTH,
    StructuralSubstrateBundle, block_interval, commit_symbol, encode, gather, np, read_slice,
)
from diagnose_stage_residual import checkpoints, design, log_loss, projection


HORIZON = 16
TRAIN_OFFSET = 251_000_000
OFFSET = 253_000_000
FIT_BLOCKS = 64
EVAL_BLOCKS = 64
POSITION_INDICES = (7, 12, 17, 22)
BUDGET = 8
DIMENSION = 8
PENALTY = 0.01
STEPS = 16


def residual(train, check, prior, target):
    paired = {"fit": train, **check}
    features = projection(train, paired)
    fit = design(features.pop("fit"), DIMENSION)
    coef = next(weight for step, weight in checkpoints(fit, prior, target, PENALTY)
                if step == STEPS)
    return {key: design(rows, DIMENSION) @ coef for key, rows in features.items()}


def probabilities(logits):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    scores = np.exp(shifted)
    return scores / scores.sum(axis=-1, keepdims=True)


def prior_targets(readout, summary, fields, strength, keys, target):
    prior = readout.probabilities(keys, HORIZON, fields=fields, strength=strength)
    target = np.where(target < summary.n_leaves, target, readout.stay)
    return np.log(np.maximum(prior.astype(np.float64), 1e-12)), target


def evaluation_rows(bundle, blocks, block_ids, embeddings, summary, readout):
    rows = []
    for index in block_ids:
        tokens = blocks[index]
        state = summary.summarize(embeddings[tokens][None])
        keys = state.keys(summary.n_leaves, summary.n_older)[0]
        needed = HORIZON // summary.stride
        first_end = int(state.ends[POSITION_INDICES[0]])
        history = tokens[:first_end + 1].tolist()
        ctrl, slow = start_episode(bundle, history)
        for pos in POSITION_INDICES:
            end = int(state.ends[pos])
            for token in tokens[len(history):end + 1]:
                bundle.temp_memory.observe(int(token), source="external")
                slow = bundle.class_policy.update_slow_state(slow, int(token))
                history.append(int(token))
            actions, _, _ = ctrl.decide_distribution(history[-8:], slow, k=BUDGET)
            future = state.leaf[0, pos + 1:pos + 1 + needed]
            changed = future[future != state.leaf[0, pos]]
            target = int(changed[0]) if len(changed) else readout.stay
            true = int(tokens[end + 1])
            if true != 0 and actions:
                rows.append((int(index), end, tuple(map(int, actions)), true, keys[pos], target))
    return rows


def same_state(left, right):
    if left.steps != right.steps:
        return False
    for name in ("s", "s2", "s3", "M", "M_anchor", "r_hat", "q_last", "s_anchor", "slow_anchor_w", "z_ema_top"):
        a, b = getattr(left, name), getattr(right, name)
        if (a is None) != (b is None):
            return False
        if a is not None and not np.array_equal(a, b):
            return False
    return True


def features(model, blocks, rows, chunk_memory):
    previous_block = None
    state_rows, action_rows, factual, start = [], [], [], 0
    recent, checked, matched = [], 0, 0
    for index, end, actions, truth, _, _ in rows:
        if index != previous_block:
            model.state = model._make_zero_state()
            previous_block, start, recent = index, 0, []
        for token in blocks[index, start:end + 1]:
            commit_symbol(model, int(token), recent, chunk_memory)
        start = end + 1
        parent = model.state
        before = model._effective_readout_vec(parent, self_mode=False).copy()
        state_rows.append(before)
        ordered = list(dict.fromkeys((*actions, truth)))
        chunks = [int(chunk_memory.committed_chunk_id(recent + [int(action)])) for action in ordered]
        trial_states = [model.fork_step(parent, int(action), chunk_id=chunk) for action, chunk in zip(ordered, chunks)]
        trial = [model._effective_readout_vec(state, self_mode=False).copy() for state in trial_states]
        truth_at = ordered.index(truth)
        model.state = parent.copy()
        commit_symbol(model, truth, recent, chunk_memory)
        if not same_state(trial_states[truth_at], model.state):
            raise RuntimeError(f"fork commit diverged at block {index} end {end}")
        recent.pop()
        checked += 1
        matched += int(chunks[truth_at] != 0)
        model.state = parent
        factual.append(trial[truth_at])
        action_rows.extend(trial[:len(actions)])
    return np.stack(state_rows), np.stack(action_rows), np.stack(factual), {"checked_commits": checked, "nonzero_true_chunks": matched}


def compare(model, train, train_prior, train_target, blocks, rows, prior, target, chunk_memory):
    before, branches, actual, check = features(model, blocks, rows, chunk_memory)
    state_logits = prior + residual(train["state"], {"state": before}, train_prior, train_target)["state"]
    acted = residual(train["acted"], {"branch": branches, "true": actual}, train_prior, train_target)
    true_logits = prior + acted["true"]
    groups = np.cumsum([0, *(len(row[2]) for row in rows)])
    block_ids = np.asarray([row[0] for row in rows])
    distances, mismatches, ids = [], [], []
    for i, row in enumerate(rows):
        actions, truth = row[2], row[3]
        predicted = probabilities(prior[i] + acted["branch"][groups[i]:groups[i + 1]])
        local = predicted[0]
        distances.extend(np.abs(predicted[1:] - local).sum(axis=1))
        if truth in actions and len(actions) > 1:
            factual = -np.log(max(predicted[actions.index(truth), target[i]], 1e-12))
            other = [-np.log(max(p[target[i]], 1e-12))
                     for a, p in zip(actions, predicted) if a != truth]
            mismatches.append(float(np.mean(other) - factual))
            ids.append(block_ids[i])
    state_loss = log_loss(state_logits, target)
    truth_loss = log_loss(true_logits, target)
    return {
        "state_nll": block_interval(state_loss, block_ids),
        "action_nll": block_interval(truth_loss, block_ids),
        "action_gain": block_interval(state_loss - truth_loss, block_ids),
        "gain_over_summary": block_interval(log_loss(prior, target) - truth_loss, block_ids),
        "branch_comparisons_against_local_top": len(distances),
        "mean_l1_to_local_top": float(np.mean(distances)),
        "share_l1_over_0_01": float(np.mean(np.asarray(distances) > 0.01)),
        "matched_real_action_vs_other_candidate_gain": block_interval(mismatches, ids),
        "commit_matches_fork": check,
    }


def main():
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    with gzip.open(MODEL_160, "rb") as stream:
        large = pickle.load(stream)
    with gzip.open(SUMMARY, "rb") as stream:
        summary, readouts, settings = pickle.load(stream)
    readout = readouts["leaf"]
    fields, strength = settings["leaf"]
    embeddings = bundle.stage_model.feature_map.embeddings_
    training = encode(bundle, read_slice(CORPUS, TRAIN_OFFSET, COUNT))
    fit_indices = np.linspace(1, len(training) // WIDTH - 2, FIT_BLOCKS, dtype=int)
    evaluation = encode(bundle, read_slice(CORPUS, OFFSET, COUNT)).reshape(-1, WIDTH)
    eval_indices = np.linspace(1, len(evaluation) - 2, EVAL_BLOCKS, dtype=int)
    rows = evaluation_rows(bundle, evaluation, eval_indices, embeddings, summary, readout)
    log_prior, targets = prior_targets(
        readout, summary, fields, strength, np.stack([row[4] for row in rows]),
        np.asarray([row[5] for row in rows]),
    )
    report = {
        "fit_offset": TRAIN_OFFSET,
        "eval_offset": OFFSET,
        "horizon": HORIZON,
        "dimension": DIMENSION,
        "penalty": PENALTY,
        "steps": STEPS,
        "origins": len(rows),
        "real_action_in_pool": sum(row[3] in row[2] for row in rows),
        "chunk_input": "committed_chunk_id on the same recent suffix as controller observe",
        "fit_before_eval": TRAIN_OFFSET + COUNT <= OFFSET,
        "models": {},
    }
    for name, model in (("64M", bundle.stateful_policy), ("160M", large)):
        print("FIT AND FORK", name, flush=True)
        fit = gather(model, training, embeddings, summary, fit_indices, bundle.chunk_memory)
        fit_prior, fit_targets = prior_targets(
            readout, summary, fields, strength, fit["key"], fit["exit"][HORIZON],
        )
        report["models"][name] = compare(
            model, fit, fit_prior, fit_targets, evaluation, rows, log_prior, targets, bundle.chunk_memory,
        )
        print(name, json.dumps(report["models"][name]), flush=True)
    path = OUT / "stage_candidate_fork.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
