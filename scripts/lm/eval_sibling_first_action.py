"""Compare long-range signals on identical observed prefixes and real candidates."""

import argparse
import gzip
import json
import pickle

from diagnose_rollout_context import decode, sample, start_episode
from diagnose_sibling_value import (
    CORPUS, DECIDE, DEVELOPMENT, EVAL_CHARS, OUT, READOUT, STAGE, STRIDE, WIDTH,
    StructuralSubstrateBundle, CHECKPOINT, encode, fit_window, np, read_slice, readout_tables,
)
from eval_stage_exit_shadow import MAX_WINDOW, OUT as EXIT_OUT, outcomes
from eval_stage_summary_shadow import OUT as SUMMARY_OUT, observations, records
from eval_sibling_continuation import HORIZON, WEIGHT
from multiscale_stage_model import stage_descriptors


K = 8
ORIGINS = 96
PREFIX_END = 127
SUFFIX = 32
ROLLOUT_STEPS = 24


def fit_exit_values(raw, embeddings, summarizer, parent, readout, tables):
    """Fit continuation values after a first exit or after the observed stay window."""
    shape = (int(parent.max()) + 1, readout.unknown + 1)
    counts = np.zeros(shape)
    totals = np.zeros(shape)
    pair, pair_totals, marginal = tables
    first = (summarizer.history_size - summarizer.window) // STRIDE
    ids = raw[READOUT:]
    ids = ids[:len(ids) // WIDTH * WIDTH]
    for blocks in np.array_split(ids.reshape(-1, WIDTH), 64):
        summary = summarizer.summarize(embeddings[blocks])
        origins = summary.ends[first:-(MAX_WINDOW // STRIDE)]
        source, _, dest, duration, event = outcomes(parent[summary.leaf[:, first:]])
        label = readout.outcome(dest, duration, event, HORIZON)
        end = origins[None, :] + np.minimum(duration, HORIZON).reshape(len(blocks), -1)
        prev, nxt = blocks[:, :-1], blocks[:, 1:]
        feedback = np.log((pair[prev, nxt] + 16.0 * marginal[nxt]) / (pair_totals[prev] + 16.0))
        cumulative = np.pad(np.cumsum(feedback, axis=1), ((0, 0), (1, 0)))
        future = (np.take_along_axis(cumulative, end + SUFFIX, axis=1)
                  - np.take_along_axis(cumulative, end, axis=1)) / SUFFIX
        np.add.at(counts, (source, label), 1)
        np.add.at(totals, (source, label), future.ravel())
    mean = totals.sum(axis=1, keepdims=True) / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    values = (totals - counts * mean) / (counts + 32.0)
    values[:, readout.unknown] = 0
    return values


def endpoint_features(bundle, embeddings, actions):
    model = bundle.stateful_policy
    states = [model.fork_step(model.state, action, is_self=True) for action in actions]
    paths = [list(actions)]
    for _ in range(HORIZON - 1):
        maps, _ = model.predict_batch_with_pmi(states, k=4, self_mode=True, need_pmi=False)
        step = [next(iter(sorted((s for s in scores if s > 0), key=scores.get, reverse=True)), 1)
                for scores in maps]
        paths.append(step)
        states = [model.fork_step(state, token, is_self=True) for state, token in zip(states, step)]
    _, _, features = stage_descriptors(embeddings[np.asarray(paths).T], stride=STRIDE)
    return features[:, 0]


def suffix_feedback(model, prefix, suffix):
    """Evaluate the same observed suffix with full and reset 32-token histories."""
    states = [model._make_zero_state(), model._make_zero_state()]
    for s, context in enumerate((prefix, prefix[-32:])):
        for token in context:
            states[s] = model._step_state_inplace(states[s], int(token))
    total = np.zeros(2)
    count = 0
    for token in suffix:
        if token:
            vectors = np.stack([model._effective_readout_vec(state, self_mode=False) for state in states])
            logits = vectors @ model.W_out_ + model.b_out_
            logits = logits[:, 1:]
            logits -= logits.max(axis=1, keepdims=True)
            total += logits[:, token - 1] - np.log(np.exp(logits).sum(axis=1))
            count += 1
        for state in states:
            model._step_state_inplace(state, int(token))
    return total / count if count else None


def measure_prefix_depth(data, exact, readout, configuration):
    keys, actions, (sources, _, dest, duration, event) = data
    target = readout.outcome(dest, duration, event, HORIZON)
    fields, strength = configuration
    prior = readout.probabilities(keys, HORIZON, fields=fields, strength=strength)
    sizes = (1, 2, 3)
    policy = {length: [] for length in sizes}
    for i, (source, action, observed) in enumerate(zip(sources, actions, target)):
        for length in sizes:
            estimate = exact.predict(int(source), action[:length], HORIZON)
            combined = readout.with_action(estimate, prior[i])
            if combined is not None:
                policy[length].append((i, -np.log(max(1e-8, combined[observed]))))
    common = dict(policy[3])
    result = {}
    for length, items in policy.items():
        if not items:
            result[length] = {"supported": 0}
            continue
        index, loss = zip(*items)
        base = -np.log(np.maximum(prior[index, target[list(index)]], 1e-8))
        match = [value for i, value in items if i in common]
        result[length] = {"supported": len(items), "origins": len(keys), "prior_nll": float(base.mean()),
                          "with_action_nll": float(np.mean(loss)),
                          "on_depth3_support_nll": float(np.mean(match)) if match else None}
    return result


class CandidateScorers:
    def __init__(self, bundle, embeddings, summarizer, fields, parent, exact, readout, cfg, exit_values):
        self.bundle = bundle
        self.embeddings = embeddings
        self.summarizer = summarizer
        self.fields = fields
        self.parent = parent
        self.exact = exact
        self.readout = readout
        self.cfg = cfg
        self.exit_values = exit_values

    def score(self, ctrl, history, slow, *, method=None):
        actions, local_probs, _ = ctrl.decide_distribution(history[-8:], slow, k=K)
        actions = list(map(int, actions))
        logp = np.log(np.maximum(local_probs, 1e-12))
        local = int(np.argmax(logp))
        summary = self.summarizer.latest(self.embeddings[history])
        key = summary.keys(self.summarizer.n_leaves, self.summarizer.n_older)[:, -1]
        source = int(summary.leaf[0, -1])
        source_parent = int(self.parent[source])
        prior = self.readout.probabilities(key, HORIZON, fields=self.cfg[0], strength=self.cfg[1])[0]
        estimates = [self.exact.predict(source_parent, (a,), HORIZON) for a in actions]
        supported = [bool(e.episodes and e.unknown < 1) for e in estimates]
        fields = {name: field for name, field in self.fields.items() if method in (None, name)}
        features = (endpoint_features(self.bundle, self.embeddings, actions)
                    if any(field.allows(source) for field in fields.values()) else None)
        scores = {"local": logp}
        for name, field in fields.items():
            value = field.values(source, features) if features is not None else np.zeros(len(actions))
            scores[name] = logp + WEIGHT * (value - value.mean()) / (value.std() + 1e-6)
        offsets = np.zeros(len(actions))
        if supported[local]:
            for i, estimate in enumerate(estimates):
                if supported[i]:
                    offsets[i] = (self.readout.with_action(estimate, prior) - prior) @ self.exit_values[source_parent]
            offsets[supported] -= offsets[local]
        scores["first_exit"] = logp + WEIGHT * offsets
        return actions, scores, supported, source, source_parent


def apply_scores(scores, name, supported):
    base, adjusted = scores["local"], scores[name]
    top = int(np.argmax(adjusted))
    # Keep the existing gate when comparing with 690f263.
    active = top != int(np.argmax(base)) and (name != "first_exit" or supported[top])
    effective = adjusted if active else base
    return effective - np.logaddexp.reduce(effective), active


def audit_candidates(bundle, ids, scorer):
    rows = []
    blocks = ids.reshape(-1, WIDTH)
    for index in np.linspace(0, len(blocks) - 1, ORIGINS, dtype=int):
        block = blocks[index]
        history, actual = block[:PREFIX_END + 1].tolist(), int(block[PREFIX_END + 1])
        ctrl, slow = start_episode(bundle, history)
        actions, scores, supported, source, source_parent = scorer.score(ctrl, history, slow)
        endpoint = PREFIX_END + HORIZON
        native = suffix_feedback(bundle.stateful_policy, block[:endpoint + 1], block[endpoint + 1:endpoint + SUFFIX + 1])
        row = {"block": int(index), "actual": actual, "candidates": actions, "supported": supported,
               "source": source, "source_parent": source_parent,
               "native_suffix": native.tolist() if native is not None else None, "methods": {}}
        for name in scores:
            probability, active = apply_scores(scores, name, supported)
            row["methods"][name] = {"top": actions[int(np.argmax(probability))], "changed": active,
                                    "nll": float(-probability[actions.index(actual)]) if actual in actions else None}
        rows.append(row)
    return rows


def paired_rollouts(bundle, ids, scorer):
    blocks = ids.reshape(-1, WIDTH)
    trace = []
    for row in np.linspace(29, len(blocks) - 31, 8, dtype=int):
        block = blocks[row]
        prompt = block[:PREFIX_END + 1].tolist()
        suffix_start = PREFIX_END + 1 + ROLLOUT_STEPS
        reference = block[suffix_start:suffix_start + SUFFIX]
        draws = np.random.default_rng(118 + int(row)).random(ROLLOUT_STEPS)
        episode = {"block": int(row)}
        for name in ("local", "post_endpoint", "first_exit"):
            ctrl, slow = start_episode(bundle, prompt)
            history, produced = list(prompt), []
            changed = 0
            for draw in draws:
                actions, scores, supported, _, _ = scorer.score(ctrl, history, slow, method=name)
                probabilities, active = apply_scores(scores, name, supported)
                action, _ = sample(actions, np.exp(probabilities), draw)
                changed += int(active)
                bundle.temp_memory.observe(action, source="self")
                slow = bundle.class_policy.update_slow_state(slow, action)
                history.append(action)
                produced.append(action)
            triples = list(zip(produced, produced[1:], produced[2:]))
            native = suffix_feedback(bundle.stateful_policy, history, reference)
            episode[name] = {"text": decode(bundle, produced), "guided_steps": changed,
                             "repeated_trigrams": len(triples) - len(set(triples)),
                             "reference_tail_nll": float(-native[0])}
        trace.append(episode)
    return trace


def summarize(rows):
    present = [row for row in rows if row["actual"] in row["candidates"]]
    native = np.asarray([row["native_suffix"] for row in rows if row["native_suffix"] is not None])
    return {"origins": len(rows), "observed_first_in_pool": len(present),
            "supported_candidates": sum(sum(row["supported"]) for row in rows),
            "total_candidates": sum(len(row["supported"]) for row in rows),
            "native_suffix_full_nll": float(-native[:, 0].mean()),
            "native_suffix_short_nll": float(-native[:, 1].mean()),
            "methods": {name: {
                "top_changed": sum(row["methods"][name]["changed"] for row in rows),
                "top1": sum(row["methods"][name]["top"] == row["actual"] for row in rows),
                "matched_first_token_nll": float(np.mean([row["methods"][name]["nll"] for row in present])),
            } for name in rows[0]["methods"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollouts", action="store_true")
    args = parser.parse_args()
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    with gzip.open(STAGE / "stage_model.pkl.gz", "rb") as stream:
        stage = pickle.load(stream)
    with gzip.open(SUMMARY_OUT / "summary_model.pkl.gz", "rb") as stream:
        summarizer, readouts, settings = pickle.load(stream)
    with gzip.open(EXIT_OUT / "kernel.pkl.gz", "rb") as stream:
        exact = pickle.load(stream)["parent"]
    embeddings = bundle.stage_model.feature_map.embeddings_
    encoder, parent = stage["encoder"], stage["parent"]
    raw = encode(bundle, read_slice(CORPUS, 0, DECIDE[1]))
    tables = readout_tables(raw[:READOUT], bundle.vocab_size)
    fields = {}
    for window in (("post_endpoint",) if args.rollouts else ("overlap", "post_endpoint")):
        fields[window] = fit_window(raw, embeddings, encoder, tables, window)[0]
        print("FIT", window, flush=True)
    readout, cfg = readouts["parent"], settings["parent"]
    values = fit_exit_values(raw, embeddings, summarizer, parent, readout, tables)
    scorer = CandidateScorers(bundle, embeddings, summarizer, fields, parent, exact, readout, cfg, values)
    report, trace = {}, {}
    for offset in DEVELOPMENT:
        ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
        if args.rollouts:
            trace[offset] = paired_rollouts(bundle, ids, scorer)
            variant = {}
            for name in ("local", "post_endpoint", "first_exit"):
                rows = trace[offset]
                variant[name] = {
                    "same_as_local": sum(row[name]["text"] == row["local"]["text"] for row in rows),
                    "guided_steps": sum(row[name]["guided_steps"] for row in rows),
                    "repeated_trigrams": sum(row[name]["repeated_trigrams"] for row in rows),
                    "reference_tail_nll": float(np.mean([row[name]["reference_tail_nll"] for row in rows])),
                }
            report[offset] = variant
            print("ROLLOUT", offset, json.dumps(variant), flush=True)
            continue
        parent_data = observations(records(ids, embeddings, summarizer), parent)["parent"]
        depths = measure_prefix_depth(parent_data, exact, readout, cfg)
        trace[offset] = rows = audit_candidates(bundle, ids, scorer)
        report[offset] = {"depth": depths, "candidates": summarize(rows)}
        print("DEV", offset, json.dumps(report[offset]), flush=True)
    payload = {"horizon": HORIZON, "suffix": SUFFIX, "weight": WEIGHT, "development": report}
    name = "paired_text" if args.rollouts else "first_action"
    (OUT / f"{name}_report.json").write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    (OUT / f"{name}_trace.json").write_text(json.dumps(trace, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
