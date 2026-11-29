"""Score each first action by the sibling value of its 32-character endpoint.

The short decision still comes from the one-step controller. Each candidate is
rolled forward with the state model to the same horizon the value was trained
on. The value is added only when it changes which first action ranks highest.
The source stage is the prompt's final leaf and is held for the rollout.
"""

import gzip
import json

from diagnose_rollout_context import decode, sample, start_episode
from diagnose_sibling_value import (
    DECIDE, DEVELOPMENT, EVAL_CHARS, HELD, OUT, READOUT, STAGE, TRAIN, audit, collect, decisions_from,
    index_children, readout_tables, records,
)
from eval_multiscale_stage_16m import (
    CHECKPOINT, CORPUS, WIDTH, StructuralSubstrateBundle, encode, np, read_slice,
)
from multiscale_stage_model import stage_descriptors
from sibling_value import SiblingValueField

STEPS = 24
HORIZON = 32
WEIGHT = 0.5


class SiblingStateValue:
    """Score a branch ending by how close it is to the better sibling of the root state."""

    def __init__(self, embeddings, encoder, field):
        self.embeddings = embeddings
        self.encoder = encoder
        self.field = field
        self.source = None

    def set_source(self, history):
        if len(history) < 32:
            self.source = None
            return
        _, _, features = stage_descriptors(self.embeddings[np.asarray(history[-32:], dtype=np.int64)][None], stride=8)
        self.source = int(self.encoder.encode(features)[0, 0])

    def __call__(self, histories):
        result = np.zeros(len(histories))
        if self.source is None or not self.field.allows(self.source):
            return result
        valid = [index for index, row in enumerate(histories) if len(row) >= 32]
        if not valid:
            return result
        ids = np.asarray([histories[index][-32:] for index in valid], dtype=np.int64)
        _, _, features = stage_descriptors(self.embeddings[ids], stride=8)
        result[valid] = self.field.values(self.source, features[:, 0])
        return result


def fit_field(bundle, embeddings, encoder):
    raw = encode(bundle, read_slice(CORPUS, 0, DECIDE[1]))
    tables = readout_tables(raw[:READOUT], bundle.vocab_size)
    rng = np.random.default_rng(0)
    train_bins, centroid, _ = collect(raw[TRAIN[0]:TRAIN[1]], embeddings, encoder, tables, 4, rng, "mean")
    held_bins, _, _ = collect(raw[HELD[0]:HELD[1]], embeddings, encoder, tables, 4, rng, "mean")
    decide_bins, _, _ = collect(raw[DECIDE[0]:DECIDE[1]], embeddings, encoder, tables, 4, rng, "mean")
    train = records(train_bins, centroid, 32, False)
    held = records(held_bins, centroid, 32, False)
    decide = records(decide_bins, centroid, 32, False)
    field = SiblingValueField(min_count=32).fit(
        [row for rows in train.values() for row in rows],
        [row for rows in held.values() for row in rows],
        decisions_from(train, index_children(decide), 32),
    )
    development = {}
    for offset in DEVELOPMENT:
        ids = encode(bundle, read_slice(CORPUS, offset, EVAL_CHARS))
        bins, _, _ = collect(ids, embeddings, encoder, tables, 4, rng, "mean")
        development[str(offset)] = audit(field, train, index_children(records(bins, centroid, 32, False)))
    print("DEVELOPMENT", json.dumps(development), flush=True)
    return field


def _next_symbol(model, state):
    mapping = model.predict_symbol_map(state=state, k=4, self_mode=True)
    ranked = [symbol for symbol in sorted(mapping, key=mapping.get, reverse=True) if symbol > 0]
    return int(ranked[0]) if ranked else 1


def endpoint_values(bundle, scorer, history, actions):
    """Roll each first action to a 32-character endpoint and score that window."""
    model = bundle.stateful_policy
    origin = model.state
    values = np.zeros(len(actions), dtype=float)
    if scorer.source is None or not scorer.field.allows(scorer.source):
        return values
    for index, action in enumerate(actions):
        state = model.fork_step(origin, int(action), is_self=True)
        tokens = [int(action)]
        for _ in range(HORIZON - 1):
            symbol = _next_symbol(model, state)
            tokens.append(symbol)
            state = model.fork_step(state, symbol, is_self=True)
        window = np.asarray((list(history) + tokens)[-32:], dtype=np.int64)
        _, _, features = stage_descriptors(scorer.embeddings[window][None], stride=8)
        values[index] = float(scorer.field.values(scorer.source, features[:, 0])[0])
    return values


def generate(bundle, prompt, draws, scorer, weight):
    ctrl, slow = start_episode(bundle, list(prompt))
    history = list(prompt)
    scorer.set_source(history)
    held = scorer.source
    produced, spreads, applied = [], [], 0
    for draw in draws:
        scorer.source = held
        actions, probs, _ = ctrl.decide_distribution(history[-8:], slow, k=8)
        actions, probs = actions[:8], np.asarray(probs[:8], dtype=float)
        values = endpoint_values(bundle, scorer, history, actions) if weight else np.zeros(len(actions))
        centered = values - (float(values.mean()) if len(values) else 0.0)
        scale = float(np.std(centered)) + 1e-6
        local_top = int(np.argmax(probs))
        adjusted = np.log(np.maximum(probs, 1e-12)) + weight * centered / scale
        guided_top = int(np.argmax(adjusted))
        use_value = bool(weight) and guided_top != local_top
        if use_value:
            shifted = adjusted - adjusted.max()
            weights = np.exp(shifted)
            weights /= weights.sum()
            chosen, _ = sample(actions, weights, draw)
            applied += 1
        else:
            chosen, _ = sample(actions, probs, draw)
        produced.append(chosen)
        spreads.append(float(np.ptp(values)) if len(values) else 0.0)
        history.append(chosen)
        bundle.temp_memory.observe(chosen, source="self")
        slow = bundle.class_policy.update_slow_state(slow, chosen)
    triples = list(zip(produced, produced[1:], produced[2:]))
    return {
        "text": decode(bundle, produced),
        "rep3": 1.0 - len(set(triples)) / max(len(triples), 1),
        "mean_spread": float(np.mean(spreads)),
        "applied_steps": applied,
        "held_source": None if held is None else int(held),
        "source_allowed": bool(scorer.field.allows(held)),
        "steps": len(produced),
    }


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    embeddings = bundle.stage_model.feature_map.embeddings_
    with gzip.open(STAGE / "stage_model.pkl.gz", "rb") as stream:
        encoder = __import__("pickle").load(stream)["encoder"]
    print("FIT", flush=True)
    field = fit_field(bundle, embeddings, encoder)
    print("RETAINED", len(field._parents), flush=True)
    scorer = SiblingStateValue(embeddings, encoder, field)
    report = {"retained_parents": len(field._parents), "weight": WEIGHT, "horizon": HORIZON,
              "outcome": "mean", "prompts": []}
    for offset in DEVELOPMENT:
        text = read_slice(CORPUS, offset, WIDTH + STEPS)
        prompt = encode(bundle, text[:WIDTH])
        draws = np.random.default_rng(118).random(STEPS)
        base = generate(bundle, prompt, draws, scorer, 0.0)
        guided = generate(bundle, prompt, draws, scorer, WEIGHT)
        entry = {"offset": offset, "baseline": base, "guided": guided,
                 "same_text": base["text"] == guided["text"]}
        report["prompts"].append(entry)
        print("PROMPT", json.dumps(entry, ensure_ascii=False), flush=True)
    (OUT / "rollout.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", OUT / "rollout.json", flush=True)


if __name__ == "__main__":
    main()
