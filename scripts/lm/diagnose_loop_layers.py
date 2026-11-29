"""See which readout keeps a repeated symbol likely after one sample changes.

The four trajectories are the already located forks. After the changed symbol is
committed, later steps use the local policy and record each layer's mass on the
symbol just written. The connector trajectory is also replayed with later
increments removed one segment or one step at a time. Characters are labels for
these traces, not a special case in the score.
"""

import gzip
import json
import pickle

from diagnose_rollout_context import decode, sample, start_episode
from eval_multiscale_stage_16m import (
    BASE, CHECKPOINT, CORPUS, EVAL_CHARS, WIDTH,
    StructuralSubstrateBundle, encode, np, read_slice,
)

OUT = BASE / "multiscale_stage_16m/sibling_value"
MODEL = BASE / "multiscale_stage_16m/stage_summary_shadow/summary_model.pkl.gz"
KERNEL = BASE / "multiscale_stage_16m/stage_exit_shadow/kernel.pkl.gz"
HORIZON = 32
STEPS = 24
CASES = (
    {"name": "space_after_shift", "offset": 259_100_000, "block": 8},
    {"name": "space_direct", "offset": 259_100_000, "block": 684},
    {"name": "connector", "offset": 259_600_000, "block": 1022, "ablate": True},
    {"name": "publication", "offset": 259_600_000, "block": 684},
)
LAYER_ORDER = (
    ("base", ("experts", "base")),
    ("working_memory", ("experts", "working_memory")),
    ("chunk_grammar", ("experts", "chunk_grammar")),
    ("frame", ("experts", "frame")),
    ("fused", ("fused_experts",)),
    ("after_recency", ("after_recency",)),
    ("after_context", ("after_context",)),
    ("ssm", ("ssm",)),
    ("after_ssm", ("after_ssm",)),
    ("after_circuit", ("after_circuit",)),
    ("root", ("root_distribution",)),
)
LIFTS = (
    ("recency", "after_recency", "fused"),
    ("context", "after_context", "after_recency"),
    ("ssm", "after_ssm", "after_context"),
    ("circuit", "after_circuit", "after_ssm"),
)


def share(mapping, symbol):
    if not mapping:
        return None, None
    total = float(sum(mapping.values()))
    if total <= 0:
        return None, None
    top = max(mapping.items(), key=lambda item: (item[1], -item[0]))[0]
    return float(mapping.get(symbol, 0.0)) / total, int(top)


def lookup(trace, path):
    value = trace
    for key in path:
        value = value.get(key, {}) if isinstance(value, dict) else {}
    return value


def hidden(policy):
    state = getattr(policy, "state", None)
    if state is None:
        return None
    for name in ("s2", "s"):
        value = getattr(state, name, None)
        if value is not None:
            return np.asarray(value, dtype=float).ravel().copy()
    return None


def displacement(before, after):
    if before is None or after is None:
        return None
    scale = max(float(np.linalg.norm(before)), 1e-6)
    return float(np.linalg.norm(after - before) / scale)


def longest_run(text):
    best = run = 1
    symbol = text[0] if text else ""
    for previous, current in zip(text, text[1:]):
        run = run + 1 if current == previous else 1
        if run > best:
            best, symbol = run, current
    return {"length": int(best), "symbol": symbol}


def distributions(ctrl, history, slow, embeddings, summarizer, readout, exact, fields, strength):
    trace = {}
    actions, probs, _ = ctrl.decide_distribution(history[-8:], slow, k=8, trace=trace)
    actions = list(map(int, actions))
    local = np.log(np.maximum(np.asarray(probs, dtype=float), 1e-12))
    increment = np.zeros(len(actions))
    summary = summarizer.latest(embeddings[np.asarray(history, dtype=np.int64)])
    if summary is not None:
        key = np.asarray(summary.keys(summarizer.n_leaves, summarizer.n_older)[:, -1])
        if key.ndim == 1:
            key = key[None]
        leaf = int(summary.leaf[0, -1])
        prior = readout.probabilities(key, HORIZON, fields=fields, strength=strength)[0]
        base = np.log(max(float(prior[int(np.argmax(prior))]), 1e-8))
        mode = int(np.argmax(prior))
        for index, action in enumerate(actions):
            estimate = exact.predict(leaf, (int(action),), HORIZON)
            if not estimate.episodes:
                continue
            updated = readout.with_action(estimate, prior)
            if updated is not None:
                increment[index] = np.log(max(float(updated[mode]), 1e-8)) - base
    guided = local + increment
    return {
        "actions": actions,
        "local": local - np.logaddexp.reduce(local),
        "guided": guided - np.logaddexp.reduce(guided),
        "increment": increment,
        "trace": trace,
    }


def advance(bundle, ctrl, slow, history, action):
    slow_before = np.asarray(slow, dtype=float).copy()
    hidden_before = hidden(bundle.stateful_policy)
    bundle.temp_memory.observe(action, source="self")
    slow = bundle.class_policy.update_slow_state(slow, action)
    history.append(action)
    return slow, {
        "slow": displacement(slow_before, slow),
        "ssm": displacement(hidden_before, hidden(bundle.stateful_policy)),
    }


def layer_row(bundle, row, symbol, committed, state_change):
    masses, tops = {}, {}
    for name, path in LAYER_ORDER:
        mass, top = share(lookup(row["trace"], path), symbol)
        masses[name] = None if mass is None else round(mass, 4)
        tops[name] = None if top is None else bundle.itos[top]
    lifts = {}
    for name, later, earlier in LIFTS:
        if masses[later] is None or masses[earlier] is None:
            lifts[name] = None
        else:
            lifts[name] = round(masses[later] - masses[earlier], 4)
    probability = np.exp(row["local"])
    return {
        "committed": bundle.itos[committed] if committed else "",
        "state_change": {key: None if value is None else round(value, 4) for key, value in state_change.items()},
        "mass": masses,
        "top": tops,
        "lift": lifts,
        "root_top_probability": round(float(probability.max()), 4),
        "root_entropy": round(float(-(probability * np.log(np.maximum(probability, 1e-12))).sum()), 4),
    }


def simulate(bundle, prompt, draws, embeddings, summarizer, readout, exact, fields, strength, extra_guided, record):
    ctrl, slow = start_episode(bundle, prompt)
    history = list(prompt)
    produced, rows = [], []
    forked = False
    split = None
    committed, state_change = None, {"slow": None, "ssm": None}
    for step, draw in enumerate(draws):
        row = distributions(ctrl, history, slow, embeddings, summarizer, readout, exact, fields, strength)
        local_action, _ = sample(row["actions"], np.exp(row["local"]), draw)
        guided_action, _ = sample(row["actions"], np.exp(row["guided"]), draw)
        if not forked and local_action != guided_action:
            action = guided_action
            forked = True
            split = step
        elif forked and step in extra_guided:
            action = guided_action
        else:
            action = local_action
        if record and forked:
            focus = committed if committed is not None else action
            item = layer_row(bundle, row, focus, committed, state_change)
            item["step"] = step
            item["sampled"] = bundle.itos[action]
            item["repeated"] = committed is not None and action == committed
            item["guided"] = bool(forked and step in extra_guided) or action == guided_action and action != local_action
            position = row["actions"].index(action) if action in row["actions"] else None
            item["increment"] = None if position is None else round(float(row["increment"][position]), 4)
            rows.append(item)
        slow, state_change = advance(bundle, ctrl, slow, history, action)
        committed = action
        produced.append(action)
    return {"split": split, "text": decode(bundle, produced), "steps": rows, "ids": produced}


def mean_field(rows, key):
    values = [row["lift"][key] for row in rows if row["repeated"] and row["lift"][key] is not None]
    return None if not values else round(float(np.mean(values)), 4)


def follow_summary(rows):
    repeated = [row for row in rows if row["repeated"]]
    lifts = {name: mean_field(rows, name) for name, _, _ in LIFTS}
    usable = {name: value for name, value in lifts.items() if value is not None}
    dominant = max(usable, key=usable.get) if usable else None
    experts = ("base", "working_memory", "chunk_grammar", "frame")
    expert_mass = {}
    for name in experts:
        values = [row["mass"][name] for row in repeated if row["mass"][name] is not None]
        expert_mass[name] = None if not values else round(float(np.mean(values)), 4)
    return {
        "repeated_steps": len(repeated),
        "mean_lift": lifts,
        "largest_lift": None if dominant is None else {"layer": dominant, "value": usable[dominant]},
        "mean_expert_mass": expert_mass,
        "mean_root_top_probability": None if not repeated else round(
            float(np.mean([row["root_top_probability"] for row in repeated])), 4),
    }


def ablate(bundle, prompt, draws, embeddings, summarizer, readout, exact, fields, strength, split):
    full_steps = set(range(split + 1, STEPS))
    full = simulate(bundle, prompt, draws, embeddings, summarizer, readout, exact, fields, strength, full_steps, False)
    symbol = longest_run(full["text"])["symbol"]
    runs = []
    segments = [list(range(start, min(start + 4, STEPS))) for start in range(split + 1, STEPS, 4)]
    schedules = [("segment", steps) for steps in segments]
    schedules.extend(("step", [step]) for step in range(split + 1, STEPS))
    for kind, disabled in schedules:
        kept = full_steps.difference(disabled)
        outcome = simulate(
            bundle, prompt, draws, embeddings, summarizer, readout, exact, fields, strength, kept, False)
        run = longest_run(outcome["text"])
        runs.append({
            "kind": kind,
            "disabled": disabled,
            "text": outcome["text"],
            "longest_run": run,
            "same_text": outcome["text"] == full["text"],
            "run_shortened": run["symbol"] != symbol or run["length"] + 3 < longest_run(full["text"])["length"],
        })
    return {"full_text": full["text"], "full_run": longest_run(full["text"]), "disabled": runs}


def main():
    print("LOAD", flush=True)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    if bundle.temp_memory.circuit_field is not None:
        bundle.temp_memory.enable_circuit_field(use_gpu=True)
    with gzip.open(MODEL, "rb") as stream:
        summarizer, readouts, settings = pickle.load(stream)
    with gzip.open(KERNEL, "rb") as stream:
        exact = pickle.load(stream)["leaf"]
    embeddings = bundle.stage_model.feature_map.embeddings_
    fields, strength = settings["leaf"]
    readout = readouts["leaf"]
    cached = {}
    report = {"cases": []}
    for case in CASES:
        if case["offset"] not in cached:
            ids = encode(bundle, read_slice(CORPUS, case["offset"], EVAL_CHARS))
            cached[case["offset"]] = ids[:len(ids) // WIDTH * WIDTH].reshape(-1, WIDTH)
        block = cached[case["offset"]][case["block"]]
        prompt = block[:128].tolist()
        draws = np.random.default_rng(118 + int(case["block"])).random(STEPS)
        traced = simulate(
            bundle, prompt, draws, embeddings, summarizer, readout, exact, fields, strength, set(), True)
        item = {
            "name": case["name"],
            "offset": case["offset"],
            "block": case["block"],
            "split": traced["split"],
            "text": traced["text"],
            "longest_run": longest_run(traced["text"]),
            "follow": follow_summary(traced["steps"]),
            "steps": traced["steps"],
        }
        if case.get("ablate") and traced["split"] is not None:
            item["ablation"] = ablate(
                bundle, prompt, draws, embeddings, summarizer, readout, exact, fields, strength, traced["split"])
        report["cases"].append(item)
        print("CASE", case["name"], json.dumps({key: value for key, value in item.items() if key != "steps"},
                                               ensure_ascii=False), flush=True)
    path = OUT / "loop_layers.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()
