"""Compare causal state retrieval, ordered-context retrieval and online credit.

Run from the repository root: python probes/context_transition_recall.py --seed 7
Each window starts empty. The three proposals see the same real observations.
Use --fresh for the register policy evaluation windows. Compare the default
with --register-control, then remove trajectory following with --no-advance.
"""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from memory_text_knn import build_data, build_symbol_world, clean_markdown
from core.arch import RecallConfig


WINDOWS = (144000, 152000, 160000, 176000, 184000, 192000)
FRESH_WINDOWS = (208000, 216000, 224000, 232000, 240000, 248000)


def compare(model, tokens, config, *, audit=False):
    stream = model.context_stream(config)
    # Read-only control on exactly the same real prefix. The two streams have
    # identical archives. Only the state proposal is swapped for this audit.
    refresh = model.context_stream(replace(config, register_control=False)) if audit else None
    routes = (*stream.memory.routes, "uniform", "learned")
    losses, hits, weights, orders = [], [], [], []
    actions = Counter()
    action_gains = Counter()
    local_gains = Counter()
    local_hits = Counter()
    scored = Counter()
    trace = []
    for i, symbol in enumerate(tokens[:-1]):
        pred = stream.observe(symbol)
        memory = stream.memory
        if refresh is not None:
            refresh.observe(symbol)
            alternative = memory.weights @ refresh.memory.proposals
        if memory.controller is not None:
            decision = memory.controller.decision
            actions[decision.action] += 1
        rows = np.vstack((memory.proposals, memory.proposals.mean(axis=0), pred))
        target = int(tokens[i + 1])
        if target == 0:
            continue
        losses.append(-np.log(np.maximum(rows[:, target], 1e-12)))
        if memory.controller is not None:
            scored[decision.action] += 1
            action_gains[decision.action] += losses[-1][0] - losses[-1][1]
            if refresh is not None:
                local_gains[decision.action] += (
                    -np.log(max(alternative[target], 1e-12)) - losses[-1][-1]
                )
                local_hits[decision.action] += (
                    int(pred.argmax() == target) - int(alternative.argmax() == target)
                )
        hits.append(rows.argmax(axis=1) == target)
        weights.append(memory.weights.copy())
        orders.append(memory.order)
        if hits[-1][0] != hits[-1][-1]:
            trace.append(dict(
                step=i, prefix=model.encoder.decode_tokens(tokens[max(0, i-23):i+1]),
                target=model.encoder.itos[target],
                choices=[model.encoder.itos[j] for j in rows.argmax(axis=1)],
                order=memory.order, weights=memory.weights.tolist(),
                target_p=rows[:, target].tolist(),
            ))
            if memory.controller is not None:
                trace[-1].update(decision=vars(decision), slots=memory.bank.summary()["nodes"])
                if refresh is not None:
                    trace[-1].update(refresh_choice=model.encoder.itos[alternative.argmax()],
                                     refresh_p=float(alternative[target]))
    if not losses:
        raise ValueError("no known targets")
    losses = np.asarray(losses)
    hits = np.asarray(hits)
    result = dict(
        count=len(losses), nll=dict(zip(routes, losses.mean(axis=0))),
        top1=dict(zip(routes, hits.mean(axis=0))),
        gained=int((~hits[:, 0] & hits[:, -1]).sum()),
        lost=int((hits[:, 0] & ~hits[:, -1]).sum()),
        mean_weights=dict(zip(memory.routes, np.mean(weights, axis=0))),
        orders=np.bincount(orders, minlength=config.max_order+1).tolist(),
        trace=trace,
    )
    if memory.controller is not None:
        result.update(actions=dict(actions), scored=dict(scored),
                      state_gains=dict(action_gains), writes=memory.bank.loads)
        if refresh is not None:
            result.update(local_nll_gain_sum=dict(local_gains), local_net_hits=dict(local_hits))
    return result


def benchmark(model, text, config, windows=WINDOWS, *, audit=False):
    results = {}
    for start in windows:
        tokens = model.encoder.encode_text(text[start:start + 1024])
        if len(tokens) != 1024:
            raise ValueError("not enough held-out text")
        results[start] = compare(model, tokens, config, audit=audit)
    return results


def continuations(model, text, config, seed, windows=WINDOWS):
    """Pair sampling draws while keeping the prompt and model frozen."""
    for start in windows:
        for offset in (192, 448, 704, 960):
            pos = start + offset
            prompt = model.encoder.encode_text(text[pos-192:pos])
            history = set(zip(prompt, prompt[1:], prompt[2:], prompt[3:]))
            row = dict(position=pos, prompt=text[pos-192:pos],
                       reference=text[pos:pos+64])
            for name, recall in (("base", None), ("recall", config)):
                seq = model.generate(prompt, length=64, seed=seed * 1000 + pos,
                                     recall=recall)
                triples = list(zip(seq, seq[1:], seq[2:]))
                row[name] = dict(
                    text=model.encoder.decode_tokens(seq),
                    repeats=len(triples) - len(set(triples)),
                    prompt_overlap=sum(tuple(seq[i:i+4]) in history
                                       for i in range(len(seq)-3)),
                )
            yield row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--capacity", type=int, default=1024)
    parser.add_argument("--rollouts", action="store_true")
    parser.add_argument("--register-control", action="store_true")
    parser.add_argument("--no-advance", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--audit", action="store_true",
                        help="replace only the current read with a full refresh for comparison")
    args = parser.parse_args()
    if (args.no_advance or args.audit) and not args.register_control:
        parser.error("--no-advance and --audit require --register-control")
    text = clean_markdown(Path(__file__).resolve().parents[1])
    vocab, train, _, _ = build_data(text, 120000, 512)
    model = build_symbol_world(vocab, hidden_dim=128, batch_size=256,
                               seed=args.seed, propagation="conditional")
    for _ in range(2):
        model.fit_stream(train, epochs=1, stream_chunks=32, window_steps=128)
    config = RecallConfig(capacity=args.capacity, register_control=args.register_control,
                          allow_advance=not args.no_advance)
    windows = FRESH_WINDOWS if args.fresh else WINDOWS
    results = benchmark(model, text, config, windows, audit=args.audit)
    if args.rollouts:
        results["continuations"] = list(continuations(model, text, config, args.seed, windows))
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
