"""Frozen next-symbol, operation-credit and paired continuation experiment.

Use trusted local checkpoints only. See docs/register-symbol-check.md.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import pickle

import numpy as np

from core.arch import RecallConfig, TransitionMemory
from core.arch.symbol_world import SymbolEncoder, _softmax
from core.arch.concepts import ConceptGraph, observation_pool
from core.arch.value_concepts import select_observed_columns
from probes.register_lineage import describe
from probes.symbol_edge_rollouts import repetition
from probes.symbol_output_check import SEEDS, SMALL, SOURCE, START, paired, train
from probes.symbol_parallel_rc import interventions


REF = Path("results/symbol_output_1m")
MODES = ("base", "recall", "control", "candidate")
N = 8_000_000


def prepare(out, corpus):
    out.mkdir(parents=True, exist_ok=False)
    with np.load(SOURCE/"data.npz") as ref, corpus.open(encoding="utf8", errors="replace") as f:
        ids = SymbolEncoder(ref["vocab"].tolist()).encode_text(f.read(N))
        assert len(ids) == N
        np.testing.assert_array_equal(ids[:len(ref["train"])], ref["train"])
        np.savez(out/"data.npz", train=ids, **{k: ref[k] for k in ("vocab", "text", "offsets", "dev")})


def fit(out, seed):
    import sys
    if sys.platform == "win32":
        import ctypes
        cur = ctypes.c_uint()
        if ctypes.CDLL("ucrtbase")._controlfp_s(ctypes.byref(cur), 0x01000000, 0x03000000):
            raise RuntimeError("could not set the worker's FP mode")
    train(out, "slow", seed)


def forward(model, stream):
    carry = None
    for start in range(0, len(stream)-1, 512):
        chunk = stream[start:min(start+512, len(stream)-1)]
        x, carry = model._rollout_circuit_window_cpu(chunk[None], carry)
        logits, states = model._batch_logits(x[0], return_hidden=True)
        yield from zip(chunk, states, _softmax(logits))


def operation_fit(model, ids, chunks=16, length=2048):
    # Use only the training prefix for this auxiliary fit. This estimates
    # the gain of the actually executed read, never the best of all reads.
    samples = []
    for block, start in enumerate(np.linspace(0, len(ids)-length, chunks, dtype=int)):
        memory = TransitionMemory(RecallConfig(register_control=True), model.hidden_dim)
        stream = ids[start:start+length]
        for i, (token, h, p) in enumerate(forward(model, stream)):
            memory.advance(token, h, p, valid_target=token > 0)
            op, x = memory.controller._pending
            target = stream[i+1]
            if target and op != "bypass":
                probability = memory.proposals[:2, target].clip(min=1e-12)
                samples.append((block, op, x[1:], float(np.log(probability[1]/probability[0]))))
    blocks, ops, inputs, y = zip(*samples)
    held = np.array(blocks) >= chunks*3//4
    actions = np.unique(ops, return_inverse=True)[1]
    inputs = np.stack(inputs)
    pool = observation_pool(None, inputs[~held], actions[~held], seed=0)
    accepted, report = select_observed_columns(pool, None, held, actions, np.array(y), inputs,
                                              obs_dim=5, ridge=1e-4, capacity=4)
    # A rejected slate is evaluated only as a shadow ablation, explicitly
    # separated from the selected policy in the report.
    graph = ConceptGraph.restore(pool.snapshot(report.get("shortlist", [])))
    report.update(selected="candidate" if accepted is not None else "control",
                  features=describe(graph, None, 5), counts=dict(Counter(ops)),
                  axes=["occupancy", "similarity", "confidence", "match", "successors"],
                  basis=graph.snapshot(graph.roots))
    return graph, report


def configs(graph):
    return dict(base=None, recall=RecallConfig(), control=RecallConfig(register_control=True),
                candidate=RecallConfig(register_control=True, operation_concepts=graph))


def score_window(model, stream, graph):
    memory = {name: TransitionMemory(cfg, model.hidden_dim)
              for name, cfg in configs(graph).items() if cfg}
    scores = np.empty((len(MODES), len(stream)-START, 4))
    actions = {k: Counter() for k in memory}
    for i, (token, hidden, p) in enumerate(forward(model, stream)):
        q = [p]
        for name, bank in memory.items():
            q.append(bank.advance(token, hidden, p, valid_target=token > 0))
            if bank.controller:
                actions[name][bank.controller.decision.action] += 1
        if i+1 < START:
            continue
        label = stream[i+1]
        for k, probs in enumerate(q):
            true = probs[label]
            scores[k, i+1-START] = (-np.log(max(true, 1e-12)), probs.argmax(),
                                    1+np.sum(probs > true), memory["recall"].order)
    return scores, actions


def load_model(out, seed):
    with (out/f"slow_{seed}.pkl").open("rb") as f:
        model = pickle.load(f)
    with np.load(out/"data.npz") as data:
        assert model.encoder.itos == data["vocab"].tolist()
        assert model.total_tokens_trained == np.count_nonzero(data["train"][1:])
        assert model.seed == seed
    return model


def calibrate(out, seed):
    model = load_model(out, seed)
    with np.load(out/"data.npz") as data:
        _, report = operation_fit(model, data["train"])
    (out/f"operations_{seed}.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("operation fit", seed, report["selected"], report.get("baseline"), report.get("candidate"), flush=True)


def windows(out):
    with np.load(out/"data.npz") as dev, np.load(SMALL/"check/data.npz") as check:
        np.testing.assert_array_equal(dev["vocab"], check["vocab"])
        return np.concatenate((dev["dev"], check["dev"])), np.r_[dev["offsets"], check["offsets"]]


def evaluate(job):
    out, seed, index = job
    model = load_model(out, seed)
    report = json.loads((out/f"operations_{seed}.json").read_text())
    graph = ConceptGraph.restore(report["basis"])
    if isinstance(index, int):
        stream = windows(out)[0][index]
        scores, actions = score_window(model, stream, graph)
        np.savez(out/f"window_{seed}_{index}.npz", scores=scores)
        (out/f"actions_{seed}_{index}.json").write_text(json.dumps(actions))
        if index >= 3:
            # Replace the old circuit state while preserving the actual suffix.
            # This intervention does not include the separate retrieval bank.
            with np.load(out/"data.npz") as data:
                ids = data["train"]
            mean = (model.circuit.R * np.bincount(ids, minlength=model.vocab_size) / len(ids)).astype("f")
            x = model._rollout_circuit_window_cpu(ids[None, :2048])[0][0]
            gate = model._hidden(x)[1][-1][START:].mean(axis=0)
            donor = ids[index*len(stream):(index+1)*len(stream)]
            delta = interventions(model, stream, donor, mean, gate, scores[0])
            np.savez(out/f"lags_{seed}_{index}.npz", **delta)
    else:
        items = json.loads((REF/"rollouts.json").read_text(encoding="utf8"))["prompts"]
        config = configs(graph)[index]
        rows = []
        for i, item in enumerate(items):
            prefix = model.encoder.encode_text(item["prompt"])
            for j in range(2):
                draw = 1000+2*i+j
                seq = model.generate(prefix, length=64, top_k=16, temperature=.7,
                                     rep_penalty=1., seed=draw, recall=config)
                assert len(seq) == 64 and min(seq) > 0
                text = model.encoder.decode_tokens(seq)
                rows.append(dict(seed=seed, draw=draw, prompt=i, text=text, **repetition(text)))
        (out/f"samples_{seed}_{index}.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf8")
    return seed, index


def compare(data, y):
    valid = y > 0
    metrics = {"known": int(valid.sum()), "total": int(y.size)}
    pad = (-y.shape[1]) % 256
    for name, a in data.items():
        loss = float(a[..., 0][:, valid].mean())
        metrics[name] = dict(nll=loss, ppl=float(np.exp(loss)),
                             top1=float((a[..., 1] == y)[:, valid].mean()),
                             top8=float((a[..., 2] <= 8)[:, valid].mean()))
        for ref in ("1m", "base", "recall", "control"):
            if ref == name:
                break
            d = a[..., 0] - data[ref][..., 0]
            metrics[name]["vs_"+ref] = paired(
                np.pad(d, ((0, 0), (0, 0), (0, pad))).reshape(len(SEEDS), -1),
                np.pad(valid, ((0, 0), (0, pad))).ravel())
    return metrics


def trace_sample(out, items, outputs):
    """Replay the first custom example. No target or cue is supplied to the model."""
    i = next(i for i,item in enumerate(items) if item["kind"] == "new")
    row = next(r for r in outputs["control"] if r["seed"] == 7 and r["draw"] == 1000+2*i)
    model = load_model(out, 7)
    ctx = model.context_stream(RecallConfig(register_control=True))
    for token in model.encoder.encode_text(items[i]["prompt"]):
        ctx.observe(token)
    count = ctx.memory.count
    steps = []
    for token in model.encoder.encode_text(row["text"]):
        bank = ctx.memory
        assert bank.count == count
        top = model._top_k(bank.prediction, 16, True)
        prob = np.power([p for _, p in top], 1/.7)
        prob /= prob.sum()
        steps.append(dict(written=model.encoder.itos[token], operation=bank.controller.decision.action,
                          suffix=bank.order, weights=bank.weights.tolist(), top=[
                              dict(symbol=model.encoder.itos[t], base=float(bank.proposals[0,t]),
                                   base_rank=int(1+sum(bank.proposals[0] > bank.proposals[0,t])),
                                   mixed=float(bank.prediction[t]), sampling=float(p))
                              for (t,_), p in zip(top, prob)]))
        ctx.observe(token, observed=False)
    (out/"sample_trace.json").write_text(json.dumps(dict(prompt=items[i]["prompt"], steps=steps),
                                                   ensure_ascii=False, indent=2), encoding="utf8")


def summarize(out):
    streams, offsets = windows(out)
    labels = streams[:, START:]
    old = json.loads((REF/"rollouts.json").read_text(encoding="utf8"))
    items = old["prompts"]
    selected = [json.loads((out/f"operations_{s}.json").read_text())["selected"] for s in SEEDS]
    scores = np.array([[np.load(out/f"window_{s}_{i}.npz")["scores"] for i in range(6)] for s in SEEDS])
    data = {"1m": np.stack([np.load(REF/f"1m_slow_{s}_scores.npz")["scores"] for s in SEEDS])}
    data.update({k:scores[:, :, i, :, :3] for i,k in enumerate(MODES)})
    data["selected"] = np.stack([data[k][i] for i,k in enumerate(selected)])
    results = dict(offsets=offsets.tolist(), selected=selected)
    lag_data = [[dict(np.load(out/f"lags_{s}_{i}.npz")) for i in range(3, 6)] for s in SEEDS]
    valid = labels[3:] > 0
    pad = (-valid.shape[1]) % 256
    results["history"] = {}
    for k in ("all_8", "all_16", "all_32", "all_64", "swap_16", "swap_32", "swap_64"):
        delta = np.array([[w[k] for w in seed] for seed in lag_data])
        results["history"][k] = paired(
            np.pad(delta, ((0, 0), (0, 0), (0, pad))).reshape(len(SEEDS), -1),
            np.pad(valid, ((0, 0), (0, pad))).ravel())
    results["by_suffix"] = {}
    order = scores[0, 3:, 0, :, 3]
    for lo, hi in ((0, 0), (1, 1), (2, 3), (4, 8)):
        here = valid & (order >= lo) & (order <= hi)
        if here.any():
            results["by_suffix"][f"{lo}-{hi}"] = dict(
                n=int(here.sum()), **{k:float(v[:, 3:, :, 0][:, here].mean()) for k,v in data.items()})
    for key, w in [("dev", slice(3)), ("check", slice(3, 6))] + [
            (str(off), slice(i, i+1)) for i, off in enumerate(offsets)]:
        results[key] = compare({k:a[:, w] for k,a in data.items()}, labels[w])
    outputs = {"1m": old["outputs"]["1m_slow"]}
    for mode in MODES:
        outputs[mode] = [r for s in SEEDS for r in json.loads(
            (out/f"samples_{s}_{mode}.json").read_text(encoding="utf8"))]
    outputs["selected"] = [r for s, mode in zip(SEEDS, selected) for r in outputs[mode] if r["seed"] == s]
    for k, rows in outputs.items():
        assert [(r["seed"], r["draw"], r["prompt"]) for r in rows] == [
            (r["seed"], r["draw"], r["prompt"]) for r in outputs["1m"]]
    for part in ("all", "short", "corpus"):
        metrics = {}
        idx = [i for i,it in enumerate(items) if part == "all" or
               (it["kind"] == "corpus") == (part == "corpus")]
        for k, rows in outputs.items():
            rs = [r for r in rows if r["prompt"] in idx]
            per_prompt = np.array([np.mean([r["repeats"] for r in rs if r["prompt"] == i]) for i in idx])
            if k == "base":
                base = per_prompt
            metrics[k] = dict(samples=len(rs), repeats=float(per_prompt.mean()),
                              long_runs=sum(r["long_run"] for r in rs))
            if k not in ("1m", "base"):
                boot = np.random.default_rng(91).choice(per_prompt-base, (4000, len(idx))).mean(axis=1)
                metrics[k]["delta_ci"] = np.quantile(boot, [.025, .975]).tolist()
        results[part] = metrics
    (out/"summary.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    lines = ["# 8M 同提示续写", "", "训练种子 7，固定首次采样，温度 0.7，Top-16，续写 64 字，无重复惩罚。", ""]
    for n, i in enumerate(sorted(range(len(items)), key=lambda i:items[i]["kind"] != "new"), 1):
        lines += [f"## {n}. " + items[i]["prompt"].replace("\n", " "), ""]
        for k,title in [("1m","1M 快慢记忆"), ("base","8M 快慢记忆"), ("recall","8M 检索"),
                        ("control","8M 自主读写"), ("candidate","8M 派生特征" +
                         ("（未通过内部验收，仅对照）" if selected[0] == "control" else ""))]:
            text = next(r["text"] for r in outputs[k] if r["seed"] == 7 and r["draw"] == 1000+2*i)
            lines += [title, "", "~~~text", text, "~~~", ""]
    (out/"continuations.md").write_text("\n".join(lines), encoding="utf8")
    trace_sample(out, items, outputs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("results/symbol_8m_context"))
    p.add_argument("--corpus", type=Path, default=Path("../data/wiki_zhihu/corpus.txt"))
    p.add_argument("--step", choices=("train", "test", "summary", "all"), default="all")
    p.add_argument("--jobs", type=int, default=10)
    args = p.parse_args()
    out = args.out
    if args.step in ("train", "all"):
        prepare(out, args.corpus)
        with ProcessPoolExecutor(2) as pool:
            list(pool.map(fit, [out]*len(SEEDS), SEEDS))
    if args.step in ("test", "all"):
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(calibrate, [out]*len(SEEDS), SEEDS))
            for done in pool.map(evaluate, [(out,s,i) for i in (*range(6),*MODES) for s in SEEDS]):
                print(done, flush=True)
    if args.step != "train":
        summarize(out)


if __name__ == "__main__":
    main()
