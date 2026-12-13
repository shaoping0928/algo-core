"""Frozen, causal passage readouts on real symbol streams. Use trusted local models only."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import pickle

import numpy as np

from core.arch.experience_tree import ExperienceTree
from core.arch.types import Signal, Transition
from probes.symbol_circuit_ablation import prepare, paired, WARMUP
from probes.symbol_history_span import START, nll
from probes.symbol_trace_feedback import AGE, signals


HORIZON = 8
FIT = (231100000, 232100000, 233100000, 234100000, 235100000, 236100000)
CHECK = (237100000, 238100000, 239100000)
RECHECK = (240100000, 242100000, 244100000)
EXAMPLES = (241100000, 246000000)


def passage_readings(features, identity, observed):
    """Snapshot the open passage and its last closed sibling before each real transition."""
    tree = ExperienceTree()
    width = features.shape[1]
    result = np.zeros((len(observed), 4*width), dtype=np.float32)
    closed = None
    for t, action in enumerate(observed):
        current = tree.passages[-1] if tree.passages else None
        if current is not None and current.end:
            closed = current
            current = None
        if current is not None:
            result[t, :width] = current.mean
            result[t, width:2*width] = current.motion
        else:
            result[t, :width] = features[t]
        if closed is not None:
            result[t, 2*width:3*width] = closed.mean
            result[t, 3*width:] = closed.motion
        cut = str(identity[t+1]) if identity[t] != identity[t+1] else None
        tree.append(Transition(features[t], int(action), features[t+1], Signal(), step=t),
                    cut=cut, schema="slow-deviation-v1")
    # Do not treat the end of an evaluation window as an observed exit.
    return result, np.array([p.count for p in tree.passages if p.end == "cut"])


def first_exit(identity, positions):
    """Destination of the first observed change, or -1 for a full unchanged horizon."""
    after = identity[positions[:, None] + np.arange(1, HORIZON+1)]
    changed = after != identity[positions, None]
    dest = after[np.arange(len(positions)), changed.argmax(axis=1)]
    return np.where(changed.any(axis=1), dest, -1)


def extract(model, stream, mean):
    v = model.vocab_size
    states = model._rollout_circuit_batch(stream[None])[0]
    decay, _ = model.trace.coefficients(model.circuit)
    slow = states[:, 5*v:] - mean
    strength = np.abs(slow)
    phase = strength.argmax(axis=1)
    ranks = np.partition(strength, -2, axis=1)[:, -2:]
    fast = np.tanh(states[:, :5*v] @ model.W1 + model.b1)
    features = np.column_stack((fast, ranks[:, 1], ranks[:, 1]-ranks[:, 0]))
    # State i has already observed stream[i]. The next target is stream[i+1].
    passages, lengths = passage_readings(features, phase, stream[1:])
    pos = np.arange(AGE, len(stream)-1)
    label = stream[pos+1]
    remote = slow[pos-AGE] * (decay ** AGE)
    node = np.abs(remote).argmax(axis=1)
    peak = remote[np.arange(len(pos)), node]
    rows = []
    for lo in range(0, len(pos), 512):
        sl = slice(lo, lo+512)
        x = states[pos[sl]]
        full = nll(model._batch_logits(x), label[sl])
        altered = x.copy()
        altered[:, 5*v:] -= remote[sl]
        removed = nll(model._batch_logits(altered), label[sl])
        x[np.arange(len(x)), 5*v+node[sl]] -= peak[sl]
        single = nll(model._batch_logits(x), label[sl])
        rows.append(np.stack((full, removed, full, single, node[sl], peak[sl])))
    costs = np.concatenate(rows, axis=1)
    feedback = signals(costs, label > 0)
    start = START-1-AGE
    selected = pos[start:]
    keep = np.arange(start, len(pos), HORIZON)
    keep = keep[keep+HORIZON <= len(pos)]
    # Keep the same node and the same pre-suffix memory for each 8-step
    # comparison. Later drives remain intact, even when the dominant changes.
    gains = []
    for begin in range(0, len(keep), 64):
        ix = keep[begin:begin+64]
        block = ix[:, None] + np.arange(HORIZON)
        ids = np.repeat(node[ix], HORIZON)
        original = np.repeat(peak[ix], HORIZON)*decay[ids]**np.tile(np.arange(HORIZON), len(ix))
        x = states[pos[block.ravel()]]
        x[np.arange(len(ids)), 5*v+ids] -= original
        y = label[block]
        loss = nll(model._batch_logits(x), y.ravel()).reshape(y.shape)
        np.testing.assert_allclose(loss[:, 0], costs[3, ix], atol=1e-5)
        gains.append(np.where(y > 0, costs[0, block]-loss, 0.))
    slow_now = slow[selected, node[start:]]
    cap_now = states[selected, v+4*node[start:]]
    return dict(node=node[start:], phase=phase[selected], lengths=lengths,
                fast=fast[selected], context=np.column_stack((ranks[selected], peak[start:],
                    slow_now, cap_now, (phase[selected] == node[start:]).astype(float))),
                feedback=np.stack([a[start:] for a in feedback.values()], axis=1),
                tree=passages[selected], known=label[start:] > 0,
                gain=costs[0, start:]-costs[3, start:], start8=keep-start,
                gain8=np.concatenate(gains), exit8=first_exit(phase, pos[keep]))


def measure(args, seed, i):
    with (args.models / f"slow_{seed}.pkl").open("rb") as f:
        model = pickle.load(f)
    with np.load(args.out / "data.npz") as d:
        stream, train, offset = d["dev"][i], d["train"], int(d["offsets"][i])
        assert model.encoder.itos == d["vocab"].tolist()
        assert model.total_tokens_trained == np.count_nonzero(train[1:])
    assert model.seed == seed and model.trace.scale == 8 and model.propagation == "conditional"
    mean = (model.circuit.R*np.bincount(train, minlength=model.vocab_size)/len(train)).astype("f")
    result = extract(model, stream, mean)
    np.savez(args.out/f"{offset}_{seed}.npz", **result)
    return offset, seed, len(result["lengths"])


K = 32
READS = ("identity", "fast", "feedback", "fast_tree", "tree", "shuffled")


def load_window(root, offset, seed):
    with np.load(root/f"{offset}_{seed}.npz") as data:
        return {k: data[k] for k in data.files}


def design(fit, query):
    """One equal-weight distance per block. Scales are fitted only on earlier windows."""
    pairs = []
    for name in ("fast", "context", "feedback", "tree"):
        a, b = fit[name], query[name]
        center, scale = a.mean(axis=0), np.maximum(a.std(axis=0), 1.e-6)
        pairs.append(tuple((np.clip((x-center)/scale, -5., 5.) / np.sqrt(a.shape[1])).astype("f")
                           for x in (a, b)))
    return pairs


def distance(a, b):
    return (a*a).sum(axis=1)[None] + (b*b).sum(axis=1)[:, None] - 2.*(b @ a.T)


def neighbors(fit, query, group):
    """Use the same identity for all comparisons. No match means no local correction."""
    train = fit[group]
    keys = query[group]
    blocks = design(fit, query)
    rng = np.random.default_rng(418)
    for key in np.unique(keys):
        bank = np.flatnonzero(train == key)
        rows = np.flatnonzero(keys == key)
        shuffled = rng.permutation(bank)
        for start in range(0, len(rows), 256):
            take = rows[start:start+256]
            if len(bank) <= K:
                yield bank, take, {}
                continue
            d = {}
            for name, (a, b) in zip(("fast", "context", "feedback", "tree"), blocks):
                d[name] = distance(a[bank], b[take])
            fast = d["fast"] + d["context"]
            local = fast + d["feedback"]
            a, b = blocks[-1]
            distances = (fast, local, fast+d["tree"], local+d["tree"],
                         local+distance(a[shuffled], b[take]))
            yield bank, take, {k: bank[np.argpartition(v, K-1, axis=1)[:, :K]]
                               for k, v in zip(READS[1:], distances)}


def predict(fit, query, *, dense=False):
    """Learn transition distributions separately from signed readout errors."""
    size = len(query["node"])
    pred = {name: np.empty((size, 1 if dense else 2)) for name in READS}
    support = np.empty(size, int)
    # Averages of real log-score differences, with eight pseudo-observations.
    if dense:
        weights = fit["known"][:, None].astype(float)
        sums = fit["gain"][:, None]*weights
    else:
        weights = np.stack((fit["known"], fit["weight8"]), axis=1).astype(float)
        sums = np.stack((fit["gain"], fit["label8"]), axis=1)*weights
    population = sums.sum(axis=0)/np.maximum(weights.sum(axis=0), 1.)
    for bank, take, closest in neighbors(fit, query, "node"):
        support[take] = len(bank)
        prior = (sums[bank].sum(axis=0)+8*population)/(weights[bank].sum(axis=0)+8)
        for name in READS:
            if name not in closest:
                pred[name][take] = prior
                continue
            ids = closest[name]
            pred[name][take] = (sums[ids].sum(axis=1)+8*prior)/(weights[ids].sum(axis=1)+8)
    return pred, support


def transition_scores(fit, query, vocab_size):
    """Multiclass Brier score for first exit, including a separate stay outcome."""
    train = fit["exit8"]+1
    global_prob = np.bincount(train, minlength=vocab_size+1)/len(train)
    scores = {name: np.empty((len(query["phase"]), 5)) for name in READS}
    for bank, take, closest in neighbors(fit, query, "phase"):
        prior = (np.bincount(train[bank], minlength=vocab_size+1)+8*global_prob)/(len(bank)+8)
        marginal_dest = prior[1:] / max(prior[1:].sum(), 1.e-12)
        label = query["exit8"][take]+1
        for name in READS:
            prob = np.broadcast_to(prior, (len(take), len(prior)))
            if name in closest:
                prob = 8*prob
                np.add.at(prob, (np.arange(len(take))[:, None], train[closest[name]]), 1.)
                prob /= K+8
            scores[name][take, 0] = (prob*prob).sum(axis=1)+1.-2*prob[np.arange(len(take)), label]
            scores[name][take, 1] = (prob[:, 0]-(label == 0))**2
            # Score destination given a departure on actual departures only.
            dest = prob[:, 1:] / np.maximum(prob[:, 1:].sum(axis=1, keepdims=True), 1e-12)
            scores[name][take, 2] = np.where(label == 0, 0.,
                (dest*dest).sum(axis=1)+1.-2*dest[np.arange(len(take)), label-1])
            # Diagnostic: condition only the exit probability and keep all
            # destination counts from the source, including distant neighbors.
            stay = prob[:, 0]
            hit = np.where(label == 0, stay, (1.-stay)*marginal_dest[label-1])
            scores[name][take, 3] = stay**2 + (1.-stay)**2*(marginal_dest @ marginal_dest)+1.-2*hit
            if name in closest:
                seen = (train[closest[name]] == label[:, None]).any(axis=1)
            else:
                seen = np.isin(label, train[bank])
            scores[name][take, 4] = seen
    return scores


def anchors(window):
    start = window["start8"]
    keep = {k: window[k][start] for k in ("node", "phase", "fast", "tree", "feedback",
                                           "context", "known", "gain")}
    weight = window["known"][start[:, None]+np.arange(HORIZON)].mean(axis=1)
    keep.update(exit8=window["exit8"], weight8=weight,
                label8=window["gain8"].mean(axis=1)/np.maximum(weight, 1./HORIZON))
    return keep


def evaluate(args, seed):
    full = [load_window(args.out, offset, seed) for offset in FIT]
    rows = [anchors(r) for r in full]
    fit = {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
    dense = {key: np.concatenate([r[key] for r in full])
             for key in ("fast", "tree", "context", "feedback", "node", "known", "gain")}
    with np.load(args.out/"data.npz") as data:
        size = len(data["vocab"])
    for offset in CHECK+RECHECK+EXAMPLES:
        test = load_window(args.out, offset, seed)
        pred, support = predict(fit, test)
        per_step, dense_support = predict(dense, test, dense=True)
        scores = transition_scores(fit, anchors(test), size)
        np.savez(args.out/f"forecast_{offset}_{seed}.npz", support=support,
                 dense_support=dense_support, dense=np.stack(list(per_step.values()))[:, :, 0],
                 pred=np.stack(list(pred.values())), brier=np.stack(list(scores.values())))
    return seed


def summarize(args):
    report = dict(seeds=args.seeds, fit=FIT, horizon=HORIZON, k=K, windows=[])
    with np.load(args.out/"data.npz") as data:
        vocab = data["vocab"]
        texts = dict(zip(data["offsets"], data["text"]))
    for offset in CHECK+RECHECK+EXAMPLES:
        rows = [load_window(args.out, offset, s) for s in args.seeds]
        ref = rows[0]
        for row in rows[1:]:
            for field in ("node", "phase", "exit8", "start8", "known"):
                np.testing.assert_array_equal(row[field], ref[field])
        files = [load_window(args.out, "forecast_"+str(offset), s) for s in args.seeds]
        valid = ref["known"]
        starts = ref["start8"]
        moving = ref["exit8"] != -1
        all_starts = np.ones_like(moving)
        item = dict(offset=offset, known=int(valid.sum()), closed=len(ref["lengths"]),
                    median=float(np.median(ref["lengths"])), starts=len(starts), exits=int(moving.sum()),
                    group="check" if offset in CHECK else "recheck" if offset in RECHECK else "example",
                    identity_match={}, scores={}, examples=[])
        for key in ("support", "dense_support"):
            count = files[0][key]
            item["identity_match"][key] = dict(any=float((count > 0).mean()),
                                               local=float((count > K).mean()),
                                               median=float(np.median(count)))
        brier = np.stack([f["brier"] for f in files], axis=1)
        # A pooled unknown input still has a real node in the circuit. Check
        # separately how much of the observed signal rests on that identity.
        identifiable = ref["phase"][starts] != 0
        item["unknown_source"] = float((~identifiable).mean())
        item["unknown_among_exits"] = float((ref["exit8"][moving] == 0).mean())
        item["source_slices"] = {}
        for label, subset in (("known", identifiable), ("unknown", ~identifiable)):
            if not subset.any():
                continue
            item["source_slices"][label] = {}
            for j in (READS.index("fast"), READS.index("fast_tree")):
                parts = {}
                for c, key in ((1, "stay"), (2, "dest"), (3, "factorized")):
                    mask = subset & (ref["exit8"] > 0) if c == 2 else subset
                    if mask.any():
                        diff = brier[j, :, :, c]-brier[0, :, :, c]
                        parts[key] = dict(n=int(mask.sum()), **paired(diff, mask, block=256//HORIZON))
                item["source_slices"][label][READS[j]] = parts
        for j, name in enumerate(READS):
            metrics = {}
            for c, label in enumerate(("joint", "stay", "dest", "factorized", "seen_dest")):
                mask = moving if label in ("dest", "seen_dest") else all_starts
                value = brier[j, :, :, c]
                baseline = brier[0, :, :, c]
                metrics[label] = dict(mean=float(value[:, mask].mean()),
                                      vs_identity=paired(value-baseline, mask, block=256//HORIZON),
                                      vs_fast=paired(value-brier[1, :, :, c], mask, block=256//HORIZON))
            metrics["factorized_vs_joint"] = paired(brier[j, :, :, 3]-brier[j, :, :, 0],
                                                     all_starts, block=256//HORIZON)
            for task in ("sparse", "dense", "eight"):
                gain = np.stack([r["gain8"].ravel() if task == "eight" else r["gain"] for r in rows])
                if task == "dense":
                    scores = np.stack([f["dense"][j] for f in files])
                    match = files[0]["dense_support"] > 0
                else:
                    scores = np.stack([f["pred"][j, :, int(task == "eight")] for f in files])
                    match = files[0]["support"] > 0
                select = (scores > 0) & match
                if task == "eight":
                    select = select[:, starts].repeat(HORIZON, axis=1)
                acted = select * gain
                rate = select[:, valid].mean(axis=1)
                metrics[task] = dict(rate=float(rate.mean()), gain=paired(acted, valid),
                                     seeds=acted[:, valid].mean(axis=1).tolist(),
                                     random=float((rate*gain[:, valid].mean(axis=1)).mean()),
                                     vs_random=paired(acted-rate[:, None]*gain, valid))
            item["scores"][name] = metrics
        for position in args.trace:
            i = position-offset-START
            if not 0 <= i < len(valid):
                continue
            switches = np.flatnonzero(ref["phase"][i:] != ref["phase"][i])
            item["examples"].append(dict(position=int(position), target=texts[offset][i+START],
                phase=str(vocab[ref["phase"][i]]), node=str(vocab[ref["node"][i]]),
                next_phase_after=int(switches[0]) if len(switches) else None,
                support=int(files[0]["dense_support"][i]),
                forecast=[float(f["dense"][READS.index("tree"), i]) for f in files],
                realized=[float(r["gain"][i]) for r in rows] if valid[i] else None))
        report["windows"].append(item)
    (args.out/"summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("results/symbol_parallel_rc_262k"))
    p.add_argument("--source", type=Path, default=Path("results/symbol_edge_262k"))
    p.add_argument("--out", type=Path, default=Path("results/symbol_stage_conditions"))
    p.add_argument("--corpus", type=Path, default=Path("../data/wiki_zhihu/corpus.txt"))
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 23])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--trace", type=int, nargs="+", default=[])
    p.add_argument("--step", choices=("all", "measure", "evaluate", "summary"), default="all")
    args = p.parse_args()
    if args.step in ("measure", "all"):
        offsets = sorted(FIT + CHECK + RECHECK + EXAMPLES)
        with np.load(args.source/"data.npz") as data:
            prepare(argparse.Namespace(out=args.out, corpus=args.corpus, train=len(data["train"]),
                                       vocab=len(data["vocab"]), vocab_from=args.source/"data.npz",
                                       offsets=offsets, length=data["dev"].shape[1]-WARMUP))
        with ProcessPoolExecutor(args.workers) as pool:
            jobs = [pool.submit(measure, args, seed, i) for i in range(len(offsets)) for seed in args.seeds]
            for job in as_completed(jobs):
                print(job.result(), flush=True)
    if args.step in ("evaluate", "all"):
        with ProcessPoolExecutor(min(len(args.seeds), args.workers)) as pool:
            for seed in pool.map(evaluate, [args]*len(args.seeds), args.seeds):
                print("evaluated", seed, flush=True)
    if args.step in ("summary", "all"):
        summarize(args)


if __name__ == "__main__":
    main()
