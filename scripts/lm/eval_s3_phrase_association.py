"""Evaluate candidate-only forward associations on causal reference prefixes."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for directory, _, _ in os.walk(ROOT / "core"):
    sys.path.insert(0, directory)
from substrate_bundle import StructuralSubstrateBundle

PROMPT, CONTINUATION = 256, 100
MIN_AGE, MAX_AGE = 97, 384
WINDOW = 32
POOL_LIMIT = 32
SPLITS = {"calibration": 258_000_000, "validation": 259_200_000}
WEIGHTS = (0.0, 0.10, 0.25, 0.50)


def emit(label, values):
    print(label, json.dumps(values, ensure_ascii=False), flush=True)


def read_tokens(stream, length, vocab):
    part = stream.read(length)
    if len(part) != length:
        raise EOFError(f"Expected {length} characters, read {len(part)}")
    return np.fromiter((vocab.get(ch, 0) for ch in part), dtype=np.int32, count=length)


def read_dev(corpus, vocab, blocks):
    width = PROMPT + CONTINUATION
    position = 0
    with corpus.open(encoding="utf-8", errors="replace") as stream:
        for name, offset in SPLITS.items():
            while position < offset:
                part = stream.read(min(offset - position, 16_000_000))
                if not part:
                    raise EOFError(offset)
                position += len(part)
            tokens = read_tokens(stream, blocks * width, vocab)
            position += len(tokens)
            yield name, tokens.reshape(blocks, width)


def phrases(tokens, chunks):
    for start in range(len(tokens)):
        for size in (2, 3, 4):
            if start + size <= len(tokens):
                atoms = tuple(tokens[start:start + size])
                uid = chunks.get(atoms)
                if uid is not None:
                    yield start, uid


def select_cases(blocks, chunks, atoms, limit):
    """Keep one target per block, with a real same-head competitor in the prompt."""
    rng = np.random.default_rng(313)
    cases, seen_targets = [], set()
    for block_id in rng.permutation(len(blocks)):
        sequence = blocks[block_id].tolist()
        seen = list(phrases(sequence[:PROMPT], chunks))
        reference = sequence[PROMPT:]
        for offset, target in phrases(reference, chunks):
            head = atoms[target][0]
            if target in seen_targets:
                continue
            pool = defaultdict(list)
            for start, uid in seen:
                age = PROMPT + offset - start
                length = len(atoms[uid])
                if not MIN_AGE <= age <= MAX_AGE or length > CONTINUATION - offset:
                    continue
                # A nested chunk that also matches the reference is not a distractor.
                if uid != target and atoms[uid] == tuple(reference[offset:offset + length]):
                    continue
                pool[uid].append(start)
            same_head = {uid for uid in pool if atoms[uid][0] == head}
            if target not in pool or len(same_head) < 2 or len(pool) < 16:
                continue
            cases.append((int(block_id), sequence, offset, target, dict(pool)))
            seen_targets.add(target)
            break
        if len(cases) == limit:
            break
    return cases


class PhraseAssociations:
    """Count preceding cues only for the short phrases the reranker can score."""

    def __init__(self, candidates, pairs, n_units):
        self.n_units = n_units
        self.candidates = np.zeros(n_units, dtype=bool)
        self.candidates[list(candidates)] = True
        self.target_counts = np.zeros(n_units, dtype=np.int64)
        self.background_counts = np.zeros(n_units, dtype=np.int64)
        self.background_windows = 0
        self.pair_keys = np.array(sorted(pairs), dtype=np.int64)
        self.pair_counts = np.zeros(len(self.pair_keys), dtype=np.int64)

    def ingest(self, units):
        windows = np.lib.stride_tricks.sliding_window_view(units, WINDOW + 1)
        background = windows[::127, :-1]
        self.background_windows += len(background)
        cues = np.sort(background, axis=1)
        unique = np.ones_like(cues, dtype=bool)
        unique[:, 1:] = cues[:, 1:] != cues[:, :-1]
        self.background_counts += np.bincount(cues[unique], minlength=self.n_units)
        if not self.pair_keys.size:
            return

        positions = np.flatnonzero(self.candidates[units[WINDOW:]])
        for start in range(0, len(positions), 16_384):
            selected = windows[positions[start:start + 16_384]]
            targets = selected[:, -1]
            self.target_counts += np.bincount(targets, minlength=self.n_units)
            cues = np.sort(selected[:, :-1], axis=1)
            unique = cues != targets[:, None]
            unique[:, 1:] &= cues[:, 1:] != cues[:, :-1]
            codes = cues.astype(np.int64) * self.n_units + targets[:, None]
            codes = codes[unique]
            indices = np.searchsorted(self.pair_keys, codes)
            indices = np.minimum(indices, len(self.pair_keys) - 1)
            hits = indices[self.pair_keys[indices] == codes]
            occupied, counts = np.unique(hits, return_counts=True)
            self.pair_counts[occupied] += counts

    def count_lookup(self):
        return dict(zip(self.pair_keys.tolist(), self.pair_counts.tolist()))

    def score(self, target, slots, atoms, salient, counts):
        target_atoms = set(atoms[target])
        evidence = []
        for cue, weight in slots:
            # The candidate itself and its components cannot vote for their own retrieval.
            if cue == target or not salient[cue] or target_atoms.intersection(atoms.get(cue, (cue,))):
                continue
            count = counts.get(cue * self.n_units + target, 0)
            if not count:
                continue
            background = (self.background_counts[cue] + 0.5) / (self.background_windows + 1)
            expected = self.target_counts[target] * background
            # Shrink single observations and bound extreme PMI from rare cues.
            lift = max(0.0, float(np.log((count + 4 * background) / (expected + 4 * background))))
            confidence = count / (count + 4)
            if lift > 0:
                evidence.append(weight * confidence * min(lift / 4, 1.0))
        if not evidence:
            return 0.0
        strongest = sorted(evidence, reverse=True)[:3]
        return 0.25 * strongest[0] if len(strongest) == 1 else sum(strongest) / 3


def state_key(state):
    first = state.s / max(float(np.linalg.norm(state.s)), 1e-8)
    second = state.s2 / max(float(np.linalg.norm(state.s2)), 1e-8)
    return np.concatenate((np.sqrt(0.8) * first, np.sqrt(0.2) * second))


def rank(scores, target):
    """Average rank over ties, with the expected hit rate at each cutoff."""
    value = scores[target]
    ahead = sum(1 for score in scores.values() if score > value + 1e-9)
    ties = sum(1 for score in scores.values() if abs(score - value) <= 1e-9)
    positions = range(ahead + 1, ahead + ties + 1)
    return (sum(1 / position for position in positions) / ties,
            max(0, min(ties, 1 - ahead)) / ties,
            max(0, min(ties, 4 - ahead)) / ties)


def prepare_queries(bundle, cases):
    temp, model = bundle.temp_memory, bundle.stateful_policy
    ci = temp._context_integrator
    atoms = bundle.chunk_memory.chunk_to_atoms_
    queries = []
    for block_id, sequence, offset, target, pool in cases:
        temp.reset()
        at = PROMPT + offset
        starts = {start for positions in pool.values() for start in positions}
        keys = {}
        for i, token in enumerate(sequence[:at]):
            if i in starts:
                keys[i] = state_key(model.state)
            temp.observe(token, source="external")
        query = state_key(model.state)
        prev = sequence[at - 1]
        cosine = {
            uid: max(float(keys[start] @ query) + 0.10 * (start > 0 and sequence[start - 1] == prev)
                     for start in positions)
            for uid, positions in pool.items()
        }
        # This benchmark conditions on recall: keep the target and same-head distractors.
        # Fill the remaining slots by the shared cosine baseline.
        head = atoms[target][0]
        order = sorted(pool, key=lambda uid: (uid != target, atoms[uid][0] != head, -cosine[uid], uid))[:POOL_LIMIT]
        cosine = {uid: cosine[uid] for uid in order}
        max_weight = max(ci._slots.values(), default=1.0)
        slots = [(uid, weight / max_weight) for uid, weight in ci._slots.items()]
        graph_scores = {uid: score for uid, score, _ in ci.contextual_unit_scores(ci.n_units)}
        graph = {uid: float(graph_scores.get(uid, 0.0)) for uid in order}
        queries.append((block_id, offset, target, cosine, graph, slots))
    return queries


def evaluate(bundle, queries, associations, rare):
    atoms = bundle.chunk_memory.chunk_to_atoms_
    salient = bundle.temp_memory._context_integrator.is_salient_
    counts = associations.count_lookup()
    rows = []
    for block_id, offset, target, cosine, graph, slots in queries:
        order = list(cosine)
        head = atoms[target][0]
        sparse = {uid: associations.score(uid, slots, atoms, salient, counts) for uid in order}
        methods = {"cosine": cosine, "graph": graph, "sparse": sparse}
        for weight in WEIGHTS[1:]:
            methods[f"fusion_{weight:g}"] = {uid: cosine[uid] + weight * sparse[uid] for uid in order}
        same_head = [uid for uid in order if atoms[uid][0] == head]
        rows.append({
            "block": block_id, "offset": offset, "target": "".join(bundle.itos[a] for a in atoms[target]),
            "rare_head": bool(rare[head]),
            "pool": len(order), "same_head": len(same_head), "target_train_count": int(associations.target_counts[target]),
            "target_graph": graph[target], "target_sparse": sparse[target],
            "graph_coverage": sum(score > 0 for score in graph.values()) / len(order),
            "sparse_coverage": sum(score > 0 for score in sparse.values()) / len(order),
            "metrics": {name: rank(scores, target) for name, scores in methods.items()},
            "same_head_metrics": {
                name: rank({uid: scores[uid] for uid in same_head}, target) for name, scores in methods.items()
            },
        })
    return rows


def summarize(rows):
    result = {
        "cases": len(rows), "mean_pool": float(np.mean([r["pool"] for r in rows])),
        "targets_in_train": sum(r["target_train_count"] > 0 for r in rows),
        "target_graph_scored": sum(1 for r in rows if r["target_graph"] > 0),
        "target_sparse_scored": sum(1 for r in rows if r["target_sparse"] > 0),
        "mean_graph_coverage": float(np.mean([r["graph_coverage"] for r in rows])),
        "mean_sparse_coverage": float(np.mean([r["sparse_coverage"] for r in rows])),
    }
    for field in ("metrics", "same_head_metrics"):
        result[field] = {
            name: dict(zip(("mrr", "recall1", "recall4"), np.mean([r[field][name] for r in rows], axis=0).tolist()))
            for name in rows[0][field]
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT.parent / "data/wiki_zhihu/corpus.txt")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/wiki_zhihu_64m_v4096_p01_p02.pkl.gz")
    parser.add_argument("--train-chars", type=int, default=64_000_000)
    parser.add_argument("--blocks", type=int, default=2200)
    parser.add_argument("--cases", type=int, default=100)
    parser.add_argument("--output", type=Path, default=ROOT / "results/ssm_training_check/s3_phrase_association.json")
    args = parser.parse_args()
    if not 0 < args.train_chars <= 64_000_000 or not 0 < args.blocks <= 2247 or args.cases <= 0:
        parser.error("Use 1–64M training characters, 1–2247 blocks per dev split and a positive case limit.")
    bundle = StructuralSubstrateBundle.load(str(args.checkpoint))
    cm = bundle.chunk_memory
    priors = bundle.class_policy.feature_map.global_probs_
    rare = (priors > 0) & (priors <= np.median(priors[1:]))
    rare[0] = False
    chunks = {atoms: uid for atoms, uid in cm.atoms_to_chunk_.items()
              if 2 <= len(atoms) <= 4 and all(atoms) and "".join(bundle.itos[a] for a in atoms).isalpha()}
    splits = {
        name: select_cases(blocks, chunks, cm.chunk_to_atoms_, args.cases)
        for name, blocks in read_dev(args.corpus, bundle.vocab, args.blocks)
    }
    if not all(splits.values()):
        raise RuntimeError(f"No hard cases in at least one split: { {name: len(cases) for name, cases in splits.items()} }")
    emit("SETUP", {"splits": {name: len(cases) for name, cases in splits.items()}})
    # Slot and SSM updates do not use the circuit field in this ranking-only evaluation.
    temp = bundle.temp_memory
    if temp.circuit_field is not None:
        temp.circuit_field.close()
        temp.circuit_field = None
    queries = {name: prepare_queries(bundle, cases) for name, cases in splits.items()}
    candidates, pairs = set(), set()
    for query_set in queries.values():
        for _, _, _, cosine, _, slots in query_set:
            candidates.update(cosine)
            pairs.update(cue * cm.n_total_units + uid for uid in cosine for cue, _ in slots)
    emit("QUERIES", {"candidates": len(candidates), "pairs": len(pairs)})
    associations = PhraseAssociations(candidates, pairs, cm.n_total_units)
    with args.corpus.open(encoding="utf-8", errors="replace") as stream:
        for start in range(0, args.train_chars, 2_000_000):
            tokens = read_tokens(stream, min(args.train_chars - start, 2_000_000), bundle.vocab)
            units = cm.parse_stream(tokens)
            if len(units) > WINDOW:
                associations.ingest(units)
            if (start + len(tokens)) % 8_000_000 == 0 or start + len(tokens) == args.train_chars:
                emit("FIT", {"characters": start + len(tokens), "observed_pairs": int(np.count_nonzero(associations.pair_counts))})
    results, summaries = {}, {}
    for name, query_set in queries.items():
        results[name] = evaluate(bundle, query_set, associations, rare)
        summaries[name] = summarize(results[name])
        rare_rows = [row for row in results[name] if row["rare_head"]]
        summaries[name]["rare_head"] = summarize(rare_rows) if rare_rows else {"cases": 0}
        emit(name.upper(), summaries[name])
    calibration = summaries["calibration"]["metrics"]
    selected = max(("cosine", *(f"fusion_{w:g}" for w in WEIGHTS[1:])),
                   key=lambda name: calibration[name]["mrr"])
    emit("SELECTED", {"method": selected, "validation": summaries["validation"]["metrics"][selected]})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"train_chars": args.train_chars, "offsets": SPLITS,
                                      "selected": selected, "summary": summaries, "cases": results},
                                     ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
