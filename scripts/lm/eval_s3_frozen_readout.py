"""Train a small phrase/null scorer on frozen SSM states and evaluate it causally."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import json

from eval_s3_phrase_association import (
    CONTINUATION, MAX_AGE, MIN_AGE, PROMPT, ROOT, StructuralSubstrateBundle, emit, np, phrases,
)

SPLITS = {
    "train": (60_000_000, 4_000_000, 400),
    "calibration": (258_000_000, 780_000, 120),
    "validation": (259_200_000, 780_000, 160),
}
FALSE_TRIGGER_TARGET = 0.05
ARMS = {
    "static": (0, 1, 2, 3, 4, 5),
    "layer1": (0, 1, 2, 3, 4, 5, 6, 8),
    "layer2": (0, 1, 2, 3, 4, 5, 7, 9),
    "both": tuple(range(10)),
}


def read_slice(corpus, offset, length):
    with corpus.open(encoding="utf-8", errors="replace") as stream:
        while offset:
            part = stream.read(min(offset, 16_000_000))
            if not part:
                raise EOFError(offset)
            offset -= len(part)
        part = stream.read(length)
        if len(part) != length:
            raise EOFError(f"Expected {length} characters, read {len(part)}")
    return part


@dataclass
class Query:
    group: str
    features: np.ndarray
    cosine: np.ndarray
    ssm: np.ndarray
    positive: np.ndarray
    rare: bool


def sample_blocks(tokens, atoms, chunks, rare_head, limit, split):
    """Sample a challenge pair per block and an unconditioned query in evaluation."""
    width = PROMPT + CONTINUATION
    rng = np.random.default_rng(919)
    regular = 0
    extra_rare = 0
    rare_limit = max(2, limit // 4)
    for block in rng.permutation(len(tokens) // width):
        sequence = tokens[block * width:(block + 1) * width].tolist()
        occurrences = list(phrases(sequence[:PROMPT], chunks))
        if not occurrences:
            continue
        candidates = {}
        for offset, uid in phrases(sequence[PROMPT:], chunks):
            candidates.setdefault(offset, set()).add(uid)
        if regular == limit:
            starts_by_uid = {}
            for start, uid in occurrences:
                starts_by_uid.setdefault(uid, []).append(start)
            if not any(rare_head[atoms[uid][0]] and
                       any(MIN_AGE <= PROMPT + off - start <= MAX_AGE for start in starts_by_uid.get(uid, ()))
                       for off, targets in candidates.items() for uid in targets):
                continue
        points = {}
        # Eligibility depends only on the observed prompt, age and generation budget.
        for offset in range(CONTINUATION - 1):
            pool = {}
            for start, uid in occurrences:
                if MIN_AGE <= PROMPT + offset - start <= MAX_AGE and len(atoms[uid]) <= CONTINUATION - offset:
                    pool.setdefault(uid, []).append(start)
            if pool:
                positives = candidates.get(offset, set()).intersection(pool)
                points[offset] = (pool, positives)
        positive_offsets = [off for off, (_, pos) in points.items() if pos]
        null_offsets = [off for off, (_, pos) in points.items() if not pos]
        selected = {}
        if split != "train" and regular < limit:
            natural_offset = int(rng.integers(CONTINUATION - 1))
            # Positions without an eligible phrase are automatic abstentions.
            selected[natural_offset] = ("natural", *points.get(natural_offset, ({}, set())))
        if positive_offsets and null_offsets:
            uncommon = [off for off in positive_offsets
                        if all(rare_head[atoms[uid][0]] for uid in points[off][1])]
            if regular == limit and not uncommon:
                continue
            target_offset = int(rng.choice(uncommon or positive_offsets))
            nearby_null = [off for off in null_offsets if abs(off - target_offset) <= 16]
            null_offset = int(rng.choice(nearby_null or null_offsets))
            if split == "train":
                selected[target_offset] = ("challenge", *points[target_offset])
                selected[null_offset] = ("challenge", *points[null_offset])
            else:
                # A position can serve both cohorts with identical features.
                for off in (target_offset, null_offset):
                    if off in selected:
                        selected[off] = ("both", *points[off])
                    else:
                        selected[off] = ("challenge", *points[off])
        if not selected:
            continue
        yield sequence, selected
        if regular < limit:
            regular += 1
        else:
            extra_rare += 1
        if regular == limit and extra_rare == rare_limit:
            break


def unit(x):
    return x / max(float(np.linalg.norm(x)), 1e-8)


def log_probs(logits):
    logits = logits.copy()
    logits[0] = -np.inf
    peak = logits.max()
    shifted = logits - peak
    return shifted - np.log(np.exp(shifted).sum())


def features_at(model, state, sequence, offset, pool, positives, keys, atoms, priors, rare, group):
    if not pool:
        return Query(group, np.empty((0, 10), np.float32), np.empty(0), np.empty(0),
                     np.empty(0, bool), False)
    uids = list(pool)
    heads = [atoms[uid][0] for uid in uids]
    at = PROMPT + offset
    recent_key, slow_key = unit(state.s), unit(state.s2)
    layer1_logits = log_probs(state.s @ model.W_out_ + 0.5 * model.b_out_)
    layer2_logits = log_probs(state.s2 @ model.W_out_ + 0.5 * model.b_out_)
    ssm = log_probs(model._effective_readout_vec(state, self_mode=offset > 0) @ model.W_out_ + model.b_out_)
    starts = np.array(sorted({start for positions in pool.values() for start in positions}))
    index = {start: i for i, start in enumerate(starts.tolist())}
    local_sim = np.stack([keys[start][0] for start in starts]) @ recent_key
    slow_sim = np.stack([keys[start][1] for start in starts]) @ slow_key
    same_prev = (starts > 0) & (np.asarray(sequence)[starts - 1] == sequence[at - 1])
    features, cosine = [], []
    for uid, head in zip(uids, heads):
        pos = pool[uid]
        indices = [index[start] for start in pos]
        features.append([
            1.0, len(atoms[uid]), np.log1p(len(pos)), (at - max(pos)) / MAX_AGE,
            np.log(max(priors[head], 1e-9)), float(same_prev[indices].any()),
            float(local_sim[indices].max()), float(slow_sim[indices].max()),
            float(layer1_logits[head]), float(layer2_logits[head]),
        ])
        joint = 0.8 * local_sim[indices] + 0.2 * slow_sim[indices] + 0.10 * same_prev[indices]
        cosine.append(joint.max())
    positive = np.array([uid in positives for uid in uids])
    # Report the old rarity restriction without applying it to the shared candidate pool.
    eligible = np.asarray(rare[heads], dtype=bool)
    return Query(group, np.asarray(features, np.float32), np.asarray(cosine), ssm[heads],
                 positive, bool(positives) and bool(eligible[positive].all()))


def extract(bundle, corpus, split, limit_scale):
    model, cm = bundle.stateful_policy, bundle.chunk_memory
    p = bundle.class_policy.feature_map.global_probs_
    rare = (p > 0) & (p <= np.median(p[1:]))
    rare[0] = False
    atoms = cm.chunk_to_atoms_
    chunks = {a: uid for a, uid in cm.atoms_to_chunk_.items()
              if 2 <= len(a) <= 4 and all(a) and "".join(bundle.itos[t] for t in a).isalpha()}
    offset, length, limit = SPLITS[split]
    raw = read_slice(corpus, offset, length)
    tokens = np.fromiter((bundle.vocab.get(ch, 0) for ch in raw), dtype=np.int32, count=len(raw))
    queries = []
    for block_no, (sequence, selected) in enumerate(sample_blocks(
        tokens, atoms, chunks, rare, max(2, int(limit * limit_scale)), split
    ), 1):
        keys = {}
        model.reset_state()
        starts = {s for _, pool, _ in selected.values() for pp in pool.values() for s in pp}
        last = PROMPT + max(selected)
        for i in range(last + 1):
            if i == PROMPT:
                model.pin_macro_anchor()
            if i in starts:
                keys[i] = (unit(model.state.s), unit(model.state.s2))
            if i >= PROMPT and i - PROMPT in selected:
                group, pool, positives = selected[i - PROMPT]
                queries.append(features_at(model, model.state, sequence, i - PROMPT,
                                           pool, positives, keys, atoms, p, rare, group))
            if i < last and sequence[i]:
                matched = cm.match_suffix_units(sequence[max(0, i - 5):i + 1])
                cid = matched[0] if matched and matched[0] >= cm.vocab_size else 0
                model.observe(sequence[i], chunk_id=cid, source="external" if i < PROMPT else "self")
        if block_no % 50 == 0:
            emit("EXTRACT", {"split": split, "blocks": block_no, "queries": len(queries)})
    return queries


class Readout:
    """Grouped softmax over all eligible phrases and a null action with logit zero."""

    def __init__(self, queries, features):
        self.features = list(features)
        labelled = [q for q in queries if len(q.features)]
        counts = np.array([len(q.features) + 1 for q in labelled], dtype=np.int32)
        starts = np.cumsum(counts) - counts
        group = np.repeat(np.arange(len(counts)), counts)
        observed = np.concatenate([q.features[:, self.features] for q in labelled])
        self.center = observed.mean(axis=0)
        self.scale = observed.std(axis=0).clip(1e-4)
        # Keep the candidate-vs-null intercept as a learnable feature.
        self.center[0], self.scale[0] = 0, 1
        xs = np.zeros((counts.sum(), len(features)), dtype=np.float64)
        positive = np.zeros(counts.sum(), dtype=bool)
        for start, count, q in zip(starts, counts, labelled):
            xs[start + 1:start + count] = self.transform(q)
            positive[start] = not q.positive.any()
            positive[start + 1:start + count] = q.positive
        weights = np.zeros(len(features))
        first = np.zeros_like(weights)
        second = np.zeros_like(weights)
        for step in range(1, 251):
            logits = xs @ weights
            exp = np.exp(logits - np.maximum.reduceat(logits, starts)[group])
            all_prob = exp / np.add.reduceat(exp, starts)[group]
            gold_logits = np.where(positive, logits, -np.inf)
            gold_exp = np.exp(gold_logits - np.maximum.reduceat(gold_logits, starts)[group])
            gold_prob = gold_exp / np.add.reduceat(gold_exp, starts)[group]
            grad = (xs.T @ (all_prob - gold_prob)) / len(counts) + 0.002 * weights
            first = 0.9 * first + 0.1 * grad
            second = 0.999 * second + 0.001 * grad ** 2
            weights -= 0.04 * (first / (1 - 0.9 ** step)) / (np.sqrt(second / (1 - 0.999 ** step)) + 1e-8)
        self.weights = weights

    def transform(self, query):
        return (query.features[:, self.features] - self.center) / self.scale

    def __call__(self, query):
        return self.transform(query) @ self.weights


def score_queries(queries, scorer):
    rows = []
    for q in queries:
        scores = scorer(q)
        if not len(scores):
            rows.append((q.group, False, False, -np.inf, False, 0., 0.))
            continue
        best = float(scores.max())
        have = bool(q.positive.any())
        if have:
            best_gold = scores[q.positive].max()
            ahead = np.count_nonzero(scores > best_gold)
            ties = np.count_nonzero(scores == best_gold)
            good_ties = np.count_nonzero((scores == best_gold) & q.positive)
            rank1 = float(good_ties / ties) if ahead == 0 else 0.0
            # Expected Recall@4 in the tie group containing the best gold.
            slots = min(int(ties), max(0, 4 - int(ahead)))
            no_hit = 1.0
            for i in range(slots):
                no_hit *= max(0, int(ties - good_ties) - i) / (int(ties) - i)
            recall4 = 1.0 - no_hit
        else:
            rank1, recall4 = 0.0, 0.0
        rows.append((q.group, have, q.rare, best, True, rank1, recall4))
    return rows


def threshold_for(rows):
    negatives = sorted((score for group, have, _, score, _, _, _ in rows
                        if group in ("natural", "both") and not have), reverse=True)
    if not negatives:
        raise ValueError("No natural negatives to calibrate the gate")
    return negatives[int(FALSE_TRIGGER_TARGET * len(negatives))]


def summarize(rows, threshold, cohort):
    selected = [r for r in rows if r[0] in (cohort, "both")]
    positives = [r for r in selected if r[1]]
    negatives = [r for r in selected if not r[1]]
    rare = [r for r in positives if r[2]]
    return {
        "positive": len(positives), "null": len(negatives), "rare_positive": len(rare),
        "rank1": sum(r[5] for r in positives), "recall4": sum(r[6] for r in positives),
        "rare_rank1": sum(r[5] for r in rare),
        "correct_trigger": sum(r[5] for r in positives if r[4] and r[3] > threshold),
        "wrong_trigger": sum(1 - r[5] for r in positives if r[4] and r[3] > threshold),
        "false_trigger": sum(1 for r in negatives if r[4] and r[3] > threshold),
        "rare_correct_trigger": sum(r[5] for r in rare if r[4] and r[3] > threshold),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=ROOT.parent / "data/wiki_zhihu/corpus.txt")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/wiki_zhihu_64m_v4096_p01_p02.pkl.gz")
    parser.add_argument("--output", type=Path, default=ROOT / "results/ssm_training_check/s3_frozen_readout.json")
    parser.add_argument("--limit-scale", type=float, default=1.0, help="Fraction of the default blocks for a smoke run.")
    args = parser.parse_args()
    if not 0 < args.limit_scale <= 1:
        parser.error("--limit-scale must be in (0, 1]")
    bundle = StructuralSubstrateBundle.load(str(args.checkpoint))
    samples = {}
    for split in SPLITS:
        samples[split] = extract(bundle, args.corpus, split, args.limit_scale)
        emit("SPLIT", {"split": split, "queries": len(samples[split]),
                       "positives": sum(1 for q in samples[split] if q.positive.any())})
    scorers = {"cosine": lambda q: q.cosine, "ssm_head": lambda q: q.ssm}
    for name, indices in ARMS.items():
        scorers[name] = Readout(samples["train"], indices)
    results = {}
    for name, scorer in scorers.items():
        calibration = score_queries(samples["calibration"], scorer)
        validation = score_queries(samples["validation"], scorer)
        threshold = threshold_for(calibration)
        result = {"threshold": threshold if np.isfinite(threshold) else None}
        for split, rows in (("calibration", calibration), ("validation", validation)):
            result[split] = {cohort: summarize(rows, threshold, cohort) for cohort in ("challenge", "natural")}
        if isinstance(scorer, Readout):
            result["weights"] = scorer.weights.tolist()
            result["center"] = scorer.center.tolist()
            result["scale"] = scorer.scale.tolist()
        results[name] = result
        emit("ARM", {"name": name, **result})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"splits": SPLITS, "arms": results}, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
