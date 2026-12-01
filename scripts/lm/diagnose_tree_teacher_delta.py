"""Can the older tree summary reconstruct the frozen SSM's history correction?"""

import argparse
import gzip
import pickle
from time import perf_counter

from diagnose_tree_summary_information import (
    ARMS, BOUNDARIES, CHECKPOINT, DIM, ROOT, SOURCE, WIDTH, StructuralSubstrateBundle,
    chunk_rows, describe, dump, encode, frozen_features, native_logits, np, paired, prepare, recurrent_rows, rows,
)
from eval_online_history_feedback import BASE


OUT = BASE / "tree_teacher_delta"
SPLITS = {"fit": (249_800_000, 1536), "dev_a": (253_800_000, 384), "dev_b": (254_700_000, 384)}
PENALTY = 0.01


def prepare_split(model, ids, memory, basis, observations):
    split = prepare(model, ids, chunk_rows(memory, ids), memory, basis, observations)
    suffix = ids[:, BOUNDARIES[:, None] - np.arange(64, 0, -1)].reshape(-1, 64)
    states = recurrent_rows(model, suffix, chunk_rows(memory, suffix), [-1])[:, 0]
    split["recent64"] = states[ids[:, BOUNDARIES].ravel() > 0]
    return split


def fit_delta(features, delta):
    center = features.mean(axis=0)
    scale = features.std(axis=0).clip(0.01)
    normalized = ((features - center) / scale).astype(np.float64)
    bias = delta.mean(axis=0)
    gram = normalized.T @ normalized
    gram.flat[::len(gram) + 1] += PENALTY * len(normalized)
    weights = np.linalg.solve(gram, normalized.T @ (delta - bias)).astype(np.float32)
    return center, scale, bias, weights


def log_probabilities(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def teacher_distance(logits, teacher, split):
    # UNK is masked in both distributions. Slice it before taking the log ratio.
    teacher_p, teacher_log = teacher
    log_p = log_probabilities(logits[:, 1:])
    kl = np.sum(teacher_p * (teacher_log - log_p), axis=1, dtype=np.float64)
    groups = split["groups"]
    n = np.bincount(groups)
    return np.column_stack((n, np.bincount(groups, weights=kl), np.zeros(len(n))))


def compare(base, trial, absolute):
    return {"mean": float(trial[:, 1].sum() / trial[:, 0].sum()),
            "minus_recent": paired(base, trial)[absolute]}


def evaluate(model, split, recent, basis, readout, fitted, bias, *, comparisons=()):
    student = native_logits(model, split[recent])
    full = native_logits(model, split["full"])
    full_log = log_probabilities(full[:, 1:])
    teacher = (np.exp(full_log), full_log)
    full_rows, student_rows = rows(full, split), rows(student, split)
    student_kl = teacher_distance(student, teacher, split)
    actual_delta = split["full"] - split[recent]
    projected_delta = actual_delta @ basis
    # This reference knows the true state difference; its logits use the same fixed rank.
    rank_reference = student + projected_delta @ readout
    origin = {"nll": describe(student_rows)["nll"], "top8": describe(student_rows)["top8"],
              "teacher_kl": float(student_kl[:, 1].sum() / student_kl[:, 0].sum())}
    report = {"recent": origin, "full_minus_recent": paired(student_rows, full_rows), "arms": {}}
    evaluations = {}

    def record(name, logits):
        scores = rows(logits, split)
        kl = teacher_distance(logits, teacher, split)
        report["arms"][name] = {
            "native": describe(scores), "native_minus_recent": paired(student_rows, scores),
            "teacher_kl": compare(student_kl, kl, "nll"),
        }
        evaluations[name] = (kl, scores)
        return kl, scores

    record("known_rank24_difference", rank_reference)
    record("mean_difference", student + bias @ readout)
    for arm, (center, scale, baseline, weights) in fitted.items():
        x = (split["features"][arm] - center) / scale
        shuffled = (split["shuffled"][arm] - center) / scale
        correction = x @ weights + baseline
        effect = student + correction @ readout
        swap_effect = student + (shuffled @ weights + baseline) @ readout
        actual_kl, actual_scores = record(arm, effect)
        swap_kl = teacher_distance(swap_effect, teacher, split)
        mean_error = np.mean((projected_delta - baseline) ** 2, dtype=np.float64)
        residual_error = np.mean((projected_delta - correction) ** 2, dtype=np.float64)
        report["arms"][arm].update({
            "teacher_kl_shuffled_minus_actual": paired(actual_kl, swap_kl)["nll"],
            "native_shuffled_minus_actual": paired(actual_scores, rows(swap_effect, split)),
            "projected_delta_r2_over_mean": float(1.0 - residual_error / mean_error),
        })
        if arm in split.get("routing_controls", {}):
            wrong = (split["routing_controls"][arm] - center) / scale
            control = student + (wrong @ weights + baseline) @ readout
            report["arms"][arm]["wrong_route_minus_actual"] = {
                "teacher_kl": paired(actual_kl, teacher_distance(control, teacher, split))["nll"],
                "native": paired(actual_scores, rows(control, split)),
            }
    for trial, reference in comparisons:
        a_kl, a_native = evaluations[reference]
        b_kl, b_native = evaluations[trial]
        report.setdefault("arm_differences", {})[f"{trial}_minus_{reference}"] = {
            "teacher_kl": paired(a_kl, b_kl)["nll"],
            "native": paired(a_native, b_native),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = OUT.with_name(f"{OUT.name}_smoke") if args.smoke else OUT
    out.mkdir(parents=True, exist_ok=True)
    destination = out / "summary.json"
    if destination.exists():
        parser.error("this report already exists")
    with gzip.open(SOURCE, "rb") as stream:
        model = pickle.load(stream)
    if model.W_history_ is not None or model.vocab_size != 4096:
        raise ValueError("Expected the frozen 176M V4096 control")
    known = model.W_out_[:, 1:]
    _, vectors = np.linalg.eigh(known @ known.T)
    basis = vectors[:, -DIM:].copy()
    readout = np.ascontiguousarray(basis.T @ model.W_out_)
    observations = frozen_features(model.E_, width=DIM)
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    corpus = ROOT.parent / "data/wiki_zhihu/corpus.txt"
    report = {"checkpoint": str(SOURCE), "basis_rank": DIM, "leaf": 32, "tree_excludes_recent": 64,
              "penalty": PENALTY, "splits": {}, "dev": {}}
    batches = {}
    for name, (offset, count) in SPLITS.items():
        count = min(count, 12) if args.smoke else count
        begin = perf_counter()
        ids = encode(corpus, bundle, offset, count * WIDTH).reshape(-1, WIDTH)
        batch = prepare_split(model, ids, bundle.chunk_memory, basis, observations)
        batches[name] = batch
        report["splits"][name] = {"offset": offset, "blocks": count, "n": len(batch["targets"])}
        print("PREPARE", name, report["splits"][name], f"{perf_counter() - begin:.1f}s", flush=True)
    del bundle
    train = batches.pop("fit")
    for recent in ("short", "recent64"):
        delta = (train["full"] - train[recent]) @ basis
        fitted = {arm: fit_delta(train["features"][arm], delta) for arm in ARMS}
        bias = delta.mean(axis=0)
        for name, split in batches.items():
            metrics = evaluate(model, split, recent, basis, readout, fitted, bias)
            report["dev"].setdefault(name, {})[recent] = metrics
            print("DEV", name, recent, {"baseline": metrics["recent"], **{
                arm: (values["native_minus_recent"]["nll"]["delta"], values["teacher_kl"]["minus_recent"]["delta"])
                for arm, values in metrics["arms"].items()}}, flush=True)
    for name, split in batches.items():
        a = rows(native_logits(model, split["short"]), split)
        b = rows(native_logits(model, split["recent64"]), split)
        report["dev"][name]["recent64_minus_short32"] = paired(a, b)
    dump(destination, report)


if __name__ == "__main__":
    main()
