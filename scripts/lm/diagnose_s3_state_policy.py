"""Separate long-state signal, readout, and policy on matched reference prefixes."""

from collections import defaultdict
import gzip
import json
import os
from pathlib import Path
import pickle

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
from eval_s3_phrase_association import (
    CONTINUATION, POOL_LIMIT, PROMPT, StructuralSubstrateBundle,
    emit, np, read_dev, select_cases, phrases,
)

OUT = ROOT / "results/ssm_training_check"
CORPUS = ROOT.parent / "data/wiki_zhihu/corpus.txt"
BASE = ROOT / "checkpoints/wiki_zhihu_64m_v4096_p01_p02.pkl.gz"
FOUR = OUT / "s1_pilot/four_heads_two_slow.pkl.gz"


def replay(model, cm, sequence):
    model.reset_state()
    chunks = cm.match_stream_chunks(sequence)
    for token, local_chunk in zip(sequence, chunks.tolist()):
        if token:
            model.observe(token, chunk_id=cm.vocab_size - 1 + local_chunk if local_chunk else 0)
    return model.state


def logits(model, state, self_mode=False, slow_start=None):
    out = model._effective_readout_vec(state, self_mode=self_mode) @ model.W_out_ + model.b_out_
    if slow_start is not None:
        out -= (state.r_hat[slow_start:] @ model.W_fw_out_[slow_start:]) @ model.W_out_
    out[0] = -np.inf
    return out


def head_metrics(scores, target):
    rank = 1 + int(np.count_nonzero(scores > scores[target]))
    peak = float(scores.max())
    nll = peak + float(np.log(np.exp(scores - peak).sum())) - float(scores[target])
    return {"rank": rank, "nll": nll}


def tail_pairs(model, cm, state, prefix, target, alternatives, slow_start=None, self_mode=False):
    """Compare the correct and competing character at their first divergence."""
    pairs = []
    by_divergence = defaultdict(list)
    for distractor in alternatives:
        for i, (gold, other) in enumerate(zip(target, distractor)):
            if gold != other:
                by_divergence[i].append(other)
                break
    branch = state
    suffix = prefix[-5:]
    for i in range(1, max(by_divergence, default=0) + 1):
        symbol = target[i - 1]
        units = cm.match_suffix_units(suffix + [symbol])
        cid = units[0] if units and units[0] >= cm.vocab_size else 0
        branch = model.fork_step(branch, symbol, chunk_id=cid, is_self=self_mode)
        suffix = (suffix + [symbol])[-5:]
        if by_divergence[i]:
            scores = logits(model, branch, self_mode, slow_start)
            pairs.extend(float(scores[target[i]] - scores[other]) for other in sorted(set(by_divergence[i])))
    return pairs


def summary(rows):
    result = {"cases": len(rows), "head": {}, "tail": {}, "policy": {}}
    for name in rows[0]["head"]:
        h = [row["head"][name] for row in rows]
        result["head"][name] = {
            "top1": sum(r["rank"] == 1 for r in h),
            "top8": sum(r["rank"] <= 8 for r in h),
            "top16": sum(r["rank"] <= 16 for r in h),
            "nll": float(np.mean([r["nll"] for r in h])),
        }
    for name in rows[0]["tail"]:
        pairs = [p for row in rows for p in row["tail"][name]]
        result["tail"][name] = {
            "pairs": len(pairs), "wins": sum(p > 0 for p in pairs),
            "margin_mean": float(np.mean(pairs)) if pairs else None,
        }
    for name in ("root", "lookahead"):
        ranks = [row[name] for row in rows]
        result["policy"][name] = {
            "top1": ranks.count(1), "top5": sum(0 < r <= 5 for r in ranks),
            "top8": sum(0 < r <= 8 for r in ranks),
        }
    losses = defaultdict(int)
    for row in rows:
        raw = row["head"]["base_self"]["rank"] <= 16
        root = row["root"] > 0
        losses[f"raw16_{raw}_controller8_{root}"] += 1
    result["policy"]["transitions"] = dict(losses)
    return result


def rare_cases(blocks, chunks, atoms, rare):
    result, used = [], set()
    for block_id, array in enumerate(blocks):
        sequence = array.tolist()
        prompt_positions = defaultdict(list)
        for pos, uid in phrases(sequence[:PROMPT], chunks):
            prompt_positions[uid].append(pos)
        for offset, target in phrases(sequence[PROMPT:], chunks):
            if not rare[atoms[target][0]] or target in used:
                continue
            if any(97 <= PROMPT + offset - pos <= 384 for pos in prompt_positions.get(target, ())):
                pool = {uid: positions for uid, positions in prompt_positions.items()
                        if atoms[uid][0] == atoms[target][0] and
                        any(97 <= PROMPT + offset - pos <= 384 for pos in positions)}
                result.append((block_id, sequence, offset, target, pool))
                used.add(target)
                break
        if len(result) >= 60:
            break
    return result


def main():
    bundle = StructuralSubstrateBundle.load(str(BASE))
    base, cm, temp = bundle.stateful_policy, bundle.chunk_memory, bundle.temp_memory
    with gzip.open(FOUR, "rb") as handle:
        four = pickle.load(handle)
    if temp.circuit_field is not None:
        temp.enable_circuit_field(use_gpu=True)
    cp = bundle.class_policy
    probs = cp.feature_map.global_probs_
    rare = (probs > 0) & (probs <= np.median(probs[1:]))
    rare[0] = False
    atoms = cm.chunk_to_atoms_
    chunks = {phrase: uid for phrase, uid in cm.atoms_to_chunk_.items()
              if 2 <= len(phrase) <= 4 and all(phrase) and "".join(bundle.itos[a] for a in phrase).isalpha()}
    blocks = dict(read_dev(CORPUS, bundle.vocab, 2200))["validation"]
    cohorts = {
        "matched_same_head": select_cases(blocks, chunks, atoms, 100),
        "rare_head": rare_cases(blocks, chunks, atoms, rare),
    }
    emit("SETUP", {"cases": {k: len(v) for k, v in cohorts.items()},
                   "circuit_backend": getattr(temp.circuit_field, "backend", None)})
    all_rows, summaries = {}, {}
    for name, cases in cohorts.items():
        rows = []
        for block_id, seq, offset, uid, pool in cases:
            at = PROMPT + offset
            prompt, prefix = seq[:PROMPT], seq[:at]
            target = atoms[uid]
            alternatives = [atoms[cid] for cid in pool
                            if cid != uid and atoms[cid][0] == target[0]
                            and len(atoms[cid]) <= CONTINUATION - offset][:POOL_LIMIT]
            head, tail = {}, {}
            for variant, model, context in (
                ("base_short", base, prefix[-32:]), ("base_full", base, prefix),
                ("four_short", four, prefix[-32:]), ("four_full", four, prefix),
            ):
                state = replay(model, cm, context)
                head[variant] = head_metrics(logits(model, state), target[0])
                tail[variant] = tail_pairs(model, cm, state, prefix, target, alternatives)
                if variant == "four_full":
                    start = (four.fw_heads - four.fw_slow_heads) * four.fw_head_dim
                    head["four_no_slow"] = head_metrics(logits(model, state, slow_start=start), target[0])
                    tail["four_no_slow"] = tail_pairs(model, cm, state, prefix, target, alternatives, start)
            ctrl = bundle.make_controller(use_arbitrator=True, stage_tree=bundle.build_prompt_stage_tree(prompt),
                                          lookahead_depth=2, lookahead_beam=5)
            ctrl.stateful_weight = float(bundle.metadata.get("union_blend_alpha_dev", 0.45))
            ctrl.self_stateful_beta = 0.0
            ctrl.circuit_diff_weight = 0.85
            temp.reset()
            slow = np.zeros(cp.feature_map.embeddings_.shape[1])
            for token in prompt:
                temp.observe(token, source="external")
                slow = cp.update_slow_state(slow, token)
            temp.pin_root_context()
            ctrl.pin_anchor_state(slow)
            for token in prefix[PROMPT:]:
                temp.observe(token, source="self")
                slow = cp.update_slow_state(slow, token)
            self_mode = offset > 0
            head["base_self"] = head_metrics(logits(base, base.state, self_mode), target[0])
            tail["base_self"] = tail_pairs(base, cm, base.state, prefix, target, alternatives, self_mode=self_mode)
            root, _, _ = ctrl.decide_distribution(prefix[-8:], slow, k=8)
            lookahead, _, _ = ctrl.decide_with_lookahead(prefix[-8:], slow, k=8, depth=2, beam_width=5)
            root_rank = root.index(target[0]) + 1 if target[0] in root else 0
            la_rank = lookahead.index(target[0]) + 1 if target[0] in lookahead else 0
            rows.append({"block": block_id, "offset": offset, "target": "".join(bundle.itos[a] for a in target),
                         "head": head, "tail": tail, "root": root_rank, "lookahead": la_rank})
        all_rows[name] = rows
        summaries[name] = summary(rows) if rows else {"cases": 0}
        emit(name.upper(), summaries[name])
    if temp.circuit_field is not None:
        temp.circuit_field.close()
    (OUT / "s3_state_policy_diagnosis.json").write_text(
        json.dumps({"summary": summaries, "rows": all_rows}, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
