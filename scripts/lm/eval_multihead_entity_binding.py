"""Probe cross-sentence entity binding with swapped roles and fixed candidates."""

import argparse
import gzip
import json
from pathlib import Path
import pickle

import numpy as np

from eval_s1_multihead_scale import BASE_BUNDLE, StructuralSubstrateBundle, encode_text, live_chunk_ids


CASES = (
    ("苏州", "杭州", "这批书的最终收货地是{}。{}只负责中转。", "货单上写着，这批书最终要送到"),
    ("李明", "王伟", "今天负责送钥匙的是{}。{}负责登记来访的人。", "值班表上写着，负责送钥匙的是"),
    ("南京", "北京", "展览将在{}举办。{}只负责准备展品。", "通知最后确认，这次展览的举办地是"),
    ("刘芳", "赵敏", "{}负责在会后整理记录。{}只负责在门口接待。", "按原来的分工，在会后整理记录的是"),
    ("上海", "成都", "这份报告的调查地点是{}。{}提供了经费。", "报告再次说明，调查是在"),
    ("陈平", "周宁", "名单上写明{}是这本书的作者。{}为它写了序。", "介绍结束以后，主持人再次提到，这本书的作者是"),
    ("黄河", "长江", "这次拍摄的主题是{}。{}是下一期的主题。", "他翻开笔记，确认这次拍摄的主题是"),
    ("春天", "秋天", "计划把第一次访问安排在{}。第二次访问安排在{}。", "他在日程表上重新确认，第一次访问安排在"),
)
TAIL = (
    "这件事先记在纸上，等到下班的时候再把纸收起来。大家把需要核对的事项列成一张清单，"
    "商定必须逐项查看，一项也不能遗漏。几天以后，他们回到原来的地方，把旧材料重新翻了一遍。"
    "桌面上很快摆满了文件。最后，一位同事把桌子收拾好，又拿出那份已经签过字的文件。"
)


def phrase_logprob(model, memory, parent, history, phrase):
    state = parent
    history = history.copy()
    total = 0.0
    for position, token in enumerate(phrase):
        vec = model._effective_readout_vec(state, self_mode=False)
        logits = vec @ model.W_out_ + model.b_out_
        total += float(logits[token] - np.logaddexp.reduce(logits[1:]))
        if position + 1 < len(phrase):
            history.append(int(token))
            chunk = int(memory.committed_chunk_id(history))
            state = model.fork_step(state, int(token), chunk_id=chunk)
    return total


def evaluate(model, vocab, memory):
    report = {}
    for label, middle in (("short", ""), ("long", TAIL)):
        pairs = []
        for first, second, roles, end in CASES:
            margins, n_context = [], []
            for target, alternative in ((first, second), (second, first)):
                ids = encode_text(roles.format(target, alternative) + middle + end, vocab)
                true_ids = encode_text(target, vocab)
                alternative_ids = encode_text(alternative, vocab)
                if not np.all(true_ids) or not np.all(alternative_ids):
                    raise ValueError(f"Entity is outside the fixed vocabulary: {target}, {alternative}")
                model.reset_state()
                chunks = live_chunk_ids(memory.match_stream_chunks(ids), model.vocab_size)
                for token, chunk in zip(ids, chunks):
                    model.observe(int(token), chunk_id=int(chunk))
                history = ids[-16:].tolist()
                margins.append(
                    phrase_logprob(model, memory, model.state, history, true_ids)
                    - phrase_logprob(model, memory, model.state, history, alternative_ids)
                )
                n_context.append(len(ids))
            pairs.append({"entities": [first, second], "margins": margins, "context_chars": n_context})
        values = np.asarray([p["margins"] for p in pairs])
        report[label] = {"mean_paired_margin": float(values.mean()), "positive_pairs": int((values.mean(1) > 0).sum()),
                         "correct_preferences": int((values > 0).sum()), "pairs": pairs}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bundle = StructuralSubstrateBundle.load(str(BASE_BUNDLE))
    report = {}
    for path in args.models:
        with gzip.open(path, "rb") as source:
            model = pickle.load(source)
        report[path.stem.removesuffix(".pkl")] = evaluate(model, bundle.vocab, bundle.chunk_memory)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
