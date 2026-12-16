"""Frozen character prediction on local text. Name selection is evaluation-only.

python -m probes.pointer_real_text --out results/pointer_real_text --jobs 8
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import re

from core.arch import PointerSearchConfig, ReferenceRuleController
from probes.symbol_register_check import forward, load_model


NAMES = """鲁迅 胡适 老舍 茅盾 钱钟书 朱自清 巴金 冰心 张爱玲 徐志摩 王国维 梁启超
孙中山 蔡元培 沈从文 司马迁 苏轼 李白 杜甫 李清照 曹雪芹 罗贯中 吴承恩 王安石
王羲之 欧阳修 白居易 陶渊明 孔子 孟子 庄子 韩愈 柳宗元 杜牧 王维 曹操 刘备
诸葛亮 李世民 朱元璋 秦始皇 王阳明 徐霞客 李时珍 祖冲之 张衡 牛顿 达尔文
爱因斯坦 伽利略 贝多芬 莫扎特 拿破仑 莎士比亚""".split()
PREFIX = 128
QUERY = 8
WIDTH = 12


def person_windows(text, origin, cap):
    """Select by prefix only. Keep competing continuations of the first character."""
    counts = Counter()
    stop = 0
    for match in re.finditer("|".join(NAMES), text):
        name = match[0]
        if counts[name] >= cap:
            continue
        # Place the earlier occurrence in the searchable history, never the query.
        pos = text.find(name[0], match.end() + QUERY, match.start() + PREFIX - 1)
        if pos < 0 or pos + len(name) > len(text) or pos + 1 - PREFIX < stop:
            continue
        stop = pos + len(name)
        counts[name] += 1
        yield ("names", origin + pos + 1, name, text[pos+1-PREFIX:stop])


def windows(corpus, cap, length):
    if not 1 <= length <= 1_000_000 - PREFIX or cap <= 0:
        raise ValueError("invalid window size or per-name cap")
    with corpus.open(encoding="utf8") as stream:
        stream.read(8_000_000)
        for part, origin in (("train", 8_000_000), ("ordinary", 12_000_000)):
            text = stream.read(4_000_000)
            for i in range(4):
                start = i * 1_000_000
                yield part, origin + start + PREFIX, "", text[start:start+PREFIX+length]
        yield from person_windows(stream.read(20_000_000), 16_000_000, cap)


def init_model(checkpoint, seed):
    global model
    model = load_model(checkpoint, seed)


def base_predictions(item):
    part, offset, name, text = item
    ids = model.encoder.encode_text(text)
    vocab = model.encoder.itos
    predictions = "".join(vocab[int(p[1:].argmax()) + 1]
                          for i, (_, _, p) in enumerate(forward(model, ids))
                          if i + 1 >= PREFIX)
    assert len(predictions) == len(text) - PREFIX
    return dict(part=part, offset=offset, name=name, text=text, base=predictions,
                known=(ids[PREFIX:] > 0).tolist())


def mount(host, history):
    # Fixed-size chunks ending strictly before the visible query. Discard
    # old graphs between windows, keeping just the learned relative rules.
    host.begin_episode()
    leaves = [host.remember_leaf(history[i:i+WIDTH]) for i in range(0, len(history), WIDTH)]
    host.focus(host.group(leaves))


def score(data, depth, min_confirmations=2, min_evidence_bits=0.0):
    config = PointerSearchConfig(max_hops=depth, min_confirmations=min_confirmations,
                                 min_evidence_bits=min_evidence_bits)
    host = ReferenceRuleController(path_search=config, max_rules=32)
    rows = []
    for item in data:
        text, train = item["text"], item["part"] == "train"
        for i, base in enumerate(item["base"]):
            pos = i + PREFIX
            prefix = text[i:pos]
            history, context = prefix[:-QUERY], prefix[-QUERY:]
            # A disposable workspace keeps only this prefix accessible.
            if i % 256 == 0:
                fresh = ReferenceRuleController(path_search=config, max_rules=32)
                fresh.rules = host.rules
                host = fresh
            mount(host, history)
            prediction = host.forecast(context, baseline=base, learn=train)
            actual = text[pos]
            if train:
                host.observe_result(context, actual)
                continue
            previous = history.rfind(context[-1], 0, len(history)-1)
            nearest = history[previous+1] if previous >= 0 else base
            rows.append(dict(part=item["part"], offset=item["offset"]+i, name=item["name"], step=i,
                             prefix=prefix, known=item["known"][i], actual=actual,
                             base=base, nearest=nearest, chosen=prediction.value,
                             hops=len(prediction.trace), reason=prediction.reason,
                             rule=asdict(prediction.path) if prediction.path else None,
                             sources=[dict(record="".join(host.tree.graph.get(h.record).value["sequence"]),
                                           start=h.source, end=h.target)
                                      for h in prediction.trace]))
    stats = [dict(path=asdict(p), verified=host.rules.verified(p), **asdict(s))
             for p, s in host.rules.evidence.items()]
    return rows, stats


def summary(rows):
    c = Counter()
    for row in rows:
        truth = row["actual"]
        c["n"] += 1
        for key in ("base", "nearest", "one", "chosen"):
            c[key] += int(row[key] == truth)
        c["used"] += int(row["hops"] > 0)
        c["multi"] += int(row["hops"] > 1)
        c["multi_right"] += int(row["hops"] > 1 and row["chosen"] == truth)
        c["rescued"] += int(row["base"] != truth == row["chosen"])
        c["lost"] += int(row["base"] == truth != row["chosen"])
        c["conflict"] += int(row["reason"] == "conflict")
    return dict(c)


def full_names(rows):
    # Exact greedy recovery iff every step along the true continuation
    # matches. A later correct prediction can never undo an earlier error.
    groups = {}
    for row in rows:
        if row["name"]:
            groups.setdefault(row["offset"] - row["step"], []).append(row)
    totals = Counter()
    for group in groups.values():
        first = group[0]
        expected = first["name"][1:]
        first["reference_tail"] = "".join(r["actual"] for r in group)
        if expected != first["reference_tail"]:
            continue
        totals["n"] += 1
        for key in ("base", "one", "chosen", "nearest"):
            ok = all(r[key] == r["actual"] for r in group)
            first["exact_"+key] = ok
            totals[key] += int(ok)
        totals["multi"] += int(any(r["hops"] > 1 for r in group))
    return dict(totals)


def direct_audit(names):
    """Post-hoc eligibility of the unguarded +1 hop in the same chunk layout."""
    counts = Counter()
    for row in names:
        history, key = row["prefix"][:-QUERY], row["prefix"][-1]
        following = [history[i+1] for i in range(len(history)-1)
                     if i % WIDTH < WIDTH-1 and history[i] == key and history[i+1] != key]
        if len(following) == 1:
            counts["unique"] += 1
            counts["unique_correct"] += int(following[0] == row["actual"])
            counts["unique_unused"] += int(not row["hops"])
        else:
            counts["ambiguous" if following else "missing"] += 1
    return dict(counts)


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--corpus", type=Path, default=Path("../data/wiki_zhihu/corpus.txt"))
    p.add_argument("--checkpoint", type=Path, default=Path("results/symbol_8m_context"))
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--cap", type=int, default=8)
    p.add_argument("--length", type=int, default=4096)
    p.add_argument("--min-confirmations", type=int, default=2)
    p.add_argument("--min-evidence-bits", type=float, default=0.0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs, initializer=init_model,
                             initargs=(args.checkpoint, args.seed)) as pool:
        data = list(pool.map(base_predictions, windows(args.corpus, args.cap, args.length)))
    print("prepared", len(data), flush=True)
    with ProcessPoolExecutor(2) as pool:
        single, paths = [pool.submit(score, data, depth, args.min_confirmations,
                                     args.min_evidence_bits) for depth in (1, 4)]
        one, one_stats = single.result()
        rows, stats = paths.result()
    for row, ref in zip(rows, one, strict=True):
        assert row["offset"] == ref["offset"] and row["actual"] == ref["actual"]
        row["one"] = ref["chosen"]
    names = [r for r in rows if r["name"] and not r["step"]]
    report = dict(seed=args.seed, min_confirmations=args.min_confirmations,
                  min_evidence_bits=args.min_evidence_bits,
                  ordinary=summary(r for r in rows if not r["name"]),
                  ordinary_nonspace=summary(r for r in rows if not r["name"] and not r["actual"].isspace()),
                  full_names=full_names(rows),
                  full_long=full_names([r for r in rows if len(r["name"]) > 2]),
                  direct_audit=direct_audit(names),
                  names=summary(names), name_strings=len({r["name"] for r in names}),
                  repeated=summary(r for r in names if r["actual"] == r["name"][1]),
                  competing=summary(r for r in names if r["actual"] != r["name"][1]),
                  known_names=summary(r for r in names if r["known"]),
                  known_ordinary=summary(r for r in rows if not r["name"] and r["known"]))
    print(report)
    save(args.out/"summary.json", report)
    save(args.out/"rules.json", dict(single=one_stats, paths=stats))
    save(args.out/"names.json", names)
    save(args.out/"changed.json", [r for r in rows if r["base"] != r["chosen"]])


if __name__ == "__main__":
    main()
