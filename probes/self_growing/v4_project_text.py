"""Out-of-document calibration of a character trigram on the local project text.

Three disjoint sets of files fit the n-gram, train V4, and measure Brier loss.
Repeated whole Chinese passages are used only once. No model sees test labels.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from math import log, log1p
from pathlib import Path
from random import Random
import re
from statistics import mean
import subprocess

from core.self_growing.v4 import UnifiedKernelConfig, UnifiedSelfGrowingAgent
from core.self_growing.v4.rule_experience import RULE_OBSERVATIONS
from probes.self_growing.v4_real_tasks_validation import _calibration_metrics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/self_growing/v4_project_text"
NAMES = ("order", "top_p", "margin", "support", "entropy")


def corpus(revision):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT)

    docs = [p for p in git("ls-tree", "-rz", "--name-only", revision, "docs").decode().split("\0")
            if p.endswith(".md") and not p.startswith("docs/archive/")]
    docs.sort(key=lambda name: sha256(name.encode()).digest())
    a, b = len(docs) * 6 // 10, len(docs) * 8 // 10
    parts = dict(ngram=docs[:a], train=docs[a:b], test=docs[b:])
    passages = defaultdict(list)
    seen = set()
    for part, paths in parts.items():
        for path in paths:
            text = git("show", f"{revision}:{path}").decode("utf8")
            for span in re.findall(r"[\u4e00-\u9fff]{5,}", text):
                if span not in seen:
                    passages[part].append(span)
                    seen.add(span)
    return parts, passages


def examples(passages):
    counts = defaultdict(Counter)
    for text in passages["ngram"]:
        for i in range(2, len(text)):
            for n in range(3):
                counts[text[i-n:i]][text[i]] += 1
    data = {}
    for part, size in (("train", 960), ("test", 2000)):
        positions = [(text, i) for text in passages[part] for i in range(2, len(text))]
        rows = []
        for text, i in Random(107).sample(positions, size):
            ctx = next(text[i-n:i] for n in (2, 1, 0) if text[i-n:i] in counts)
            dist = counts[ctx]
            total = sum(dist.values())
            best = dist.most_common(12)
            top = best[0][1] / total
            margin = top - (best[1][1] / total if len(best) > 1 else 0.)
            entropy = -sum(n/total * log(n/total) for _, n in best) / log(12.)
            rows.append((((len(ctx)+1)/3, top, margin, log1p(total)/8, entropy),
                         int(best[0][0] == text[i])))
        data[part] = rows
    return data


def run(args):
    data, seed, read = args
    # Both arms accumulate identical kinds of rule history. Only access to the
    # new observations by the existing regulator is varied.
    agent = UnifiedSelfGrowingAgent(NAMES, seed=seed, enable_regulation=True,
                                   kernel_config=UnifiedKernelConfig(
                                       probability_ports=("y",), enable_rule_experience=True))
    agent.editor.non_temporal_ports.add("y")
    reg = agent.kernel.regulation
    assert reg.observe_rules
    reg.observe_rules = read
    choices = Counter()
    for x, y in data["train"]:
        f = agent.predict(x)
        if f.review:
            decision = f.review.forecast
            rule = reg.model.graph.nodes.get(decision.chosen_nodes["reuse"])
            if rule:
                choices.update(set(rule.deps).intersection(RULE_OBSERVATIONS))
        agent.settle(f, float(y))
    # Observe via preview only. Neither the character counts nor the V4 graph
    # are updated on the test documents.
    pred = [float(agent.preview(x).formal_preds["y"]) for x, _ in data["test"]]
    labels = [y for _, y in data["test"]]
    if read:
        agent.save(OUT / f"seed{seed}.json")
    return dict(seed=seed, read=read, regulation=reg.counts, direct_references=dict(choices),
                metrics=_calibration_metrics(labels, pred), predictions=pred,
                train_cost=agent.kernel.total_cost_spent)


def main():
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()
    files, passages = corpus(revision)
    data = examples(passages)
    labels = [y for _, y in data["test"]]
    raw = _calibration_metrics(labels, [x[1] for x, y in data["test"]])
    constant = _calibration_metrics(labels, [mean(y for _, y in data["train"])] * len(labels))
    print("raw", raw, "constant", constant, flush=True)
    OUT.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(run, [(data, seed, read) for seed in range(5) for read in (False, True)]))
    summary = {}
    for read in (False, True):
        group = [r for r in results if r["read"] == read]
        summary["on" if read else "off"] = {
            name: mean(r["metrics"][name] for r in group) for name in raw}
    summary["changes"] = [sum(abs(x-y) > 1e-10 for x, y in zip(a["predictions"], b["predictions"], strict=True))
                          for a, b in zip(results[::2], results[1::2], strict=True)]
    report = dict(revision=revision, files=files, chars={k: sum(map(len,v)) for k,v in passages.items()},
                  train=len(data["train"]), test=len(labels), hit_rate=mean(labels), raw=raw, constant=constant,
                  summary=summary, results=results)
    (OUT / "summary.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf8")
    print(summary)


if __name__ == "__main__":
    main()
