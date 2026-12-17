"""Diagnostic: inspect actual rule/feature proposal content and whether
accepted deep features are just format/role proxies.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    ContextFeatureLibrary,
    ContextFeatureNode,
    FeatureProfiler,
)
from probes.dialogue_generation_probe import (  # noqa: E402
    format_pair, load_pairs,
)
from probes.macro_proposal_probe import run as proposal_run  # noqa: E402

_FORMAT_CHARS = set("问答：\n")
_PUNCT = set("，。！？；：、,.!?;:\"'“”‘’()（）《》[]{}")


def roles_for_text(text):
    roles = []
    # The diagnostic corpus is a concatenation of formatted pairs, each with
    # one question line followed by one answer line.
    for pair_text in text.split("\n"):
        if not pair_text:
            continue
        answer_start = pair_text.find("答：") + 2
        for index, char in enumerate(pair_text + "\n"):
            if char in _FORMAT_CHARS:
                roles.append("format")
            elif char in _PUNCT:
                roles.append("punct")
            elif answer_start >= 2 and index >= answer_start:
                roles.append("answer_content")
            else:
                roles.append("question_content")
    return roles


def role_mi(buckets, roles):
    buckets = np.asarray(buckets)
    roles = np.asarray(roles)
    total = len(buckets)
    if total == 0:
        return 0.0
    role_counts = Counter(roles.tolist())
    entropy_role = -sum(
        (count / total) * np.log(count / total)
        for count in role_counts.values()
    )
    if entropy_role <= 1e-12:
        return 0.0
    joint = Counter(zip(buckets.tolist(), roles.tolist()))
    conditional = 0.0
    for (bucket, role), count in joint.items():
        p = count / total
        bucket_count = sum(
            value for (b, _), value in joint.items() if b == bucket
        )
        conditional -= p * np.log(count / bucket_count)
    return float(max(0.0, (entropy_role - conditional) / entropy_role))


def feature_content_audit(data: Path, rows: int = 300, seed: int = 7,
                          vocab_size: int = 512):
    pairs, _ = load_pairs(data)
    rng = random.Random(seed)
    sample = rng.sample(pairs, min(rows, len(pairs)))
    text = "".join(format_pair(q, a) for q, a in sample)
    counts = Counter(text)
    vocab = ["<UNK>"] + [
        token for token, _ in counts.most_common(vocab_size - 1)
    ]
    ids = {token: index for index, token in enumerate(vocab)}
    stream = np.asarray(
        [ids.get(char, 0) for char in text], dtype=np.int64,
    )
    roles = np.asarray(roles_for_text(text))[1:len(stream)]
    library = ContextFeatureLibrary(max_nodes=32)
    nodes = [
        ContextFeatureNode("deep_offset_8", "symbol_offset", {"offset": 8}, level=2),
        ContextFeatureNode("deep_offset_16", "symbol_offset", {"offset": 16}, level=2),
        ContextFeatureNode("deep_offset_32", "symbol_offset", {"offset": 32}, level=2),
        ContextFeatureNode("segment_start", "segment_start", {}, level=2),
        ContextFeatureNode("segment_length", "segment_length", {"buckets": (4, 8, 16, 32)}, level=2),
        ContextFeatureNode("symbol_recency", "symbol_recency", {"max_distance": 64, "buckets": (1, 2, 4, 8, 16, 32)}, level=2),
        ContextFeatureNode("window_diversity_32", "window_diversity", {"window": 32, "buckets": (2, 4, 8, 12, 16, 24, 32)}, level=2),
        ContextFeatureNode("segment_dominant", "segment_dominant", {}, level=2),
        ContextFeatureNode("suffix_recency_2", "suffix_recency", {"order": 2, "max_distance": 128, "buckets": (1, 2, 4, 8, 16, 32, 64)}, level=3),
    ]
    for node in nodes:
        library.register(node)
    profiler = FeatureProfiler(library, vocab)
    report = {}
    for node in nodes:
        buckets = profiler.buckets(stream, node)
        bucket_counts = Counter(buckets.tolist())
        total = max(len(buckets), 1)
        top_bucket, top_count = bucket_counts.most_common(1)[0]
        top_mask = buckets == top_bucket
        top_roles = Counter(roles[top_mask].tolist())
        top_role, top_role_count = top_roles.most_common(1)[0]
        sample_index = int(np.nonzero(top_mask)[0][0])
        report[node.feature_id] = {
            "kind": node.kind,
            "params": dict(node.params),
            "unique_buckets": len(bucket_counts),
            "top_bucket": int(top_bucket),
            "top_bucket_share": top_count / total,
            "top_bucket_role": top_role,
            "top_bucket_role_purity": top_role_count / top_count,
            "top_bucket_roles": top_roles.most_common(4),
            "role_mutual_information": role_mi(buckets, roles),
            "sample_context": text[max(0, sample_index - 24):sample_index + 1],
            "sample_next": text[sample_index + 1] if sample_index + 1 < len(text) else None,
            "sample_role": roles[sample_index],
        }
    return report


def macro_content_audit():
    proposal = proposal_run(count=4, train=2, tests=8)
    return {
        "rule": proposal["proposal"],
        "online_records": [row["key"] for row in proposal["online"]],
        "online_predictions": [row["prediction"] for row in proposal["online"]],
        "frozen": proposal["frozen"],
        "evidence": proposal["evidence"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--rows", type=int, default=300)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = {"macro_content": macro_content_audit()}
    if args.data is not None:
        result["feature_content"] = feature_content_audit(
            args.data, rows=args.rows,
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")


if __name__ == "__main__":
    main()
