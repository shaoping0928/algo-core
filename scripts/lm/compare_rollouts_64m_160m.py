import gzip
import json
import pickle
import sys
from pathlib import Path

import numpy as np

root = Path.cwd()
sys.path.insert(0, str(root / "scripts/lm"))
from diagnose_rollout_context import rollout, decode, read_slice
from eval_s3_phrase_association import StructuralSubstrateBundle, emit

corpus = root.parent / "data/wiki_zhihu/corpus.txt"
base_checkpoint = root / "checkpoints/wiki_zhihu_64m_v4096_p01_p02.pkl.gz"
large_checkpoint = root / "results/ssm_training_check/v4096_scale_160m/ssm_covered_160m.pkl.gz"
outdir = root / "results/ssm_training_check/rollout_64m_vs_160m"
outdir.mkdir(parents=True, exist_ok=True)

bundle = StructuralSubstrateBundle.load(str(base_checkpoint))
model64 = bundle.stateful_policy
if bundle.temp_memory.circuit_field is not None:
    bundle.temp_memory.enable_circuit_field(use_gpu=True)

prompts = [
    ("olive", 259_050_000, 189, 502),
    ("sports", 259_320_000, 73, 386),
    ("general", 257_700_000, 120, 311),
]
results = {}
for label, offset, block, seed in prompts:
    prompt_width, continuation = 256, 100
    width = prompt_width + continuation
    raw = read_slice(corpus, offset + width * block, width)
    tokens = [bundle.vocab.get(c, 0) for c in raw]
    prompt = tokens[:prompt_width]
    entry = {"prompt": decode(bundle, prompt), "checkpoints": {}}
    draws = np.random.default_rng(seed).random(continuation)
    for size, model in (("64M", model64),):
        bundle.stateful_policy = model
        bundle.temp_memory.attach_stateful_policy(model)
        generated, _, _ = rollout(bundle, prompt, seed, False, None)
        entry["checkpoints"][size] = decode(bundle, generated)
    with gzip.open(large_checkpoint, "rb") as stream:
        model160 = pickle.load(stream)
    bundle.stateful_policy = model160
    bundle.temp_memory.attach_stateful_policy(model160)
    generated160, _, _ = rollout(bundle, prompt, seed, False, None)
    entry["checkpoints"]["160M"] = decode(bundle, generated160)
    entry["reference"] = raw[prompt_width:]
    entry["seed"] = seed
    entry["offset"] = offset + width * block
    entry["character_match_64_vs_160"] = sum(a == b for a,b in zip(entry["checkpoints"]["64M"], entry["checkpoints"]["160M"]))
    results[label] = entry
    print(json.dumps({"prompt": label, "seed":seed, "prompt_text":entry["prompt"],
        "64M":entry["checkpoints"]["64M"], "160M":entry["checkpoints"]["160M"],
        "reference":entry["reference"], "same_chars":entry["character_match_64_vs_160"]},ensure_ascii=False),flush=True)

(outdir / "comparison.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
parts = []
for label, entry in results.items():
    parts.extend([f"## {label} seed={entry['seed']} offset={entry['offset']}",
        f"Prompt: {entry['prompt']}", f"64M: {entry['checkpoints']['64M']}",
        f"160M: {entry['checkpoints']['160M']}", f"Reference: {entry['reference']}", ""])
(outdir / "comparison.md").write_text("\n".join(parts),encoding="utf-8")
