"""Check the direct joint-credit fit against paired runs and trace actual reads."""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
import argparse
import json

from probes.register_lineage import frozen, run


def trace(m, rows, offset, patterns, delay, rule, seed, out):
    reg = m.value.state_map
    assert reg.config.feedback == "joint"
    train = [r.state.info["register_step"] for r in rows if r.step == delay]
    before = [r.state.info["register_step"] for r in rows if r.step == delay-1]
    events = []
    result = frozen(m, offset, patterns, delay, trace=events)
    name = f"{rule}_{delay}_{seed}.json"
    original = json.loads((out.parent/name).read_text())["policies"]["joint"]
    for key, value in result.items():
        assert value == original[key], (name, key)
    details = []
    for i, event in enumerate(events[delay::delay+1]):
        def scores(source):
            binding = events[i*(delay+1)+source].query
            pair_query = reg._recurring(event.query)
            pair_binding = reg._recurring(binding)
            return dict(source=source, first=float(reg.effect(binding, event.query)),
                        paired_support=(pair_query, pair_binding) in reg.second_effects,
                        second_after=float(reg.second_effect(event.query, binding)))
        details.append(dict(
            pattern=result["patterns"][i], target=result["targets"][i],
            action=result["decisions"][i], retained=[scores(s) for s in result["kept"][i]],
            read=[event.source, event.second_source],
            first_score=float(event.read_effect), second_score=float(event.second_effect),
            second_threshold=max(reg.config.min_effect, float(event.write_gain))))
    report = dict(
        episodes=len(train), first_threshold=reg.config.min_effect,
        pair_in_slots=sum(set(e.retained) == {0, 4} for e in before),
        read_pair=sum({e.source, e.second_source} == {0, 4} for e in train),
        all_double_reads=sum(e.second_source is not None for e in train),
        samples=details)
    (out/name).write_text(json.dumps(report, indent=2, allow_nan=False))
    return name, result["wins"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    jobs = []
    for folder, rule, delay, seed in [
            ("xor", "xor", 16, 7412001), ("confirm", "majority", 64, 7413001),
            ("paired", "last", 64, 4551001)]:
        dest = args.root/folder/"trace"
        dest.mkdir(exist_ok=True)
        jobs.append(("credit", seed, "serial", rule, delay, dest))
    with ProcessPoolExecutor(2) as pool:
        for status in pool.map(partial(run, credit_probe=trace, credit_mode="joint"), jobs):
            print(status, flush=True)
