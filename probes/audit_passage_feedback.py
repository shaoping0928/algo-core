"""Check single-use continuation targets and score frozen residual forecasts."""
from collections import Counter
import json
from math import isclose
import os
from pathlib import Path
from statistics import mean


def audit(memory):
    passages = memory["passages"]
    frames = memory["frames"]
    updates = []
    matched = []
    for i, p in enumerate(passages):
        s = p["settlement"]
        c = s and s["contrast"]
        if c and c["status"] == "matched":
            matched.append(dict(start=p["first"] - frames[p["first"]]["step"] + c["step"],
                                predicted=c["first_difference"], supported=c["supported_onset"],
                                resolved=c["resolved_at_hit"]))
        if p["tail_end"] not in ("terminal", "horizon") or p["expected_tail"] is None:
            assert all("share" not in l for l in p["feedback"] or ())
            continue
        actual = frames[p["stop"]:p["stop"] + p["tail_steps"]]
        assert actual and all(f["episode"] == p["episode"] for f in actual)
        assert isclose(sum(f["reward"] - f["pain"] for f in actual), p["tail_net"])
        error = p["tail_net"] - p["expected_tail"]
        links = p["feedback"]
        assert isclose(sum(l["share"] for l in links), error, abs_tol=1e-10)
        assert [l["passage"] for l in links] == list(range(i, i-len(links), -1))
        for l in links:
            earlier = passages[l["passage"]]
            assert earlier["episode"] == p["episode"] and earlier["schema"] == p["schema"]
            if l["frame"] is not None:
                assert earlier["first"] <= l["frame"] < earlier["stop"]
                assert earlier["settlement"]["contrast"]["resolved_at_hit"]
        correction = sum(l["prior"] for l in links)
        updates.append(dict(end=p["stop"]-1, episode=p["episode"], expected=p["expected_tail"],
                            actual=p["tail_net"], error=error, correction=correction, links=links))
    links = [l for u in updates for l in u["links"]]
    assert sum(s["count"] for s in memory["continuation_credit"].values()) == len(links)
    repeated = [u for u in updates if any(l["support"] for l in u["links"])]
    actions = [l for l in links if l["frame"] is not None]
    summary = dict(targets=len(updates), nonzero=sum(u["error"] != 0 for u in updates),
                   links=len(links), earlier=len(links)-len(updates), action_links=len(actions),
                   earlier_actions=sum(l["frame"] is not None for u in updates for l in u["links"][1:]),
                   signed_actions=dict(Counter("positive" if l["share"] > 0 else
                                               "negative" if l["share"] < 0 else "neutral" for l in actions)),
                   timing=dict(Counter(str(r["supported"]) for r in matched)),
                   resolved=sum(r["resolved"] for r in matched), repeated=len(repeated))
    if updates:
        summary["mae"] = mean(abs(u["error"]) for u in updates)
        summary["corrected_mae"] = mean(abs(u["error"]-u["correction"]) for u in updates)
        for name, select in (
            ("current", lambda links: links[:1]),
            ("earlier", lambda links: links[1:]),
            ("action", lambda links: [l for l in links if l["frame"] is not None]),
        ):
            corrections = [sum(l["prior"] for l in select(u["links"])) for u in updates]
            summary[name + "_nonzero"] = sum(x != 0 for x in corrections)
            summary[name + "_mae"] = mean(abs(u["error"] - x) for u, x in zip(updates, corrections))
    return dict(summary=summary, timing=matched, updates=updates)


if __name__ == "__main__":
    root = Path(os.environ.get("LEARNING_TRACE_DIR", "results/learning_trace_feedback"))
    for f in sorted(root.glob("*/memory.json")):
        result = audit(json.loads(f.read_text(encoding="utf8")))
        f.with_name("feedback.json").write_text(json.dumps(result, indent=2), encoding="utf8")
        print(f.parent.name, result["summary"])
