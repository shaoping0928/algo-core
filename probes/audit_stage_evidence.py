"""Join saved architecture_learning_trace settlements to real passages, offline.

Run python -m probes.audit_stage_evidence. No environment or learner is loaded.
The schema comparison is deliberately conservative: a changed schema warrants
checking the predicate, but does not prove that the event itself changed.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path


def audit(trace, memory):
    frames = memory["frames"]
    by_end = {p["stop"] - 1: (i, p) for i, p in enumerate(memory["passages"])}
    if len(by_end) != len(memory["passages"]):
        raise ValueError("ambiguous passage endpoints")
    records = []
    seen = set()
    contrasts = Counter()
    for e in trace["settlements"]:
        end, w = e["index"], e["witness"]
        i, p = by_end[end]
        if i in seen or not p["first"] <= w <= end:
            raise ValueError(f"duplicate settlement or misplaced witness at {end}")
        seen.add(i)
        if (p["end"] == "truncated" or p["source"] != e["source"]
                or p["target"] != (e["hits"][0] if e["hits"] else "terminal")
                or frames[w]["episode"] != p["episode"]
                or frames[w]["action"] != e["action"]
                or frames[w]["demand"] != e["target"]
                or frames[w]["factor"] != e["factor"]):
            raise ValueError(f"inconsistent evidence at {end}")
        if "settlement" in p:
            saved = p["settlement"]
            if (saved is None or saved["schema"] != p["schema"]
                    or saved["witness_step"] != frames[w]["step"]
                    or (saved["observed_step"] is not None) != bool(e["observed"])
                    or any(saved[k] != e[k] for k in ("source", "target", "factor", "action", "applied"))):
                raise ValueError(f"stored settlement disagrees with independent trace at {end}")
            contrast = saved.get("contrast")
            if contrast:
                status = contrast["status"]
                contrasts[status] += 1
                start = end - frames[end]["step"] + contrast["step"]
                elapsed = contrast["elapsed"]
                controls = contrast["controls"]
                if not (p["first"] <= start <= start + elapsed - 1 <= end
                        and 0 < elapsed <= len(controls)):
                    raise ValueError(f"contrast crosses passage at {end}")
                actual = [frame["action"] for frame in frames[start:start + elapsed]]
                if (actual != controls[:elapsed]) != (status == "changed_suffix"):
                    raise ValueError(f"incorrect executed suffix at {end}")
                if status == "matched" and not (
                        elapsed == len(controls) and contrast["alternatives"]
                        and contrast["action"] not in contrast["alternatives"]
                        and saved["observed_step"] == contrast["step"] + elapsed - 1):
                    raise ValueError(f"unverified action contrast at {end}")
        mature = p["tail_end"] in ("horizon", "terminal")
        error = (p["tail_net"] - p["expected_tail"]
                 if mature and p["expected_tail"] is not None else None)
        records.append(dict(passage=i, episode=p["episode"], schema=p["schema"],
                            exit=p["target"], tail_end=p["tail_end"], tail_error=error, **e))
    applied = [r for r in records if r["applied"]]
    changes = []
    for c in trace["changes"]:
        if not c["evaluation"]:
            continue
        # Old traces don't store the full predicate. These are possible sources
        # of credit, never proof of an identical condition or a causal effect.
        matches = [r for r in applied if r["factor"] == c["factor"]
                   and r["target"] == c["target"] and r["source"] == c["source"]]
        schema = trace["rounds"][-1]["schema"]
        changes.append(dict(index=c["index"], schema=schema,
                            same_schema=[r["index"] for r in matches if r["schema"] == schema],
                            other_schema=[r["index"] for r in matches if r["schema"] != schema]))
    if any(p.get("settlement") is not None and i not in seen
           for i, p in enumerate(memory["passages"])):
        raise ValueError("unmatched stored settlement")
    summary = dict(joined=len(records), applied=len(applied), contrasts=dict(contrasts),
                   tail_status=dict(Counter(r["tail_end"] or "no_tail" for r in applied)),
                   with_tail_error=sum(r["tail_error"] is not None for r in applied),
                   evaluation_changes=changes)
    return dict(summary=summary, records=records)


if __name__ == "__main__":
    root = Path(os.environ.get("LEARNING_TRACE_DIR", "results/learning_trace_detail"))
    files = sorted(root.glob("*/trace.json"))
    if not files:
        raise SystemExit("Run python -m probes.architecture_learning_trace first")
    for file in files:
        report = audit(json.loads(file.read_text(encoding="utf8")),
                       json.loads(file.with_name("memory.json").read_text(encoding="utf8")))
        file.with_name("evidence.json").write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        print(file.parent.name, report["summary"])
