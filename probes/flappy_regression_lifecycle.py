"""Replay the four-round Flappy regression in independent Git snapshots.

python -m probes.flappy_regression_lifecycle --help
Observe the original learner and audit fixed-state alternatives without feeding
their scores/actions back to it. The historical 5-world score is a reference,
never an estimate from a shortened rollout.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results/flappy_rule_path_20261222"
REFERENCE = ROOT / "results/flappy_bisect_20261222_1538"
CASES = ("be8c4a1", "e7df1a1", "e7df1a1:mute", "0693cbb", "0693cbb:boundary",
         "3623d39", "4084956", "416c45a", "416c45a:boundary", "416c45a:legacy")
OPTIONS = dict(base={}, mute={}, boundary=dict(use_boundary_rules=True),
               legacy=dict(feature_readout="state", node_include_edges=False,
                           node_include_input_edges=False, node_include_circuit=False,
                           node_circuit_gpu=False, node_select_features=False,
                           use_boundary_rules=True, value_td_truncated="mc"))
RAW = ("y−0.5", "10·vy", "dx", "dy", "next_dx", "next_dy")
BANKS = {"boundary": "_boundary_rules", "doom": "_doom_rules"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def feature_layout(provider):
    if provider is None:
        return list(RAW), list(range(6))
    assert provider.include_values and not provider.max_regions and not provider.normalize
    core = [int(c) for c in provider.core_feature_indices]
    assert len(core) == len(RAW)
    names = []
    edges = (("related", "energy", "product", "mismatch", "incoming", "local_in", "directed")
             if hasattr(provider, "_edge_block") else tuple("stat%d" % i for i in range(7)))
    for i, label in enumerate(RAW):
        assert core[i] == len(names)
        names.append(label)
        names.extend(f"edge.{label}.{s}" for s in edges[:provider.edge_features])
    if provider.include_input_edges:
        for n in provider.input_nodes:
            names.extend(f"edge.{n.name}.{s}" for s in edges[:provider.edge_features])
    if provider.circuit_features:
        for label in RAW:
            names.extend(f"circuit.{label}.{s}" for s in ("cap", "int", "diff", "out"))
    names.append("bias")
    assert len(names) == provider.dim, (len(names), provider.dim)
    return names, core


def splits(packed, cols):
    """Count internal splits by source column, including magnitude transforms."""
    if packed is None:
        return {}
    _, features, _, left, right, _, _ = packed
    result = Counter()
    for f in features[left != right]:
        assert 0 <= f < 2 * len(cols)
        result[int(cols[int(f) % len(cols)])] += 1
    return dict(result)


def literal_key(rule, layout):
    return tuple(sorted((int(layout[l.dim]) if layout is not None else int(l.dim),
                         bool(l.magnitude), l.op, round(float(l.threshold), 9))
                        for l in rule.literals))


def bank_rows(bank, cols):
    if bank is None:
        return
    for state, rules in (("active", bank.rules_), ("decayed", bank._decayed_rules)):
        for rule in rules:
            sig = bank._rule_sig(rule.literals)
            uses = max(int(rule.uses), int(bank._rule_uses.get(sig, 0)))
            yield literal_key(rule, cols), state, rule, uses
    for rule, fading in getattr(bank, "_dormant", []):
        yield literal_key(rule, None), "dormant", rule, int(rule.uses)


def evidence(key, X, labels, *, row_ids=None):
    """Hard conjunction, evaluated before smoothing or credit weighting."""
    if any(c not in X for c, *_ in key):
        return None
    mask = np.ones(len(labels), dtype=bool)
    for c, mag, op, threshold in key:
        v = np.abs(X[c]) if mag else X[c]
        mask &= v < threshold if op == "<" else v > threshold
    positive = labels > 0.5
    counts = {k: int(v.sum()) for k, v in (
        ("tp", mask & positive), ("fp", mask & ~positive),
        ("fn", ~mask & positive), ("tn", ~mask & ~positive))}
    if row_ids is not None:
        counts["false_steps"] = row_ids[mask & ~positive].tolist()
    return counts


def expr(key, names):
    def literal(c, mag, op, val):
        name = f"|{names[c]}|" if mag else names[c]
        return f"{name} {op} {val:.7g}"
    return " ∧ ".join(literal(*lit) for lit in key)


def change(before, after, reset=False, derived=False, single=False):
    """A predicate re-created after clearing its slot is not a retained object."""
    if after is None:
        if reset:
            return "lost", "特征列变化，拟合前清空旧活动规则"
        if single:
            return "lost", "旧版预期失败样本缺少一类，活动规则清空"
        if before == "dormant":
            return "lost", "休眠库中不再存在"
        return "lost", "重验后未保留"
    if after == "dormant":
        return (("retained", "仍缺少所需特征") if before == "dormant"
                else ("suspended", "缺少所需特征，整条暂停"))
    if reset and before:
        return "relearned", "列变化先清空活动规则，随后重新发现同一条件"
    if before is None:
        return (("refined", "由出现反例的旧规则派生") if derived
                else ("born", "新覆盖的纯合取条件"))
    if after == "decayed":
        return "decayed", "出现反例，降低信用，保留弱票"
    if before == "decayed":
        return "revived", "本轮重验未发现反例，回到活动库"
    if before == "dormant":
        return "restored", "所需特征重新出现，移回活动库"
    return "retained", "保留同一条件"


class Ledger:
    def __init__(self, names, core):
        self.names, self.core = names, core
        self.ids, self.counts = {}, Counter()
        self.previous = {}
        self.layout = None
        self.by_object = {}

    def tag(self, kind, key):
        if (kind, key) not in self.ids:
            self.counts[kind] += 1
            self.ids[kind, key] = kind[0].upper() + f"{self.counts[kind]:02d}"
        return self.ids[kind, key]

    def update(self, banks, cols, targets, pairs, old):
        records = []
        self.by_object.clear()
        next_records = {}
        for kind, bank in banks.items():
            if bank is None:
                continue
            eligible = (np.ones(len(targets.pains), bool) if kind == "boundary" else
                        (targets.pains <= .5) & ~targets.doom_ignore)
            labels = (targets.pains if kind == "boundary" else targets.doom)[eligible]
            single = old and kind == "doom" and (not np.any(labels > .5) or not np.any(labels <= .5))
            X = {i: targets.xs[eligible, i] for i in range(targets.xs.shape[1])}
            prior = self.previous.get(kind, {})
            now = {key: (state, rule, uses) for key, state, rule, uses in bank_rows(bank, cols)}
            parents = {child: parent for who, parent, child in pairs if who is bank}
            next_records[kind] = {}
            for key in sorted(set(prior) | set(now)):
                before = prior.get(key)
                prev = before["state"] if before else None
                state, rule, uses = now.get(key, (None, None, 0))
                reset = old and prev == "active" and self.layout != cols
                event, reason = change(prev, state, reset, key in parents, single)
                ident = self.tag(kind, key)
                parent = self.tag(kind, parents[key]) if key in parents else None
                # Use full precision for evidence. The rounded key is used only for identity.
                precise = (sorted((int(l.dim if state == "dormant" else cols[l.dim]),
                                   bool(l.magnitude), l.op, float(l.threshold)) for l in rule.literals)
                           if rule is not None else before["literals"])
                ev = evidence(precise, X, labels, row_ids=np.flatnonzero(eligible) + 1)
                credit = float(rule.credit) if rule else None
                if state is None and not reset and not single and ev and ev["fp"]:
                    reason = "重验出现反例，衰减后未保留"
                item = dict(id=ident, kind=kind, expr=expr(precise, self.names), literals=precise,
                            event=event, state=state or "absent", previous_state=prev,
                            reason=reason, parent=parent, credit=credit,
                            previous_credit=before["credit"] if before else None,
                            support=int(rule.support) if rule else 0,
                            positives=int(rule.positives) if rule else 0,
                            negatives=int(rule.negatives) if rule else 0, uses=uses,
                            eligible=int(eligible.sum()), replay=ev, forward=None,
                            batches=0, votes=0, tested=0, flips=0)
                records.append(item)
                if rule is not None:
                    next_records[kind][key] = item
                    if state != "dormant":
                        self.by_object[id(rule)] = item
        self.previous, self.layout = next_records, list(cols)
        return records

    def forward(self, rows):
        X = {c: np.array([tr.next_obs[j] for tr in rows]) for j, c in enumerate(self.core)}
        y = np.array([tr.signal.pain for tr in rows])
        for item in self.previous.get("boundary", {}).values():
            if item["state"] in ("active", "decayed"):
                item["forward"] = evidence(item["literals"], X, y)


def shadow_fit(banks, previous_cols, cols, targets):
    """An isolated learner sees the very same replay rows; no vote enters control."""
    for bank in banks.values():
        if previous_cols is not None and previous_cols != cols:
            bank.remap(previous_cols, cols)
    X = targets.xs[:, cols]
    banks["boundary"].fit(X, targets.pains)
    eligible = (targets.pains <= .5) & ~targets.doom_ignore
    if eligible.any():
        banks["doom"].fit(X[eligible], targets.doom[eligible])


def forest_view(field):
    return [dict(cols=[int(c) for c in cols], risk=splits(risk, cols), value=splits(value, cols))
            for cols, risk, _, value in field._snapshots]


@contextmanager
def replace_attr(obj, name, value):
    """Restore a descriptor if it was supplied by the class."""
    own = name in vars(obj)
    previous = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        if own:
            setattr(obj, name, previous)
        else:
            delattr(obj, name)

class Audit:
    """One fresh instance per worker. Instrumentation is local to its subprocess."""

    def __init__(self, system, result, stride):
        from core.arch.boundary_rules import BoundaryRuleSet
        self.s, self.result, self.stride = system, result, stride
        self.f = system.value.field
        self.mode = result["mode"]
        self.names, self.core = feature_layout(system.value.feature_provider)
        self.ledger = Ledger(self.names, self.core)
        self.shadow = {"boundary": BoundaryRuleSet(), "doom": BoundaryRuleSet(margin_fraction=.06)}
        self.old = not hasattr(BoundaryRuleSet, "remap")
        self.window = None
        self.arrivals = []
        self.observe = False
        self.hidden = None
        self.pairs = []
        self.in_plan = False
        self.actual = self.f._rule_pain_prediction
        assert self.f.risk_combine == "gated" and not self.f.risk_action
        assert self.f.risk_forest_threshold == .8 and self.f.pain_horizon == 1
        assert self.f.risk_target == "horizon" and self.f.precursor_weight == 0.
        self.attach(BoundaryRuleSet)

    def attach(self, cls):
        f = self.f
        if self.mode == "mute":
            f._rule_pain_prediction = lambda states, n: None
        original = cls._score_rule
        derive = cls._derive_refined_rule

        def score(bank, rule, states, margins, track_uses):
            if self.hidden is rule:
                return np.zeros(len(states))
            out = original(bank, rule, states, margins, track_uses and not self.in_plan)
            if self.observe:
                item = self.ledger.by_object[id(rule)]
                n = int(np.count_nonzero(out > 0.))
                item["votes"] += n
                item["batches"] += int(n > 0)
            return out

        def refined(bank, parent, *args, **kw):
            child = derive(bank, parent, *args, **kw)
            if child is not None:
                self.pairs.append((bank, literal_key(parent, f.keep_cols),
                                   literal_key(child, f.keep_cols)))
            return child
        cls._score_rule = score
        cls._derive_refined_rule = refined
        packed, snapshot = f._predict_packed, f._snapshot_pain
        self.capture = False

        def predict(p, X):
            out = packed(p, X)
            if self.capture:
                self.last = out
            return out

        def risk(pain_packed, pre_packed, X, rule_p1, n):
            if not self.observe:
                return snapshot(pain_packed, pre_packed, X, rule_p1, n)
            self.capture = True
            self.last = None
            try:
                out = snapshot(pain_packed, pre_packed, X, rule_p1, n)
            finally:
                self.capture = False
            w = self.window
            w["risk_rows"] += int(n)
            if rule_p1 is not None and self.last is not None:
                raw = np.clip(self.last, 0., 1.)
                w["gate_filtered"] += int(np.count_nonzero((rule_p1 == 0.) & (raw > 0.) & (raw < .8)))
                w["rule_overrides"] += int(np.count_nonzero((rule_p1 > 0.) & (rule_p1 != raw)))
                w["rule_lowers"] += int(np.count_nonzero((rule_p1 > 0.) & (rule_p1 < raw)))
            return out

        f._predict_packed, f._snapshot_pain = predict, risk
        self.field_fit, self.fit, self.collect = f.fit, self.s.fit, self.s.collect_round
        self.act = self.s.policy.act
        self.behave = self.s.behavior.act
        self.s.behavior.act = self.behavior
        self.s.policy.act = self.policy
        self.s.collect_round = self.collect_round
        self.s.fit, f.fit = self.system_fit, self.forest_fit

    def behavior(self, state, history=None):
        self.step += 1
        return self.behave(state, history=history)

    def policy(self, state, history=None):
        w = self.window
        if w is None:
            return self.act(state, history=history)
        w["policy_steps"] += 1
        self.observe = True
        try:
            action = self.act(state, history=history)
        finally:
            self.observe = False
        selected = (w["policy_steps"] - 1) % self.stride == 0
        targeted = self.step in self.targets
        if selected or targeted:
            sample = self.interventions(state, history, action)
            sample["scheduled"] = selected
            sample["targeted"] = targeted
            w["samples"].append(sample)
        return action

    def interventions(self, state, history, action):
        # The alternative plans see exactly the same observations, action history
        # and fitted forest. Never apply a counterfactual action to the world.
        f = self.f
        saved_plan = self.s.policy.last_plan
        saved = (f._rule_pain_prediction, f._boundary_rules, f._doom_rules,
                 f.use_boundary_rules, f.risk_forest_threshold)
        w = self.window
        self.in_plan = True
        choice = lambda: int(self.act(state, history=history))
        try:
            shadow = w["bank"] == "off"
            if shadow:
                f._boundary_rules = self.shadow["boundary"]
                f._doom_rules = self.shadow["doom"]
            f.use_boundary_rules = True
            f._rule_pain_prediction = self.actual
            both = choice() if w["bank"] != "on" else int(action)
            f._rule_pain_prediction = lambda states, n: np.zeros(n)
            zero = choice()
            f._rule_pain_prediction = lambda states, n: None
            none = choice() if w["bank"] == "on" else int(action)
            f._rule_pain_prediction = self.actual
            f.risk_forest_threshold = 0.
            ungated = choice()
            f.risk_forest_threshold = saved[-1]
            changed = []
            for bank in (f._boundary_rules, f._doom_rules):
                if bank is None:
                    continue
                for rule in bank.rules_ + bank._decayed_rules:
                    self.hidden = rule
                    item = self.ledger.by_object[id(rule)]
                    item["tested"] += 1
                    if choice() != both:
                        changed.append(item["id"])
                        item["flips"] += 1
            self.hidden = None
            return dict(step=self.step, action=int(action), both=both, none=none, zero=zero,
                        ungated=ungated, changed=changed, observed=state.as_array().tolist(),
                        history=history.tolist(), cost=float(saved_plan.cost))
        finally:
            self.hidden = None
            (f._rule_pain_prediction, f._boundary_rules, f._doom_rules,
             f.use_boundary_rules, f.risk_forest_threshold) = saved
            repeat = choice()
            assert repeat == action and self.s.policy.last_plan.cost == saved_plan.cost
            self.s.policy.last_plan = saved_plan
            self.in_plan = False

    def collect_round(self, count):
        self.step = 0
        index = len(self.result["rounds"])
        self.targets = set(self.result["forks"].get(str(index + 1), []))
        rows = self.collect(count)
        assert self.step == len(rows) == 500
        if self.window is not None:
            self.ledger.forward(rows)
            for name in BANKS.values():
                bank = getattr(self.f, name)
                for _, status, rule, uses in bank_rows(bank, self.f.keep_cols):
                    if status != "dormant":
                        self.ledger.by_object[id(rule)]["uses_end"] = uses
        obs = np.array([r.obs for r in rows], dtype="<f8").tobytes()
        self.arrivals.extend(r.next_obs for r in rows)
        self.training = dict(round=index + 1, actions="".join(str(int(r.action)) for r in rows),
                             pains=sum(int(r.signal.pain > .5) for r in rows),
                             obs_hash=hashlib.sha256(obs).hexdigest())
        return rows

    def forest_fit(self, *args, **kw):
        self.targets_built = kw["targets"]
        return self.field_fit(*args, **kw)

    def system_fit(self, *args, **kw):
        self.pairs = []
        outcome = self.fit(*args, **kw)
        f = self.f
        cols = [int(x) for x in f.keep_cols]
        t = self.targets_built
        assert len(t.xs) == self.training["round"] * 500
        assert t.xs.shape[1] == len(self.names)
        assert np.array_equal(t.xs[:, self.core], np.asarray(self.arrivals))
        banks = {k: getattr(f, attr) for k, attr in BANKS.items()}
        enabled = banks["boundary"] is not None
        if not enabled:
            shadow_fit(self.shadow, self.ledger.layout, cols, t)
        records = self.ledger.update(banks if enabled else self.shadow, cols, t, self.pairs, self.old)
        self.window = dict(**self.training, cols=cols, feature_names=[self.names[i] for i in cols],
                           bank=("muted" if self.mode == "mute" else "on") if enabled else "off",
                           configured=bool(f.use_boundary_rules),
                           rules=records if enabled else [], shadow_rules=[] if enabled else records,
                           replay_rows=len(t.xs), replay_pain=int(np.sum(t.pains > .5)),
                           replay_doom=int(np.sum((t.doom > .5) & (t.pains <= .5) & ~t.doom_ignore)),
                           samples=[], gate_filtered=0, rule_overrides=0, rule_lowers=0,
                           risk_rows=0, policy_steps=0, snapshots=forest_view(f))
        self.result["rounds"].append(self.window)
        print(self.training["round"], self.window["bank"], len(records), flush=True)
        return outcome

def training_reference(archive, ref, mode, seed):
    path = archive / f"flappy_{ref}_{mode}_{seed}_5.json"
    if path.exists():
        return read(path)
    return None


def planned_forks(archive, ref, mode, seed, baseline):
    if not baseline:
        return {}
    # Targeted cases are always stored separately from the systematic sample.
    forks = {}
    for a, b in (("be8c4a1", "e7df1a1"), ("e7df1a1", "0693cbb"), ("3623d39", "4084956")):
        if ref not in (a, b) or mode != "base":
            continue
        other = training_reference(archive, a if ref == b else b, "base", seed)
        if not other:
            continue
        def sequence(run):
            return "".join(t["actions"] for t in run["train"])
        diff = next((i for i, (x, y) in enumerate(zip(sequence(baseline), sequence(other))) if x != y), None)
        if diff is not None:
            forks.setdefault(str(1 + diff // 500), []).append(1 + diff % 500)
    return forks


def checkpoints(system, result, baseline, horizon):
    """Independent rerun of the unmodified policy, with four fixed-world evaluations."""
    from dataclasses import replace

    f = system.value.field
    if result["mode"] == "mute":
        f._rule_pain_prediction = lambda states, n: None
    collect, fit, evaluate = system.collect_round, system.fit, system.evaluate
    seed_base = 2_000_000 + result["seed"] * 1000
    factory = system.env_factory
    result["horizon"] = horizon
    pending = {}

    def collect_round(n):
        rows = collect(n)
        pending.update(actions="".join(str(int(r.action)) for r in rows),
                       pains=sum(int(r.signal.pain > .5) for r in rows),
                       obs_hash=hashlib.sha256(np.asarray([r.obs for r in rows], dtype="<f8").tobytes()).hexdigest())
        return rows

    def after_fit(*args, **kw):
        out = fit(*args, **kw)
        index = len(result["rounds"])
        worlds = []
        def test_world(seed):
            env = factory(seed)
            trial = dict(seed=int(seed), actions="", terminal=False)
            worlds.append(trial)
            step = env.step
            def trace(action):
                obs, signal, done = step(action)
                trial["actions"] += str(int(action))
                trial["terminal"] = bool(done or signal.pain > .5)
                return obs, signal, done
            env.step = trace
            return env
        with replace_attr(system, "env_factory", test_world), replace_attr(
                system, "config", replace(system.config, max_episode_steps=horizon)):
            scores = evaluate(worlds=5, seed_base=seed_base)
        lengths = [len(w["actions"]) for w in worlds]
        assert len(lengths) == 5 and sum(lengths) / 5 == scores["mean_steps"]
        if index == 3 and baseline:
            assert all(w["actions"] == v["actions"][:horizon] and w["seed"] == v["seed"]
                       for w, v in zip(worlds, baseline["evaluation"], strict=True))
            result["final_prefix_match"] = True
        result["rounds"].append(dict(**pending, round=index + 1, worlds=worlds,
                                     lengths=lengths, survived=sum(not w["terminal"] for w in worlds)))
        print("checkpoint", index + 1, lengths, flush=True)
        return out
    system.collect_round, system.fit = collect_round, after_fit



def train(cfg):
    sys.path.insert(0, os.getcwd())
    from probes import architecture_cross_task_regression as probe
    assert Path(probe.__file__).resolve().is_relative_to(Path.cwd())
    ref, mode, seed = cfg["ref"], cfg["mode"], cfg["seed"]
    archive = Path(cfg["reference"])
    baseline = training_reference(archive, ref, mode, seed)
    source = ref
    if ref == "416c45a" and mode == "base" and not baseline:
        # Compare a matching historical trajectory separately from same-revision verification.
        source = "4084956"
        baseline = training_reference(archive, source, mode, seed)
    result = dict(**cfg, rounds=[], verified=None, score=None, reference_ref=source,
                  forks=planned_forks(archive, ref, mode, seed, baseline))
    original = probe.build_search_system
    def factory(*args, **kw):
        system = original(*args, **{**kw, **OPTIONS[mode]})
        if cfg.get("horizon"):
            checkpoints(system, result, baseline, cfg["horizon"])
        else:
            audit = Audit(system, result, cfg["stride"])
            result["layout"] = audit.names
            result["core_cols"] = audit.core
        # End the probe at the fourth fit. Do not fabricate evaluation metrics.
        def finish(*args, **kw):
            raise EndTraining
        system.evaluate = finish
        return system

    class EndTraining(Exception):
        pass
    probe.build_search_system = factory
    try:
        probe.run_one(("flappy", seed, 5, "mc", "bootstrap", "blend", .25, False, 4, 4, .02, 2, 0., 0.))
    except EndTraining:
        pass
    assert len(result["rounds"]) == 4
    if baseline:
        result["verified"] = all(all(x[k] == y[k] for k in ("actions", "obs_hash", "pains"))
                                 for x, y in zip(result["rounds"], baseline["train"], strict=True))
        if source == ref:
            assert result["verified"], "Instrumentation changed the reference rollout"
        if result["verified"]:
            result["score"] = baseline["row"]["mean_steps"]
        if ref == "416c45a" and mode == "base" and (archive / "comparison.json").exists():
            result["score"] = read(archive / "comparison.json")["results"][ref]["seeds"][seed]
    write(Path(cfg["path"]), result)


def run_case(args, case, seed):
    ref, _, mode = case.partition(":")
    mode = mode or "base"
    if case not in CASES:
        raise ValueError("Unsupported historical case " + case)
    revision = subprocess.check_output(["git", "rev-parse", ref], cwd=ROOT, text=True).strip()
    prefix = f"eval{args.checkpoints}" if args.checkpoints else "trace"
    path = args.output / f"{prefix}_{ref}_{mode}_{seed}.json"
    cfg = dict(mode=mode, seed=seed, ref=ref, revision=revision, stride=args.stride,
               reference=str(args.reference), path=str(path))
    if args.checkpoints:
        cfg["horizon"] = args.checkpoints
    if path.exists() and not args.force:
        data = read(path)
        if not all(data[k] == v for k, v in cfg.items()):
            raise ValueError(f"Different settings for {path}. Pick another directory or use --force.")
        print("Already recorded", path.name, flush=True)
        return
    raw = subprocess.check_output(["git", "archive", "--format=zip", revision,
                                   "core", "modules", "probes", "tests"], cwd=ROOT)
    with tempfile.TemporaryDirectory(dir=args.output, prefix=f"replay_{ref}_{seed}_") as tmp:
        root = Path(tmp).resolve()
        assert root.parent == args.output
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            assert all((root / part).resolve().is_relative_to(root) for part in z.namelist())
            z.extractall(root)
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OMP_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
        with path.with_suffix(".log").open("w", encoding="utf8") as log:
            rc = subprocess.run([sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                                 "--worker", json.dumps(cfg)], env=env, cwd=root,
                                stdout=log, stderr=subprocess.STDOUT).returncode
    if rc:
        raise RuntimeError(path.name + " " + path.with_suffix(".log").read_text(encoding="utf8")[-1600:])
    print("Recorded", path.name, "trajectory match:", read(path)["verified"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEFAULT_OUT)
    p.add_argument("--reference", type=Path, default=REFERENCE, help="Existing archive of per-seed training actions")
    p.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--stride", type=int, default=25, help="Sample every Nth planned training action, starting with the first")
    p.add_argument("--checkpoints", type=int, default=0, metavar="STEPS",
                   help="Run frozen evaluations instead of rule instrumentation. Limit each episode to STEPS.")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if min(args.stride, args.workers) < 1:
        p.error("workers and stride must be positive")
    args.output = args.output.resolve()
    args.reference = args.reference.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(run_case, args, case, seed)
                for seed in dict.fromkeys(args.seeds) for case in dict.fromkeys(args.cases)]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        train(json.loads(sys.argv[2]))
    else:
        main()
