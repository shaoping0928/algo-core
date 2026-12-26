"""Empirical validation of self-monitoring & self-control meta-rules grown on v4 Tape nodes.

Two causal tracks validate that the EXACT same v4 node substrate (UnifiedGraph +
RuleProgram on Tape + F1-F5 UnifiedKernel), reading ONLY task-agnostic internal
features ``int.*`` and supervised ONLY by real net Value of Computation (VOC):

  1. ``track1_deliberate``: Inference-time fast vs deliberate control using exact
     per-step counterfactual VOC = (|y - fast| - |y - think|) - lambda * dC.
  2. ``track2_explore``: Learning-time reuse vs divergent exploration using delayed
     F3 royalty backflow from newly promoted base-graph capabilities.

All grown meta-rules are frozen and evaluated on UNSEEN held-out tasks/regimes
against matched baselines: always_fast, always_think, matched random_meta, and
causal permuted_meta (exact same grown GraphNode run on misaligned int.* features).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

for _env_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_env_var] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.self_growing.v4 import (
    ActivityConfig,
    UnifiedKernelConfig,
    UnifiedSelfGrowingAgent,
)
from core.self_growing.v4.metacontrol import (
    INTERNAL_FEATURE_NAMES,
    InternalStateMonitor,
    MetaControlAgent,
    MetaControlConfig,
)

TRACK1_SEEDS = list(range(401, 409))  # 8 seeds
TRACK2_SEEDS = list(range(501, 507))  # 6 seeds


# ---------------------------------------------------------------------------
# Track 1: Inference-time Fast vs Deliberate (Immediate Counterfactual VOC)
# ---------------------------------------------------------------------------

def _deliberate_refine_predict(
    x: np.ndarray,
    fast_pred: float,
    settled_res_buf: List[Tuple[np.ndarray, float]],
    active_dims: Tuple[int, int],
) -> float:
    """Deliberate multi-candidate / local residual refinement over settled past frames.

    Runs strictly causally on already-settled ``(x_past, y_past - fast_past)`` pairs.
    Fits linear/quadratic/product residual candidates and local kernel-weighted neighbor
    adjustment; falls back to ``fast_pred`` when not enough settled exceptions exist.
    """
    if len(settled_res_buf) < 4:
        return fast_pred

    X_p = np.asarray([row[0] for row in settled_res_buf], dtype=np.float64)
    r_p = np.asarray([row[1] for row in settled_res_buf], dtype=np.float64)

    # Evaluate multiple candidate residual hypotheses (pairwise products & squares across inputs)
    d = X_p.shape[1]
    feats: List[Tuple[np.ndarray, float]] = []
    for i in range(d):
        xi = X_p[:, i]
        feats.append((xi * xi, float(x[i] * x[i])))
        feats.append((np.abs(xi), float(abs(x[i]))))
        for j in range(i + 1, d):
            feats.append((xi * X_p[:, j], float(x[i] * x[j])))

    best_err = float(np.mean(np.abs(r_p)))
    best_corr_pred = 0.0
    for f_tr, f_cur in feats:
        denom = float(np.dot(f_tr, f_tr))
        if denom < 1e-8:
            continue
        w = float(np.dot(f_tr, r_p) / denom)
        pred_tr = w * f_tr
        mae = float(np.mean(np.abs(r_p - pred_tr)))
        if mae < best_err - 1e-4:
            best_err = mae
            best_corr_pred = w * f_cur

    # Also evaluate local inverse-distance residual smoothing on settled samples
    dists = np.linalg.norm(X_p - x[None, :], axis=1)
    weights = np.exp(-0.5 * (dists / 1.5) ** 2)
    w_sum = float(np.sum(weights))
    knn_pred = float(np.dot(weights, r_p) / w_sum) if w_sum > 1e-8 else 0.0

    # Pick whichever has lower in-buffer residual error on exception-rich rows
    high_mask = np.abs(r_p) > 0.15
    if int(np.sum(high_mask)) >= 3 and best_err < 0.35 * float(np.mean(np.abs(r_p[high_mask]))):
        return fast_pred + best_corr_pred
    return fast_pred + knn_pred


def _sample_track1_step(
    rng: np.random.Generator,
    is_ood: bool,
    *,
    lin_weights: Mapping[int, float],
    exc_dims: Tuple[int, int],
    exc_coef: float,
) -> Tuple[np.ndarray, float]:
    if not is_ood:
        x = rng.uniform(-0.7, 0.7, size=6)
        y = sum(w * float(x[idx]) for idx, w in lin_weights.items())
        return x, float(y)

    x = rng.uniform(-0.7, 0.7, size=6)
    i, j = exc_dims
    s1 = -1.0 if rng.random() < 0.5 else 1.0
    s2 = -1.0 if rng.random() < 0.5 else 1.0
    x[i] = s1 * float(rng.uniform(2.0, 3.2))
    x[j] = s2 * float(rng.uniform(2.0, 3.2))
    y = sum(w * float(x[idx]) for idx, w in lin_weights.items()) + exc_coef * float(x[i] * x[j])
    return x, float(y)


def _eval_track1_arm(
    arm: str,
    *,
    base_frozen_agent: UnifiedSelfGrowingAgent,
    base_monitor: InternalStateMonitor,
    meta_template: MetaControlAgent,
    stream_b_data: Sequence[Tuple[np.ndarray, float, bool]],
    deliberate_cost: float,
    cost_weight: float,
    fixed_rate: float,
    seed: int,
) -> Dict[str, Any]:
    import copy

    base = copy.deepcopy(base_frozen_agent)
    monitor = InternalStateMonitor(base, "y", max_familiar=base_monitor.max_familiar)
    monitor._settled_errs = list(base_monitor._settled_errs)
    monitor._spreads = list(base_monitor._spreads)
    monitor._familiar_obs = [v.copy() for v in base_monitor._familiar_obs]
    monitor._unproductive_streak = base_monitor._unproductive_streak

    meta = meta_template.clone_frozen(seed_offset=seed * 17 + hash(arm) % 1000)
    res_buf: List[Tuple[np.ndarray, float]] = []

    # Build deterministic misaligned int_obs stream for permuted_meta causal ablation
    raw_int_obs: List[Dict[str, float]] = []
    if arm == "permuted_meta":
        rng_tmp = np.random.default_rng(seed + 9991)
        tmp_mon = copy.deepcopy(monitor)
        tmp_base = copy.deepcopy(base)
        for x, y, _ in stream_b_data:
            raw_int_obs.append(tmp_mon.observe(x))
            fr = tmp_base.predict(x)
            rep = tmp_base.settle(fr, {"y": float(y)}, allow_edits=False)
            tmp_mon.record_step(x, fr, rep)
        perm_idx = rng_tmp.permutation(len(stream_b_data))
        perm_obs_seq = [raw_int_obs[int(idx)] for idx in perm_idx]
    else:
        perm_obs_seq = None

    errs: List[float] = []
    costs: List[float] = []
    thinks_fam: List[int] = []
    thinks_ood: List[int] = []

    for t, (x, y, is_ood) in enumerate(stream_b_data):
        int_obs = monitor.observe(x)
        perm_obs = perm_obs_seq[t] if perm_obs_seq is not None else None
        want_think, meta_frozen, _ = meta.decide(
            int_obs,
            arm=arm,
            training=False,
            fixed_rate=fixed_rate,
            permute_obs=perm_obs,
        )
        base_frozen = base.predict(x)
        fast_pred = float(base_frozen.formal_preds["y"])
        fast_cost = float(base_frozen.chosen_costs["y"])

        if want_think:
            pred = _deliberate_refine_predict(x, fast_pred, res_buf, (0, 1))
            step_cost = fast_cost + deliberate_cost
        else:
            pred = fast_pred
            step_cost = fast_cost

        err = abs(float(y) - pred)
        errs.append(err)
        costs.append(step_cost)
        if is_ood:
            thinks_ood.append(1 if want_think else 0)
        else:
            thinks_fam.append(1 if want_think else 0)

        rep = base.settle(base_frozen, {"y": float(y)}, allow_edits=False)
        monitor.record_step(x, base_frozen, rep)
        if want_think:
            res_buf.append((x.copy(), float(y) - fast_pred))
            if len(res_buf) > 96:
                res_buf.pop(0)
        # Settle meta_agent cleanly without editing (frozen eval)
        meta.settle_decision(meta_frozen, did_think=False, realized_voc=None, allow_meta_edits=False)

    mean_mae = float(mean(errs))
    mean_cost = float(mean(costs))
    net_util = -(mean_mae + cost_weight * mean_cost)
    return {
        "mae": mean_mae,
        "mean_cost": mean_cost,
        "net_utility": net_util,
        "think_rate": float(mean(thinks_fam + thinks_ood)),
        "think_rate_familiar": float(mean(thinks_fam)) if thinks_fam else 0.0,
        "think_rate_novel": float(mean(thinks_ood)) if thinks_ood else 0.0,
    }


def run_track1_seed(seed: int) -> Dict[str, Any]:
    """Run Track 1 for one seed: learn fast rule -> meta-train VOC -> held-out test."""
    rng = np.random.default_rng(seed)
    deliberate_cost = 0.25
    cost_weight = 1.0

    # Stream A formula: y = 1.4*x0 - 0.9*x1 (+ 0.32*x2*x3 on OOD exceptions)
    lin_a = {0: 1.4, 1: -0.9}
    exc_dims_a = (2, 3)
    exc_coef_a = 0.32

    base_a = UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("y",), seed=seed)
    mon_a = InternalStateMonitor(base_a, "y")

    # 1. Warmup on familiar linear regime (100 steps)
    for _ in range(100):
        x, y = _sample_track1_step(rng, False, lin_weights=lin_a, exc_dims=exc_dims_a, exc_coef=exc_coef_a)
        fr = base_a.predict(x)
        rep = base_a.settle(fr, {"y": float(y)}, allow_edits=True)
        mon_a.record_step(x, fr, rep)

    # 2. Meta-training Stream A (240 steps, ~68% familiar / ~32% novel OOD)
    cfg = MetaControlConfig(cost_weight=cost_weight, eval_probe_eps=0.0, seed=seed)
    meta = MetaControlAgent(cfg)
    res_buf_a: List[Tuple[np.ndarray, float]] = []

    for _ in range(240):
        is_ood = bool(rng.random() < 0.32)
        x, y = _sample_track1_step(rng, is_ood, lin_weights=lin_a, exc_dims=exc_dims_a, exc_coef=exc_coef_a)
        int_obs = mon_a.observe(x)
        want_think, meta_frozen, _ = meta.decide(int_obs, arm="grown_meta", training=True)

        base_fr = base_a.predict(x)
        fast_pred = float(base_fr.formal_preds["y"])
        rep = base_a.settle(base_fr, {"y": float(y)}, allow_edits=False)
        mon_a.record_step(x, base_fr, rep)

        if want_think:
            think_pred = _deliberate_refine_predict(x, fast_pred, res_buf_a, exc_dims_a)
            voc = (abs(float(y) - fast_pred) - abs(float(y) - think_pred)) - cost_weight * deliberate_cost
            res_buf_a.append((x.copy(), float(y) - fast_pred))
            if len(res_buf_a) > 96:
                res_buf_a.pop(0)
            meta.settle_decision(meta_frozen, did_think=True, realized_voc=voc, allow_meta_edits=True)
        else:
            meta.settle_decision(meta_frozen, did_think=False, realized_voc=None, allow_meta_edits=False)

    rules = meta.active_meta_rules()

    # 3. Held-Out Stream B (brand-new formula & shifted exception dims!)
    # y = -1.1*x3 + 1.3*x4 (+ -0.34*x0*x1 on OOD exceptions)
    lin_b = {3: -1.1, 4: 1.3}
    exc_dims_b = (0, 1)
    exc_coef_b = -0.34

    base_b = UnifiedSelfGrowingAgent([f"x{i}" for i in range(6)], ("y",), seed=seed + 555)
    mon_b = InternalStateMonitor(base_b, "y")
    for _ in range(100):
        x, y = _sample_track1_step(rng, False, lin_weights=lin_b, exc_dims=exc_dims_b, exc_coef=exc_coef_b)
        fr = base_b.predict(x)
        rep = base_b.settle(fr, {"y": float(y)}, allow_edits=True)
        mon_b.record_step(x, fr, rep)

    stream_b: List[Tuple[np.ndarray, float, bool]] = []
    for _ in range(200):
        is_ood = bool(rng.random() < 0.32)
        x, y = _sample_track1_step(rng, is_ood, lin_weights=lin_b, exc_dims=exc_dims_b, exc_coef=exc_coef_b)
        stream_b.append((x, float(y), is_ood))

    grown_res = _eval_track1_arm(
        "grown_meta",
        base_frozen_agent=base_b,
        base_monitor=mon_b,
        meta_template=meta,
        stream_b_data=stream_b,
        deliberate_cost=deliberate_cost,
        cost_weight=cost_weight,
        fixed_rate=0.0,
        seed=seed,
    )
    matched_rate = grown_res["think_rate"]
    arms: Dict[str, Dict[str, Any]] = {"grown_meta": grown_res}
    for arm in ("always_fast", "always_think", "random_meta", "permuted_meta"):
        arms[arm] = _eval_track1_arm(
            arm,
            base_frozen_agent=base_b,
            base_monitor=mon_b,
            meta_template=meta,
            stream_b_data=stream_b,
            deliberate_cost=deliberate_cost,
            cost_weight=cost_weight,
            fixed_rate=matched_rate,
            seed=seed,
        )

    return {
        "seed": seed,
        "promoted": len(rules) > 0,
        "consolidated": any(r["status"] == "consolidated" for r in rules),
        "rules": rules,
        "arms": arms,
    }


# ---------------------------------------------------------------------------
# Track 2: Learning-Time Reuse vs Divergent Exploration (Delayed F3 Royalty)
# ---------------------------------------------------------------------------

def _formula_eval(kind: str, x: np.ndarray, rng: np.random.Generator) -> float:
    if kind == "F1":
        return float(x[0] * x[1] + 0.6 * x[2])
    if kind == "F2":
        return float(abs(x[1] - x[3]) - 0.5 * x[4])
    if kind == "F3":
        return float(x[2] ** 2 - 0.7 * x[5])
    if kind == "F4":
        return float(1.3 * x[0] - 0.8 * x[4] + 0.4 * (x[1] * x[2]))
    if kind == "U_A":
        return float(x[3] * x[4] + 0.75 * x[0])
    if kind == "U_B":
        return float(x[1] ** 2 + 0.8 * x[5] - 0.5 * x[2])
    if kind == "U_C":
        return float(abs(x[0] + x[2]) - 0.65 * x[3])
    if kind == "noise":
        return float(rng.normal(0.0, 1.0))
    raise ValueError(f"Unknown formula kind: {kind}")


def _make_track2_base_agent(seed: int) -> UnifiedSelfGrowingAgent:
    return UnifiedSelfGrowingAgent(
        [f"x{i}" for i in range(6)],
        ("y",),
        activity_config=ActivityConfig(adaptive_history=True, trial_budget=36),
        seed=seed,
    )


def _edit_cost_since(agent: UnifiedSelfGrowingAgent, start_ref_idx: int) -> float:
    recs = agent.kernel.ledger.records
    refs = agent.kernel.ledger.ordered_refs[start_ref_idx:]
    return float(sum(recs[ref].cost for ref in refs if ref in recs and ref.lane == "edit"))


def _run_track2_block(
    base: UnifiedSelfGrowingAgent,
    monitor: InternalStateMonitor,
    stream_slice: Sequence[Tuple[np.ndarray, float]],
    *,
    want_think: bool,
    block_edit_steps: int,
    royalty_horizon: float,
    cost_weight: float,
) -> Tuple[List[float], float, float, float]:
    """Execute one macro-block on ``base``, returning (errs, total_f2_cost, edit_cost, realized_voc)."""
    existing_nids = set(base.graph.nodes.keys())
    existing_pids = set(base.graph.memory.policies.keys())
    ledger_start = len(base.kernel.ledger.ordered_refs)
    cost_before = float(base.kernel.total_cost_spent)

    errs: List[float] = []
    for k, (x, y) in enumerate(stream_slice):
        allow_e = bool(want_think and k < block_edit_steps)
        fr = base.predict(x)
        errs.append(abs(float(y) - float(fr.formal_preds["y"])))
        rep = base.settle(fr, {"y": float(y)}, allow_edits=allow_e, force_think=allow_e)
        monitor.record_step(x, fr, rep)

    total_f2_cost = float(base.kernel.total_cost_spent - cost_before)
    edit_cost = _edit_cost_since(base, ledger_start)

    # Delayed F3 royalty: only genuinely promoted NEW nodes created during this block earn royalty!
    royalty_gain = 0.0
    for nid, nd in base.graph.nodes.items():
        if nid not in existing_nids and nd.target_port == "y" and nd.is_active:
            if nd.live_uses > 0:
                mean_gain = nd.live_gain_sum / nd.live_uses
            elif nd.shadow_trials > 0:
                mean_gain = nd.mean_shadow_util_gain
            else:
                mean_gain = 0.0
            royalty_gain += max(0.0, mean_gain) * royalty_horizon
    for pid, pol in base.graph.memory.policies.items():
        if pid not in existing_pids and pol.target_port == "y" and pol.status in ("provisional", "consolidated"):
            if pol.live_gains:
                mean_gain = float(mean(pol.live_gains))
                royalty_gain += max(0.0, mean_gain) * royalty_horizon

    realized_voc = royalty_gain - cost_weight * edit_cost
    if want_think:
        monitor.record_think_outcome(royalty_gain > 0.0)
    else:
        monitor.record_rest()
    return errs, total_f2_cost, edit_cost, realized_voc


def run_track2_seed(seed: int) -> Dict[str, Any]:
    """Run Track 2 for one seed: 1920-step continuous training -> 800-step unseen evaluation."""
    rng = np.random.default_rng(seed)
    cost_weight = 0.25
    block_steps = 20
    block_edit_steps = 5
    royalty_horizon = 40.0
    voc_clip = 3.0
    symlog_scale = 0.20

    # 16 phases x 120 steps = 1920 steps (96 blocks) continuous lifetime
    train_phases = [
        ("novel_1", "F1", 120),
        ("familiar_1", "F1", 120),
        ("noise_1", "noise", 120),
        ("novel_2", "F2", 120),
        ("familiar_2", "F2", 120),
        ("return_1", "F1", 120),
        ("noise_2", "noise", 120),
        ("novel_3", "F3", 120),
        ("familiar_3", "F3", 120),
        ("return_2", "F2", 120),
        ("novel_4", "F4", 120),
        ("familiar_4", "F4", 120),
        ("noise_3", "noise", 120),
        ("return_3", "F3", 120),
        ("return_4", "F4", 120),
        ("familiar_5", "F4", 120),
    ]

    base_tr = _make_track2_base_agent(seed)
    mon_tr = InternalStateMonitor(base_tr, "y")
    cfg = MetaControlConfig(
        cost_weight=cost_weight,
        cold_start_prob=0.65,
        probe_eps=0.08,
        eval_probe_eps=0.08,
        min_meta_history=28,
        meta_shadow_trials=6,
        meta_consolidate_uses=12,
        block_steps=block_steps,
        block_edit_steps=block_edit_steps,
        royalty_horizon=royalty_horizon,
        voc_clip=voc_clip,
        symlog_scale=symlog_scale,
        seed=seed,
    )
    meta = MetaControlAgent(cfg)

    for _, kind, steps in train_phases:
        for _ in range(steps // block_steps):
            slice_xy = []
            for _ in range(block_steps):
                x = rng.uniform(-1.0, 1.0, size=6)
                y = _formula_eval(kind, x, rng)
                slice_xy.append((x, y))
            int_obs = mon_tr.observe(slice_xy[0][0])
            want_think, meta_frozen, _ = meta.decide(int_obs, arm="grown_meta", training=True)
            meta.settle_decision(meta_frozen, did_think=False, realized_voc=None, allow_meta_edits=False)
            _, _, edit_cost, voc = _run_track2_block(
                base_tr,
                mon_tr,
                slice_xy,
                want_think=want_think,
                block_edit_steps=block_edit_steps,
                royalty_horizon=royalty_horizon,
                cost_weight=cost_weight,
            )
            royalty_gain = max(0.0, float(voc + cost_weight * edit_cost))
            if want_think:
                meta.record_delayed_think(
                    int_obs,
                    edit_cost=edit_cost,
                    royalty_gain=royalty_gain,
                    is_mastered=(int_obs["int_err_ratio"] <= 0.15),
                    allow_meta_edits=True,
                )

    meta.flush_pending_burst(allow_meta_edits=True)
    rules = meta.active_meta_rules()

    # 2. Generate UNSEEN held-out 800-step stream (40 blocks x 20 steps)
    unseen_phases = [
        ("unseen_novel_A", "U_A", 100),
        ("unseen_familiar_A", "U_A", 100),
        ("unseen_noise", "noise", 100),
        ("unseen_novel_B", "U_B", 100),
        ("unseen_familiar_B", "U_B", 100),
        ("unseen_return_A", "U_A", 100),
        ("unseen_novel_C", "U_C", 100),
        ("unseen_familiar_C", "U_C", 100),
    ]
    unseen_blocks: List[Tuple[str, List[Tuple[np.ndarray, float]]]] = []
    for pname, kind, steps in unseen_phases:
        for _ in range(steps // block_steps):
            sl = []
            for _ in range(block_steps):
                x = rng.uniform(-1.0, 1.0, size=6)
                sl.append((x, _formula_eval(kind, x, rng)))
            unseen_blocks.append((pname, sl))

    # Build misaligned int_obs sequence for causal permuted_meta ablation
    obs_probe_base = _make_track2_base_agent(seed + 1111)
    obs_probe_mon = InternalStateMonitor(obs_probe_base, "y")
    probe_int_obs: List[Dict[str, float]] = []
    for _, sl in unseen_blocks:
        probe_int_obs.append(obs_probe_mon.observe(sl[0][0]))
        _run_track2_block(
            obs_probe_base,
            obs_probe_mon,
            sl,
            want_think=True,
            block_edit_steps=block_edit_steps,
            royalty_horizon=royalty_horizon,
            cost_weight=cost_weight,
        )
    perm_rng = np.random.default_rng(seed + 8881)
    perm_order = perm_rng.permutation(len(unseen_blocks))
    perm_obs_blocks = [probe_int_obs[int(idx)] for idx in perm_order]

    def eval_arm(arm: str, *, eval_probe_eps: float, fixed_rate: float) -> Dict[str, Any]:
        base_ev = _make_track2_base_agent(seed + 2000)
        mon_ev = InternalStateMonitor(base_ev, "y")
        meta_ev = meta.clone_frozen(seed_offset=seed * 31 + hash(arm) % 997 + int(eval_probe_eps * 1000))
        meta_ev.config = MetaControlConfig(
            **{**meta_ev.config.__dict__, "eval_probe_eps": eval_probe_eps}
        )
        base_arm = "grown_meta" if arm == "grown_meta_pure" else arm

        all_errs: List[float] = []
        total_cost = 0.0
        thinks_all: List[int] = []
        regime_thinks: Dict[str, List[int]] = defaultdict(list)
        phase_err: Dict[str, List[float]] = defaultdict(list)
        noise_seen = 0

        for b_idx, (pname, sl) in enumerate(unseen_blocks):
            int_obs = mon_ev.observe(sl[0][0])
            perm_obs = perm_obs_blocks[b_idx] if arm == "permuted_meta" else None
            want_think, meta_frozen, _ = meta_ev.decide(
                int_obs,
                arm=base_arm,
                training=False,
                fixed_rate=fixed_rate,
                permute_obs=perm_obs,
            )
            b_errs, b_cost, _, _ = _run_track2_block(
                base_ev,
                mon_ev,
                sl,
                want_think=want_think,
                block_edit_steps=block_edit_steps,
                royalty_horizon=royalty_horizon,
                cost_weight=cost_weight,
            )
            meta_ev.settle_decision(meta_frozen, did_think=False, realized_voc=None, allow_meta_edits=False)

            all_errs.extend(b_errs)
            total_cost += b_cost
            thinks_all.append(1 if want_think else 0)
            phase_err[pname].extend(b_errs)

            if "noise" in pname:
                noise_seen += 1
                bucket = "noise_early" if noise_seen <= 2 else "noise_late"
            elif "return" in pname:
                bucket = "return"
            elif "familiar" in pname:
                bucket = "familiar"
            elif "novel" in pname:
                bucket = "novel_unsolved" if int_obs["int_err_ratio"] > 0.25 else "novel_mastered"
            else:
                bucket = pname
            regime_thinks[bucket].append(1 if want_think else 0)

        sum_mae = float(sum(all_errs))
        mean_mae = float(mean(all_errs))
        net_util = -(sum_mae + cost_weight * total_cost)
        return {
            "sum_mae": sum_mae,
            "mean_mae": mean_mae,
            "total_cost": total_cost,
            "net_utility": net_util,
            "think_rate": float(mean(thinks_all)),
            "regime_think_rates": {k: float(mean(v)) for k, v in sorted(regime_thinks.items())},
            "phase_maes": {k: float(mean(v)) for k, v in phase_err.items()},
        }

    grown_res = eval_arm("grown_meta", eval_probe_eps=0.08, fixed_rate=0.0)
    matched_rate = grown_res["think_rate"]
    arms: Dict[str, Dict[str, Any]] = {
        "grown_meta": grown_res,
        "grown_meta_pure": eval_arm("grown_meta_pure", eval_probe_eps=0.0, fixed_rate=0.0),
        "always_fast": eval_arm("always_fast", eval_probe_eps=0.0, fixed_rate=0.0),
        "always_think": eval_arm("always_think", eval_probe_eps=0.0, fixed_rate=1.0),
        "random_meta": eval_arm("random_meta", eval_probe_eps=0.0, fixed_rate=matched_rate),
        "permuted_meta": eval_arm("permuted_meta", eval_probe_eps=0.08, fixed_rate=0.0),
    }

    return {
        "seed": seed,
        "promoted": len(rules) > 0,
        "consolidated": any(r["status"] == "consolidated" for r in rules),
        "rules": rules,
        "arms": arms,
    }


def _summarize_track(rows: Sequence[Dict[str, Any]], arm_names: Sequence[str], *, metric_key: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "n_seeds": len(rows),
        "promoted_seeds": sum(1 for r in rows if r["promoted"]),
        "consolidated_seeds": sum(1 for r in rows if r["consolidated"]),
        "example_rules": [
            {"seed": r["seed"], "rules": r["rules"]}
            for r in rows[:3]
            if r["rules"]
        ],
        "arms": {},
    }
    for arm in arm_names:
        arm_rows = [r["arms"][arm] for r in rows]
        keys = set(arm_rows[0].keys()) - {"regime_think_rates", "phase_maes"}
        agg: Dict[str, Any] = {k: float(mean(ar[k] for ar in arm_rows)) for k in sorted(keys)}
        if "regime_think_rates" in arm_rows[0]:
            buckets = sorted({b for ar in arm_rows for b in ar["regime_think_rates"]})
            agg["regime_think_rates"] = {
                b: float(mean(ar["regime_think_rates"][b] for ar in arm_rows if b in ar["regime_think_rates"]))
                for b in buckets
            }
        out["arms"][arm] = agg
    out["best_arm"] = max(arm_names, key=lambda a: out["arms"][a][metric_key])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--track", choices=("both", "1", "2"), default="both")
    parser.add_argument("--output", type=Path, default=ROOT / "results/self_growing/v4_metacontrol_validation.json")
    args = parser.parse_args()

    report: Dict[str, Any] = {}
    if args.track in ("both", "1"):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            t1_rows = list(pool.map(run_track1_seed, TRACK1_SEEDS))
        t1_sum = _summarize_track(
            t1_rows,
            ("always_fast", "always_think", "random_meta", "grown_meta", "permuted_meta"),
            metric_key="net_utility",
        )
        report["track1_deliberate"] = {"summary": t1_sum, "rows": t1_rows}
        print("=== Track 1 (Inference-Time Fast vs Deliberate, 8 seeds) ===")
        print(
            f"Promoted: {t1_sum['promoted_seeds']}/{t1_sum['n_seeds']}, "
            f"Consolidated: {t1_sum['consolidated_seeds']}/{t1_sum['n_seeds']}"
        )
        for ex in t1_sum["example_rules"]:
            print(f"  seed {ex['seed']} rules: {[(r['status'], r['expr']) for r in ex['rules']]}")
        for arm, st in t1_sum["arms"].items():
            print(
                f"  {arm:14s} | MAE={st['mae']:.4f} | Cost={st['mean_cost']:.4f} | "
                f"NetUtil={st['net_utility']:.4f} | think(fam={st['think_rate_familiar']:.2f}, "
                f"novel={st['think_rate_novel']:.2f})"
            )

    if args.track in ("both", "2"):
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            t2_rows = list(pool.map(run_track2_seed, TRACK2_SEEDS))
        t2_sum = _summarize_track(
            t2_rows,
            ("always_fast", "always_think", "random_meta", "grown_meta", "grown_meta_pure", "permuted_meta"),
            metric_key="net_utility",
        )
        report["track2_explore"] = {"summary": t2_sum, "rows": t2_rows}
        print("\n=== Track 2 (Learning-Time Exploration & Consolidation, 6 seeds) ===")
        print(
            f"Promoted: {t2_sum['promoted_seeds']}/{t2_sum['n_seeds']}, "
            f"Consolidated: {t2_sum['consolidated_seeds']}/{t2_sum['n_seeds']}"
        )
        for ex in t2_sum["example_rules"]:
            print(f"  seed {ex['seed']} rules: {[(r['status'], r['expr']) for r in ex['rules']]}")
        for arm, st in t2_sum["arms"].items():
            print(
                f"  {arm:16s} | SumMAE={st['sum_mae']:.2f} (MAE={st['mean_mae']:.4f}) | "
                f"Cost={st['total_cost']:.2f} | NetUtil={st['net_utility']:.2f} | "
                f"think={st['think_rate']:.2f} | regimes={ {k: round(v, 2) for k, v in st['regime_think_rates'].items()} }"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nSaved validation report to {args.output}")


if __name__ == "__main__":
    main()
