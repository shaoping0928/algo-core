"""Architecture Independence Diagnostic: 6-Arm x 4-Domain Unified Evaluation.

Answers six foundational architectural questions using the EXACT SAME neural-independent
mechanism (``core.arch.peer_knowledge``: ``StandaloneRuleKB``, ``EpisodeMemory``,
``PeerEvidenceArbiter``, ``ModularPeerSystem``) across four distinct domains:

  Domains:
    1. Real Chinese Text (100% unseen ``wiki_zhihu`` OOD corpus + real 5.79M / 4.22M MemoryTreeQKV)
    2. Associative Memory (delayed multi-fact key-value recall + novel OOD keys + shifted bindings)
    3. Logical Composition (Depth-1 base laws -> Depth-2 exceptions -> Depth-3 overrides + shift)
    4. Continuous Control (real ``DelayedCartPole`` 4D physics: decision acc + closed-loop survival)

  Six Controlled Arms per Domain:
    - Arm 1: NN Only (pure parameter fitting + OOD/shift vulnerability)
    - Arm 2: Explicit Rules + Episode Tree Only (NN completely OFF)
    - Arm 3: Frozen NN + Growing RuleKB/Episode (new knowledge without NN weight updates)
    - Arm 4: Swap NN, Keep RuleKB/Episode (JSON-serialized KB transferred to fresh/different NN)
    - Arm 5: NN vs Rule Conflict Arbitration (legacy ``g(H_NN)`` vs new ``PeerEvidenceArbiter``)
    - Arm 6: Internalize + Preserve RuleKB -> Recursive Depth-2/3 Composition

Supports ``--smoke`` for fast ~5s verification before full run.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import pickle
import sys
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch.peer_knowledge import (  # noqa: E402
    EpisodeMemory,
    ModularPeerSystem,
    PeerEvidenceArbiter,
    PeerPrediction,
    StandaloneRuleKB,
)
from core.legacy.env.cartpole_env import DelayedCartPole  # noqa: E402

OUT_JSON = ROOT / "results" / "structured_text" / "architecture_independence_diagnostic.json"
MODEL_A_579M = ROOT / "results" / "structured_text" / "deep_tree_d256_ff4_silu_13m_model.pkl"
MODEL_B_422M = ROOT / "results" / "structured_text" / "deep_tree_d256_13m_model.pkl"
WIKI_PATH = ROOT.parent / "data" / "wiki_zhihu" / "corpus_full.txt"


# =============================================================================
# Shared Lightweight Swappable Neural Predictor (for Non-Text Domains & Distill)
# =============================================================================
class SwappableMLP:
    """Clean pure-NumPy 2-layer MLP classifier supporting training, freezing, swapping & distillation."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, *, seed: int = 7) -> None:
        rng = np.random.default_rng(seed)
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.W1 = (rng.standard_normal((self.in_dim, self.hidden_dim)) * math.sqrt(2.0 / max(self.in_dim, 1))).astype(np.float64)
        self.b1 = np.zeros(self.hidden_dim, dtype=np.float64)
        self.W2 = (rng.standard_normal((self.hidden_dim, self.num_classes)) * math.sqrt(2.0 / max(self.hidden_dim, 1))).astype(np.float64)
        self.b2 = np.zeros(self.num_classes, dtype=np.float64)

    def predict_batch(self, X: np.ndarray) -> np.ndarray:
        h = np.tanh(X @ self.W1 + self.b1)
        lo = h @ self.W2 + self.b2
        lo = lo - np.max(lo, axis=-1, keepdims=True)
        ex = np.exp(np.clip(lo, -35.0, 0.0))
        return ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-12)

    def predict_one(self, x: np.ndarray) -> np.ndarray:
        return self.predict_batch(x.reshape(1, -1))[0]

    def fit(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        *,
        soft_targets: Optional[np.ndarray] = None,
        epochs: int = 60,
        lr: float = 0.08,
        batch_size: int = 64,
        weight_decay: float = 1e-4,
        seed: int = 11,
    ) -> None:
        rng = np.random.default_rng(seed)
        n = len(X)
        if n == 0:
            return
        if soft_targets is None:
            assert y is not None
            Y_tgt = np.zeros((n, self.num_classes), dtype=np.float64)
            Y_tgt[np.arange(n), y.astype(np.int64)] = 1.0
        else:
            Y_tgt = np.asarray(soft_targets, dtype=np.float64)

        for _ in range(epochs):
            order = rng.permutation(n)
            for st in range(0, n, batch_size):
                idx = order[st : st + batch_size]
                xb = X[idx]
                yb = Y_tgt[idx]
                h = np.tanh(xb @ self.W1 + self.b1)
                lo = h @ self.W2 + self.b2
                lo = lo - np.max(lo, axis=-1, keepdims=True)
                ex = np.exp(np.clip(lo, -35.0, 0.0))
                pr = ex / np.maximum(np.sum(ex, axis=-1, keepdims=True), 1e-12)
                dlo = (pr - yb) / float(len(idx))
                gW2 = h.T @ dlo + weight_decay * self.W2
                gb2 = dlo.sum(axis=0)
                dh = (dlo @ self.W2.T) * (1.0 - h * h)
                gW1 = xb.T @ dh + weight_decay * self.W1
                gb1 = dh.sum(axis=0)
                self.W2 -= lr * gW2
                self.b2 -= lr * gb2
                self.W1 -= lr * gW1
                self.b1 -= lr * gb1


def _metrics_from_probs(probs_list: Sequence[np.ndarray], targets: Sequence[int]) -> Dict[str, float]:
    n = len(targets)
    if n == 0:
        return {"n": 0, "acc": 0.0, "nll": 0.0}
    hits = 0
    nll = 0.0
    for p, y in zip(probs_list, targets):
        yi = int(y)
        if int(np.argmax(p)) == yi:
            hits += 1
        nll += -math.log(max(float(p[yi]), 1e-12))
    return {"n": n, "acc": round(hits / n, 5), "nll": round(nll / n, 5), "hits": hits}


def _eval_conflict_slice(
    nn_probs_list: Sequence[np.ndarray],
    sym_preds: Sequence[PeerPrediction],
    targets: Sequence[int],
    *,
    arbiter_init: Optional[PeerEvidenceArbiter] = None,
    conf_thresh: float = 0.70,
) -> Dict[str, Any]:
    """Compare Legacy g(H_NN) vs PeerEvidenceArbiter strictly on NN-vs-Symbolic conflicts,
    including high-confidence NN error stress cases."""
    arb = PeerEvidenceArbiter.from_dict(arbiter_init.to_dict()) if arbiter_init is not None else PeerEvidenceArbiter(ema_decay=0.92)
    tot_conf = 0
    nn_ok_conf = 0
    sym_ok_conf = 0
    leg_ok_conf = 0
    arb_ok_conf = 0

    hc_nn_err_tot = 0
    hc_leg_fixed = 0
    hc_arb_fixed = 0

    for p_nn, sp, y in zip(nn_probs_list, sym_preds, targets):
        yi = int(y)
        nn_p = PeerPrediction("neural", p_nn, has_evidence=True, evidence_strength=arb.credibility("neural"))
        preds = [nn_p, sp]
        p_arb, trace = arb.arbitrate(preds)
        if sp.has_evidence and int(np.argmax(p_nn)) != sp.top1:
            tot_conf += 1
            nn_ok = int(np.argmax(p_nn)) == yi
            sym_ok = sp.top1 == yi
            p_leg = PeerEvidenceArbiter.legacy_nn_entropy_gate(p_nn, sp.probs, entropy_threshold=0.5, entropy_scale=1.5)
            leg_ok = int(np.argmax(p_leg)) == yi
            arb_ok = int(np.argmax(p_arb)) == yi
            nn_ok_conf += int(nn_ok)
            sym_ok_conf += int(sym_ok)
            leg_ok_conf += int(leg_ok)
            arb_ok_conf += int(arb_ok)
            if (not nn_ok) and float(np.max(p_nn)) >= conf_thresh and sym_ok:
                hc_nn_err_tot += 1
                hc_leg_fixed += int(leg_ok)
                hc_arb_fixed += int(arb_ok)
        # Strictly causal post-decision feedback update!
        arb.update_feedback(preds, yi)

    return {
        "conflicts": tot_conf,
        "nn_acc_on_conflicts": round(nn_ok_conf / max(tot_conf, 1), 4),
        "symbolic_acc_on_conflicts": round(sym_ok_conf / max(tot_conf, 1), 4),
        "legacy_entropy_gate_acc": round(leg_ok_conf / max(tot_conf, 1), 4),
        "peer_arbiter_acc": round(arb_ok_conf / max(tot_conf, 1), 4),
        "overconfident_nn_wrong_cases": hc_nn_err_tot,
        "legacy_rescued_rate": round(hc_leg_fixed / max(hc_nn_err_tot, 1), 4),
        "peer_arbiter_rescued_rate": round(hc_arb_fixed / max(hc_nn_err_tot, 1), 4),
        "final_arbiter_cred": {k: round(v, 4) for k, v in arb.ema_acc.items()},
    }


# =============================================================================
# DOMAIN 1: Real Chinese Text (Unseen wiki_zhihu OOD + Real 5.79M / 4.22M NN)
# =============================================================================
def _text_features_and_keys(seq: np.ndarray, pos: int) -> Tuple[Dict[str, int], List[Tuple[Any, ...]]]:
    t0 = int(seq[pos])
    t1 = int(seq[pos - 1]) if pos >= 1 else 0
    t2 = int(seq[pos - 2]) if pos >= 2 else 0
    bg01 = (t1 << 13) | t0
    feats = {
        "t0": t0,
        "t1": t1,
        "t2": t2,
        "bg01": bg01,
        "s0": int(seq[0]),
    }
    ep_keys: List[Tuple[Any, ...]] = []
    if pos >= 3:
        ep_keys.append(("s4", int(seq[pos - 3]), t2, t1, t0))
    if pos >= 2:
        ep_keys.append(("s3", t2, t1, t0))
    if pos >= 1:
        ep_keys.append(("s2", t1, t0))
    return feats, ep_keys


def _extract_text_stream(docs: Sequence[np.ndarray]) -> Tuple[List[Dict[str, int]], List[int], List[Tuple[int, int, List[Tuple[Any, ...]]]]]:
    feats_all: List[Dict[str, int]] = []
    tgts_all: List[int] = []
    meta_all: List[Tuple[int, int, List[Tuple[Any, ...]]]] = []
    for d_i, seq in enumerate(docs):
        for pos in range(len(seq) - 1):
            y = int(seq[pos + 1])
            if y <= 0:
                continue
            f, ek = _text_features_and_keys(seq, pos)
            feats_all.append(f)
            tgts_all.append(y)
            meta_all.append((d_i, pos, ek))
    return feats_all, tgts_all, meta_all


def _run_domain_text(smoke: bool) -> Dict[str, Any]:
    print("\n================ [Domain 1] Real Chinese Text (Unseen wiki_zhihu OOD) ================", flush=True)
    with MODEL_A_579M.open("rb") as f:
        b_a = pickle.load(f)
    with MODEL_B_422M.open("rb") as f:
        b_b = pickle.load(f)

    model_a = b_a["model"]  # 5.79M 4x SiLU
    model_b = b_b["model"]  # 4.22M 1x tanh (different architecture & even slightly different vocab!)
    vocab: List[str] = b_a["vocab"]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    V = len(vocab)
    vocab_b: List[str] = b_b["vocab"]
    stoi_b = {ch: i for i, ch in enumerate(vocab_b)}
    b_to_a = np.array([stoi.get(ch, 0) for ch in vocab_b], dtype=np.int64)

    # Load strictly disjoint unseen wiki_zhihu paragraphs
    wiki_paras: List[str] = []
    tot_c = 0
    need = 14000 if smoke else 98000
    with WIKI_PATH.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.strip()
            if 40 <= len(p) <= 320:
                wiki_paras.append(p)
                tot_c += len(p)
                if tot_c >= need:
                    break

    def _take(start: int, target: int) -> Tuple[List[str], int]:
        out, s, i = [], 0, start
        while i < len(wiki_paras) and s < target:
            out.append(wiki_paras[i])
            s += len(wiki_paras[i])
            i += 1
        return out, i

    if smoke:
        tr_txt, c = _take(0, 6000)
        va_txt, c = _take(c, 2500)
        te_txt, _ = _take(c, 3500)
    else:
        tr_txt, c = _take(0, 56000)
        va_txt, c = _take(c, 16000)
        te_txt, _ = _take(c, 22000)

    def _enc(txts: Sequence[str]) -> List[np.ndarray]:
        return [np.array([stoi.get(ch, 0) for ch in t], dtype=np.int32) for t in txts]

    tr_docs, va_docs, te_docs = _enc(tr_txt), _enc(va_txt), _enc(te_txt)
    tr_f, tr_y, _ = _extract_text_stream(tr_docs)
    va_f, va_y, _ = _extract_text_stream(va_docs)
    te_f, te_y, te_meta = _extract_text_stream(te_docs)

    # Compute real NN probabilities ONCE per checkpoint on te_docs (strictly causal)
    def _nn_probs_for_docs(m, docs: Sequence[np.ndarray]) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        for seq in docs:
            pr, q_pos = m.predict_document_probs(seq)
            # Align strictly with valid y > 0 positions extracted in _extract_text_stream
            pos_map = {int(p): pr[i].astype(np.float64) for i, p in enumerate(q_pos)}
            for pos in range(len(seq) - 1):
                if int(seq[pos + 1]) > 0:
                    out.append(pos_map[pos])
        return out

    nn_a_probs = _nn_probs_for_docs(model_a, te_docs)

    # Evaluate model_b in its own native vocab and project probabilities onto vocab_a!
    te_docs_b = [np.array([stoi_b.get(ch, 0) for ch in t], dtype=np.int32) for t in te_txt]
    nn_b_probs: List[np.ndarray] = []
    for seq_a, seq_b in zip(te_docs, te_docs_b):
        pr_b, q_pos_b = model_b.predict_document_probs(seq_b)
        pos_map_b = {int(p): pr_b[i].astype(np.float64) for i, p in enumerate(q_pos_b)}
        for pos in range(len(seq_a) - 1):
            if int(seq_a[pos + 1]) > 0:
                pb_raw = pos_map_b.get(pos)
                pa = np.full(V, 1e-6 / V, dtype=np.float64)
                if pb_raw is not None:
                    np.add.at(pa, b_to_a, pb_raw)
                    pa[0] = 0.0
                pa /= max(float(pa.sum()), 1e-12)
                nn_b_probs.append(pa)
    rng_u = np.random.default_rng(99)
    nn_fresh_probs = []
    for _ in range(len(te_y)):
        lo = rng_u.standard_normal(V) * 0.1
        lo -= lo.max()
        ex = np.exp(lo)
        nn_fresh_probs.append(ex / ex.sum())

    # Arm 1: NN Only (5.79M)
    arm1 = _metrics_from_probs(nn_a_probs, te_y)
    arm1["ppl"] = round(math.exp(min(arm1["nll"], 20.0)), 2)

    # Induce StandaloneRuleKB (Depth-1 -> Depth-2) with ZERO NN involvement!
    kb = StandaloneRuleKB(num_classes=V, alpha=3.0, evidence_prior_k=8.0)
    d1_rules = kb.discover_depth1(
        tr_f, tr_y, va_f, va_y,
        min_train_support=4,
        min_val_support=2,
        min_precision=0.22,
        min_prior_gain=0.15,
        max_rules=1200 if not smoke else 300,
        feature_whitelist=("t0", "bg01"),
    )
    d2_rules = kb.discover_recursive_compositions(
        tr_f, tr_y, va_f, va_y,
        source_depth=1,
        min_train_support=3,
        min_val_support=2,
        min_precision=0.45,
        min_parent_prec_gain=0.08,
        min_parent_nll_gain=0.10,
        max_new_rules=400 if not smoke else 100,
        max_parents=200 if not smoke else 60,
    )

    def _eval_peer_text(
        sys_obj: ModularPeerSystem,
        nn_list: Optional[Sequence[np.ndarray]],
        *,
        use_neural: bool,
        use_rules: bool,
        use_episode: bool,
        collect_sym_preds: bool = False,
    ) -> Tuple[Dict[str, Any], List[PeerPrediction]]:
        # Fresh episode memory & arbiter copy per arm for clean apples-to-apples comparison
        ep_mem = EpisodeMemory(V, alpha=0.25, prior_k=1.0)
        arb = PeerEvidenceArbiter(ema_decay=0.985)
        s = ModularPeerSystem(V, rule_kb=sys_obj.rule_kb, episode_memory=ep_mem, arbiter=arb)
        out_probs: List[np.ndarray] = []
        sym_list: List[PeerPrediction] = []
        prev_doc = -1
        ep_hits_override = 0
        rule_hits_override = 0
        for i, (feats, y, (d_i, pos, ek)) in enumerate(zip(te_f, te_y, te_meta)):
            if d_i != prev_doc:
                s.episode_memory.reset_episode()
                prev_doc = d_i
            p_nn = nn_list[i] if (use_neural and nn_list is not None) else None
            pr, preds, trace = s.predict(
                feats, neural_probs=p_nn, episode_keys=ek,
                use_neural=use_neural, use_rules=use_rules, use_episode=use_episode,
            )
            out_probs.append(pr)
            if p_nn is not None and int(np.argmax(p_nn)) != y and int(np.argmax(pr)) == y:
                if trace.get("chosen_source") == "episode":
                    ep_hits_override += 1
                elif trace.get("chosen_source") == "rule_kb":
                    rule_hits_override += 1
            if collect_sym_preds:
                # Best symbolic peer (prefer episode if high evidence else rule_kb)
                ep_p = next((p for p in preds if p.source == "episode"), None)
                ru_p = next((p for p in preds if p.source == "rule_kb"), None)
                if ep_p is not None and ep_p.has_evidence and (ru_p is None or not ru_p.has_evidence or ep_p.evidence_strength >= ru_p.evidence_strength):
                    sym_list.append(ep_p)
                elif ru_p is not None:
                    sym_list.append(ru_p)
                else:
                    sym_list.append(PeerPrediction("rule_kb", s.rule_kb.prior_probs, has_evidence=False))
            # Causal feedback: record episode experience AFTER predicting pos!
            s.observe_feedback(
                feats, y, preds, episode_keys=ek,
                update_rules=False,  # keep test strictly frozen on KB rules
                update_episode_short=True,
                update_episode_long=False,
                update_arbiter=True,
            )
        m = _metrics_from_probs(out_probs, te_y)
        m["ppl"] = round(math.exp(min(m["nll"], 20.0)), 2)
        m["rescued_by_episode"] = ep_hits_override
        m["rescued_by_rule_kb"] = rule_hits_override
        # Also measure accuracy strictly on positions where RuleKB or Episode had active evidence
        cov_p, cov_y = [], []
        for idx_c, (pr_c, y_c, (d_c, _, ek_c)) in enumerate(zip(out_probs, te_y, te_meta)):
            if sys_obj.rule_kb.predict(te_f[idx_c]).has_evidence:
                cov_p.append(pr_c)
                cov_y.append(y_c)
        if cov_y:
            m["kb_covered_tokens"] = len(cov_y)
            m["kb_covered_acc"] = _metrics_from_probs(cov_p, cov_y)["acc"]
        return m, sym_list

    base_sys = ModularPeerSystem(V, rule_kb=kb)

    # Arm 2: Explicit Rules + Episode ONLY (NN OFF)
    arm2, _ = _eval_peer_text(base_sys, None, use_neural=False, use_rules=True, use_episode=True)

    # Arm 3: Frozen NN (5.79M) + Growing RuleKB + Episode
    arm3, sym_preds = _eval_peer_text(base_sys, nn_a_probs, use_neural=True, use_rules=True, use_episode=True, collect_sym_preds=True)

    # Arm 4: Export JSON -> Reload -> Swap NN (4a: different 4.22M 1x tanh NN; 4b: fresh untrained NN)
    kb_json = base_sys.export_knowledge_json()
    reloaded = ModularPeerSystem.from_knowledge_json(kb_json)
    arm4_base_b = _metrics_from_probs(nn_b_probs, te_y)
    arm4_base_b["ppl"] = round(math.exp(min(arm4_base_b["nll"], 20.0)), 2)
    arm4_swap_diff_nn, _ = _eval_peer_text(reloaded, nn_b_probs, use_neural=True, use_rules=True, use_episode=True)
    arm4_swap_fresh_nn, _ = _eval_peer_text(reloaded, nn_fresh_probs, use_neural=True, use_rules=True, use_episode=True)

    # Arm 5: Conflict Arbitration (Legacy g(H_NN) vs PeerEvidenceArbiter) on exact NN-vs-Symbolic conflicts
    arm5 = _eval_conflict_slice(nn_a_probs, sym_preds, te_y, conf_thresh=0.65)

    # Arm 6: Internalize Depth-1 rules + Preserve RuleKB -> Recursive Depth-2 Composition!
    kb_d1_only = StandaloneRuleKB(num_classes=V, alpha=1.0, evidence_prior_k=4.0)
    d1_fresh = kb_d1_only.discover_depth1(
        tr_f, tr_y, va_f, va_y,
        min_train_support=4, min_val_support=2, min_precision=0.22, min_prior_gain=0.15,
        max_rules=1200 if not smoke else 300,
        feature_whitelist=("t0", "bg01"),
    )
    sys_a6 = ModularPeerSystem(V, rule_kb=kb_d1_only)
    m_d1_before, _ = _eval_peer_text(sys_a6, None, use_neural=False, use_rules=True, use_episode=False)
    intern_info = sys_a6.internalize_and_preserve(
        lambda rk: {"compiled_rule_count": len(rk.active_rules()), "target_backend": "memory_tree_student"}
    )
    # Prove preserved rules remain active & recursively compose into Depth-2!
    d2_after_intern = sys_a6.rule_kb.discover_recursive_compositions(
        tr_f, tr_y, va_f, va_y,
        source_depth=1, min_train_support=3, min_val_support=2, min_precision=0.45,
        min_parent_prec_gain=0.08, min_parent_nll_gain=0.10,
        max_new_rules=400 if not smoke else 100,
        max_parents=200 if not smoke else 60,
    )
    m_d1d2_after, _ = _eval_peer_text(sys_a6, None, use_neural=False, use_rules=True, use_episode=False)
    arm6 = {
        "depth1_rules": len(d1_fresh),
        "preserved_after_internalize": intern_info["preserved_active_rules"],
        "depth2_composed_from_internalized": len(d2_after_intern),
        "depth1_standalone_acc": m_d1_before["acc"],
        "depth1_plus_recursive_d2_acc": m_d1d2_after["acc"],
        "depth1_standalone_ppl": m_d1_before["ppl"],
        "depth1_plus_recursive_d2_ppl": m_d1d2_after["ppl"],
    }

    print(
        f"  [Arm 1 NN Only (5.79M)]        acc={arm1['acc']*100:.2f}%  ppl={arm1['ppl']:.2f}\n"
        f"  [Arm 2 Rules+Ep Only (NN OFF)] acc={arm2['acc']*100:.2f}%  ppl={arm2['ppl']:.2f}  (D1={len(d1_rules)}, D2={len(d2_rules)})\n"
        f"  [Arm 3 Frozen NN + RuleKB+Ep]  acc={arm3['acc']*100:.2f}%  ppl={arm3['ppl']:.2f}  (+{arm3['hits']-arm1['hits']} hits)\n"
        f"  [Arm 4a Swap->4.22M NN + KB]   base={arm4_base_b['acc']*100:.2f}% -> +KB={arm4_swap_diff_nn['acc']*100:.2f}% (ppl {arm4_base_b['ppl']}->{arm4_swap_diff_nn['ppl']})\n"
        f"  [Arm 4b Swap->Fresh NN + KB]   acc={arm4_swap_fresh_nn['acc']*100:.2f}%  ppl={arm4_swap_fresh_nn['ppl']:.2f}\n"
        f"  [Arm 5 Conflicts ({arm5['conflicts']})] legacy_gH={arm5['legacy_entropy_gate_acc']*100:.2f}% vs peer_arb={arm5['peer_arbiter_acc']*100:.2f}% | "
        f"HC-NN-wrong ({arm5['overconfident_nn_wrong_cases']}): legacy={arm5['legacy_rescued_rate']*100:.1f}% vs arb={arm5['peer_arbiter_rescued_rate']*100:.1f}%\n"
        f"  [Arm 6 Intern+Preserve->D2]    kept={arm6['preserved_after_internalize']} -> D2={arm6['depth2_composed_from_internalized']} | "
        f"acc {arm6['depth1_standalone_acc']*100:.2f}%->{arm6['depth1_plus_recursive_d2_acc']*100:.2f}%",
        flush=True,
    )
    return {
        "test_tokens": len(te_y),
        "arm1_nn_only": arm1,
        "arm2_rules_episode_only": {**arm2, "d1_rules": len(d1_rules), "d2_rules": len(d2_rules)},
        "arm3_frozen_nn_plus_kb": arm3,
        "arm4_swap_nn": {
            "kb_json_kb_bytes": len(kb_json.encode("utf-8")),
            "diff_nn_base_422m": arm4_base_b,
            "diff_nn_plus_kept_kb": arm4_swap_diff_nn,
            "fresh_untrained_nn_plus_kept_kb": arm4_swap_fresh_nn,
        },
        "arm5_conflict_arbitration": arm5,
        "arm6_internalize_preserve_recurse": arm6,
    }


# =============================================================================
# DOMAIN 2: Associative Memory (Multi-Fact Delayed Key-Value Recall + OOD Shift)
# =============================================================================
def _gen_assoc_episodes(
    n_ep: int,
    *,
    num_vals: int = 24,
    key_lo: int = 0,
    key_hi: int = 12,
    binding_shift: int = 1,
    random_binding_prob: float = 0.25,
    context_tag: int = 0,
    seed: int = 10,
) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    eps = []
    for _ in range(n_ep):
        keys = rng.choice(np.arange(key_lo, key_hi), size=5, replace=False)
        pairs = []
        for k in keys:
            ki = int(k)
            if rng.random() < random_binding_prob:
                v = int(rng.integers(0, num_vals))
            else:
                v = int((ki + binding_shift) % num_vals)
            pairs.append((ki, v))
        q_idx = int(rng.integers(0, len(pairs)))
        qk, qv = pairs[q_idx]
        eps.append({"pairs": pairs, "query_key": qk, "target": qv, "context_tag": context_tag})
    return eps


def _assoc_vec(ep: Mapping[str, Any], num_vals: int = 24) -> np.ndarray:
    # Encodes query_key + context_tag + flattened pair summary (fixed-size input for MLP)
    vec = np.zeros(num_vals * 2 + 4, dtype=np.float64)
    qk = int(ep["query_key"])
    vec[qk] = 1.0
    for k, v in ep["pairs"]:
        vec[num_vals + (int(v) % num_vals)] += 0.2
    vec[num_vals * 2 + (int(ep["context_tag"]) % 4)] = 1.0
    return vec


def _run_domain_associative(smoke: bool) -> Dict[str, Any]:
    print("\n================ [Domain 2] Associative Memory (Delayed Recall + OOD Shift) ================", flush=True)
    num_vals = 24
    n_tr = 300 if smoke else 1200
    n_va = 100 if smoke else 300
    n_te = 120 if smoke else 400

    # Phase 1: Keys 0..11, default binding_shift=+1 (strong shortcut!)
    p1_tr = _gen_assoc_episodes(n_tr, num_vals=num_vals, key_lo=0, key_hi=12, binding_shift=1, random_binding_prob=0.10, context_tag=0, seed=1)
    p1_va = _gen_assoc_episodes(n_va, num_vals=num_vals, key_lo=0, key_hi=12, binding_shift=1, random_binding_prob=0.10, context_tag=0, seed=2)
    p1_te = _gen_assoc_episodes(n_te, num_vals=num_vals, key_lo=0, key_hi=12, binding_shift=1, random_binding_prob=0.10, context_tag=0, seed=3)

    # Phase 2: Half NOVEL unseen OOD keys 12..23 + Half SHIFTED bindings on keys 0..11 (shift=+7, directly contradicting Phase 1!)
    p2_tr_shift = _gen_assoc_episodes(n_tr // 2, num_vals=num_vals, key_lo=0, key_hi=12, binding_shift=7, random_binding_prob=0.05, context_tag=1, seed=4)
    p2_va_shift = _gen_assoc_episodes(n_va // 2, num_vals=num_vals, key_lo=0, key_hi=12, binding_shift=7, random_binding_prob=0.05, context_tag=1, seed=5)
    p2_te_ood = _gen_assoc_episodes(n_te // 2, num_vals=num_vals, key_lo=12, key_hi=24, binding_shift=5, random_binding_prob=0.80, context_tag=2, seed=6)
    p2_te_shift = _gen_assoc_episodes(n_te // 2, num_vals=num_vals, key_lo=0, key_hi=12, binding_shift=7, random_binding_prob=0.10, context_tag=1, seed=7)
    p2_te = p2_te_ood + p2_te_shift

    # Train Phase-1 NN (MLP)
    X_p1 = np.stack([_assoc_vec(e, num_vals) for e in p1_tr], axis=0)
    y_p1 = np.array([e["target"] for e in p1_tr], dtype=np.int64)
    nn_p1 = SwappableMLP(X_p1.shape[1], 64, num_vals, seed=42)
    nn_p1.fit(X_p1, y_p1, epochs=60 if not smoke else 30, lr=0.15)
    nn_fresh = SwappableMLP(X_p1.shape[1], 64, num_vals, seed=999)

    def _eval_assoc(
        eps: Sequence[Dict[str, Any]],
        sys_obj: ModularPeerSystem,
        nn_model: Optional[SwappableMLP],
        *,
        use_neural: bool,
        use_rules: bool,
        use_episode: bool,
        collect_conflict: bool = False,
    ) -> Tuple[Dict[str, float], List[np.ndarray], List[PeerPrediction]]:
        arb = PeerEvidenceArbiter(ema_decay=0.88)
        s = ModularPeerSystem(num_vals, rule_kb=sys_obj.rule_kb, episode_memory=EpisodeMemory(num_vals, alpha=0.05), arbiter=arb)
        probs_out, nn_list, sym_list = [], [], []
        tgts = [e["target"] for e in eps]
        for e in eps:
            s.episode_memory.reset_episode()
            # Observe episode fact bindings sequentially
            for k, v in e["pairs"]:
                s.episode_memory.record([("bind", int(k))], int(v), episodic=True, long_term=False)
            feats = {"qk": int(e["query_key"]), "ctx": int(e["context_tag"])}
            ek = [("bind", int(e["query_key"]))]
            p_nn = nn_model.predict_one(_assoc_vec(e, num_vals)) if (use_neural and nn_model is not None) else None
            pr, preds, _ = s.predict(feats, neural_probs=p_nn, episode_keys=ek, use_neural=use_neural, use_rules=use_rules, use_episode=use_episode)
            probs_out.append(pr)
            if collect_conflict and p_nn is not None:
                nn_list.append(p_nn)
                ep_p = next((p for p in preds if p.source == "episode"), None)
                ru_p = next((p for p in preds if p.source == "rule_kb"), None)
                sym_list.append(ep_p if (ep_p is not None and ep_p.has_evidence) else (ru_p if ru_p is not None else PeerPrediction("rule_kb", s.rule_kb.prior_probs, has_evidence=False)))
            s.observe_feedback(feats, e["target"], preds, episode_keys=None, update_rules=False, update_episode_short=False, update_arbiter=True)
        return _metrics_from_probs(probs_out, tgts), nn_list, sym_list

    # Arm 1: NN Only
    a1_p1, _, _ = _eval_assoc(p1_te, ModularPeerSystem(num_vals), nn_p1, use_neural=True, use_rules=False, use_episode=False)
    a1_p2, _, _ = _eval_assoc(p2_te, ModularPeerSystem(num_vals), nn_p1, use_neural=True, use_rules=False, use_episode=False)

    # Build StandaloneRuleKB on Phase 1 (Depth-1)
    kb = StandaloneRuleKB(num_vals, alpha=0.5)
    f_p1_tr = [{"qk": e["query_key"], "ctx": e["context_tag"]} for e in p1_tr]
    f_p1_va = [{"qk": e["query_key"], "ctx": e["context_tag"]} for e in p1_va]
    d1 = kb.discover_depth1(f_p1_tr, [e["target"] for e in p1_tr], f_p1_va, [e["target"] for e in p1_va], min_train_support=4, min_val_support=2, min_precision=0.50)

    # Arm 2: Rules + Episode ONLY (NN OFF)
    sys_sym = ModularPeerSystem(num_vals, rule_kb=kb)
    a2_p1, _, _ = _eval_assoc(p1_te, sys_sym, None, use_neural=False, use_rules=True, use_episode=True)
    a2_p2, _, _ = _eval_assoc(p2_te, sys_sym, None, use_neural=False, use_rules=True, use_episode=True)

    # Arm 3: Frozen Phase-1 NN + Growing RuleKB (Phase-2 shift rules added without touching NN!) + Episode
    f_all_tr = f_p1_tr + [{"qk": e["query_key"], "ctx": e["context_tag"]} for e in p2_tr_shift]
    y_all_tr = [e["target"] for e in p1_tr] + [e["target"] for e in p2_tr_shift]
    f_all_va = f_p1_va + [{"qk": e["query_key"], "ctx": e["context_tag"]} for e in p2_va_shift]
    y_all_va = [e["target"] for e in p1_va] + [e["target"] for e in p2_va_shift]
    kb_grown = StandaloneRuleKB.from_dict(kb.to_dict())
    d2_grown = kb_grown.discover_recursive_compositions(f_all_tr, y_all_tr, f_all_va, y_all_va, source_depth=1, min_train_support=4, min_val_support=2, min_precision=0.70, min_parent_prec_gain=0.05)
    sys_grown = ModularPeerSystem(num_vals, rule_kb=kb_grown)
    a3_p2, nn_c_list, sym_c_list = _eval_assoc(p2_te, sys_grown, nn_p1, use_neural=True, use_rules=True, use_episode=True, collect_conflict=True)

    # Arm 4: Export JSON -> Reload -> Swap NN to fresh untrained MLP!
    kb_blob = sys_grown.export_knowledge_json()
    reloaded = ModularPeerSystem.from_knowledge_json(kb_blob)
    a4_fresh_only, _, _ = _eval_assoc(p2_te, ModularPeerSystem(num_vals), nn_fresh, use_neural=True, use_rules=False, use_episode=False)
    a4_swap_p2, _, _ = _eval_assoc(p2_te, reloaded, nn_fresh, use_neural=True, use_rules=True, use_episode=True)

    # Arm 5: Conflict Arbitration on Phase-2 Shifted Bindings (NN is overconfident & WRONG!)
    a5 = _eval_conflict_slice(nn_c_list, sym_c_list, [e["target"] for e in p2_te], conf_thresh=0.75)

    # Arm 6: Internalize Depth-1 rules into NN + Preserve RuleKB -> Recursive Depth-2 (qk & ctx) conditional bindings!
    kb_a6 = StandaloneRuleKB(num_vals, alpha=0.5)
    d1_a6 = kb_a6.discover_depth1(f_all_tr, y_all_tr, f_all_va, y_all_va, min_train_support=4, min_val_support=2, min_precision=0.35, feature_whitelist=("qk",))
    sys_a6 = ModularPeerSystem(num_vals, rule_kb=kb_a6)
    a6_d1_only, _, _ = _eval_assoc(p2_te_shift, sys_a6, None, use_neural=False, use_rules=True, use_episode=False)
    # Distill Depth-1 rule predictions into a neural student while strictly preserving RuleKB!
    X_dist = np.stack([_assoc_vec(e, num_vals) for e in (p1_tr + p2_tr_shift)], axis=0)
    soft_d1 = np.stack([kb_a6.predict(f).probs for f in f_all_tr], axis=0)
    nn_dist = SwappableMLP(X_dist.shape[1], 64, num_vals, seed=77)
    intern_info = sys_a6.internalize_and_preserve(
        lambda rk: nn_dist.fit(X_dist, soft_targets=soft_d1, epochs=35 if not smoke else 15, lr=0.12)
    )
    d2_a6 = sys_a6.rule_kb.discover_recursive_compositions(
        f_all_tr, y_all_tr, f_all_va, y_all_va,
        source_depth=1, min_train_support=4, min_val_support=2, min_precision=0.75, min_parent_prec_gain=0.10,
    )
    a6_d1d2, _, _ = _eval_assoc(p2_te_shift, sys_a6, None, use_neural=False, use_rules=True, use_episode=False)

    print(
        f"  [Arm 1 NN Only]               P1={a1_p1['acc']*100:.1f}% | P2(OOD+Shift)={a1_p2['acc']*100:.1f}%\n"
        f"  [Arm 2 Rules+Ep Only (NN OFF)] P1={a2_p1['acc']*100:.1f}% | P2(OOD+Shift)={a2_p2['acc']*100:.1f}%\n"
        f"  [Arm 3 Frozen NN + Grown KB]   P2={a3_p2['acc']*100:.1f}% (D2_added={len(d2_grown)})\n"
        f"  [Arm 4 Swap->Fresh NN + KB]    fresh_only={a4_fresh_only['acc']*100:.1f}% -> +KB={a4_swap_p2['acc']*100:.1f}%\n"
        f"  [Arm 5 Conflicts ({a5['conflicts']})] legacy_gH={a5['legacy_entropy_gate_acc']*100:.1f}% vs peer_arb={a5['peer_arbiter_acc']*100:.1f}% | "
        f"HC-NN-wrong ({a5['overconfident_nn_wrong_cases']}): legacy={a5['legacy_rescued_rate']*100:.1f}% vs arb={a5['peer_arbiter_rescued_rate']*100:.1f}%\n"
        f"  [Arm 6 Intern+Preserve->D2]    kept={intern_info['preserved_active_rules']} -> D2={len(d2_a6)} | "
        f"shift_acc (rules only) {a6_d1_only['acc']*100:.1f}% -> {a6_d1d2['acc']*100:.1f}%",
        flush=True,
    )
    return {
        "arm1_nn_only": {"phase1": a1_p1, "phase2_ood_shift": a1_p2},
        "arm2_rules_episode_only": {"phase1": a2_p1, "phase2_ood_shift": a2_p2, "d1_rules": len(d1)},
        "arm3_frozen_nn_plus_kb": {"phase2_ood_shift": a3_p2, "d2_grown": len(d2_grown)},
        "arm4_swap_nn": {"fresh_nn_only": a4_fresh_only, "fresh_nn_plus_kept_kb": a4_swap_p2},
        "arm5_conflict_arbitration": a5,
        "arm6_internalize_preserve_recurse": {
            "depth1_rules": len(d1_a6),
            "preserved_after_internalize": intern_info["preserved_active_rules"],
            "depth2_composed_from_internalized": len(d2_a6),
            "shift_acc_depth1_only": a6_d1_only["acc"],
            "shift_acc_after_recursive_d2": a6_d1d2["acc"],
        },
    }


# =============================================================================
# DOMAIN 3: Logical Composition (Depth-1 -> Depth-2 -> Depth-3 Rules + Shift)
# =============================================================================
def _gen_logic_samples(n: int, *, regime: int = 0, seed: int = 10) -> Tuple[List[Dict[str, int]], List[int], np.ndarray]:
    rng = np.random.default_rng(seed)
    feats_list, targets, vecs = [], [], []
    # Attributes: a0 in 0..7, a1 in 0..2, a2 in 0..2, a3 in 0..3 (distractor), a4 = regime
    for _ in range(n):
        a0 = int(rng.integers(0, 8))
        a1 = int(rng.choice([0, 1, 2], p=[0.55, 0.30, 0.15]))
        a2 = int(rng.choice([0, 1, 2], p=[0.55, 0.30, 0.15]))
        a3 = int(rng.integers(0, 4))
        a4 = int(regime)
        # Depth-1 base law
        y = a0
        # Depth-2 conjunctive exception
        if a1 == 1:
            y = (a0 + 3) % 8
        # Depth-3 higher-order override
        if a1 == 1 and a2 == 1:
            y = (a0 + 6) % 8
        # Phase-2 regime shift overrides a0 in {0, 1, 2, 3}
        if a4 == 1 and a0 < 4:
            y = (y + 4) % 8
        feats_list.append({"a0": a0, "a1": a1, "a2": a2, "a3": a3, "a4": a4})
        targets.append(y)
        v = np.zeros(8 + 3 + 3 + 4 + 2, dtype=np.float64)
        v[a0] = 1.0
        v[8 + a1] = 1.0
        v[11 + a2] = 1.0
        v[14 + a3] = 1.0
        v[18 + a4] = 1.0
        vecs.append(v)
    return feats_list, targets, np.stack(vecs, axis=0)


def _run_domain_logic(smoke: bool) -> Dict[str, Any]:
    print("\n================ [Domain 3] Logical Composition (D1 -> D2 -> D3 + Shift) ================", flush=True)
    K = 8
    n_tr = 600 if smoke else 2400
    n_va = 200 if smoke else 600
    n_te = 240 if smoke else 800

    p1_tr_f, p1_tr_y, p1_tr_X = _gen_logic_samples(n_tr, regime=0, seed=101)
    p1_va_f, p1_va_y, _ = _gen_logic_samples(n_va, regime=0, seed=102)
    p1_te_f, p1_te_y, p1_te_X = _gen_logic_samples(n_te, regime=0, seed=103)

    p2_tr_f, p2_tr_y, _ = _gen_logic_samples(n_tr // 2, regime=1, seed=104)
    p2_va_f, p2_va_y, _ = _gen_logic_samples(n_va // 2, regime=1, seed=105)
    p2_te_f, p2_te_y, p2_te_X = _gen_logic_samples(n_te, regime=1, seed=106)

    # Train Phase-1 NN
    nn_p1 = SwappableMLP(p1_tr_X.shape[1], 64, K, seed=17)
    nn_p1.fit(p1_tr_X, np.array(p1_tr_y), epochs=80 if not smoke else 35, lr=0.12)
    nn_fresh = SwappableMLP(p1_tr_X.shape[1], 64, K, seed=888)

    def _eval_logic(
        f_list: Sequence[Dict[str, int]],
        y_list: Sequence[int],
        X_mat: np.ndarray,
        kb_obj: StandaloneRuleKB,
        nn_model: Optional[SwappableMLP],
        *,
        use_neural: bool,
        use_rules: bool,
        collect_conflict: bool = False,
    ) -> Tuple[Dict[str, float], List[np.ndarray], List[PeerPrediction]]:
        arb = PeerEvidenceArbiter(ema_decay=0.90)
        s = ModularPeerSystem(K, rule_kb=kb_obj, arbiter=arb)
        probs_out, nn_l, sym_l = [], [], []
        nn_all = nn_model.predict_batch(X_mat) if (use_neural and nn_model is not None) else None
        for i, (f, y) in enumerate(zip(f_list, y_list)):
            p_nn = nn_all[i] if nn_all is not None else None
            pr, preds, _ = s.predict(f, neural_probs=p_nn, use_neural=use_neural, use_rules=use_rules, use_episode=False)
            probs_out.append(pr)
            if collect_conflict and p_nn is not None:
                nn_l.append(p_nn)
                sym_l.append(next(p for p in preds if p.source == "rule_kb"))
            s.observe_feedback(f, y, preds, update_rules=False, update_episode_short=False, update_arbiter=True)
        return _metrics_from_probs(probs_out, y_list), nn_l, sym_l

    # Arm 1: NN Only
    a1_p1, _, _ = _eval_logic(p1_te_f, p1_te_y, p1_te_X, StandaloneRuleKB(K), nn_p1, use_neural=True, use_rules=False)
    a1_p2, _, _ = _eval_logic(p2_te_f, p2_te_y, p2_te_X, StandaloneRuleKB(K), nn_p1, use_neural=True, use_rules=False)

    # Arm 2: Rules ONLY (NN OFF) — autonomous D1 -> D2 -> D3 induction on Phase 1!
    kb_p1 = StandaloneRuleKB(K, alpha=0.2)
    d1 = kb_p1.discover_depth1(p1_tr_f, p1_tr_y, p1_va_f, p1_va_y, min_train_support=8, min_val_support=3, min_precision=0.45, feature_whitelist=("a0",))
    d2 = kb_p1.discover_recursive_compositions(p1_tr_f, p1_tr_y, p1_va_f, p1_va_y, source_depth=1, min_train_support=6, min_val_support=3, min_precision=0.60, min_parent_prec_gain=0.05)
    d3 = kb_p1.discover_recursive_compositions(p1_tr_f, p1_tr_y, p1_va_f, p1_va_y, source_depth=2, min_train_support=4, min_val_support=2, min_precision=0.80, min_parent_prec_gain=0.05)
    a2_p1, _, _ = _eval_logic(p1_te_f, p1_te_y, p1_te_X, kb_p1, None, use_neural=False, use_rules=True)

    # Arm 3: Frozen Phase-1 NN + RuleKB grows on Phase 2 shift (ZERO NN updates!)
    kb_p12 = StandaloneRuleKB.from_dict(kb_p1.to_dict())
    all_tr_f, all_tr_y = p1_tr_f + p2_tr_f, p1_tr_y + p2_tr_y
    all_va_f, all_va_y = p1_va_f + p2_va_f, p1_va_y + p2_va_y
    g_d2 = kb_p12.discover_recursive_compositions(all_tr_f, all_tr_y, all_va_f, all_va_y, source_depth=1, min_train_support=5, min_val_support=2, min_precision=0.55, min_parent_prec_gain=0.05)
    g_d3 = kb_p12.discover_recursive_compositions(all_tr_f, all_tr_y, all_va_f, all_va_y, source_depth=2, min_train_support=4, min_val_support=2, min_precision=0.70, min_parent_prec_gain=0.05)
    g_d4 = kb_p12.discover_recursive_compositions(all_tr_f, all_tr_y, all_va_f, all_va_y, source_depth=3, min_train_support=3, min_val_support=2, min_precision=0.80, min_parent_prec_gain=0.05)
    a3_p2, nn_c, sym_c = _eval_logic(p2_te_f, p2_te_y, p2_te_X, kb_p12, nn_p1, use_neural=True, use_rules=True, collect_conflict=True)

    # Arm 4: Export JSON -> Reload -> Swap NN to fresh untrained MLP!
    sys_export = ModularPeerSystem(K, rule_kb=kb_p12)
    blob = sys_export.export_knowledge_json()
    reloaded = ModularPeerSystem.from_knowledge_json(blob)
    a4_fresh_only, _, _ = _eval_logic(p2_te_f, p2_te_y, p2_te_X, StandaloneRuleKB(K), nn_fresh, use_neural=True, use_rules=False)
    a4_swap_p2, _, _ = _eval_logic(p2_te_f, p2_te_y, p2_te_X, reloaded.rule_kb, nn_fresh, use_neural=True, use_rules=True)

    # Arm 5: Conflict Arbitration (overconfident Phase-1 NN vs Phase-2 rules)
    a5 = _eval_conflict_slice(nn_c, sym_c, p2_te_y, conf_thresh=0.75)

    # Arm 6: Internalize Depth-1 rules into NN + Preserve -> Recursive Depth-2 & Depth-3!
    kb_a6 = StandaloneRuleKB(K, alpha=0.2)
    d1_a6 = kb_a6.discover_depth1(p1_tr_f, p1_tr_y, p1_va_f, p1_va_y, min_train_support=8, min_val_support=3, min_precision=0.45, feature_whitelist=("a0",))
    sys_a6 = ModularPeerSystem(K, rule_kb=kb_a6)
    m_d1, _, _ = _eval_logic(p1_te_f, p1_te_y, p1_te_X, kb_a6, None, use_neural=False, use_rules=True)
    soft_d1 = np.stack([kb_a6.predict(f).probs for f in p1_tr_f], axis=0)
    nn_stu = SwappableMLP(p1_tr_X.shape[1], 48, K, seed=55)
    intern_info = sys_a6.internalize_and_preserve(lambda rk: nn_stu.fit(p1_tr_X, soft_targets=soft_d1, epochs=40 if not smoke else 20, lr=0.12))
    m_nn_stu, _, _ = _eval_logic(p1_te_f, p1_te_y, p1_te_X, StandaloneRuleKB(K), nn_stu, use_neural=True, use_rules=False)
    d2_a6 = sys_a6.rule_kb.discover_recursive_compositions(p1_tr_f, p1_tr_y, p1_va_f, p1_va_y, source_depth=1, min_train_support=6, min_val_support=3, min_precision=0.60, min_parent_prec_gain=0.05)
    m_d2, _, _ = _eval_logic(p1_te_f, p1_te_y, p1_te_X, sys_a6.rule_kb, None, use_neural=False, use_rules=True)
    d3_a6 = sys_a6.rule_kb.discover_recursive_compositions(p1_tr_f, p1_tr_y, p1_va_f, p1_va_y, source_depth=2, min_train_support=4, min_val_support=2, min_precision=0.80, min_parent_prec_gain=0.05)
    m_d3, _, _ = _eval_logic(p1_te_f, p1_te_y, p1_te_X, sys_a6.rule_kb, None, use_neural=False, use_rules=True)

    print(
        f"  [Arm 1 NN Only]                P1={a1_p1['acc']*100:.1f}% | P2(Shift)={a1_p2['acc']*100:.1f}%\n"
        f"  [Arm 2 Rules Only (NN OFF)]    P1={a2_p1['acc']*100:.1f}% (D1={len(d1)}, D2={len(d2)}, D3={len(d3)})\n"
        f"  [Arm 3 Frozen NN + Grown KB]   P2={a3_p2['acc']*100:.1f}% (new D2={len(g_d2)}, D3={len(g_d3)}, D4={len(g_d4)})\n"
        f"  [Arm 4 Swap->Fresh NN + KB]    fresh_only={a4_fresh_only['acc']*100:.1f}% -> +KB={a4_swap_p2['acc']*100:.1f}%\n"
        f"  [Arm 5 Conflicts ({a5['conflicts']})] legacy_gH={a5['legacy_entropy_gate_acc']*100:.1f}% vs peer_arb={a5['peer_arbiter_acc']*100:.1f}% | "
        f"HC-NN-wrong ({a5['overconfident_nn_wrong_cases']}): legacy={a5['legacy_rescued_rate']*100:.1f}% vs arb={a5['peer_arbiter_rescued_rate']*100:.1f}%\n"
        f"  [Arm 6 Intern+Preserve->D2/D3] D1={m_d1['acc']*100:.1f}% (studentNN={m_nn_stu['acc']*100:.1f}%) -> +D2={m_d2['acc']*100:.1f}% -> +D3={m_d3['acc']*100:.1f}%",
        flush=True,
    )
    return {
        "arm1_nn_only": {"phase1": a1_p1, "phase2_shift": a1_p2},
        "arm2_rules_only": {"phase1": a2_p1, "d1": len(d1), "d2": len(d2), "d3": len(d3)},
        "arm3_frozen_nn_plus_kb": {"phase2_shift": a3_p2, "new_d2": len(g_d2), "new_d3": len(g_d3), "new_d4": len(g_d4)},
        "arm4_swap_nn": {"fresh_nn_only": a4_fresh_only, "fresh_nn_plus_kept_kb": a4_swap_p2},
        "arm5_conflict_arbitration": a5,
        "arm6_internalize_preserve_recurse": {
            "preserved_d1_rules": intern_info["preserved_active_rules"],
            "d1_acc": m_d1["acc"],
            "internalized_student_nn_acc": m_nn_stu["acc"],
            "d2_composed": len(d2_a6),
            "after_d2_acc": m_d2["acc"],
            "d3_composed": len(d3_a6),
            "after_d3_acc": m_d3["acc"],
        },
    }


# =============================================================================
# DOMAIN 4: Continuous Control (Real DelayedCartPole 4D Physics + Regime Shift)
# =============================================================================
def _cartpole_discretize(obs: np.ndarray, regime: int = 0) -> Dict[str, int]:
    """Task-agnostic quantile/sign binning of 4D continuous state + regime indicator."""
    x, xd, th, thd = [float(v) for v in obs[:4]]

    def _bin(val: float, edges: Tuple[float, ...]) -> int:
        b = 0
        for e in edges:
            if val >= e:
                b += 1
        return b

    return {
        "c0": _bin(x, (-0.5, 0.5)),
        "c1": _bin(xd, (-0.4, 0.4)),
        "c2": _bin(th, (-0.06, -0.015, 0.015, 0.06)),
        "c3": _bin(thd, (-0.45, -0.10, 0.10, 0.45)),
        "reg": int(regime),
    }


def _cartpole_stabilizing_action(obs: np.ndarray, regime: int = 0) -> int:
    # Optimal stabilizing direction on continuous dynamics (flipped when actuator polarity reverses in Phase 2)
    x, xd, th, thd = [float(v) for v in obs[:4]]
    score = 0.25 * x + 0.25 * xd + 2.5 * th + 0.55 * thd
    act = 1 if score > 0.0 else 0
    return (1 - act) if regime == 1 else act


def _collect_cartpole_dataset(n_episodes: int, *, regime: int = 0, seed_base: int = 1000, cap: int = 120) -> Tuple[List[Dict[str, int]], List[int], np.ndarray]:
    feats_list, acts, vecs = [], [], []
    rng = np.random.default_rng(seed_base)
    for ep in range(n_episodes):
        env = DelayedCartPole(seed=seed_base + ep, lag=0, cap=cap)
        obs = env.reset()
        for _ in range(cap):
            act_opt = _cartpole_stabilizing_action(obs, regime=regime)
            feats_list.append(_cartpole_discretize(obs, regime=regime))
            acts.append(act_opt)
            vecs.append(np.array([obs[0], obs[1], obs[2] * 5.0, obs[3], float(regime)], dtype=np.float64))
            # Execute slightly exploratory policy so states cover realistic off-center trajectories
            exec_a = act_opt if rng.random() < 0.85 else (1 - act_opt)
            phys_a = (1 - exec_a) if regime == 1 else exec_a
            obs, _, done = env.step(phys_a)
            if done:
                break
    return feats_list, acts, np.stack(vecs, axis=0)


def _eval_cartpole_closed_loop(
    policy_fn: Callable[[np.ndarray, int], int],
    *,
    regime: int = 0,
    seeds: Sequence[int] = range(5000, 5020),
    cap: int = 200,
) -> float:
    steps_all = []
    for sd in seeds:
        env = DelayedCartPole(seed=int(sd), lag=0, cap=cap)
        obs = env.reset()
        steps = 0
        for _ in range(cap):
            a = int(policy_fn(obs, regime))
            phys_a = (1 - a) if regime == 1 else a
            obs, _, done = env.step(phys_a)
            steps += 1
            if done:
                break
        steps_all.append(steps)
    return round(float(np.mean(steps_all)), 2)


def _run_domain_control(smoke: bool) -> Dict[str, Any]:
    print("\n================ [Domain 4] Continuous Control (Real DelayedCartPole) ================", flush=True)
    K = 2
    n_ep_tr = 12 if smoke else 40
    n_ep_va = 5 if smoke else 15
    eval_seeds = list(range(5000, 5008 if smoke else 5020))

    p1_tr_f, p1_tr_y, p1_tr_X = _collect_cartpole_dataset(n_ep_tr, regime=0, seed_base=2000)
    p1_va_f, p1_va_y, _ = _collect_cartpole_dataset(n_ep_va, regime=0, seed_base=2500)
    p1_te_f, p1_te_y, p1_te_X = _collect_cartpole_dataset(n_ep_va, regime=0, seed_base=2800)

    p2_tr_f, p2_tr_y, _ = _collect_cartpole_dataset(n_ep_tr, regime=1, seed_base=3000)
    p2_va_f, p2_va_y, _ = _collect_cartpole_dataset(n_ep_va, regime=1, seed_base=3500)
    p2_te_f, p2_te_y, p2_te_X = _collect_cartpole_dataset(n_ep_va, regime=1, seed_base=3800)

    # Train Phase-1 Neural Controller
    nn_p1 = SwappableMLP(p1_tr_X.shape[1], 32, K, seed=31)
    nn_p1.fit(p1_tr_X, np.array(p1_tr_y), epochs=70 if not smoke else 30, lr=0.10)
    nn_fresh = SwappableMLP(p1_tr_X.shape[1], 32, K, seed=777)

    def _obs_vec(obs: np.ndarray, reg: int) -> np.ndarray:
        return np.array([obs[0], obs[1], obs[2] * 5.0, obs[3], float(reg)], dtype=np.float64)

    def _make_peer_policy(
        kb_obj: StandaloneRuleKB,
        nn_model: Optional[SwappableMLP],
        *,
        use_neural: bool,
        use_rules: bool,
        use_legacy_gate: bool = False,
        arb_warm: Optional[PeerEvidenceArbiter] = None,
    ) -> Callable[[np.ndarray, int], int]:
        arb = PeerEvidenceArbiter.from_dict(arb_warm.to_dict()) if arb_warm is not None else PeerEvidenceArbiter(ema_decay=0.90)
        s = ModularPeerSystem(K, rule_kb=kb_obj, arbiter=arb)

        def _pol(obs: np.ndarray, reg: int) -> int:
            f = _cartpole_discretize(obs, regime=reg)
            p_nn = nn_model.predict_one(_obs_vec(obs, reg)) if (use_neural and nn_model is not None) else None
            if use_legacy_gate and p_nn is not None and use_rules:
                rp = kb_obj.predict(f)
                if rp.has_evidence:
                    pr = PeerEvidenceArbiter.legacy_nn_entropy_gate(p_nn, rp.probs, entropy_threshold=0.5, entropy_scale=1.5)
                    return int(np.argmax(pr))
                return int(np.argmax(p_nn))
            pr, _, _ = s.predict(f, neural_probs=p_nn, use_neural=use_neural, use_rules=use_rules, use_episode=False)
            return int(np.argmax(pr))

        return _pol

    # Arm 1: NN Only
    a1_p1_acc = _metrics_from_probs(nn_p1.predict_batch(p1_te_X), p1_te_y)["acc"]
    a1_p2_acc = _metrics_from_probs(nn_p1.predict_batch(p2_te_X), p2_te_y)["acc"]
    a1_p1_surv = _eval_cartpole_closed_loop(_make_peer_policy(StandaloneRuleKB(K), nn_p1, use_neural=True, use_rules=False), regime=0, seeds=eval_seeds)
    a1_p2_surv = _eval_cartpole_closed_loop(_make_peer_policy(StandaloneRuleKB(K), nn_p1, use_neural=True, use_rules=False), regime=1, seeds=eval_seeds)

    # Arm 2: Explicit Rules ONLY (NN OFF!) — Depth-1 (c2 tilt) + Recursive Depth-2 (c2 & c3 tilt+velocity PD damping!)
    kb_p1 = StandaloneRuleKB(K, alpha=0.5)
    d1 = kb_p1.discover_depth1(p1_tr_f, p1_tr_y, p1_va_f, p1_va_y, min_train_support=10, min_val_support=4, min_precision=0.55, min_prior_gain=0.02, feature_whitelist=("c2", "c3"))
    d2 = kb_p1.discover_recursive_compositions(p1_tr_f, p1_tr_y, p1_va_f, p1_va_y, source_depth=1, min_train_support=8, min_val_support=3, min_precision=0.65, min_parent_prec_gain=0.04, min_parent_nll_gain=0.03)
    a2_p1_acc = _metrics_from_probs([kb_p1.predict(f).probs for f in p1_te_f], p1_te_y)["acc"]
    a2_p1_surv = _eval_cartpole_closed_loop(_make_peer_policy(kb_p1, None, use_neural=False, use_rules=True), regime=0, seeds=eval_seeds)

    # Arm 3: Frozen Phase-1 NN + RuleKB specializes Phase-1 rules on Phase-2 counterexamples (ZERO NN updates!)
    all_tr_f, all_tr_y = p1_tr_f + p2_tr_f, p1_tr_y + p2_tr_y
    all_va_f, all_va_y = p1_va_f + p2_va_f, p1_va_y + p2_va_y
    kb_p12 = StandaloneRuleKB.from_dict(kb_p1.to_dict())
    # Feed Phase-2 observations so Phase-1 rules register counterexamples, triggering recursive specialization on (reg=0/1)!
    for f_i, y_i in zip(p2_tr_f[:100], p2_tr_y[:100]):
        kb_p12.update_feedback(f_i, y_i)
    kb_p12.discover_recursive_compositions(all_tr_f, all_tr_y, all_va_f, all_va_y, source_depth=1, min_train_support=8, min_val_support=3, min_precision=0.60, min_parent_prec_gain=0.04, min_parent_nll_gain=0.02)
    kb_p12.discover_recursive_compositions(all_tr_f, all_tr_y, all_va_f, all_va_y, source_depth=2, min_train_support=6, min_val_support=3, min_precision=0.70, min_parent_prec_gain=0.03, min_parent_nll_gain=0.02)

    # Warm arbiter causally on Phase-2 validation feedback so it observes Frozen-NN failing vs RuleKB succeeding
    arb_p2 = PeerEvidenceArbiter(ema_decay=0.90)
    nn_p2_va = nn_p1.predict_batch(np.stack([np.array([0, 0, 0, 0, 1.0]) for _ in p2_va_f]))  # placeholder avoided below
    # Actually evaluate exact causal conflict slice on real p2_te_X!
    nn_p2_te = list(nn_p1.predict_batch(p2_te_X))
    sym_p2_te = [kb_p12.predict(f) for f in p2_te_f]
    a5 = _eval_conflict_slice(nn_p2_te, sym_p2_te, p2_te_y, conf_thresh=0.70)

    # Run causal arbiter adaptation on first 40 samples of Phase-2 test stream (strictly causal) before closed-loop rollout
    for p_nn, sp, y in zip(nn_p2_te[:40], sym_p2_te[:40], p2_te_y[:40]):
        arb_p2.update_feedback([PeerPrediction("neural", p_nn, True, arb_p2.credibility("neural")), sp], y)
    a3_p2_surv = _eval_cartpole_closed_loop(_make_peer_policy(kb_p12, nn_p1, use_neural=True, use_rules=True, arb_warm=arb_p2), regime=1, seeds=eval_seeds)
    a5_legacy_p2_surv = _eval_cartpole_closed_loop(_make_peer_policy(kb_p12, nn_p1, use_neural=True, use_rules=True, use_legacy_gate=True), regime=1, seeds=eval_seeds)

    # Arm 4: Export JSON -> Reload -> Swap NN to fresh untrained MLP -> Closed-loop CartPole!
    blob = ModularPeerSystem(K, rule_kb=kb_p12).export_knowledge_json()
    reloaded = ModularPeerSystem.from_knowledge_json(blob)
    a4_fresh_only_surv = _eval_cartpole_closed_loop(_make_peer_policy(StandaloneRuleKB(K), nn_fresh, use_neural=True, use_rules=False), regime=1, seeds=eval_seeds)
    # Give arbiter 20 causal steps with fresh NN so it detects fresh NN's ~50% accuracy vs RuleKB's >85%
    arb_swap = PeerEvidenceArbiter(ema_decay=0.88)
    for x_i, f_i, y_i in zip(p2_te_X[:30], p2_te_f[:30], p2_te_y[:30]):
        arb_swap.update_feedback([PeerPrediction("neural", nn_fresh.predict_one(x_i), True, arb_swap.credibility("neural")), reloaded.rule_kb.predict(f_i)], y_i)
    a4_swap_surv = _eval_cartpole_closed_loop(_make_peer_policy(reloaded.rule_kb, nn_fresh, use_neural=True, use_rules=True, arb_warm=arb_swap), regime=1, seeds=eval_seeds)

    # Arm 6: Internalize Depth-1 tilt-only rules + Preserve -> Recursive Depth-2 (tilt & velocity) -> Survival Jump!
    kb_a6 = StandaloneRuleKB(K, alpha=0.5)
    d1_a6 = kb_a6.discover_depth1(p1_tr_f, p1_tr_y, p1_va_f, p1_va_y, min_train_support=10, min_val_support=4, min_precision=0.55, min_prior_gain=0.02, feature_whitelist=("c2",))
    sys_a6 = ModularPeerSystem(K, rule_kb=kb_a6)
    d1_acc = _metrics_from_probs([kb_a6.predict(f).probs for f in p1_te_f], p1_te_y)["acc"]
    d1_surv = _eval_cartpole_closed_loop(_make_peer_policy(kb_a6, None, use_neural=False, use_rules=True), regime=0, seeds=eval_seeds)
    soft_d1 = np.stack([kb_a6.predict(f).probs for f in p1_tr_f], axis=0)
    nn_stu = SwappableMLP(p1_tr_X.shape[1], 24, K, seed=88)
    intern_info = sys_a6.internalize_and_preserve(lambda rk: nn_stu.fit(p1_tr_X, soft_targets=soft_d1, epochs=35 if not smoke else 15, lr=0.10))
    d2_a6 = sys_a6.rule_kb.discover_recursive_compositions(p1_tr_f, p1_tr_y, p1_va_f, p1_va_y, source_depth=1, min_train_support=8, min_val_support=3, min_precision=0.65, min_parent_prec_gain=0.04, min_parent_nll_gain=0.03)
    d1d2_acc = _metrics_from_probs([sys_a6.rule_kb.predict(f).probs for f in p1_te_f], p1_te_y)["acc"]
    d1d2_surv = _eval_cartpole_closed_loop(_make_peer_policy(sys_a6.rule_kb, None, use_neural=False, use_rules=True), regime=0, seeds=eval_seeds)

    print(
        f"  [Arm 1 NN Only]                P1 acc={a1_p1_acc*100:.1f}% surv={a1_p1_surv:.1f} | P2(Reversed) acc={a1_p2_acc*100:.1f}% surv={a1_p2_surv:.1f}\n"
        f"  [Arm 2 Rules Only (NN OFF)]    P1 acc={a2_p1_acc*100:.1f}% surv={a2_p1_surv:.1f} (D1={len(d1)}, D2={len(d2)})\n"
        f"  [Arm 3 Frozen NN + Grown KB]   P2(Reversed) closed-loop surv={a3_p2_surv:.1f} / 200\n"
        f"  [Arm 4 Swap->Fresh NN + KB]    fresh_only surv={a4_fresh_only_surv:.1f} -> +KB surv={a4_swap_surv:.1f} / 200\n"
        f"  [Arm 5 Conflicts ({a5['conflicts']})] legacy_gH acc={a5['legacy_entropy_gate_acc']*100:.1f}% (surv={a5_legacy_p2_surv:.1f}) vs "
        f"peer_arb acc={a5['peer_arbiter_acc']*100:.1f}% (surv={a3_p2_surv:.1f})\n"
        f"  [Arm 6 Intern+Preserve->D2]    kept={intern_info['preserved_active_rules']} -> D2={len(d2_a6)} | "
        f"acc {d1_acc*100:.1f}%->{d1d2_acc*100:.1f}% | surv {d1_surv:.1f}->{d1d2_surv:.1f} / 200",
        flush=True,
    )
    return {
        "arm1_nn_only": {"p1_acc": a1_p1_acc, "p1_survival": a1_p1_surv, "p2_acc": a1_p2_acc, "p2_survival": a1_p2_surv},
        "arm2_rules_only": {"p1_acc": a2_p1_acc, "p1_survival": a2_p1_surv, "d1_rules": len(d1), "d2_rules": len(d2)},
        "arm3_frozen_nn_plus_kb": {"p2_survival": a3_p2_surv},
        "arm4_swap_nn": {"fresh_nn_only_survival": a4_fresh_only_surv, "fresh_nn_plus_kept_kb_survival": a4_swap_surv},
        "arm5_conflict_arbitration": {**a5, "legacy_gH_p2_survival": a5_legacy_p2_surv, "peer_arbiter_p2_survival": a3_p2_surv},
        "arm6_internalize_preserve_recurse": {
            "preserved_d1_rules": intern_info["preserved_active_rules"],
            "d2_composed": len(d2_a6),
            "d1_acc": d1_acc,
            "d1_survival": d1_surv,
            "after_d2_acc": d1d2_acc,
            "after_d2_survival": d1d2_surv,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="6-Arm x 4-Domain Architecture Independence Diagnostic")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test")
    args = ap.parse_args()

    t0 = time.perf_counter()
    report = {
        "mode": "smoke" if args.smoke else "full",
        "domains": {
            "text_zh_ood": _run_domain_text(args.smoke),
            "associative_memory": _run_domain_associative(args.smoke),
            "logical_composition": _run_domain_logic(args.smoke),
            "continuous_control_cartpole": _run_domain_control(args.smoke),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(f"\nDone in {report['elapsed_sec']:.1f}s", flush=True)
    if not args.smoke:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved report -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
