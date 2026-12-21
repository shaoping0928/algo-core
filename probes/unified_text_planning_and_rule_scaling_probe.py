"""Unified Single-Base Text Dialogue Planning + Non-Neural Rule/Episode Scaling Probe.

Strictly enforces the separated two-system architecture:
  - System 1 (External Neural Input Adapter): extracts perceptual features ONLY
    (``W_out`` prediction head completely stripped — ZERO neural logits in any decision!).
  - System 2 (Our Universal Non-Neural Learning Base): performs 100% of learning, rule
    induction, experience memory lookup, planning, and decisions!

Two complementary experiments:
  Part A — Unified ``core.arch.build_search_system`` + ``NeuralPerceptualEncoder`` (0 NN logits):
    - A1: Real CrossWOZ 6-Act Dialogue Strategy & Termination World
          (Recommend / Address / Info / Nearby / Taxi / Close_Dialogue — directly testing
           whether the unified base learns explicit dialogue termination instead of looping!)
    - A2: Supervised 4-Genre Discrimination including ``wiki_zhihu_prose``
          (exact fixed 24-char slices, ZERO leading-zero length shortcuts!)

  Part B — Non-Neural Core Scaling Law on Real Chinese Text (ZERO Neural Output Head!):
    - Freeze the perceptual encoder as a read-only ``NeuralTextFeatureAdapter`` (0 NN logits).
    - Scale ONLY the non-neural ``StandaloneRuleKB + EpisodeMemory`` across 50k -> 150k -> 300k
      chars + richer multi-scale perceptual concepts (k_state=64 -> 192) + phrase/trigram rules
      + long-term experience memory bank across ALL 6 real Chinese blind test genres!
    - Also inspect unedited 60-char continuations generated with ZERO neural decoder head!

Supports ``--smoke`` for fast ~15s verification before full run.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import pickle
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REAL_ZH = ROOT / "results" / "real_zh_v1"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch import SystemConfig, build_search_system, connect_world  # noqa: E402
from core.arch.input_adapter import (  # noqa: E402
    NeuralPerceptualEncoder,
    NeuralTextFeatureAdapter,
    RawSurfaceTextAdapter,
    TextAdapterConfig,
)
from core.arch.peer_knowledge import (  # noqa: E402
    EpisodeMemory,
    ModularPeerSystem,
    PeerEvidenceArbiter,
    StandaloneRuleKB,
)
from probes.architecture_independence_diagnostic import MODEL_A_579M, _metrics_from_probs  # noqa: E402
from probes.crosswoz_full_stack_scale_probe import _load_jsonl  # noqa: E402
from probes.multitopic_balanced_full_stack_probe import DATA_DIR, _build_balanced_splits, _disjoint_pools  # noqa: E402

OUT_JSON = ROOT / "results" / "structured_text" / "unified_text_planning_and_rule_scaling_probe.json"


# =============================================================================
# Shared Clean Fixed-Window Contextual World for Unified build_search_system
# =============================================================================
class FixedWindowTextWorld:
    """Clean 1-step contextual decision world with fixed-width ``ctx_len`` char windows."""

    def __init__(
        self,
        samples: Sequence[Tuple[np.ndarray, int]],
        vocab_size: int,
        num_actions: int,
        *,
        ctx_len: int = 24,
        seed: int = 0,
    ) -> None:
        self.samples = list(samples)
        self.vocab_size = int(vocab_size)
        self.action_space = tuple(range(int(num_actions)))
        self.ctx_len = int(ctx_len)
        self.seed = int(seed)
        self.rng = np.random.RandomState(self.seed & 0xFFFFFFFF)
        self._cur_idx = 0
        self._last_ok = False
        self.dead = False
        self.reset()

    def reset(self) -> np.ndarray:
        self.rng = np.random.RandomState(self.seed & 0xFFFFFFFF)
        self._cur_idx = int(self.rng.randint(0, len(self.samples)))
        self._last_ok = False
        self.dead = False
        return self.obs()

    def obs(self) -> np.ndarray:
        toks, _ = self.samples[self._cur_idx]
        win = np.zeros(self.ctx_len, dtype=np.float32)
        use = toks[-self.ctx_len:]
        win[-len(use):] = use.astype(np.float32) / float(self.vocab_size)
        return np.concatenate([win, np.array([0.0], dtype=np.float32)])

    def feedback(self) -> dict:
        return {"dopamine": 1.0, "pain": 0.0} if self._last_ok else {"dopamine": 0.0, "pain": 1.0}

    def step(self, action: int):
        _, label = self.samples[self._cur_idx]
        self._last_ok = (int(action) == int(label))
        self.dead = True
        return self.obs(), (1.0 if self._last_ok else 0.0), True


# =============================================================================
# Part A1: Real CrossWOZ 6-Act Dialogue Response Strategy & Explicit Termination
# =============================================================================
ACT_NAMES = ["Recommend", "Address", "Info_Phone_Price", "Nearby", "Taxi", "Close_Dialogue"]


def _classify_sys_reply_act(sys_turn: str) -> int:
    """Map system reply in CrossWOZ to one of 6 mutually exclusive dialogue acts (or -1 if ambiguous)."""
    checks = [
        (5, ("不客气", "再见", "愉快", "不用客气", "别客气")),
        (4, ("车型", "车牌")),
        (3, ("周边", "附近")),
        (1, ("地址",)),
        (2, ("电话", "营业时间", "评分", "门票", "人均", "价格", "推荐菜", "游玩时间")),
        (0, ("推荐", "建议", "符合您的要求", "不错的选择", "不错的地方")),
    ]
    hits = [act_id for act_id, kws in checks if any(kw in sys_turn for kw in kws)]
    return hits[0] if len(hits) == 1 else -1


def _extract_crosswoz_dialogue_act_pairs(
    rows: Sequence[dict],
    stoi: Dict[str, int],
    *,
    max_per_class: int = 80,
) -> List[Tuple[np.ndarray, int]]:
    """Extract (user_turn_with_prev_context, true_next_system_dialogue_act) pairs."""
    per_cls = [0] * 6
    out: List[Tuple[np.ndarray, int]] = []
    for r in rows:
        turns = r.get("turns", ())
        for i in range(0, len(turns) - 1, 2):
            u_turn = turns[i]
            s_turn = turns[i + 1]
            act = _classify_sys_reply_act(s_turn)
            if act < 0 or per_cls[act] >= max_per_class:
                continue
            # Include short previous turn prefix so termination ("好的，谢谢" after info) has full context
            ctx_str = (turns[i - 1][-14:] + "\n" + u_turn) if i >= 1 else u_turn
            if len(ctx_str) < 10:
                continue
            arr = np.array([stoi.get(ch, 0) for ch in ctx_str], dtype=np.int32)
            out.append((arr, act))
            per_cls[act] += 1
    return out


def _eval_per_class_on_system(sys_u, samples: Sequence[Tuple[np.ndarray, int]], V: int, ctx_len: int, n_act: int) -> Dict[str, Any]:
    """Deterministic full-dataset evaluation over every single blind test sample (zero sampling variance!)."""
    hits = 0
    per_tot = [0] * n_act
    per_hit = [0] * n_act
    tp_close = fp_close = fn_close = 0
    for idx, (toks, label) in enumerate(samples):
        win = np.zeros(ctx_len, dtype=np.float32)
        use = toks[-ctx_len:]
        win[-len(use):] = use.astype(np.float32) / float(V)
        obs = np.concatenate([win, np.array([0.0], dtype=np.float32)])
        sys_u.encoder.reset()
        hist = np.zeros(max(int(sys_u.config.max_history), 1), dtype=float)
        st = sys_u._compose(sys_u.encoder.encode(obs, hist).as_array())
        plan = sys_u.planner.plan(st, sys_u.world, sys_u.value, sys_u.objective, tuple(range(n_act)), hist)
        pred = int(plan.first_action)
        per_tot[label] += 1
        if pred == label:
            hits += 1
            per_hit[label] += 1
        if n_act == 6:
            if pred == 5 and label == 5:
                tp_close += 1
            elif pred == 5 and label != 5:
                fp_close += 1
            elif pred != 5 and label == 5:
                fn_close += 1
    n = max(len(samples), 1)
    res: Dict[str, Any] = {
        "n": len(samples),
        "acc": round(hits / n, 4),
        "per_class_n": dict(enumerate(per_tot)),
        "per_class_acc": {i: round(per_hit[i] / max(per_tot[i], 1), 3) for i in range(n_act)},
    }
    if n_act == 6:
        prec = tp_close / max(tp_close + fp_close, 1)
        rec = tp_close / max(tp_close + fn_close, 1)
        res["termination_precision"] = round(prec, 4)
        res["termination_recall"] = round(rec, 4)
        res["termination_f1"] = round(2 * prec * rec / max(prec + rec, 1e-9), 4)
    return res


def _genre_windows(train, test, stoi, n_train, n_test):
    """Hold out distinct model inputs, reserving every test prefix before fitting."""
    seen = set()

    def collect(pools, limit):
        out = []
        for g_id, docs in enumerate(pools):
            count = 0
            for txt in docs:
                clean = txt.replace("\n", " ").strip()
                key = tuple(stoi.get(ch, 0) for ch in clean[:24])
                if len(key) < 24 or 0 in key or key in seen:
                    continue
                seen.add(key)
                if count < limit:
                    out.append((np.array(key, dtype=np.int32), g_id))
                    count += 1
            if count == 0:
                raise ValueError(f"No distinct 24-token windows for genre {g_id}")
        return out

    held = collect(test, n_test)
    return collect(train, n_train), held


def _run_part_a(encoder, vocab: List[str], stoi: Dict[str, int], splits: Dict[str, Any], smoke: bool) -> Dict[str, Any]:
    print("\n================ [Part A] Unified build_search_system + NeuralPerceptualEncoder (0 NN logits) ================", flush=True)
    V = len(vocab)
    ctx_len = 28

    # --- A1: 6-Act Real CrossWOZ Dialogue Response Strategy & Termination ---
    tr_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_train.jsonl")
    te_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_test.jsonl")
    mpc_tr = 25 if smoke else 85
    mpc_te = 15 if smoke else 45
    a1_tr = _extract_crosswoz_dialogue_act_pairs(tr_rows[:1200], stoi, max_per_class=mpc_tr)
    a1_te = _extract_crosswoz_dialogue_act_pairs(te_rows[:500], stoi, max_per_class=mpc_te)

    pe_a1 = NeuralPerceptualEncoder(encoder, vocab_size=V, ctx_len=ctx_len, proj_dim=16, obs_is_normalized=True, append_raw_tail=1, max_window=ctx_len)
    pca_a1 = pe_a1.fit_unsupervised([t for t, _ in a1_tr[:200]])

    def mk_a1(samples):
        return lambda seed: connect_world(FixedWindowTextWorld(samples, V, 6, ctx_len=ctx_len, seed=int(seed)), action_space=tuple(range(6)))

    cfg_a1 = SystemConfig(rounds=4 if not smoke else 2, steps_per_round=420 if not smoke else 150, max_episode_steps=1, horizon=1, gamma=0.0, max_history=1, seed=19)
    sys_a1_raw = build_search_system(mk_a1(a1_tr), cfg_a1, encoder=None, value_aggregation="path", value_weight=10.0, risk_weight=0.0, outcome_rule_kb=False)
    sys_a1_raw.run()
    m_a1_raw = _eval_per_class_on_system(sys_a1_raw, a1_te, V, ctx_len, 6)

    sys_a1_per = build_search_system(mk_a1(a1_tr), cfg_a1, encoder=pe_a1, value_aggregation="path", value_weight=10.0, risk_weight=0.0, outcome_rule_kb=False)
    sys_a1_per.run()
    m_a1_per = _eval_per_class_on_system(sys_a1_per, a1_te, V, ctx_len, 6)

    print(
        f"  [A1 CrossWOZ 6-Act & Termination] train={len(a1_tr)}, blind_test={len(a1_te)} (rand=16.7%)\n"
        f"    IdentityEncoder (raw chars):         acc={m_a1_raw['acc']*100:.1f}% | Close_Dialogue F1={m_a1_raw['termination_f1']*100:.1f}%\n"
        f"    NeuralPerceptualEncoder (0 logits):  acc={m_a1_per['acc']*100:.1f}% (+{(m_a1_per['acc']-m_a1_raw['acc'])*100:.1f}pp) | "
        f"Close_Dialogue F1={m_a1_per['termination_f1']*100:.1f}% (P={m_a1_per['termination_precision']*100:.1f}%, R={m_a1_per['termination_recall']*100:.1f}%)",
        flush=True,
    )

    # A2 is supervised. Wikipedia/Zhihu is unseen only in the separate generation probe.
    genres = ["crosswoz_test", "tianji_etiquette", "stories", "wiki_zhihu_prose"]
    topic_map = {item[0]: item[-1] for item in splits["test_topics"]}
    pools = splits["train_by_domain"]
    with (DATA_DIR / "wiki_zhihu" / "corpus_full.txt").open(encoding="utf-8") as fh:
        wiki_train = fh.read(360 * 300)
    a2_tr, a2_te = _genre_windows(
        [pools["crosswoz"], pools["tianji"], pools["stories"],
         [wiki_train[i:i + 360] for i in range(0, len(wiki_train), 360)]],
        [topic_map[k] for k in genres], stoi, 30 if smoke else 80, 20 if smoke else 45,
    )

    pe_a2 = NeuralPerceptualEncoder(encoder, vocab_size=V, ctx_len=24, proj_dim=16, obs_is_normalized=True, append_raw_tail=1, max_window=24)
    pca_a2 = pe_a2.fit_unsupervised([t for t, _ in a2_tr[:200]])

    def mk_a2(samples):
        return lambda seed: connect_world(FixedWindowTextWorld(samples, V, 4, ctx_len=24, seed=int(seed)), action_space=(0, 1, 2, 3))

    cfg_a2 = SystemConfig(rounds=4 if not smoke else 2, steps_per_round=320 if not smoke else 120, max_episode_steps=1, horizon=1, gamma=0.0, max_history=1, seed=23)
    sys_a2_raw = build_search_system(mk_a2(a2_tr), cfg_a2, encoder=None, value_aggregation="path", value_weight=10.0, risk_weight=0.0, outcome_rule_kb=False)
    sys_a2_raw.run()
    m_a2_raw = _eval_per_class_on_system(sys_a2_raw, a2_te, V, 24, 4)

    sys_a2_per = build_search_system(mk_a2(a2_tr), cfg_a2, encoder=pe_a2, value_aggregation="path", value_weight=10.0, risk_weight=0.0, outcome_rule_kb=False)
    sys_a2_per.run()
    m_a2_per = _eval_per_class_on_system(sys_a2_per, a2_te, V, 24, 4)

    print(
        f"  [A2 Supervised 4-Genre incl. Wiki (exact 24-char, 0 pad)] train={len(a2_tr)}, test={len(a2_te)} (rand=25.0%)\n"
        f"    IdentityEncoder (raw 24-char):       acc={m_a2_raw['acc']*100:.1f}% | Wiki recall={m_a2_raw['per_class_acc'][3]*100:.1f}%\n"
        f"    NeuralPerceptualEncoder (0 logits):  acc={m_a2_per['acc']*100:.1f}% (+{(m_a2_per['acc']-m_a2_raw['acc'])*100:.1f}pp) | "
        f"Wiki recall={m_a2_per['per_class_acc'][3]*100:.1f}%",
        flush=True,
    )
    return {
        "outcome_rule_kb": False,
        "A1_crosswoz_6act_termination": {
            "label_source": "keyword-derived reply act",
            "act_names": ACT_NAMES,
            "pca": pca_a1,
            "identity_encoder": m_a1_raw,
            "neural_perceptual_encoder": m_a1_per,
        },
        "A2_4genre_supervised": {
            "genres": genres,
            "pca": pca_a2,
            "identity_encoder": m_a2_raw,
            "neural_perceptual_encoder": m_a2_per,
        },
    }


# =============================================================================
# Part B: Scaling the 100%-Non-Neural RuleKB + Episode Core (ZERO Neural Logits!)
# =============================================================================
def _generate_non_neural_text(
    sys_u: ModularPeerSystem,
    adapter: NeuralTextFeatureAdapter,
    stoi: Dict[str, int],
    itos: Sequence[str],
    prompt: str,
    *,
    length: int = 60,
    temperature: float = 0.40,
    seed: int = 42,
) -> Tuple[str, Dict[str, int]]:
    """Open-loop Chinese generation using ZERO neural output logits — 100% explicit rules + episodes!"""
    rng = np.random.default_rng(seed)
    seq = [stoi.get(c, 0) for c in prompt]
    # Populate short-term episode memory causally from the prompt itself!
    sys_u.episode_memory.reset_episode()
    pf, py, peks = adapter.extract_document(seq)
    for y_p, ek_p in zip(py, peks):
        sys_u.episode_memory.record(ek_p, y_p, episodic=True, long_term=False)

    out_chars: List[str] = []
    source_counts: Dict[str, int] = {"rule_kb": 0, "episode": 0, "prior": 0}
    for _ in range(length):
        # Extract perceptual features for current prefix (append dummy target 1 so last pos is emitted)
        f_list, _, ek_list = adapter.extract_document(seq + [1])
        feats = f_list[-1]
        ek = ek_list[-1]
        pr, _, trace = sys_u.predict(feats, neural_probs=None, episode_keys=ek, use_neural=False, use_rules=True, use_episode=True)
        src = str(trace.get("chosen_source", "prior"))
        source_counts[src] = source_counts.get(src, 0) + 1
        # Mask <UNK>=0 and apply light repetition & 3-gram anti-orbit guard
        p = pr.copy()
        p[0] = 0.0
        for rec_tok in seq[-6:]:
            if 0 < rec_tok < len(p):
                p[rec_tok] *= 0.85
        if len(seq) >= 2 and seq[-1] == seq[-2]:
            p[seq[-1]] *= 0.1
        if len(seq) >= 4:
            tail = seq[-32:]
            a, b = seq[-2], seq[-1]
            for j in range(len(tail) - 2):
                if tail[j] == a and tail[j + 1] == b:
                    nxt_seen = tail[j + 2]
                    if 0 < nxt_seen < len(p):
                        p[nxt_seen] *= 0.12
        # Temperature sampling over top-16
        top_k = np.argpartition(-p, 16)[:16]
        tp = np.maximum(p[top_k], 1e-12) ** (1.0 / max(temperature, 0.05))
        tp /= tp.sum()
        nxt = int(rng.choice(top_k, p=tp))
        # Record generated experience into short-term episode memory
        sys_u.episode_memory.record(ek, nxt, episodic=True, long_term=False)
        seq.append(nxt)
        out_chars.append(itos[nxt])
    return "".join(out_chars), source_counts


def _run_part_b(encoder, vocab: List[str], stoi: Dict[str, int], splits: Dict[str, Any], smoke: bool) -> Dict[str, Any]:
    print("\n================ [Part B] Scaling 100%-Non-Neural RuleKB + Episode Core (ZERO NN Logits!) ================", flush=True)
    V = len(vocab)
    # Build clean balanced train pool (disjoint from all 6 blind test topics!)
    rng_s = np.random.default_rng(77)
    tr, va = _disjoint_pools(splits, stoi)
    tr_pool = [t for docs in tr.values() for t in docs]
    rng_s.shuffle(tr_pool)
    va_pool = [t for docs in va.values() for t in docs]
    rng_s.shuffle(va_pool)

    def _take_docs(pool: Sequence[str], target_chars: int) -> List[np.ndarray]:
        out, tot = [], 0
        for t in pool:
            out.append(np.array([stoi.get(c, 0) for c in t], dtype=np.int32))
            tot += len(t)
            if tot >= target_chars:
                break
        return out

    va_docs = _take_docs(va_pool, 6000 if smoke else 24000)
    scales = (
        [("S1_10k_k32", 10000, 32, 16, 12, 400, 120, False)]
        if smoke
        else [
            ("Scale1_50k_k64", 50000, 64, 32, 24, 1500, 400, False),
            ("Scale2_150k_k192_Phrase", 150000, 192, 64, 32, 4000, 1000, True),
            ("Scale3_300k_k192_LongTerm", 300000, 192, 64, 32, 7000, 1600, True),
        ]
    )

    # Pre-encode all 6 blind test genres (6,000 chars each, ~36k tokens total)
    test_docs_by_genre: Dict[str, List[np.ndarray]] = {}
    for item in splits["test_topics"]:
        g_name, g_texts = item[0], item[-1]
        test_docs_by_genre[g_name] = _take_docs(g_texts, 2000 if smoke else 6000)

    def _extract_stream(ad, docs):
        fs, ys, eks = [], [], []
        for d_i, seq in enumerate(docs):
            f_d, y_d, ek_d = ad.extract_document(seq)
            fs.extend(f_d)
            ys.extend(y_d)
            eks.extend([(d_i, ek) for ek in ek_d])
        return fs, ys, eks

    scale_reports: Dict[str, Any] = {}
    last_sys = None
    last_adapter = None

    for tag, n_chars, k_st, k_mem, k_prv, max_d1, max_d2, use_rich in scales:
        t0 = time.perf_counter()
        tr_docs = _take_docs(tr_pool, n_chars)
        adapter = NeuralTextFeatureAdapter(
            encoder,
            TextAdapterConfig(k_state=k_st, k_mem=k_mem, k_prev_seg=k_prv, max_fit_samples=32000, seed=19, include_surface=True),
        )
        ad_stats = adapter.fit_unsupervised(tr_docs[:400])
        tr_f, tr_y, tr_eks = _extract_stream(adapter, tr_docs)
        va_f, va_y, _ = _extract_stream(adapter, va_docs)

        wl = ("t0", "bg01", "tg012", "p_state", "p_mem", "p_prev", "p_st_t0", "p_mem_t0", "p_st_bg01") if use_rich else ("t0", "bg01", "p_state", "p_mem", "p_prev", "p_st_t0")
        kb = StandaloneRuleKB(num_classes=V, alpha=2.5, evidence_prior_k=6.0)
        d1 = kb.discover_depth1(
            tr_f, tr_y, va_f, va_y,
            min_train_support=4, min_val_support=2, min_precision=0.20, min_prior_gain=0.12,
            max_rules=max_d1, feature_whitelist=wl,
        )
        d2 = kb.discover_recursive_compositions(
            tr_f, tr_y, va_f, va_y,
            source_depth=1, min_train_support=4, min_val_support=2, min_precision=0.45,
            min_parent_prec_gain=0.06, min_parent_nll_gain=0.08,
            max_new_rules=max_d2, max_parents=280, min_bic_gain=1.5,
        )

        # Build long-term verbatim experience bank for Scale 3 (4-gram & 3-gram exact corpus phrases!)
        lt_ep = EpisodeMemory(V, alpha=0.25, prior_k=2.0)
        if "LongTerm" in tag:
            for y_i, (_, ek_i) in zip(tr_y, tr_eks):
                # Store high-specificity 4-gram and 3-gram verbatim phrases into long-term experience memory
                long_keys = [k for k in ek_i if k[0] in ("s4", "s3")]
                if long_keys:
                    lt_ep.record(long_keys, y_i, episodic=False, long_term=True)

        # Evaluate across ALL 6 blind test genres with ZERO neural logits (neural_probs=None)!
        genre_res: Dict[str, Any] = {}
        tot_hits = tot_toks = 0
        tot_nll = 0.0
        for g_name, g_docs in test_docs_by_genre.items():
            te_f, te_y, te_eks = _extract_stream(adapter, g_docs)
            # Clone long-term bank cleanly per genre
            ep_g = EpisodeMemory(V, alpha=0.25, prior_k=2.0)
            ep_g._long_term = lt_ep._long_term
            sys_g = ModularPeerSystem(V, rule_kb=kb, episode_memory=ep_g, arbiter=PeerEvidenceArbiter(ema_decay=0.98))
            out_p: List[np.ndarray] = []
            prev_d = -1
            rule_cov = 0
            for feats, y, (d_i, ek) in zip(te_f, te_y, te_eks):
                if d_i != prev_d:
                    sys_g.episode_memory.reset_episode()
                    prev_d = d_i
                pr, preds, _ = sys_g.predict(feats, neural_probs=None, episode_keys=ek, use_neural=False, use_rules=True, use_episode=True)
                if any(p.source == "rule_kb" and p.has_evidence for p in preds):
                    rule_cov += 1
                out_p.append(pr)
                sys_g.observe_feedback(feats, y, preds, episode_keys=ek, update_rules=False, update_episode_short=True, update_arbiter=True)
            m = _metrics_from_probs(out_p, te_y)
            m["ppl"] = round(math.exp(min(m["nll"], 20.0)), 2)
            m["rule_coverage"] = round(rule_cov / max(len(te_y), 1), 4)
            genre_res[g_name] = m
            tot_hits += m["hits"]
            tot_toks += m["n"]
            tot_nll += m["nll"] * m["n"]

        dt = round(time.perf_counter() - t0, 1)
        mean_acc = round(tot_hits / max(tot_toks, 1), 4)
        mean_ppl = round(math.exp(min(tot_nll / max(tot_toks, 1), 20.0)), 2)
        print(
            f"\n  [{tag}] fit_chars={len(tr_y):,} | D1={len(d1)}, D2={len(d2)} | LT_phrases={len(lt_ep._long_term):,} | {dt}s\n"
            f"    6-Genre Macro: Top1={mean_acc*100:.2f}%, GeoMeanPPL={mean_ppl:.1f}\n"
            + "\n".join(
                f"      {gn:18s}: Top1={gm['acc']*100:5.2f}% | PPL={gm['ppl']:6.1f} | rule_cov={gm['rule_coverage']*100:4.1f}%"
                for gn, gm in genre_res.items()
            ),
            flush=True,
        )
        scale_reports[tag] = {
            "fit_tokens": len(tr_y),
            "adapter_stats": ad_stats,
            "d1_rules": len(d1),
            "d2_rules": len(d2),
            "long_term_keys": len(lt_ep._long_term),
            "sec": dt,
            "macro_top1": mean_acc,
            "macro_geomean_ppl": mean_ppl,
            "genres": genre_res,
        }
        last_sys = ModularPeerSystem(V, rule_kb=kb, episode_memory=lt_ep, arbiter=PeerEvidenceArbiter(ema_decay=0.98))
        last_adapter = adapter

    # Live unedited 60-char continuations generated with ZERO neural output head!
    gens = []
    if last_sys is not None and last_adapter is not None:
        prompts = [
            "你好，我想找一个评分4.5分以上的景点游玩，给我推荐一个吧。\n推荐您去八达岭长城游玩。\n这个景点的",
            "从前有一只小猫去河边钓鱼，它看见一条大鱼游了过来，",
        ]
        print("\n  [Live 100%-Non-Neural Generation (ZERO W_out logits!)]", flush=True)
        for idx, pr_txt in enumerate(prompts):
            gen_txt, src_cnt = _generate_non_neural_text(last_sys, last_adapter, stoi, vocab, pr_txt, length=60, temperature=0.35, seed=100 + idx)
            gens.append({"prompt": pr_txt, "generated_60": gen_txt, "source_counts": src_cnt})
            print(f"    PROMPT: {pr_txt.replace(chr(10), ' / ')}\n    GEN:    {gen_txt.replace(chr(10), ' / ')}\n    SOURCES: {src_cnt}", flush=True)

    return {"scales": scale_reports, "non_neural_generations": gens}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast ~15s end-to-end verification")
    args = ap.parse_args()

    t0 = time.perf_counter()
    with MODEL_A_579M.open("rb") as f:
        bundle = pickle.load(f)
    encoder = bundle["model"]
    encoder.params.pop("W_out", None)
    encoder.params.pop("b_out", None)
    vocab: List[str] = bundle["vocab"]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    splits = _build_balanced_splits()

    report = {
        "mode": "smoke" if args.smoke else "full",
        "part_a_unified_base_text_planning": _run_part_a(encoder, vocab, stoi, splits, args.smoke),
        "part_b_non_neural_rule_episode_scaling": _run_part_b(encoder, vocab, stoi, splits, args.smoke),
        "total_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"\n=== COMPLETED IN {report['total_sec']}s ===", flush=True)
    if not args.smoke:
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
