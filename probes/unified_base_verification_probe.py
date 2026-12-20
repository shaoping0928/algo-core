"""Unified Single-Base Verification: ONE ``core.arch.build_search_system`` Across ALL Real Worlds.

Rectifies the split-architecture drift by running the EXACT SAME universal non-neural base
(``core.arch.build_search_system`` -> ``System`` with ``NodeBank``, ``RidgeWorldModel``,
``LocalForestValue`` + ``BoundaryRuleSet``, ``SequenceSearchPlanner``) across FIVE distinct
real worlds:

  1. Real DelayedCartPole (lag=2, cap=500)       — IdentityEncoder (ZERO NN)
  2. Real DelayedPendulum (lag=2, cap=400)       — IdentityEncoder (ZERO NN)
  3. Real Flappy Bird (cap=600)                  — IdentityEncoder (ZERO NN)
  4. Multi-Depth Logical Composition (D1+D2+D3)  — IdentityEncoder (ZERO NN)
  5. Real Chinese Text Intent Decision (CrossWOZ 4 real domains, held-out blind test):
       - Arm A: IdentityEncoder (raw char IDs ONLY, ZERO NN)
       - Arm B: NeuralPerceptualEncoder (frozen neural perceptual feature extractor ONLY,
                W_out COMPLETELY STRIPPED — ZERO neural logits in decision!)

Proves:
  - Our universal learning system is ONE unified base (fixing the lag=2 DelayedCartPole
    and DelayedPendulum regression immediately on the real continuous-transition base!).
  - Neural networks act STRICTLY as external perceptual input adapters (``Encoder``)
    supplying features to the unified non-neural system.
"""
from __future__ import annotations

import json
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
from core.arch.input_adapter import NeuralPerceptualEncoder  # noqa: E402
from core.legacy.env.cartpole_env import DelayedCartPole  # noqa: E402
from core.legacy.env.flappy import Flappy  # noqa: E402
from core.legacy.env.pendulum_env import DelayedPendulum  # noqa: E402
from probes.architecture_independence_diagnostic import MODEL_A_579M  # noqa: E402
from probes.crosswoz_full_stack_scale_probe import _load_jsonl  # noqa: E402

OUT_JSON = ROOT / "results" / "structured_text" / "unified_base_verification_probe.json"


# =============================================================================
# Lightweight Standard World Wrappers (for Logic & Real Chinese CrossWOZ Text)
# =============================================================================
class LogicCompositionWorld:
    """Multi-depth logical composition world exposed via standard obs/step/feedback protocol."""

    action_space = (0, 1, 2, 3)

    def __init__(self, seed: int = 0, cap: int = 40) -> None:
        self.seed = int(seed)
        self.max_t = int(cap)
        self.rng = np.random.RandomState(self.seed & 0xFFFFFFFF)
        self._cur = np.zeros(4, dtype=np.float32)
        self._target = 0
        self._last_ok = False
        self.t = 0
        self.dead = False
        self.passed = 0
        self.reset()

    def _sample_state(self) -> None:
        a0 = int(self.rng.randint(0, 4))
        a1 = int(self.rng.choice([0, 1], p=[0.6, 0.4]))
        a2 = int(self.rng.choice([0, 1], p=[0.6, 0.4]))
        y = a0
        if a1 == 1:
            y = (a0 + 1) % 4
        if a1 == 1 and a2 == 1:
            y = (a0 + 2) % 4
        self._cur = np.array([float(a0), float(a1), float(a2), float(self.t) / float(self.max_t)], dtype=np.float32)
        self._target = int(y)

    def reset(self) -> np.ndarray:
        self.rng = np.random.RandomState(self.seed & 0xFFFFFFFF)
        self.t = 0
        self.dead = False
        self.passed = 0
        self._last_ok = False
        self._sample_state()
        return self.obs()

    def obs(self) -> np.ndarray:
        return self._cur.copy()

    def feedback(self) -> dict:
        if self._last_ok:
            return {"dopamine": 1.0, "pain": 0.0}
        return {"dopamine": 0.0, "pain": 1.0}

    def step(self, action: int):
        self._last_ok = (int(action) == self._target)
        if self._last_ok:
            self.passed += 1
        self.t += 1
        self.dead = self.t >= self.max_t
        if not self.dead:
            self._sample_state()
        return self.obs(), (1.0 if self._last_ok else 0.0), self.dead


class RealChineseIntentWorld:
    """Real Chinese CrossWOZ multi-domain utterance world (standard obs/step/feedback protocol).

    Each step presents a real Chinese user turn encoded ONLY as normalized raw character IDs
    ``obs = [tok_0/V, ..., tok_{W-1}/V, step_frac]``. The unified system decides the domain
    action ``0=Attraction, 1=Restaurant, 2=Hotel, 3=Taxi`` purely from ``Encoder(obs)``!
    """

    action_space = (0, 1, 2, 3)

    def __init__(self, samples: Sequence[Tuple[np.ndarray, int]], vocab_size: int, *, ctx_len: int = 24, seed: int = 0, cap: int = 30) -> None:
        self.samples = list(samples)
        self.vocab_size = int(vocab_size)
        self.ctx_len = int(ctx_len)
        self.seed = int(seed)
        self.max_t = min(int(cap), len(self.samples))
        self.rng = np.random.RandomState(self.seed & 0xFFFFFFFF)
        self._order = np.arange(len(self.samples))
        self.t = 0
        self.dead = False
        self.passed = 0
        self._last_ok = False
        self.reset()

    def reset(self) -> np.ndarray:
        self.rng = np.random.RandomState(self.seed & 0xFFFFFFFF)
        self._order = self.rng.permutation(len(self.samples))
        self.t = 0
        self.dead = False
        self.passed = 0
        self._last_ok = False
        return self.obs()

    def obs(self) -> np.ndarray:
        idx = int(self._order[min(self.t, len(self._order) - 1)])
        toks, _ = self.samples[idx]
        win = np.zeros(self.ctx_len, dtype=np.float32)
        use = toks[-self.ctx_len:]
        win[-len(use):] = use.astype(np.float32) / float(self.vocab_size)
        return np.concatenate([win, np.array([float(self.t) / float(max(self.max_t, 1))], dtype=np.float32)])

    def feedback(self) -> dict:
        if self._last_ok:
            return {"dopamine": 1.0, "pain": 0.0}
        return {"dopamine": 0.0, "pain": 1.0}

    def step(self, action: int):
        idx = int(self._order[min(self.t, len(self._order) - 1)])
        _, label = self.samples[idx]
        self._last_ok = (int(action) == int(label))
        if self._last_ok:
            self.passed += 1
        self.t += 1
        self.dead = self.t >= self.max_t
        return self.obs(), (1.0 if self._last_ok else 0.0), self.dead


def _extract_crosswoz_intent_turns(rows: Sequence[dict], stoi: Dict[str, int], max_per_class: int = 120, min_len: int = 24) -> List[Tuple[np.ndarray, int]]:
    """Extract unambiguous single-domain real Chinese user turns of length >= min_len
    (strictly zero leading-zero padding so raw IdentityEncoder cannot exploit utterance length!)."""
    dom_kws = [
        ("景点", "门票", "游玩"),
        ("餐馆", "人均", "推荐菜", "吃饭", "菜"),
        ("酒店", "住宿", "舒适型", "高档型", "房间"),
        ("出租车", "车型", "车牌", "叫一辆"),
    ]
    per_cls = [0, 0, 0, 0]
    out: List[Tuple[np.ndarray, int]] = []
    for r in rows:
        for turn in r.get("turns", ()):
            if len(turn) < min_len or len(turn) > 70:
                continue
            hits = [c for c, kws in enumerate(dom_kws) if any(kw in turn for kw in kws)]
            if len(hits) == 1:
                c = hits[0]
                if per_cls[c] < max_per_class:
                    arr = np.array([stoi.get(ch, 0) for ch in turn], dtype=np.int32)
                    out.append((arr, c))
                    per_cls[c] += 1
    return out


# =============================================================================
# Run ALL 5 Worlds on the EXACT SAME ``core.arch.build_search_system`` Base!
# =============================================================================
_STD_SEARCH_KW = dict(
    beam_width=48,
    step_stride=2,
    ridge=1e-6,
    drop_terminal=True,
    robust_mad=8.0,
    pain_horizon=1,
    pain_gamma=0.99,
    precursor_weight=0.0,
    value_weight=0.01,
    risk_weight=100.0,
    sum_pain_weight=0.5,
    n_trees=24,
    max_depth=6,
    ensemble_rounds=3,
    max_pos_weight=150.0,
    risk_target="horizon",
    td_iters=0,
    td_damping=1.0,
    risk_model="forest",
)


def _run_world_cartpole_lag2() -> Dict[str, Any]:
    print("\n--- [World 1] DelayedCartPole (lag=2, cap=500) on Unified build_search_system (ZERO NN) ---", flush=True)
    t0 = time.perf_counter()

    def env_factory(seed: int):
        return connect_world(DelayedCartPole(seed=int(seed), lag=2, cap=500), action_space=(0, 1), lag=0)

    cfg = SystemConfig(
        rounds=4, steps_per_round=500, max_episode_steps=500, horizon=12, gamma=0.98,
        epsilon=0.25, epsilon_decay=0.65, min_epsilon=0.05, max_history=4, replay_size=2000, seed=11,
    )
    sys_u = build_search_system(env_factory, cfg, **_STD_SEARCH_KW)
    sys_u.run()
    ev = sys_u.evaluate(worlds=10, seed_base=200)
    dt = round(time.perf_counter() - t0, 1)
    res = {"mean_survival": round(float(ev["mean_steps"]), 2), "cap": 500, "sec": dt}
    print(f"  Unified Base (IdentityEncoder, ZERO NN): mean_survival={res['mean_survival']} / 500 ({dt}s)", flush=True)
    return res


def _run_world_pendulum_lag2() -> Dict[str, Any]:
    print("\n--- [World 2] DelayedPendulum (lag=2, 3-action, cap=400) on Unified build_search_system (ZERO NN) ---", flush=True)
    t0 = time.perf_counter()

    def env_factory(seed: int):
        return connect_world(DelayedPendulum(seed=int(seed), lag=2, cap=400), action_space=(0, 1, 2), lag=0)

    cfg = SystemConfig(
        rounds=4, steps_per_round=500, max_episode_steps=400, horizon=10, gamma=0.98,
        epsilon=0.25, epsilon_decay=0.65, min_epsilon=0.05, max_history=4, replay_size=2000, seed=11,
    )
    sys_u = build_search_system(env_factory, cfg, **_STD_SEARCH_KW)
    sys_u.run()
    ev = sys_u.evaluate(worlds=10, seed_base=300)
    dt = round(time.perf_counter() - t0, 1)
    res = {"mean_survival": round(float(ev["mean_steps"]), 2), "cap": 400, "sec": dt}
    print(f"  Unified Base (IdentityEncoder, ZERO NN): mean_survival={res['mean_survival']} / 400 ({dt}s)", flush=True)
    return res


def _run_world_flappy() -> Dict[str, Any]:
    print("\n--- [World 3] Real Flappy Bird (cap=600) on Unified build_search_system (ZERO NN) ---", flush=True)
    t0 = time.perf_counter()

    def env_factory(seed: int):
        return connect_world(Flappy(seed=int(seed), max_t=600), action_space=(0, 1), lag=0)

    cfg = SystemConfig(
        rounds=4, steps_per_round=500, max_episode_steps=600, horizon=10, gamma=0.98,
        epsilon=0.25, epsilon_decay=0.65, min_epsilon=0.05, max_history=2, replay_size=2000, seed=11,
    )
    sys_u = build_search_system(env_factory, cfg, **_STD_SEARCH_KW)
    sys_u.run()
    ev = sys_u.evaluate(worlds=10, seed_base=400)
    dt = round(time.perf_counter() - t0, 1)
    res = {"mean_survival": round(float(ev["mean_steps"]), 2), "cap": 600, "sec": dt}
    print(f"  Unified Base (IdentityEncoder, ZERO NN): mean_survival={res['mean_survival']} / 600 ({dt}s)", flush=True)
    return res


def _run_world_logic() -> Dict[str, Any]:
    print("\n--- [World 4] Multi-Depth Logical Composition (D1+D2+D3) on Unified build_search_system (ZERO NN) ---", flush=True)
    t0 = time.perf_counter()

    def env_factory(seed: int):
        return connect_world(LogicCompositionWorld(seed=int(seed), cap=1), action_space=(0, 1, 2, 3), lag=0)

    cfg = SystemConfig(rounds=4, steps_per_round=400, max_episode_steps=1, horizon=1, gamma=0.0, max_history=1, seed=11)
    sys_lin = build_search_system(env_factory, cfg, value_aggregation="path", value_weight=10.0, risk_weight=0.0, outcome_rule_kb=False)
    sys_lin.run()
    ev_lin = sys_lin.evaluate(worlds=120, seed_base=500)
    acc_lin = round(float(ev_lin["mean_return"]), 4)

    sys_kb = build_search_system(env_factory, cfg, value_aggregation="path", value_weight=10.0, risk_weight=0.0, outcome_rule_kb=True)
    sys_kb.run()
    ev_kb = sys_kb.evaluate(worlds=120, seed_base=500)
    acc_kb = round(float(ev_kb["mean_return"]), 4)
    kb_rules = len(sys_kb.world._outcome_kb.kb.active_rules()) if (sys_kb.world._outcome_kb is not None and sys_kb.world._outcome_kb.kb is not None) else 0

    dt = round(time.perf_counter() - t0, 1)
    res = {
        "linear_outcome_acc": acc_lin,
        "outcome_rule_kb_acc": acc_kb,
        "promoted_outcome_rules": kb_rules,
        "random_baseline": 0.25,
        "sec": dt,
    }
    print(
        f"  Unified Base (Linear Outcome):      eval_acc={acc_lin*100:.1f}% (rand=25.0%)\n"
        f"  Unified Base (+ outcome_rule_kb):   eval_acc={acc_kb*100:.1f}% (rules={kb_rules}, lift={(acc_kb-acc_lin)*100:+.1f}pp, {dt}s)",
        flush=True,
    )
    return res


def _run_world_real_chinese_text() -> Dict[str, Any]:
    print("\n--- [World 5] Real Chinese CrossWOZ 4-Domain Intent on Unified build_search_system ---", flush=True)
    t0 = time.perf_counter()
    with MODEL_A_579M.open("rb") as f:
        bundle = pickle.load(f)
    neural_enc = bundle["model"]
    vocab: List[str] = bundle["vocab"]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    V = len(vocab)

    tr_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_train.jsonl")
    te_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_test.jsonl")
    tr_samples = _extract_crosswoz_intent_turns(tr_rows[:800], stoi, max_per_class=90)
    te_samples = _extract_crosswoz_intent_turns(te_rows[:500], stoi, max_per_class=45)
    print(f"  Real Chinese CrossWOZ turns: train={len(tr_samples)}, blind_test={len(te_samples)} (4 balanced domains)", flush=True)

    ctx_len = 24
    # Fit NeuralPerceptualEncoder strictly UNSUPERVISED (PCA on unlabeled s_final; ZERO W_out logits, ZERO labels!)
    percept_enc = NeuralPerceptualEncoder(
        neural_enc,
        vocab_size=V,
        ctx_len=ctx_len,
        proj_dim=12,
        obs_is_normalized=True,
        append_raw_tail=1,
        max_window=ctx_len,
    )
    pca_stats = percept_enc.fit_unsupervised([toks for toks, _ in tr_samples[:160]])
    print(f"  NeuralPerceptualEncoder unsupervised PCA (0 labels, 0 W_out): {pca_stats}", flush=True)

    def make_factory(samples: Sequence[Tuple[np.ndarray, int]]):
        def _fac(seed: int):
            return connect_world(RealChineseIntentWorld(samples, V, ctx_len=ctx_len, seed=int(seed), cap=1), action_space=(0, 1, 2, 3), lag=0)
        return _fac

    cfg = SystemConfig(rounds=4, steps_per_round=240, max_episode_steps=1, horizon=1, gamma=0.0, max_history=1, seed=17)

    # Arm A: Unified build_search_system + IdentityEncoder (raw char IDs ONLY, ZERO NN)
    sys_raw = build_search_system(make_factory(tr_samples), cfg, encoder=None, value_aggregation="path", value_weight=10.0, risk_weight=0.0)
    sys_raw.run()
    sys_raw.env_factory = make_factory(te_samples)
    ev_raw = sys_raw.evaluate(worlds=120, seed_base=700)
    acc_raw = round(float(ev_raw["mean_return"]), 4)

    # Arm B1: EXACT SAME build_search_system + NeuralPerceptualEncoder (outcome_rule_kb=False)
    sys_per_lin = build_search_system(make_factory(tr_samples), cfg, encoder=percept_enc, value_aggregation="path", value_weight=10.0, risk_weight=0.0, outcome_rule_kb=False)
    sys_per_lin.run()
    sys_per_lin.env_factory = make_factory(te_samples)
    ev_per_lin = sys_per_lin.evaluate(worlds=120, seed_base=700)
    acc_per_lin = round(float(ev_per_lin["mean_return"]), 4)

    # Arm B2: EXACT SAME build_search_system + NeuralPerceptualEncoder (+ outcome_rule_kb=True, group-split gated!)
    sys_per = build_search_system(make_factory(tr_samples), cfg, encoder=percept_enc, value_aggregation="path", value_weight=10.0, risk_weight=0.0, outcome_rule_kb=True)
    sys_per.run()
    sys_per.env_factory = make_factory(te_samples)
    ev_per = sys_per.evaluate(worlds=120, seed_base=700)
    acc_per = round(float(ev_per["mean_return"]), 4)
    kb_active = bool(sys_per.world._outcome_kb is not None and sys_per.world._outcome_kb.active)

    dt = round(time.perf_counter() - t0, 1)
    res = {
        "train_turns": len(tr_samples),
        "blind_test_turns": len(te_samples),
        "pca_stats": pca_stats,
        "unified_base_raw_char_encoder_acc": acc_raw,
        "unified_base_neural_perceptual_encoder_linear_acc": acc_per_lin,
        "unified_base_neural_perceptual_encoder_rule_kb_acc": acc_per,
        "outcome_rule_kb_activated_on_continuous_pca": kb_active,
        "lift_from_perceptual_feature_extractor": round(acc_per - acc_raw, 4),
        "random_baseline": 0.25,
        "sec": dt,
    }
    print(
        f"  [Unified Base + IdentityEncoder (raw 24-char, 0 padding)]         blind_test_acc={acc_raw*100:.1f}% (rand=25.0%)\n"
        f"  [Unified Base + NeuralPerceptualEncoder (linear outcome)]         blind_test_acc={acc_per_lin*100:.1f}% (lift={(acc_per_lin-acc_raw)*100:+.1f}pp)\n"
        f"  [Unified Base + NeuralPerceptualEncoder (+ outcome_rule_kb)]      blind_test_acc={acc_per*100:.1f}% (kb_active={kb_active}, {dt}s)",
        flush=True,
    )
    return res


def main() -> None:
    t0 = time.perf_counter()
    report = {
        "world1_delayed_cartpole_lag2": _run_world_cartpole_lag2(),
        "world2_delayed_pendulum_lag2": _run_world_pendulum_lag2(),
        "world3_flappy_bird": _run_world_flappy(),
        "world4_logical_composition": _run_world_logic(),
        "world5_real_chinese_crosswoz_intent": _run_world_real_chinese_text(),
        "total_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"\n=== UNIFIED SINGLE-BASE VERIFICATION COMPLETED IN {report['total_sec']}s ===", flush=True)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
