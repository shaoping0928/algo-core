"""Verify the shared build_search_system entrypoint on five worlds.

  1. Real DelayedCartPole (lag=2, cap=500)       — IdentityEncoder (ZERO NN)
  2. Real DelayedPendulum (lag=2, cap=400)       — IdentityEncoder (ZERO NN)
  3. Real Flappy Bird (cap=600)                  — IdentityEncoder (ZERO NN)
  4. Logical composition: fresh seeds and the full 16-input truth table
  5. CrossWOZ four-way intent: every held-out turn once, with keyword-derived labels

The first three use the default stack with outcome_rule_kb disabled. The last
two compare that stack with an opt-in, self-validated outcome rule head.
"""
from __future__ import annotations

import json
from collections import Counter
from itertools import product
from pathlib import Path
import pickle
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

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

    def __init__(self, seed: int = 0, cap: int = 40, *, fixed_input: Optional[Tuple[int, int, int]] = None) -> None:
        self.seed = int(seed)
        self.fixed_input = fixed_input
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
        if self.fixed_input is None:
            a0 = int(self.rng.randint(0, 4))
            a1 = int(self.rng.choice([0, 1], p=[0.6, 0.4]))
            a2 = int(self.rng.choice([0, 1], p=[0.6, 0.4]))
        else:
            a0, a1, a2 = self.fixed_input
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

    Each step presents a real Chinese dialogue turn encoded as normalized raw character IDs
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
    """Assign a weak label to turns matching keywords from exactly one domain."""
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
    outcome_rule_kb=False,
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


def _evaluate_cases(system, cases: Sequence[Any], make_world: Callable, *, seed_base: int) -> List[int]:
    """Use the normal evaluation path, one fresh single-step world per fixed case."""
    if not len(cases):
        raise ValueError("evaluation requires at least one case")
    old_factory = system.env_factory
    try:
        system.env_factory = lambda seed: make_world(cases[seed - seed_base], seed)
        result = system.evaluate(worlds=len(cases), seed_base=seed_base, details=True)
    finally:
        system.env_factory = old_factory
    return [int(x) for x in result["world_returns"]]


def _control_results(system, seed_base: int, cap: int, t0: float) -> Dict[str, Any]:
    # The default control configuration collects consecutive episodes.
    seed_base = max(seed_base, system.config.seed + system._episode_counter)
    ev = system.evaluate(worlds=10, seed_base=seed_base)
    return {
        "mean_survival": round(float(ev["mean_steps"]), 2),
        "cap": cap,
        "eval_seed_base": seed_base,
        "outcome_rule_kb_enabled": system.world.outcome_rule_kb,
        "outcome_rule_kb_active": bool(system.world._outcome_kb is not None and system.world._outcome_kb.active),
        "sec": round(time.perf_counter() - t0, 1),
    }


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
    res = _control_results(sys_u, 200, 500, t0)
    print(f"  Default control: mean_survival={res['mean_survival']} / 500 ({res['sec']}s)", flush=True)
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
    res = _control_results(sys_u, 300, 400, t0)
    print(f"  Default control: mean_survival={res['mean_survival']} / 400 ({res['sec']}s)", flush=True)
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
    res = _control_results(sys_u, 400, 600, t0)
    print(f"  Default control: mean_survival={res['mean_survival']} / 600 ({res['sec']}s)", flush=True)
    return res


def _run_world_logic() -> Dict[str, Any]:
    print("\n--- [World 4] Multi-Depth Logical Composition (D1+D2+D3) on Unified build_search_system (ZERO NN) ---", flush=True)
    t0 = time.perf_counter()

    def env_factory(seed: int):
        return connect_world(LogicCompositionWorld(seed=int(seed), cap=1), action_space=(0, 1, 2, 3), lag=0)

    cfg = SystemConfig(rounds=4, steps_per_round=400, max_episode_steps=1, horizon=1, gamma=0.0, max_history=1, seed=11)
    sys_lin = build_search_system(env_factory, cfg, value_aggregation="path", value_weight=10.0, risk_weight=0.0, outcome_rule_kb=False)
    sys_lin.run()

    sys_kb = build_search_system(env_factory, cfg, value_aggregation="path", value_weight=10.0, risk_weight=0.0, outcome_rule_kb=True)
    sys_kb.run()
    train_stop = cfg.seed + max(sys_lin._episode_counter, sys_kb._episode_counter)
    eval_base = max(100_000, train_stop)
    eval_n = 120
    ev_lin = sys_lin.evaluate(worlds=eval_n, seed_base=eval_base)
    ev_kb = sys_kb.evaluate(worlds=eval_n, seed_base=eval_base)
    acc_lin = round(float(ev_lin["mean_return"]), 4)
    acc_kb = round(float(ev_kb["mean_return"]), 4)
    kb_rules = len(sys_kb.world._outcome_kb.kb.active_rules()) if (sys_kb.world._outcome_kb is not None and sys_kb.world._outcome_kb.kb is not None) else 0

    # Fresh seeds still draw the same 16 possible states, with unequal probabilities.
    # Report equal-weight coverage separately from seeded accuracy.
    cases = list(product(range(4), range(2), range(2)))
    def fixed_world(case, seed):
        world = LogicCompositionWorld(seed=seed, cap=1, fixed_input=case)
        return connect_world(world, action_space=world.action_space, lag=0)

    truth_table = {"count": len(cases)}
    for name, system in (("linear", sys_lin), ("outcome_rule_kb", sys_kb)):
        correct = _evaluate_cases(system, cases, fixed_world, seed_base=eval_base + eval_n)
        truth_table[name] = {
            "hits": sum(correct),
            "accuracy": sum(correct) / len(cases),
            "missed_inputs": [list(row) for row, ok in zip(cases, correct) if not ok],
        }
    dt = round(time.perf_counter() - t0, 1)
    res = {
        "train_seeds_half_open": [cfg.seed, train_stop],
        "eval_seeds_half_open": [eval_base, eval_base + eval_n],
        "truth_table": truth_table,
        "linear_outcome_acc": acc_lin,
        "outcome_rule_kb_acc": acc_kb,
        "outcome_rule_kb_active": bool(sys_kb.world._outcome_kb is not None and sys_kb.world._outcome_kb.active),
        "promoted_outcome_rules": kb_rules,
        "random_baseline": 0.25,
        "sec": dt,
    }
    print(
        f"  Unified Base (Linear Outcome):      eval_acc={acc_lin*100:.1f}% (rand=25.0%)\n"
        f"  Unified Base (+ outcome_rule_kb):   eval_acc={acc_kb*100:.1f}% (rules={kb_rules}, lift={(acc_kb-acc_lin)*100:+.1f}pp, {dt}s)\n"
        f"  Truth table (16 inputs): {truth_table['linear']['hits']} -> {truth_table['outcome_rule_kb']['hits']} correct",
        flush=True,
    )
    return res


def _run_world_real_chinese_text() -> Dict[str, Any]:
    print("\n--- [World 5] Real Chinese CrossWOZ 4-Domain Intent on Unified build_search_system ---", flush=True)
    t0 = time.perf_counter()
    with MODEL_A_579M.open("rb") as f:
        bundle = pickle.load(f)
    neural_enc = bundle["model"]
    neural_enc.params.pop("W_out", None)
    neural_enc.params.pop("b_out", None)
    vocab: List[str] = bundle["vocab"]
    stoi = {ch: i for i, ch in enumerate(vocab)}
    V = len(vocab)

    tr_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_train.jsonl")
    te_rows = _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_test.jsonl")
    tr_samples = _extract_crosswoz_intent_turns(tr_rows[:800], stoi, max_per_class=90)
    te_samples = _extract_crosswoz_intent_turns(te_rows[:500], stoi, max_per_class=45)
    print(f"  CrossWOZ, keyword-derived labels: train={len(tr_samples)}, test={len(te_samples)}", flush=True)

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

    # Feed each test row once. A one-row world makes permutation sampling a no-op.
    def fixed_world(sample, seed):
        world = RealChineseIntentWorld([sample], V, ctx_len=ctx_len, seed=seed, cap=1)
        return connect_world(world, action_space=world.action_space, lag=0)

    # Also quantify exact input overlap after the model's truncation to 24 tokens.
    train_windows = {tuple(t[-ctx_len:]) for t, _ in tr_samples}
    test_windows = [tuple(t[-ctx_len:]) for t, _ in te_samples]
    multiplicity = Counter(test_windows)
    distinct_hits = {}
    def score(system, name):
        correct = _evaluate_cases(system, te_samples, fixed_world, seed_base=100_000)
        distinct_hits[name] = sum(
            hit / multiplicity[key] for key, hit in zip(test_windows, correct) if key not in train_windows
        )
        return round(sum(correct) / len(te_samples), 4)

    # Arm A: Unified build_search_system + IdentityEncoder (raw char IDs ONLY, ZERO NN)
    sys_raw = build_search_system(make_factory(tr_samples), cfg, encoder=None, value_aggregation="path", value_weight=10.0, risk_weight=0.0, outcome_rule_kb=False)
    sys_raw.run()
    acc_raw = score(sys_raw, "raw")

    # Arm B1: EXACT SAME build_search_system + NeuralPerceptualEncoder (outcome_rule_kb=False)
    sys_per_lin = build_search_system(make_factory(tr_samples), cfg, encoder=percept_enc, value_aggregation="path", value_weight=10.0, risk_weight=0.0, outcome_rule_kb=False)
    sys_per_lin.run()
    acc_per_lin = score(sys_per_lin, "perceptual_linear")

    # Arm B2: EXACT SAME build_search_system + NeuralPerceptualEncoder (+ outcome_rule_kb=True, group-split gated!)
    sys_per = build_search_system(make_factory(tr_samples), cfg, encoder=percept_enc, value_aggregation="path", value_weight=10.0, risk_weight=0.0, outcome_rule_kb=True)
    sys_per.run()
    acc_per = score(sys_per, "perceptual_rule_kb")
    kb_active = bool(sys_per.world._outcome_kb is not None and sys_per.world._outcome_kb.active)

    unseen_n = len(set(test_windows) - train_windows)
    dt = round(time.perf_counter() - t0, 1)
    res = {
        "train_turns": len(tr_samples),
        "blind_test_turns": len(te_samples),
        "label_source": "keyword-derived, both speakers",
        "decoder_removed": "W_out" not in neural_enc.params and "b_out" not in neural_enc.params,
        "test_class_counts": np.bincount([y for _, y in te_samples], minlength=4).tolist(),
        "distinct_test_windows": len(multiplicity),
        "distinct_nonoverlap_windows": unseen_n,
        "nonoverlap_window_accuracy": {
            name: round(hit / unseen_n, 4) if unseen_n else None for name, hit in distinct_hits.items()
        },
        "pca_stats": pca_stats,
        "unified_base_raw_char_encoder_acc": acc_raw,
        "unified_base_neural_perceptual_encoder_linear_acc": acc_per_lin,
        "unified_base_neural_perceptual_encoder_rule_kb_acc": acc_per,
        "outcome_rule_kb_activated_on_continuous_pca": kb_active,
        "lift_from_perceptual_feature_extractor": round(acc_per_lin - acc_raw, 4),
        "lift_from_outcome_rule_kb": round(acc_per - acc_per_lin, 4),
        "random_baseline": 0.25,
        "sec": dt,
    }
    print(
        f"  [Unified Base + IdentityEncoder (raw 24-char, 0 padding)]         test_acc={acc_raw*100:.1f}% (rand=25.0%)\n"
        f"  [Unified Base + NeuralPerceptualEncoder (linear outcome)]         test_acc={acc_per_lin*100:.1f}% (lift={(acc_per_lin-acc_raw)*100:+.1f}pp)\n"
        f"  [Unified Base + NeuralPerceptualEncoder (+ outcome_rule_kb)]      test_acc={acc_per*100:.1f}% (kb_active={kb_active}, {dt}s)",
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
