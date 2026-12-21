"""Hierarchical Multi-Level Stage Controller & Scoped Memory (Zero Neural Output Logits).

Implements the universal multi-level stage-completion & handoff principle:
  - Termination is NOT a special-case stop hack; at EVERY level of the hierarchy,
    finishing the current stage signals **stage completion**, stops extending the
    current stage, and hands control up to the parent level to predict & enter the
    **next** stage (stopping the entire episode only when the top-level stage itself
    transitions into a terminal stage).
  - Active higher-level stage IDs scope lower-level retrieval and rule matching
    (``ScopedEpisodeMemory`` + stage-conditioned ``StandaloneRuleKB`` features),
    preventing high-frequency experiences from one macro-regime from hijacking
    another regime while preserving verbatim within-episode recall.

Strictly task-agnostic: operates on arbitrary integer stage IDs, discrete symbol IDs,
and pluggable perception/planning modules with ZERO neural decoder logits.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .peer_knowledge import (
    EpisodeMemory,
    ModularPeerSystem,
    PeerEvidenceArbiter,
    PeerPrediction,
    StandaloneRuleKB,
)
from .peer_planner import TransitionRuleKB

StageDecision = Union[Tuple[int, int], Tuple[int, int, float]]
StagePredictor = Callable[[Sequence[int]], StageDecision]


class ScopedEpisodeMemory:
    """EpisodeMemory with macro-stage isolation for long-term experience retrieval.

    Key design:
      - **Short-term episodic buffer** (within the current episode): shared across stages
        of the SAME episode so newly mentioned entities/bindings persist across stage
        transitions (e.g. remembering an entity from Stage 1 during Stage 2).
      - **Long-term experience bank** (across past episodes): strictly partitioned by
        ``scope_id`` (the active higher-level stage/regime ID!) so frequent patterns from
        one macro-regime NEVER hijack a different regime (e.g. dialogue phrases cannot
        hijack a narrative or encyclopedia regime!).
    """

    def __init__(self, num_classes: int, *, alpha: float = 0.25, prior_k: float = 2.0) -> None:
        self.num_classes = int(num_classes)
        self.alpha = float(alpha)
        self.prior_k = float(prior_k)
        self._short_term = EpisodeMemory(num_classes, alpha=alpha, prior_k=1.0)
        self._scoped_long: Dict[int, EpisodeMemory] = {}
        self._global_long = EpisodeMemory(num_classes, alpha=alpha, prior_k=prior_k)

    def reset_episode(self) -> None:
        self._short_term.reset_episode()

    def _get_scope_mem(self, scope_id: int) -> EpisodeMemory:
        sid = int(scope_id)
        mem = self._scoped_long.get(sid)
        if mem is None:
            mem = EpisodeMemory(self.num_classes, alpha=self.alpha, prior_k=self.prior_k)
            self._scoped_long[sid] = mem
        return mem

    def record_short_term(self, context_keys: Sequence[Tuple[Any, ...]], target: int) -> None:
        self._short_term.record(context_keys, target, episodic=True, long_term=False)

    def record_long_term(
        self,
        scope_id: int,
        context_keys: Sequence[Tuple[Any, ...]],
        target: int,
        *,
        also_global: bool = False,
    ) -> None:
        self._get_scope_mem(scope_id).record(context_keys, target, episodic=False, long_term=True)
        if also_global:
            self._global_long.record(context_keys, target, episodic=False, long_term=True)

    def scope_key_counts(self) -> Dict[int, int]:
        return {sid: len(mem._long_term) for sid, mem in self._scoped_long.items()}

    def predict(
        self,
        context_keys: Sequence[Tuple[Any, ...]],
        *,
        scope_id: Optional[int] = None,
        prior_probs: Optional[np.ndarray] = None,
        allow_global_fallback: bool = False,
    ) -> PeerPrediction:
        """Query short-term current-episode memory first, then active-scope long-term bank."""
        # 1. Verbatim within-episode memory (always safe & current-episode specific!)
        p_st = self._short_term.predict(context_keys, prefer_episodic=True, prior_probs=prior_probs)
        if p_st.has_evidence:
            p_st.detail["memory_tier"] = "short_term_episode"
            return p_st

        # 2. Strictly scoped long-term experience bank for the active higher-level stage/regime
        if scope_id is not None:
            sc_mem = self._scoped_long.get(int(scope_id))
            if sc_mem is not None:
                p_lt = sc_mem.predict(context_keys, prefer_episodic=False, prior_probs=prior_probs)
                if p_lt.has_evidence:
                    p_lt.detail["memory_tier"] = f"scoped_long:{int(scope_id)}"
                    return p_lt

        # 3. Optional global fallback ONLY if explicitly allowed
        if allow_global_fallback:
            p_gl = self._global_long.predict(context_keys, prefer_episodic=False, prior_probs=prior_probs)
            if p_gl.has_evidence:
                p_gl.detail["memory_tier"] = "global_long"
                return p_gl

        bg = (
            prior_probs
            if (prior_probs is not None and len(prior_probs) == self.num_classes)
            else np.full(self.num_classes, 1.0 / max(self.num_classes, 1), dtype=np.float64)
        )
        return PeerPrediction(
            source="episode",
            probs=bg,
            has_evidence=False,
            evidence_strength=0.0,
            support_count=0,
            detail={},
        )

    def update_feedback(self, pred: PeerPrediction, true_target: int, *, scope_id: Optional[int] = None) -> None:
        if not pred.has_evidence:
            return
        tier = str(pred.detail.get("memory_tier", ""))
        if tier == "short_term_episode":
            self._short_term.update_feedback(pred, true_target)
        elif tier.startswith("scoped_long:") and scope_id is not None:
            sc_mem = self._scoped_long.get(int(scope_id))
            if sc_mem is not None:
                sc_mem.update_feedback(pred, true_target)
        elif tier == "global_long":
            self._global_long.update_feedback(pred, true_target)


@dataclass
class StageTraceEntry:
    """Inspectable record of one completed lower-level stage and its upward handoff."""

    stage_index: int
    macro_stage: int
    sub_stage: int
    generated_tokens: List[int]
    handoff_reason: str  # "boundary_token" | "stage_complete_signal" | "max_stage_len"
    next_macro_stage: int
    next_sub_stage: int
    source_counts: Dict[str, int] = field(default_factory=dict)
    macro_confidence: Optional[float] = None
    is_ood: bool = False


class HierarchicalStageController:
    """Multi-level stage-completion & transition controller (Level 2 -> Level 1 -> Level 0).

    - **Level 2 (Macro Regime / Stage)** sets the scope for Level 0 rules & long-term memory,
      and governs macro-stage transitions via explicit ``TransitionRuleKB``.
    - **Level 1 (Within-Stage Sub-Stage)** predicts the active sub-stage and transitions
      to the next sub-stage whenever Level 0 signals stage completion (instead of continuing
      to pad/loop the completed stage!).
    - **Level 0 (Micro Realization)** generates symbols strictly from ``StandaloneRuleKB``
      (optionally per-scope KBs) + ``ScopedEpisodeMemory`` + ``PeerEvidenceArbiter`` —
      ZERO neural output logits!
    """

    def __init__(
        self,
        num_classes: int,
        *,
        scoped_kbs: Mapping[int, StandaloneRuleKB],
        fallback_kb: StandaloneRuleKB,
        scoped_memory: ScopedEpisodeMemory,
        stage_transition_kb: Optional[TransitionRuleKB] = None,
        terminal_sub_stages: Iterable[int] = (),
        boundary_tokens: Iterable[int] = (),
        max_stage_len: int = 36,
        min_stage_len: int = 4,
        entity_peer: Optional[Any] = None,
        ood_margin_threshold: float = 0.0,
        unknown_fact_abstention_tokens: Sequence[int] = (),
    ) -> None:
        self.num_classes = int(num_classes)
        self.scoped_kbs: Dict[int, StandaloneRuleKB] = {int(k): v for k, v in scoped_kbs.items()}
        self.fallback_kb = fallback_kb
        self.scoped_memory = scoped_memory
        self.stage_transition_kb = stage_transition_kb if stage_transition_kb is not None else TransitionRuleKB()
        self.terminal_sub_stages = {int(s) for s in terminal_sub_stages}
        self.boundary_tokens = {int(t) for t in boundary_tokens}
        self.max_stage_len = max(int(max_stage_len), 1)
        self.min_stage_len = max(int(min_stage_len), 1)
        self.entity_peer = entity_peer
        self.ood_margin_threshold = max(float(ood_margin_threshold), 0.0)
        self.unknown_fact_abstention_tokens = tuple(int(t) for t in unknown_fact_abstention_tokens if int(t) > 0)
        self.arbiter = PeerEvidenceArbiter(ema_decay=0.98)

    def active_kb(self, macro_stage: int) -> StandaloneRuleKB:
        return self.scoped_kbs.get(int(macro_stage), self.fallback_kb)

    def smooth_scoped_priors(self, global_blend: float = 0.25) -> None:
        """Blend a gentle fraction of ``fallback_kb`` global prior into each scoped KB.

        Prevents sparse tail-vocabulary NLL spikes in smaller macro-regimes while
        keeping ``(1 - global_blend)`` of each macro-regime's own empirical prior.
        """
        w = float(np.clip(global_blend, 0.0, 1.0))
        if w <= 0.0:
            return
        g_prior = self.fallback_kb.prior_probs
        for kb in self.scoped_kbs.values():
            if kb is self.fallback_kb:
                continue
            tot = max(float(kb.prior_counts.sum()), 1.0)
            m_prior = kb.prior_probs
            blended = (1.0 - w) * m_prior + w * g_prior
            kb.prior_counts = np.maximum(blended * tot, 1e-4)

    def predict_next_symbol(
        self,
        obs_feats: Mapping[str, int],
        episode_keys: Sequence[Tuple[Any, ...]],
        *,
        macro_stage: int,
        sub_stage: Optional[int] = None,
        macro_confidence: Optional[float] = None,
        prefix_seq: Optional[Sequence[int]] = None,
        allow_fallback_kb: bool = True,
        allow_global_ep_fallback: bool = False,
    ) -> Tuple[np.ndarray, List[PeerPrediction], Dict[str, Any]]:
        """Level-0 strictly scoped non-neural prediction (ZERO neural output logits!)."""
        is_ood = (
            (macro_confidence is not None and self.ood_margin_threshold > 0.0 and float(macro_confidence) < self.ood_margin_threshold)
            or (int(macro_stage) not in self.scoped_kbs)
        )
        kb = self.fallback_kb if is_ood else self.active_kb(macro_stage)
        eff_global_ep = bool(allow_global_ep_fallback or is_ood)
        eff_scope_id = None if is_ood else int(macro_stage)

        # Enrich observation with explicit higher-level stage context so stage-conditioned rules match!
        scoped_feats = dict(obs_feats)
        scoped_feats["_macro"] = int(macro_stage)
        if sub_stage is not None:
            scoped_feats["_sub"] = int(sub_stage)
            if "t0" in obs_feats:
                scoped_feats["_sub_t0"] = int(sub_stage) * self.num_classes + int(obs_feats["t0"])

        p_rule = kb.predict(scoped_feats)
        # Optionally fall back to general KB on OOD misses (disabled during strict scoped generation)
        if (allow_fallback_kb or is_ood) and not p_rule.has_evidence and kb is not self.fallback_kb:
            p_fb = self.fallback_kb.predict(scoped_feats)
            if p_fb.has_evidence:
                p_rule = p_fb
        p_ep = self.scoped_memory.predict(
            episode_keys,
            scope_id=eff_scope_id,
            prior_probs=kb.prior_probs,
            allow_global_fallback=eff_global_ep,
        )
        preds: List[PeerPrediction] = [p_rule, p_ep]
        ent_detail: Dict[str, Any] = {}
        p_ent: Optional[PeerPrediction] = None
        if self.entity_peer is not None and prefix_seq is not None:
            p_ent = self.entity_peer.predict_next_token(prefix_seq, prior_probs=kb.prior_probs)
            ent_detail = dict(p_ent.detail)
            preds.append(p_ent)

        if not any(p.has_evidence for p in preds):
            return kb.prior_probs, preds, {
                "chosen_source": "prior",
                "active_sources": [],
                "is_ood": is_ood,
                "entity_detail": ent_detail,
            }
        # Specificity override with real-feedback guard: a high-precision grounded ($X, relation)
        # factual span is strictly more specific than generic literal n-gram rules, provided its
        # empirical causal credibility has not degraded below 0.45.
        if (
            p_ent is not None
            and p_ent.has_evidence
            and p_ent.evidence_strength >= 0.65
            and self.arbiter.credibility("entity_binding") >= 0.45
        ):
            return p_ent.probs, preds, {
                "chosen_source": "entity_binding",
                "active_sources": [p.source for p in preds if p.has_evidence],
                "specificity_override": True,
                "is_ood": is_ood,
                "entity_detail": ent_detail,
            }
        probs, trace = self.arbiter.arbitrate(preds)
        trace["is_ood"] = is_ood
        trace["entity_detail"] = ent_detail
        return probs, preds, trace

    def observe_symbol_feedback(
        self,
        true_target: int,
        preds: Sequence[PeerPrediction],
        episode_keys: Sequence[Tuple[Any, ...]],
        *,
        macro_stage: int,
    ) -> None:
        self.arbiter.update_feedback(preds, true_target)
        for p in preds:
            if p.source == "episode":
                self.scoped_memory.update_feedback(p, true_target, scope_id=macro_stage)
        self.scoped_memory.record_short_term(episode_keys, true_target)

    def predict_next_stage(
        self,
        macro_stage: int,
        sub_stage: int,
        *,
        stage_predictor: Optional[StagePredictor] = None,
        seq_tokens: Sequence[int] = (),
    ) -> StageDecision:
        """Level 1/2 handoff: when current stage finishes, predict the NEXT (macro_stage, sub_stage)."""
        # 1. If a learned unified-base stage predictor is supplied (e.g. build_search_system), query it!
        if stage_predictor is not None:
            return stage_predictor(seq_tokens)
        # 2. Otherwise follow learned explicit TransitionRuleKB (macro_stage, sub_stage) -> next_stage!
        s_key = (int(macro_stage), int(sub_stage))
        r = self.stage_transition_kb.get_rule(s_key, 0)
        if r is not None and r.mode_next is not None and len(r.mode_next) == 2:
            return int(r.mode_next[0]), int(r.mode_next[1])
        return int(macro_stage), int(sub_stage)

    def generate_multistage(
        self,
        prompt_tokens: Sequence[int],
        extract_step_fn: Callable[[Sequence[int]], Tuple[Dict[str, int], List[Tuple[Any, ...]]]],
        *,
        init_macro_stage: int,
        init_sub_stage: int = 0,
        macro_confidence: Optional[float] = None,
        stage_predictor: Optional[StagePredictor] = None,
        max_stages: int = 4,
        max_total_tokens: int = 120,
        temperature: float = 0.35,
        seed: int = 42,
        allow_fallback_kb: bool = False,
    ) -> Tuple[List[int], List[StageTraceEntry]]:
        """Hierarchical multi-stage continuation with explicit stage-end handoff & transition.

        Whenever a stage reaches a boundary token (e.g. sentence/turn end) or stage-len cap,
        Level 0 STOPS extending that stage and hands control up to Level 1/2 to enter the NEXT
        stage — terminating cleanly only when a terminal top-level stage itself completes!

        A predictor may return a third element with the new routing margin. A
        two-element response never transfers confidence to a different scope.
        """
        rng = np.random.default_rng(seed)
        seq = [int(t) for t in prompt_tokens]
        self.scoped_memory.reset_episode()
        reset_peer = getattr(self.entity_peer, "reset_episode", None)
        if reset_peer is not None:
            reset_peer()
        # Prime short-term episode memory strictly from the prompt (zero future leakage)
        for pos in range(1, len(seq)):
            _, ek_p = extract_step_fn(seq[:pos])
            self.scoped_memory.record_short_term(ek_p, seq[pos])

        cur_macro = int(init_macro_stage)
        cur_sub = int(init_sub_stage)
        all_gen: List[int] = []
        traces: List[StageTraceEntry] = []

        for st_idx in range(max_stages):
            if len(all_gen) >= max_total_tokens:
                break
            stage_gen: List[int] = []
            src_cnt: Dict[str, int] = {"rule_kb": 0, "episode": 0, "prior": 0}
            reason = "max_stage_len"
            is_ood = False

            for step_in_stage in range(self.max_stage_len):
                if len(all_gen) >= max_total_tokens:
                    reason = "max_total_tokens"
                    break
                feats, ek = extract_step_fn(seq)
                pr, _, trace = self.predict_next_symbol(
                    feats,
                    ek,
                    macro_stage=cur_macro,
                    sub_stage=cur_sub,
                    macro_confidence=macro_confidence,
                    prefix_seq=seq,
                    allow_fallback_kb=allow_fallback_kb,
                    allow_global_ep_fallback=False,
                )
                is_ood = trace["is_ood"]
                ent_det = trace.get("entity_detail") or {}
                # Anti-hallucination guard: if an active entity $X is queried for an UNKNOWN fact,
                # emit explicit abstention span instead of letting generic rules fabricate another entity's value!
                if (
                    ent_det.get("unknown_fact")
                    and int(ent_det.get("emitted_len", 0)) == 0
                    and self.unknown_fact_abstention_tokens
                ):
                    for i, ab_tok in enumerate(self.unknown_fact_abstention_tokens):
                        if len(all_gen) >= max_total_tokens:
                            break
                        if i:
                            _, ek = extract_step_fn(seq)
                        self.scoped_memory.record_short_term(ek, ab_tok)
                        src_cnt["entity_abstain"] = src_cnt.get("entity_abstain", 0) + 1
                        seq.append(ab_tok)
                        stage_gen.append(ab_tok)
                        all_gen.append(ab_tok)
                        if ab_tok in self.boundary_tokens:
                            break
                    reason = "unknown_fact_abstain"
                    break

                src = str(trace.get("chosen_source", "prior"))
                src_cnt[src] = src_cnt.get(src, 0) + 1

                p = pr.copy()
                if len(p) > 0:
                    p[0] = 0.0
                if src == "entity_binding":
                    # Exact factual span recall: do NOT distort digits/addresses with recency penalties!
                    nxt = int(np.argmax(p))
                else:
                    # Prevent degenerate single-char & 3-gram self-orbits
                    for rec_tok in seq[-6:]:
                        if 0 < rec_tok < len(p):
                            p[rec_tok] *= 0.85
                    if len(seq) >= 2 and seq[-1] == seq[-2] and 0 < seq[-1] < len(p):
                        p[seq[-1]] *= 0.1
                    if len(seq) >= 4:
                        tail = seq[-32:]
                        a, b = seq[-2], seq[-1]
                        for j in range(len(tail) - 2):
                            if tail[j] == a and tail[j + 1] == b:
                                ns = tail[j + 2]
                                if 0 < ns < len(p):
                                    p[ns] *= 0.10
                    # Prevent premature boundary before min_stage_len
                    if step_in_stage < self.min_stage_len:
                        for bt in self.boundary_tokens:
                            if 0 <= bt < len(p):
                                p[bt] *= 0.05

                    k_top = min(16, max(len(p) - 1, 1))
                    top_k = np.argpartition(-p, k_top)[:k_top]
                    tp = np.maximum(p[top_k], 1e-12) ** (1.0 / max(temperature, 0.05))
                    tp_s = float(tp.sum())
                    if tp_s <= 0.0:
                        break
                    tp /= tp_s
                    nxt = int(rng.choice(top_k, p=tp))

                self.scoped_memory.record_short_term(ek, nxt)
                seq.append(nxt)
                stage_gen.append(nxt)
                all_gen.append(nxt)

                # Stage completion boundary reached -> STOP extending current stage and hand off upward!
                if nxt in self.boundary_tokens and step_in_stage + 1 >= self.min_stage_len:
                    reason = "boundary_token"
                    break

            # Upward handoff: if the stage that JUST completed was a terminal top-level stage, finish cleanly!
            if cur_sub in self.terminal_sub_stages:
                traces.append(
                    StageTraceEntry(
                        stage_index=st_idx,
                        macro_stage=cur_macro,
                        sub_stage=cur_sub,
                        generated_tokens=stage_gen,
                        handoff_reason=f"{reason}->terminal_stage_completed",
                        next_macro_stage=cur_macro,
                        next_sub_stage=-1,
                        source_counts=src_cnt,
                        macro_confidence=macro_confidence,
                        is_ood=is_ood,
                    )
                )
                break

            # Otherwise predict & enter the NEXT stage (Level 1 / Level 2 transition!)
            decision = self.predict_next_stage(
                cur_macro, cur_sub, stage_predictor=stage_predictor, seq_tokens=seq,
            )
            next_macro, next_sub = decision[:2]
            traces.append(
                StageTraceEntry(
                    stage_index=st_idx,
                    macro_stage=cur_macro,
                    sub_stage=cur_sub,
                    generated_tokens=stage_gen,
                    handoff_reason=reason,
                    next_macro_stage=next_macro,
                    next_sub_stage=next_sub,
                    source_counts=src_cnt,
                    macro_confidence=macro_confidence,
                    is_ood=is_ood,
                )
            )
            if len(decision) == 3:
                macro_confidence = decision[2]
            elif next_macro != cur_macro:
                macro_confidence = None
            cur_macro, cur_sub = next_macro, next_sub
            if cur_sub < 0:
                break

        return all_gen, traces
