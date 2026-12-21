"""Task-Agnostic Entity Slot Binding ($X), Relational Fact KB & Multi-Hop Symbolic Rules.

Provides a strictly non-neural symbolic working-memory & relational-reasoning layer
that plugs directly into ``PeerEvidenceArbiter`` and ``HierarchicalStageController``:

1. ``SlotBindingMemory``:
   Maintains active episode slots (e.g. ``$X`` = active entity) as exact discrete token
   sequences, persisting across stage transitions and working identically on seen and
   100%-unseen zero-shot entities.
2. ``RelationalFactKB``:
   Two-tier explicit ``(entity, relation) -> value`` memory:
     - **Episode-local assertions** (facts declared inside the current episode; strictly
       override long-term background memory and support zero-shot entities).
     - **Long-term empirical fact table** (learned purely from training episodes, JSON-
       serializable, completely independent of any neural network).
3. ``RelationalRuleKB``:
   Discovers & verifies variable-lifted multi-hop composition rules such as:
     ``R1($X, $Y) ∧ R2($Y, $Z) => R_target($X, $Z)``
   (plus inverse-first-hop ``R1($Y, $X) ∧ R2($Y, $Z) => R_target($X, $Z)``),
   with zero-counterexample preservation and zero-shot generalization to unseen entities.
4. ``TokenAnchorExtractor`` & ``EntityGroundedPeer``:
   Causally scans discrete token streams using structural prefix/stop anchor templates to:
     - bind active entity slot ``$X`` in working memory,
     - induce ``($X, relation, value)`` triples from training streams or live episodes,
     - emit calibrated ``PeerPrediction(source="entity_binding")`` token-by-token when a
       relation trigger matches, OR explicitly flag ``unknown_fact=True`` to prevent
       hallucinating another entity's attribute value!
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .peer_knowledge import PeerPrediction


TokenSpan = Tuple[int, ...]
FactKey = Tuple[TokenSpan, str]


def _clean_span(tokens: Sequence[int]) -> TokenSpan:
    # An unknown symbol cannot identify an entity or be copied as a fact.
    # Dropping it would turn (a, UNK, b) into an unrelated known (a, b).
    span = tuple(map(int, tokens))
    return span if all(t > 0 for t in span) else ()


@dataclass
class BoundSlot:
    """One symbolic variable binding in working memory."""

    slot_name: str
    tokens: TokenSpan
    source: str = "episode"
    step: int = 0


class SlotBindingMemory:
    """Episode-scoped symbolic working memory for active variable bindings ($X, $Y, ...)."""

    def __init__(self, max_history: int = 16) -> None:
        self.max_history = max(int(max_history), 1)
        self.slots: Dict[str, BoundSlot] = {}
        self.entity_history: List[TokenSpan] = []

    def reset_episode(self) -> None:
        self.slots.clear()
        self.entity_history.clear()

    def bind(
        self,
        slot_name: str,
        tokens: Sequence[int],
        *,
        source: str = "episode",
        step: int = 0,
    ) -> TokenSpan:
        span = _clean_span(tokens)
        if not span:
            self.slots.pop(slot_name, None)
            return ()
        prev = self.slots.get(slot_name)
        if slot_name == "$X" and prev is not None and prev.tokens != span:
            self.slots["$PREV"] = BoundSlot("$PREV", prev.tokens, source=prev.source, step=prev.step)
        self.slots[slot_name] = BoundSlot(slot_name, span, source=source, step=int(step))
        if slot_name == "$X":
            if not self.entity_history or self.entity_history[-1] != span:
                self.entity_history.append(span)
                if len(self.entity_history) > self.max_history:
                    self.entity_history = self.entity_history[-self.max_history :]
        return span

    def get(self, slot_name: str = "$X") -> Optional[TokenSpan]:
        b = self.slots.get(slot_name)
        return b.tokens if b is not None else None


@dataclass
class FactQueryResult:
    """Inspectable result of querying ``RelationalFactKB`` for ``(entity, relation)``."""

    found: bool
    value: TokenSpan = ()
    tier: str = "none"  # "episode" | "derived" | "long_term" | "none"
    support: int = 0
    confidence: float = 0.0
    alternatives: int = 0


@dataclass(frozen=True)
class _Derivation:
    value: TokenSpan
    confidence: float
    rule_id: str
    support: int = 1
    # Transitive dependency keys, including intermediate conclusions.
    premises: FrozenSet[FactKey] = frozenset()


class RelationalFactKB:
    """Two-tier explicit ``(entity, relation) -> value`` symbolic knowledge base.

    Strictly preserves precedence:
      1. ``episode`` (assertions stated in the current episode — zero-shot & override-safe)
      2. ``derived`` (facts deduced via ``RelationalRuleKB`` from current episode facts)
      3. ``long_term`` (empirical facts accumulated across past training episodes)
    """

    def __init__(self, *, min_long_term_support: int = 1, prior_k: float = 0.4) -> None:
        self.min_long_term_support = max(int(min_long_term_support), 1)
        self.prior_k = max(float(prior_k), 0.1)
        self._episode: Dict[FactKey, TokenSpan] = {}
        self._derived: Dict[FactKey, _Derivation] = {}
        self._long_term: Dict[Tuple[TokenSpan, str], Counter[TokenSpan]] = defaultdict(Counter)

    def reset_episode(self) -> None:
        self._episode.clear()
        self._derived.clear()

    def _invalidate(self, key: FactKey) -> None:
        self._derived.pop(key, None)
        for dep in [k for k, d in self._derived.items() if key in d.premises]:
            del self._derived[dep]

    def assert_episode_fact(self, entity: Sequence[int], relation: str, value: Sequence[int]) -> None:
        e, v = _clean_span(entity), _clean_span(value)
        if e and v and relation:
            key = (e, str(relation))
            if self._episode.get(key) != v:
                self._invalidate(key)
                self._episode[key] = v

    def assert_derived_fact(
        self,
        entity: Sequence[int],
        relation: str,
        value: Sequence[int],
        *,
        confidence: float = 0.9,
        rule_id: str = "",
    ) -> None:
        e, v = _clean_span(entity), _clean_span(value)
        if e and v and relation:
            key = (e, str(relation))
            cur = self._derived.get(key)
            if key not in self._episode and (cur is None or float(confidence) > cur.confidence):
                self._invalidate(key)
                self._derived[key] = _Derivation(v, float(confidence), str(rule_id))

    def record_long_term_fact(
        self,
        entity: Sequence[int],
        relation: str,
        value: Sequence[int],
        *,
        weight: int = 1,
    ) -> None:
        e, v = _clean_span(entity), _clean_span(value)
        if e and v and relation and int(weight) > 0:
            self._long_term[(e, str(relation))][v] += int(weight)

    def all_episode_triples(self) -> List[Tuple[TokenSpan, str, TokenSpan]]:
        out: List[Tuple[TokenSpan, str, TokenSpan]] = []
        for (e, r), v in self._episode.items():
            out.append((e, r, v))
        return out

    def num_long_term_facts(self) -> int:
        return len(self._long_term)

    def known_entities(self) -> List[TokenSpan]:
        seen = {e for (e, _r) in self._long_term.keys()}
        seen.update(e for (e, _r) in self._episode.keys())
        return sorted(seen, key=lambda x: (-len(x), x))

    def query(self, entity: Sequence[int], relation: str) -> FactQueryResult:
        e = _clean_span(entity)
        rel = str(relation)
        if not e or not rel:
            return FactQueryResult(found=False)

        key = (e, rel)
        # 1. Episode-local assertion always wins!
        ep_val = self._episode.get(key)
        if ep_val is not None:
            return FactQueryResult(found=True, value=ep_val, tier="episode", support=1, confidence=0.98, alternatives=1)

        # 2. Rule-derived fact from current episode
        der = self._derived.get(key)
        if der is not None:
            return FactQueryResult(
                found=True, value=der.value, tier="derived", support=der.support,
                confidence=float(np.clip(der.confidence, 0.0, 0.97)), alternatives=1,
            )

        # 3. Long-term empirical KB
        cnts = self._long_term.get(key)
        if cnts:
            best_val, best_c = cnts.most_common(1)[0]
            tot = int(sum(cnts.values()))
            if best_c >= self.min_long_term_support and tot > 0:
                prec = float(best_c) / float(tot)
                shrink = float(best_c) / float(best_c + self.prior_k)
                conf = float(np.clip(prec * (0.20 + 0.78 * shrink), 0.0, 0.97))
                return FactQueryResult(
                    found=True,
                    value=best_val,
                    tier="long_term",
                    support=int(best_c),
                    confidence=conf,
                    alternatives=len(cnts),
                )

        return FactQueryResult(found=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "min_long_term_support": self.min_long_term_support,
            "prior_k": self.prior_k,
            "long_term": [
                {
                    "entity": list(e),
                    "relation": r,
                    "values": [[list(v), int(c)] for v, c in cnts.items()],
                }
                for (e, r), cnts in self._long_term.items()
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RelationalFactKB":
        kb = cls(
            min_long_term_support=int(data.get("min_long_term_support", 1)),
            prior_k=float(data.get("prior_k", 1.5)),
        )
        for item in data.get("long_term", ()):
            e = tuple(int(x) for x in item["entity"])
            r = str(item["relation"])
            for v_list, c in item.get("values", ()):
                kb.record_long_term_fact(e, r, [int(x) for x in v_list], weight=int(c))
        return kb


@dataclass
class MultiHopRelationalRule:
    """Variable-lifted 2-hop Horn rule over arbitrary entities ($X, $Y, $Z).

    - ``mode == "chain"``:   ``r1($X, $Y) ∧ r2($Y, $Z) => target_rel($X, $Z)``
    - ``mode == "inv_first"``: ``r1($Y, $X) ∧ r2($Y, $Z) => target_rel($X, $Z)``
    """

    rule_id: str
    r1: str
    r2: str
    target_rel: str
    mode: str = "chain"
    support: int = 0
    hits: int = 0
    counterexamples: int = 0
    validated_precision: float = 0.0
    validated_support: int = 0
    active: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "r1": self.r1,
            "r2": self.r2,
            "target_rel": self.target_rel,
            "mode": self.mode,
            "support": int(self.support),
            "hits": int(self.hits),
            "counterexamples": int(self.counterexamples),
            "validated_precision": float(self.validated_precision),
            "validated_support": int(self.validated_support),
            "active": bool(self.active),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MultiHopRelationalRule":
        return cls(
            rule_id=str(data["rule_id"]),
            r1=str(data["r1"]),
            r2=str(data["r2"]),
            target_rel=str(data["target_rel"]),
            mode=str(data.get("mode", "chain")),
            support=int(data.get("support", 0)),
            hits=int(data.get("hits", 0)),
            counterexamples=int(data.get("counterexamples", 0)),
            validated_precision=float(data.get("validated_precision", 0.0)),
            validated_support=int(data.get("validated_support", 0)),
            active=bool(data.get("active", True)),
        )


class RelationalRuleKB:
    """Discovers & applies entity-agnostic multi-hop relational rules with zero neural nets."""

    def __init__(self) -> None:
        self.rules: List[MultiHopRelationalRule] = []
        self._keys: Dict[Tuple[str, str, str, str], MultiHopRelationalRule] = {}

    @staticmethod
    def _join_2hop(
        triples: Sequence[Tuple[TokenSpan, str, TokenSpan]],
        r1: str,
        r2: str,
        mode: str,
    ) -> List[Tuple[TokenSpan, TokenSpan]]:
        # A repeated fact or a second path to the same target in one episode
        # does not constitute an independent observation of that target.
        clean = [(_clean_span(a), rel, _clean_span(b)) for a, rel, b in triples]
        by_r2: Dict[TokenSpan, List[TokenSpan]] = defaultdict(list)
        for a, rel, b in clean:
            if rel == r2 and a and b:
                by_r2[a].append(b)
        out = set()
        for a, rel, b in clean:
            if rel == r1 and a and b:
                x, y = (a, b) if mode == "chain" else (b, a)
                for z in by_r2.get(y, ()):
                    out.add((x, z))
        return sorted(out)

    def discover_from_episodes(
        self,
        train_episodes: Sequence[Tuple[Sequence[Tuple[TokenSpan, str, TokenSpan]], Sequence[Tuple[TokenSpan, str, TokenSpan]]]],
        val_episodes: Sequence[Tuple[Sequence[Tuple[TokenSpan, str, TokenSpan]], Sequence[Tuple[TokenSpan, str, TokenSpan]]]],
        *,
        min_train_support: int = 2,
        min_val_support: int = 1,
        min_precision: float = 0.85,
    ) -> int:
        """Induce variable-lifted 2-hop rules from ``(context_triples, target_triples)`` episodes."""
        cand_hits: Counter[Tuple[str, str, str, str]] = Counter()
        cand_tot: Counter[Tuple[str, str, str, str]] = Counter()

        # 1. Count candidate 2-hop explanations across training episodes
        for ctx_triples, tgt_triples in train_episodes:
            tgt_map: Dict[Tuple[TokenSpan, str], set[TokenSpan]] = defaultdict(set)
            for x, trel, z in tgt_triples:
                tgt_map[(x, trel)].add(z)
            rels = sorted({r for _, r, _ in ctx_triples})
            trels = sorted({r for _, r, _ in tgt_triples})
            for r1 in rels:
                for r2 in rels:
                    for mode in ("chain", "inv_first"):
                        pairs = self._join_2hop(ctx_triples, r1, r2, mode)
                        if not pairs:
                            continue
                        for trel in trels:
                            for x, z in pairs:
                                if (x, trel) in tgt_map:
                                    k = (r1, r2, trel, mode)
                                    cand_tot[k] += 1
                                    if z in tgt_map[(x, trel)]:
                                        cand_hits[k] += 1

        # 2. Validate surviving rules on held-out validation episodes
        added = 0
        for key, tot in cand_tot.items():
            hits = cand_hits[key]
            if tot < min_train_support or (hits / float(tot)) < min_precision:
                continue
            r1, r2, trel, mode = key
            v_tot = 0
            v_hits = 0
            for ctx_triples, tgt_triples in val_episodes:
                tgt_map = defaultdict(set)
                for x, tr, z in tgt_triples:
                    tgt_map[(x, tr)].add(z)
                for x, z in self._join_2hop(ctx_triples, r1, r2, mode):
                    if (x, trel) in tgt_map:
                        v_tot += 1
                        if z in tgt_map[(x, trel)]:
                            v_hits += 1
            if v_tot < min_val_support:
                continue
            v_prec = float(v_hits) / float(v_tot)
            if v_prec < min_precision:
                continue
            if key not in self._keys:
                rid = f"RR{len(self.rules) + 1:04d}"
                rule = MultiHopRelationalRule(
                    rule_id=rid,
                    r1=r1,
                    r2=r2,
                    target_rel=trel,
                    mode=mode,
                    support=int(tot),
                    hits=int(hits),
                    counterexamples=int(tot - hits),
                    validated_precision=v_prec,
                    validated_support=int(v_tot),
                    active=True,
                )
                self.rules.append(rule)
                self._keys[key] = rule
                added += 1
        return added

    def infer_into_kb(self, fact_kb: RelationalFactKB, *, max_rounds: int = 2) -> int:
        """Recompute episode conclusions in parallel rounds, returning the number changed."""
        previous = fact_kb._derived
        # Rebuild from original facts, so a withdrawn rule cannot support its own
        # conclusion. Explicitly supplied derivations have no rule dependencies.
        seeds = {k: d for k, d in previous.items() if not d.premises}
        resolved = seeds
        for _ in range(max(int(max_rounds), 1)):
            facts = {k: d.value for k, d in resolved.items()}
            facts.update(fact_kb._episode)
            candidates: Dict[FactKey, List[_Derivation]] = defaultdict(list)
            for rule in self.rules:
                if not rule.active:
                    continue
                for left, b in facts.items():
                    a, rel = left
                    if rel != rule.r1:
                        continue
                    x, y = (a, b) if rule.mode == "chain" else (b, a)
                    right = (y, rule.r2)
                    key = (x, rule.target_rel)
                    if right not in facts or key in fact_kb._episode:
                        continue
                    premises = {left, right}
                    conf = rule.validated_precision
                    support = max(rule.validated_support, 1)
                    for source in (left, right):
                        parent = resolved.get(source)
                        if parent is not None:
                            premises.update(parent.premises)
                            conf = min(conf, parent.confidence)
                            support = min(support, parent.support)
                    if key not in premises:
                        candidates[key].append(_Derivation(
                            facts[right], conf, rule.rule_id, support, frozenset(premises),
                        ))

            winners = seeds.copy()
            for key, options in candidates.items():
                if key in seeds:
                    options.append(seeds[key])
                score = max((d.confidence, d.support) for d in options)
                best = [d for d in options if (d.confidence, d.support) == score]
                if len({d.value for d in best}) == 1:
                    winners[key] = min(best, key=lambda d: (len(d.premises), d.rule_id, sorted(d.premises)))
                else:
                    # Equally credible contradictory evidence: abstain.
                    winners.pop(key, None)
            if winners == resolved:
                break
            # Discard proofs using a premise superseded in this same round,
            # including on the final iteration of the bounded search.
            changed = {k for k, d in resolved.items() if winners.get(k) != d}
            resolved = {k: d for k, d in winners.items() if d.premises.isdisjoint(changed)}
        fact_kb._derived = resolved
        return sum(previous.get(k) != d for k, d in resolved.items())

    def to_dict(self) -> Dict[str, Any]:
        return {"rules": [r.to_dict() for r in self.rules]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RelationalRuleKB":
        kb = cls()
        for rd in data.get("rules", ()):
            r = MultiHopRelationalRule.from_dict(rd)
            kb.rules.append(r)
            kb._keys[(r.r1, r.r2, r.target_rel, r.mode)] = r
        return kb


@dataclass(frozen=True)
class SpanTemplate:
    """Structural token-sequence template: ``prefix_tokens + [SPAN] + stop_token``."""

    kind: str  # "entity" | "relation_assert"
    relation: str  # "" for entity, else relation name (e.g. "address", "phone")
    prefix: TokenSpan
    stop_tokens: Tuple[int, ...]
    min_len: int = 2
    max_len: int = 28


class TokenAnchorExtractor:
    """Causally extracts entity bindings ``$X`` and ``($X, rel, val)`` facts from token streams."""

    def __init__(
        self,
        templates: Sequence[SpanTemplate],
        *,
        entity_suffix_markers: Sequence[Tuple[TokenSpan, str]] = (),
        bad_entity_tokens: Iterable[int] = (),
        trim_suffixes: Sequence[TokenSpan] = (),
        question_stop_tokens: Iterable[int] = (),
        bad_value_tokens: Iterable[int] = (),
        generic_entity_blacklist: Sequence[TokenSpan] = (),
    ) -> None:
        self.entity_templates = [t for t in templates if t.kind == "entity" and len(t.prefix) > 0]
        self.assert_templates = [t for t in templates if t.kind == "relation_assert" and len(t.prefix) > 0]
        # Longest-prefix-first for deterministic matching
        self.entity_templates.sort(key=lambda t: -len(t.prefix))
        self.assert_templates.sort(key=lambda t: -len(t.prefix))
        self.entity_suffix_markers = sorted(
            [(tuple(int(x) for x in m), str(r)) for m, r in entity_suffix_markers if len(m) > 0],
            key=lambda x: -len(x[0]),
        )
        self.bad_entity_tokens = {int(t) for t in bad_entity_tokens}
        self.trim_suffixes = sorted([tuple(int(x) for x in s) for s in trim_suffixes if len(s) > 0], key=lambda x: -len(x))
        self.question_stop_tokens = {int(t) for t in question_stop_tokens}
        self.bad_value_tokens = {int(t) for t in bad_value_tokens}
        self.generic_entity_blacklist = {tuple(int(x) for x in g) for g in generic_entity_blacklist if len(g) > 0}

    def _trim_entity(self, span: TokenSpan) -> TokenSpan:
        cur = span
        changed = True
        while changed and cur:
            changed = False
            for suf in self.trim_suffixes:
                if len(cur) > len(suf) + 1 and cur[-len(suf) :] == suf:
                    cur = cur[: -len(suf)]
                    changed = True
        return cur

    def _valid_entity(self, span: TokenSpan, min_len: int, max_len: int) -> bool:
        if len(span) < min_len or len(span) > max_len:
            return False
        if span in self.generic_entity_blacklist:
            return False
        if any(t in self.bad_entity_tokens for t in span):
            return False
        return True

    def _match_entity_before_suffix(
        self,
        seq: Sequence[int],
        pos: int,
        boundary_tokens: set[int],
    ) -> Tuple[Optional[TokenSpan], str]:
        """Detect patterns like ``[BOUNDARY] <ENTITY> 的地址`` ending at ``pos``."""
        for marker, rel in self.entity_suffix_markers:
            ml = len(marker)
            if pos + 1 >= ml and tuple(seq[pos + 1 - ml : pos + 1]) == marker:
                end_e = pos + 1 - ml
                start_e = end_e
                while start_e > 0 and (end_e - start_e) < 20:
                    tok = int(seq[start_e - 1])
                    if tok in boundary_tokens or tok in self.bad_entity_tokens:
                        break
                    start_e -= 1
                raw = _clean_span(seq[start_e:end_e])
                if start_e < end_e and not raw:
                    # A new, unresolvable subject invalidates the previous slot.
                    return (), rel
                cand = self._trim_entity(raw)
                if self._valid_entity(cand, 2, 18):
                    return cand, rel
        return None, ""

    def scan_causal(
        self,
        seq: Sequence[int],
        slot_mem: SlotBindingMemory,
        fact_kb: RelationalFactKB,
        *,
        record_long_term: bool = False,
        assert_episode: bool = True,
        boundary_tokens: Iterable[int] = (),
        known_entities: Optional[Sequence[TokenSpan]] = None,
    ) -> Dict[str, Any]:
        """Walk ``seq`` strictly left-to-right (causal) updating ``slot_mem`` & ``fact_kb``."""
        arr = [int(t) for t in seq]
        n = len(arr)
        bset = {int(t) for t in boundary_tokens}
        extracted_entities = 0
        extracted_facts = 0
        last_queried_rel = ""

        # Optional known-entity suffix index for exact mention re-binding (e.g. "红砖美术馆")
        ke_by_last: Dict[int, List[TokenSpan]] = defaultdict(list)
        if known_entities:
            for e in known_entities:
                if len(e) >= 2:
                    ke_by_last[e[-1]].append(e)
            for k in ke_by_last:
                ke_by_last[k].sort(key=lambda x: -len(x))

        i = 0
        while i < n:
            # 1. Exact known-entity mention binding (longest match ending at i)
            if ke_by_last and arr[i] in ke_by_last:
                for ke in ke_by_last[arr[i]]:
                    kl = len(ke)
                    if i + 1 >= kl and tuple(arr[i + 1 - kl : i + 1]) == ke:
                        slot_mem.bind("$X", ke, source="known_mention", step=i)
                        extracted_entities += 1
                        break

            # 2. Check entity-before-attribute pattern: ``<ENTITY> 的地址 / 的电话 / 的评分``
            ent_s, rel_q = self._match_entity_before_suffix(arr, i, bset)
            if ent_s is not None:
                slot_mem.bind("$X", ent_s, source="attr_subject", step=i)
                extracted_entities += int(bool(ent_s))
                if rel_q:
                    last_queried_rel = rel_q

            # 3. Check entity-introduction prefix templates: ``推荐您去 <ENTITY> [stop]``
            for tmpl in self.entity_templates:
                pl = len(tmpl.prefix)
                if i + 1 >= pl and tuple(arr[i + 1 - pl : i + 1]) == tmpl.prefix:
                    j = i + 1
                    stop_set = set(tmpl.stop_tokens)
                    while j < n and (j - (i + 1)) < tmpl.max_len and arr[j] not in stop_set:
                        j += 1
                    # Require a closed boundary (or end-of-prefix with enough tokens)
                    if j > i + 1 and (j < n or (j - (i + 1)) >= tmpl.min_len):
                        raw = _clean_span(arr[i + 1 : j])
                        cand = self._trim_entity(raw)
                        if not raw:
                            slot_mem.bind("$X", ())
                        elif self._valid_entity(cand, tmpl.min_len, tmpl.max_len):
                            slot_mem.bind("$X", cand, source="intro_template", step=i)
                            extracted_entities += 1
                    break

            # 4. Check attribute assertion templates: ``地址是 <VALUE> [stop]``
            for tmpl in self.assert_templates:
                pl = len(tmpl.prefix)
                if i + 1 >= pl and tuple(arr[i + 1 - pl : i + 1]) == tmpl.prefix:
                    j = i + 1
                    stop_set = set(tmpl.stop_tokens)
                    while j < n and (j - (i + 1)) < tmpl.max_len and arr[j] not in stop_set:
                        j += 1
                    # Only finalize assertion once a closing NON-QUESTION stop token is actually observed!
                    if j < n and arr[j] in stop_set and arr[j] not in self.question_stop_tokens:
                        val = _clean_span(arr[i + 1 : j])
                        active_e = slot_mem.get("$X")
                        if (
                            active_e is not None
                            and tmpl.min_len <= len(val) <= tmpl.max_len
                            and not any(t in self.bad_value_tokens for t in val)
                        ):
                            if assert_episode:
                                fact_kb.assert_episode_fact(active_e, tmpl.relation, val)
                            if record_long_term:
                                fact_kb.record_long_term_fact(active_e, tmpl.relation, val)
                            extracted_facts += 1
                    break

            i += 1

        return {
            "active_entity": slot_mem.get("$X"),
            "extracted_entities": extracted_entities,
            "extracted_facts": extracted_facts,
            "last_queried_rel": last_queried_rel,
        }

    def active_relation_prefix_match(self, seq: Sequence[int]) -> Optional[Tuple[str, TokenSpan]]:
        """Check whether ``seq`` is currently right after (or partway inside) a relation assertion trigger.

        Returns ``(relation_name, already_emitted_value_prefix)`` or ``None``.
        """
        arr = [int(t) for t in seq]
        n = len(arr)
        best: Optional[Tuple[int, str, TokenSpan]] = None  # (prefix_offset_len, rel, emitted_prefix)
        for tmpl in self.assert_templates:
            pl = len(tmpl.prefix)
            stop_set = set(tmpl.stop_tokens)
            # Search backwards up to max_len tokens for an unclosed relation prefix
            lo = max(0, n - tmpl.max_len - pl)
            for start in range(n - pl, lo - 1, -1):
                if tuple(arr[start : start + pl]) == tmpl.prefix:
                    after = arr[start + pl :]
                    if not any(t in stop_set for t in after):
                        cand = (len(after), tmpl.relation, tuple(after))
                        if best is None or cand[0] < best[0]:
                            best = cand
                    break
        if best is None:
            return None
        return best[1], best[2]


class EntityGroundedPeer:
    """Non-neural peer predictor that grounds relation spans onto active slot ``$X``.

    Produces a first-class ``PeerPrediction(source="entity_binding")`` compatible with
    ``PeerEvidenceArbiter`` — ZERO neural logits!
    """

    def __init__(
        self,
        num_classes: int,
        *,
        extractor: TokenAnchorExtractor,
        fact_kb: RelationalFactKB,
        rule_kb: Optional[RelationalRuleKB] = None,
        boundary_tokens: Iterable[int] = (),
        end_token: int = 0,
        alpha: float = 0.08,
    ) -> None:
        self.num_classes = int(num_classes)
        self.extractor = extractor
        self.fact_kb = fact_kb
        self.rule_kb = rule_kb
        self.boundary_tokens = {int(t) for t in boundary_tokens}
        self.end_token = int(end_token)
        self.alpha = max(float(alpha), 1e-4)
        self.slot_mem = SlotBindingMemory()
        self._known_entities: List[TokenSpan] = []

    def refresh_known_entities(self) -> None:
        self._known_entities = self.fact_kb.known_entities()

    def reset_episode(self) -> None:
        self.slot_mem.reset_episode()
        self.fact_kb.reset_episode()

    def induce_long_term_from_documents(self, docs: Sequence[Sequence[int]]) -> Dict[str, int]:
        """Build train-only long-term ``RelationalFactKB`` purely causally from training docs."""
        tot_e = 0
        tot_f = 0
        for doc in docs:
            self.reset_episode()
            st = self.extractor.scan_causal(
                doc,
                self.slot_mem,
                self.fact_kb,
                record_long_term=True,
                assert_episode=False,
                boundary_tokens=self.boundary_tokens,
            )
            tot_e += int(st["extracted_entities"])
            tot_f += int(st["extracted_facts"])
        self.reset_episode()
        self.refresh_known_entities()
        return {
            "entities_scanned": tot_e,
            "facts_recorded": tot_f,
            "unique_entity_rel_facts": self.fact_kb.num_long_term_facts(),
            "unique_entities": len(self._known_entities),
        }

    def predict_next_token(
        self,
        prefix_seq: Sequence[int],
        *,
        prior_probs: Optional[np.ndarray] = None,
    ) -> PeerPrediction:
        """Return grounded next-token ``PeerPrediction`` if ``prefix_seq`` triggers a known ``($X, rel)``."""
        bg = (
            prior_probs
            if (prior_probs is not None and len(prior_probs) == self.num_classes)
            else np.full(self.num_classes, 1.0 / max(self.num_classes, 1), dtype=np.float64)
        )
        # Update episode slot memory & episode-local assertions causally from prefix_seq
        self.slot_mem.reset_episode()
        self.fact_kb.reset_episode()
        self.extractor.scan_causal(
            prefix_seq,
            self.slot_mem,
            self.fact_kb,
            record_long_term=False,
            assert_episode=True,
            boundary_tokens=self.boundary_tokens,
            known_entities=self._known_entities,
        )
        if self.rule_kb is not None and self.rule_kb.rules:
            self.rule_kb.infer_into_kb(self.fact_kb)

        active_e = self.slot_mem.get("$X")
        match = self.extractor.active_relation_prefix_match(prefix_seq)
        if active_e is None or match is None:
            return PeerPrediction(
                source="entity_binding",
                probs=bg,
                has_evidence=False,
                evidence_strength=0.0,
                support_count=0,
                detail={"active_entity": active_e, "triggered_rel": match[0] if match else ""},
            )

        rel, emitted = match
        q = self.fact_kb.query(active_e, rel)
        if not q.found:
            return PeerPrediction(
                source="entity_binding",
                probs=bg,
                has_evidence=False,
                evidence_strength=0.0,
                support_count=0,
                detail={
                    "active_entity": active_e,
                    "triggered_rel": rel,
                    "unknown_fact": True,
                    "emitted_len": len(emitted),
                },
            )

        val = q.value
        # Check whether already-emitted tokens still match the grounded value prefix
        if len(emitted) > len(val) or tuple(val[: len(emitted)]) != tuple(emitted):
            return PeerPrediction(
                source="entity_binding",
                probs=bg,
                has_evidence=False,
                evidence_strength=0.0,
                support_count=0,
                detail={"active_entity": active_e, "triggered_rel": rel, "prefix_diverged": True},
            )

        if len(emitted) < len(val):
            nxt = int(val[len(emitted)])
        elif self.end_token > 0:
            nxt = self.end_token
        else:
            return PeerPrediction(
                source="entity_binding",
                probs=bg,
                has_evidence=False,
                evidence_strength=0.0,
                support_count=0,
                detail={"active_entity": active_e, "triggered_rel": rel, "span_complete": True},
            )

        if not (0 < nxt < self.num_classes):
            return PeerPrediction(source="entity_binding", probs=bg, has_evidence=False, evidence_strength=0.0)

        # Sharp, calibrated probability distribution pointing to the exact grounded next token
        p = np.asarray(bg, dtype=np.float64) * self.alpha
        p[nxt] += 1.0
        p /= max(float(p.sum()), 1e-12)
        return PeerPrediction(
            source="entity_binding",
            probs=p,
            has_evidence=True,
            evidence_strength=float(np.clip(q.confidence, 0.25, 0.99)),
            support_count=max(int(q.support), 1),
            detail={
                "active_entity": active_e,
                "triggered_rel": rel,
                "fact_tier": q.tier,
                "grounded_value": val,
                "pos_in_val": len(emitted),
                "unknown_fact": False,
            },
        )
