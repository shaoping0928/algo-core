"""Neural-independent Bidirectional Hierarchical Planner (Goal-Backward Demand + Forward Search).

Implements the explicit planning core decoupled from neural network dominance:
  1. ``TransitionRuleKB`` learns explicit, inspectable, JSON-serializable state-action
     transition rules ``(state, action) -> next_state_dist`` from real feedback alone,
     maintaining both a forward index (for current-state rollout) and a reverse effect
     index (for goal-backward demand propagation).
  2. ``BidirectionalPeerPlanner`` combines:
       - **Goal-Backward Demand Propagation**: starts from desired goal state(s) and
         walks backward through verified transition rules to synthesize explicit
         intermediate demands ``(needed_state, required_action, reliability, depth)``.
       - **Current-State Forward Search**: expands feasible paths forward from the
         current state using peer-arbitrated next-state transitions (``TransitionRuleKB``
         + verbatim ``EpisodeMemory`` + optional swappable neural world model), checking
         for **bidirectional meeting** with active demands.
       - **Independent Value & Reliability Assessment**: scores complete meeting paths
         by ``goal_reward * path_reliability - step_cost * length``; an optional neural
         heuristic may assist tie-breaking or beam ordering, but NEVER overrides a
         verified meeting path or mutes a verified transition rule.

Strictly task-agnostic: operates on arbitrary discrete/discretized state keys and action IDs.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
import json
import math
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from .discrete_operators import discrete_action, discrete_operators, discrete_state, settle_operator
from .macro_rules import RuleBinding
from .peer_knowledge import EpisodeMemory, PeerEvidenceArbiter, PeerPrediction
from .transition_operators import TransitionOperatorConfig

StateKey = Tuple[Any, ...]


def _state_to_str(state: StateKey) -> str:
    return json.dumps(list(state), ensure_ascii=False)


def _str_to_state(raw: str) -> StateKey:
    return tuple(json.loads(raw))


@dataclass
class TransitionRule:
    """An explicit, verifiable world-transition rule ``(state, action) -> next_state``."""

    rule_id: str
    state_key: StateKey
    action: int
    next_counts: Dict[StateKey, float] = field(default_factory=dict)
    support: float = 0.0
    hits: float = 0.0
    counterexamples: float = 0.0
    active: bool = True
    operator_gains: tuple[int, ...] = ()
    operator_epoch: int = 0

    @property
    def mode_next(self) -> Optional[StateKey]:
        if not self.next_counts:
            return None
        return max(self.next_counts.items(), key=lambda kv: kv[1])[0]

    @property
    def reliability(self) -> float:
        """Laplace-smoothed empirical transition reliability in [0, 1]."""
        if self.support <= 1e-9 or not self.next_counts:
            return 0.0
        best = max(self.next_counts.values())
        return float(best / (self.support + 0.5))

    def mode_prob(self) -> float:
        if self.support <= 1e-9 or not self.next_counts:
            return 0.0
        return float(max(self.next_counts.values()) / self.support)

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "rule_id": self.rule_id,
            "state_key": list(self.state_key),
            "action": int(self.action),
            "next_counts": {_state_to_str(k): float(v) for k, v in self.next_counts.items()},
            "support": float(self.support),
            "hits": float(self.hits),
            "counterexamples": float(self.counterexamples),
            "active": bool(self.active),
        }
        if self.operator_gains or self.operator_epoch:
            data.update(operator_gains=list(self.operator_gains), operator_epoch=self.operator_epoch,
                        operator_mode=list(self.mode_next))
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TransitionRule":
        nc = {_str_to_state(k): float(v) for k, v in data.get("next_counts", {}).items()}
        gains = tuple(data.get("operator_gains", ()))
        epoch = data.get("operator_epoch", 0)
        if any(type(x) is not int or x not in (-1, 1) for x in gains) or type(epoch) is not int or epoch < 0:
            raise ValueError("invalid discrete operator evidence")
        if gains or epoch:
            # JSON object sorting need not preserve the previous winner of a tie.
            mode = discrete_state(data.get("operator_mode"))
            if mode not in nc or nc[mode] != max(nc.values()):
                raise ValueError("discrete operator evidence does not match the transition mode")
            if next(iter(nc)) != mode and sum(v == nc[mode] for v in nc.values()) > 1:
                nc = {mode: nc[mode], **nc}
        return cls(
            rule_id=str(data["rule_id"]),
            state_key=tuple(data["state_key"]),
            action=int(data["action"]),
            next_counts=nc,
            support=float(data.get("support", sum(nc.values()))),
            hits=float(data.get("hits", 0.0)),
            counterexamples=float(data.get("counterexamples", 0.0)),
            active=bool(data.get("active", True)),
            operator_gains=gains,
            operator_epoch=epoch,
        )


class TransitionRuleKB:
    """Explicit forward-and-backward indexed world-transition rule base (NN-independent).

    Supports:
      - Online real-feedback updates with smooth forgetting on counterexamples so regime
        shifts (blocked edges, reversed actuators) are detected rapidly while stable rules
        retain high verified reliability.
      - O(1) forward lookup ``rules_from(state)`` and O(1) reverse lookup ``rules_to(next_state)``
        for Goal-Backward Demand propagation.
      - Pure JSON serialization completely independent of any neural backend.
    """

    operator_config: TransitionOperatorConfig | None = None  # Also covers old pickled banks.

    def __init__(self, *, shift_decay: float = 0.65, min_reliability: float = 0.45,
                 operator_config: TransitionOperatorConfig | None = None) -> None:
        if operator_config is not None and not isinstance(operator_config, TransitionOperatorConfig):
            raise TypeError("expected TransitionOperatorConfig or None")
        self.operator_config = operator_config
        self.shift_decay = float(shift_decay)
        self.min_reliability = float(min_reliability)
        self.rules: Dict[Tuple[StateKey, int], TransitionRule] = {}
        self._by_state: Dict[StateKey, List[Tuple[StateKey, int]]] = defaultdict(list)
        self._by_effect: Dict[StateKey, Set[Tuple[StateKey, int]]] = defaultdict(set)
        self._known_states: Dict[StateKey, int] = {}
        self._id_to_state: List[StateKey] = []
        self._next_rule_num: int = 1

    def _state(self, state):
        return discrete_state(state) if self.operator_config is not None else tuple(state)

    def _action(self, action):
        return discrete_action(action) if self.operator_config is not None else int(action)

    def transition_operators(self):
        """Return current partial state -> next_state operators, one per qualified action.

        With operator_config enabled, state components must be Python integers
        or strings and actions must be Python integers. Export and execution
        are read-only. Only observe_transition updates operator evidence.
        """
        if self.operator_config is None:
            return ()
        return discrete_operators(self.rules.values(), self.operator_config)

    def register_state(self, state: StateKey) -> int:
        s = self._state(state)
        idx = self._known_states.get(s)
        if idx is None:
            idx = len(self._id_to_state)
            self._known_states[s] = idx
            self._id_to_state.append(s)
        return idx

    @property
    def num_states(self) -> int:
        return len(self._id_to_state)

    def state_of(self, idx: int) -> StateKey:
        return self._id_to_state[int(idx)]

    def observe_transition(self, state: StateKey, action: int, next_state: StateKey) -> TransitionRule:
        """Update explicit transition knowledge strictly from one real observed transition."""
        s = self._state(state)
        ns = self._state(next_state)
        a = self._action(action)
        self.register_state(s)
        self.register_state(ns)
        key = (s, a)
        rule = self.rules.get(key)
        if rule is None:
            rid = f"TR{self._next_rule_num:05d}"
            self._next_rule_num += 1
            rule = TransitionRule(
                rule_id=rid,
                state_key=s,
                action=a,
                next_counts={ns: 1.0},
                support=1.0,
                hits=1.0,
                counterexamples=0.0,
                active=True,
            )
            self.rules[key] = rule
            self._by_state[s].append(key)
            self._by_effect[ns].add(key)
            return rule

        prev_mode = rule.mode_next
        is_hit = (prev_mode == ns)
        if not is_hit and prev_mode is not None:
            # Real counterexample observed: decay stale counts cleanly so genuine regime shifts
            # (e.g., reversed actuator or blocked path) override obsolete habits quickly!
            for k_old in list(rule.next_counts.keys()):
                rule.next_counts[k_old] *= self.shift_decay
                if rule.next_counts[k_old] < 1e-3:
                    del rule.next_counts[k_old]
            rule.support = sum(rule.next_counts.values())
            rule.counterexamples += 1.0
        else:
            rule.hits += 1.0

        rule.next_counts[ns] = rule.next_counts.get(ns, 0.0) + 1.0
        rule.support = sum(rule.next_counts.values())

        new_mode = rule.mode_next
        if self.operator_config is not None:
            settle_operator(rule, prev_mode, ns, self.operator_config)
        if prev_mode != new_mode:
            if prev_mode is not None:
                self._by_effect[prev_mode].discard(key)
            if new_mode is not None:
                self._by_effect[new_mode].add(key)
        return rule

    def get_rule(self, state: StateKey, action: int) -> Optional[TransitionRule]:
        r = self.rules.get((self._state(state), self._action(action)))
        if r is not None and r.active:
            return r
        return None

    def rules_from(self, state: StateKey) -> List[TransitionRule]:
        out = []
        for k in self._by_state.get(self._state(state), ()):
            r = self.rules.get(k)
            if r is not None and r.active:
                out.append(r)
        return out

    def rules_to(self, target_state: StateKey, *, min_reliability: Optional[float] = None) -> List[TransitionRule]:
        th = self.min_reliability if min_reliability is None else float(min_reliability)
        out = []
        for k in self._by_effect.get(self._state(target_state), ()):
            r = self.rules.get(k)
            if r is not None and r.active and r.mode_next == tuple(target_state) and r.reliability >= th:
                out.append(r)
        out.sort(key=lambda r: (r.reliability, r.support), reverse=True)
        return out

    def predict_next_distribution(self, state: StateKey, action: int) -> PeerPrediction:
        """Return a standard PeerPrediction over registered discrete states."""
        n_s = max(self.num_states, 1)
        r = self.get_rule(state, action)
        if r is None or r.support <= 0.0 or not r.next_counts:
            return PeerPrediction(
                source="rule_kb",
                probs=np.full(n_s, 1.0 / n_s, dtype=np.float64),
                has_evidence=False,
                evidence_strength=0.0,
                support_count=0,
                detail={},
            )
        probs = np.full(n_s, 0.1 / n_s, dtype=np.float64)
        for ns, cnt in r.next_counts.items():
            idx = self._known_states.get(ns)
            if idx is not None and idx < n_s:
                probs[idx] += float(cnt)
        probs /= max(float(probs.sum()), 1e-12)
        return PeerPrediction(
            source="rule_kb",
            probs=probs,
            has_evidence=True,
            evidence_strength=r.reliability,
            support_count=int(round(r.support)),
            detail={"rule_id": r.rule_id, "mode_next": r.mode_next, "reliability": round(r.reliability, 4)},
        )

    def to_dict(self) -> Dict[str, Any]:
        data = {
            "shift_decay": self.shift_decay,
            "min_reliability": self.min_reliability,
            "next_rule_num": self._next_rule_num,
            "states": [list(s) for s in self._id_to_state],
            "rules": [r.to_dict() for r in self.rules.values()],
        }
        if self.operator_config is not None:
            data["operator_config"] = asdict(self.operator_config)
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TransitionRuleKB":
        options = data.get("operator_config")
        config = TransitionOperatorConfig(**options) if options is not None else None
        kb = cls(
            shift_decay=float(data.get("shift_decay", 0.65)),
            min_reliability=float(data.get("min_reliability", 0.45)),
            operator_config=config,
        )
        kb._next_rule_num = int(data.get("next_rule_num", 1))
        for st in data.get("states", ()):
            kb.register_state(tuple(st))
        for rd in data.get("rules", ()):
            if config is not None:
                discrete_state(rd["state_key"])
                discrete_action(rd["action"])
                for state in rd.get("next_counts", {}):
                    discrete_state(json.loads(state))
            r = TransitionRule.from_dict(rd)
            if config is not None and (len(r.operator_gains) > config.window or
                                       (config.qualifies(r.operator_gains) and not r.operator_epoch)):
                raise ValueError("invalid discrete operator evidence")
            key = (r.state_key, r.action)
            kb.rules[key] = r
            kb._by_state[r.state_key].append(key)
            if r.mode_next is not None:
                kb._by_effect[r.mode_next].add(key)
        return kb


@dataclass
class DemandNode:
    """An explicit backward-propagated subgoal demand synthesized from verified transition rules."""

    needed_state: StateKey
    action_to_take: Optional[int]
    expected_next: Optional[StateKey]
    steps_to_goal: int
    reliability: float
    rule_chain: Tuple[str, ...] = ()
    # Keep the exact suffix whose reliability and depth were evaluated. A
    # better path to the successor may be discovered later at a greater depth.
    successor: Optional[DemandNode] = field(default=None, repr=False, compare=False)


@dataclass
class PlanResult:
    """Transparent output of BidirectionalPeerPlanner."""

    best_action: Optional[int]
    meeting_found: bool
    meeting_state: Optional[StateKey]
    forward_steps: int
    backward_steps: int
    total_steps: int
    path_reliability: float
    value_score: float
    action_plan: List[int]
    state_plan: List[StateKey]
    rule_chain: List[str]
    demands_generated: int
    forward_nodes_expanded: int
    backward_nodes_expanded: int
    chosen_source: str


class BidirectionalPeerPlanner:
    """Goal-Backward Demand + Current-State Forward Search over Peer-Arbitrated Transitions.

    Works identically when:
      - ``neural_predictor`` is ``None`` (pure symbolic + episode bidirectional planning),
      - ``neural_predictor`` is accurate (fast tie-breaking & unexplored-branch intuition),
      - ``neural_predictor`` is stale/poisoned/swapped (``PeerEvidenceArbiter`` trusts
        verified ``TransitionRuleKB`` + ``EpisodeMemory`` based on real causal feedback!).
    """

    def __init__(
        self,
        *,
        transition_kb: Optional[TransitionRuleKB] = None,
        arbiter: Optional[PeerEvidenceArbiter] = None,
        step_cost: float = 0.08,
        goal_reward: float = 1.0,
        min_demand_reliability: float = 0.45,
        episode_decay_on_shift: bool = True,
    ) -> None:
        self.transition_kb = transition_kb if transition_kb is not None else TransitionRuleKB(min_reliability=min_demand_reliability)
        self.arbiter = arbiter if arbiter is not None else PeerEvidenceArbiter(ema_decay=0.82, min_override_evidence=0.50)
        # Recent verbatim (state, action) -> next_state episodic buffer (1-shot adaptation!)
        self._recent_ep: Dict[Tuple[StateKey, int], Tuple[StateKey, int]] = {}
        self.step_cost = float(step_cost)
        self.goal_reward = float(goal_reward)
        self.min_demand_reliability = float(min_demand_reliability)
        self.episode_decay_on_shift = bool(episode_decay_on_shift)

    def _episode_predict(self, state: StateKey, action: int) -> PeerPrediction:
        n_s = max(self.transition_kb.num_states, 1)
        rec = self._recent_ep.get((tuple(state), int(action)))
        if rec is None:
            return PeerPrediction(
                source="episode",
                probs=np.full(n_s, 1.0 / n_s, dtype=np.float64),
                has_evidence=False,
                evidence_strength=0.0,
                support_count=0,
            )
        ns, cnt = rec
        idx = self.transition_kb._known_states.get(ns)
        if idx is None or idx >= n_s:
            return PeerPrediction("episode", np.full(n_s, 1.0 / n_s, dtype=np.float64), has_evidence=False)
        probs = np.full(n_s, 0.05 / n_s, dtype=np.float64)
        probs[idx] += float(cnt)
        probs /= float(probs.sum())
        ev = float(cnt / (cnt + 0.5))
        return PeerPrediction(
            source="episode",
            probs=probs,
            has_evidence=True,
            evidence_strength=ev,
            support_count=int(cnt),
            detail={"mode_next": ns},
        )

    def predict_transition(
        self,
        state: StateKey,
        action: int,
        *,
        neural_predictor: Optional[Callable[[StateKey, int, int, Callable[[StateKey], int]], Optional[np.ndarray]]] = None,
        use_neural: bool = True,
    ) -> Tuple[Optional[StateKey], float, List[PeerPrediction], Dict[str, Any]]:
        """Peer-arbitrated next-state prediction for (state, action)."""
        s = self.transition_kb._state(state)
        a = self.transition_kb._action(action)
        n_s = self.transition_kb.num_states
        preds: List[PeerPrediction] = []

        if use_neural and neural_predictor is not None and n_s > 0:
            p_nn = neural_predictor(s, a, n_s, self.transition_kb.register_state)
            if p_nn is not None and len(p_nn) == n_s:
                preds.append(
                    PeerPrediction(
                        source="neural",
                        probs=np.asarray(p_nn, dtype=np.float64),
                        has_evidence=True,
                        evidence_strength=self.arbiter.credibility("neural"),
                        support_count=max(self.arbiter.obs_count.get("neural", 0), 1),
                    )
                )
        preds.append(self.transition_kb.predict_next_distribution(s, a))
        preds.append(self._episode_predict(s, a))

        active = [p for p in preds if p.has_evidence]
        if not active or n_s == 0:
            return None, 0.0, preds, {"chosen_source": "none"}

        probs, trace = self.arbiter.arbitrate(preds)
        best_idx = int(np.argmax(probs))
        best_prob = float(probs[best_idx])
        return self.transition_kb.state_of(best_idx), best_prob, preds, trace

    def observe_real_transition(
        self,
        state: StateKey,
        action: int,
        next_state: StateKey,
        *,
        neural_predictor: Optional[Callable[[StateKey, int, int, Callable[[StateKey], int]], Optional[np.ndarray]]] = None,
        use_neural: bool = True,
    ) -> None:
        """Observe one real transition (s, a -> s_next) and update Arbiter, RuleKB & Episode independently!"""
        s = self.transition_kb._state(state)
        ns = self.transition_kb._state(next_state)
        a = self.transition_kb._action(action)
        # Register states first so arbiter indices match
        self.transition_kb.register_state(s)
        tgt_idx = self.transition_kb.register_state(ns)

        # 1. Score each peer's causal prediction BEFORE mutating KB/Episode!
        _, _, preds, _ = self.predict_transition(s, a, neural_predictor=neural_predictor, use_neural=use_neural)
        if any(p.has_evidence for p in preds):
            self.arbiter.update_feedback(preds, tgt_idx)

        # 2. Update explicit TransitionRuleKB independently
        self.transition_kb.observe_transition(s, a, ns)

        # 3. Update recent verbatim EpisodeMemory (immediately flips if observed transition changed!)
        prev = self._recent_ep.get((s, a))
        if prev is not None and prev[0] == ns:
            self._recent_ep[(s, a)] = (ns, prev[1] + 1)
        else:
            self._recent_ep[(s, a)] = (ns, 1)

    def compute_backward_demands(
        self,
        goal_states: Iterable[StateKey],
        *,
        max_depth: int = 4,
        min_reliability: Optional[float] = None,
        available_actions: Optional[Iterable[int]] = None,
    ) -> Tuple[Dict[StateKey, DemandNode], int]:
        """Goal-Backward Demand Propagation through verified explicit TransitionRuleKB."""
        th = self.min_demand_reliability if min_reliability is None else float(min_reliability)
        allowed = None if available_actions is None else {self.transition_kb._action(a) for a in available_actions}
        demands: Dict[StateKey, DemandNode] = {}
        queue: deque[StateKey] = deque()
        for g in goal_states:
            gt = self.transition_kb._state(g)
            demands[gt] = DemandNode(
                needed_state=gt,
                action_to_take=None,
                expected_next=None,
                steps_to_goal=0,
                reliability=1.0,
                rule_chain=(),
            )
            queue.append(gt)

        expanded = 0
        while queue:
            cur = queue.popleft()
            d_cur = demands[cur]
            if d_cur.steps_to_goal >= max_depth:
                continue
            expanded += 1
            for rule in self.transition_kb.rules_to(cur, min_reliability=th):
                if allowed is not None and rule.action not in allowed:
                    continue
                pre = rule.state_key
                new_steps = d_cur.steps_to_goal + 1
                new_rel = d_cur.reliability * rule.reliability
                new_val = self.goal_reward * new_rel - self.step_cost * new_steps
                old = demands.get(pre)
                old_val = (
                    (self.goal_reward * old.reliability - self.step_cost * old.steps_to_goal)
                    if old is not None else -1e9
                )
                if new_val > old_val + 1e-9:
                    demands[pre] = DemandNode(
                        needed_state=pre,
                        action_to_take=rule.action,
                        expected_next=cur,
                        steps_to_goal=new_steps,
                        reliability=new_rel,
                        rule_chain=(rule.rule_id,) + d_cur.rule_chain,
                        successor=d_cur,
                    )
                    queue.append(pre)
        return demands, expanded

    def plan(
        self,
        current_state: StateKey,
        goal_states: Iterable[StateKey],
        available_actions: Sequence[int],
        *,
        max_forward_depth: int = 3,
        max_backward_depth: int = 3,
        beam_width: int = 16,
        pending_actions: Sequence[int] = (),
        neural_predictor: Optional[Callable[[StateKey, int, int, Callable[[StateKey], int]], Optional[np.ndarray]]] = None,
        neural_heuristic: Optional[Callable[[StateKey, int], float]] = None,
        use_neural: bool = True,
        allow_backward: bool = True,
    ) -> PlanResult:
        """Bidirectional Hierarchical Planning: Goal-Backward Demands meet Forward Search!

        When ``pending_actions`` is non-empty (action-execution lag ``L = len(pending_actions)``),
        the planner first rolls ``current_state`` forward through the already-committed
        in-flight actions using its own learned transition rules to obtain ``s_eff = s_{t+L}``
        — the exact future state where the newly chosen action will actually take effect!
        """
        s0 = self.transition_kb._state(current_state)
        pending_known = True
        for a_pend in pending_actions:
            ns_p, pr_p, _, _ = self.predict_transition(
                s0, a_pend, neural_predictor=neural_predictor, use_neural=use_neural,
            )
            if ns_p is None or pr_p <= 1e-4:
                # The effective state is unknown. Do not claim a verified plan
                # from a partially rolled-out prefix of the committed actions.
                pending_known = False
                break
            s0 = ns_p
        goals = {self.transition_kb._state(g) for g in goal_states}
        actions = [self.transition_kb._action(a) for a in available_actions]

        # 1. Backward Demand Pass from Goals
        can_search = bool(actions) and pending_known
        if not can_search:
            demands, back_exp = {}, 0
        elif allow_backward and max_backward_depth > 0:
            demands, back_exp = self.compute_backward_demands(
                goals, max_depth=max_backward_depth, available_actions=actions,
            )
        else:
            demands = {
                g: DemandNode(g, None, None, 0, 1.0, ())
                for g in goals
            }
            back_exp = 0

        best_plan: Optional[PlanResult] = None

        def _consider_meeting(
            fwd_states: List[StateKey],
            fwd_actions: List[int],
            fwd_rules: List[str],
            fwd_rel: float,
            chosen_src: str,
        ) -> None:
            nonlocal best_plan
            meet_s = fwd_states[-1]
            d_node = demands.get(meet_s)
            if d_node is None:
                return
            # Reconstruct backward suffix from demand chain
            full_actions = list(fwd_actions)
            full_states = list(fwd_states)
            dn = d_node
            seen_b = set(full_states)
            while dn.action_to_take is not None:
                if dn.successor is None or dn.expected_next in seen_b:
                    return
                full_actions.append(dn.action_to_take)
                dn = dn.successor
                full_states.append(dn.needed_state)
                seen_b.add(dn.needed_state)
            if not full_actions or full_states[-1] not in goals:
                return
            tot_steps = len(full_actions)
            tot_rel = fwd_rel * d_node.reliability
            val = self.goal_reward * tot_rel - self.step_cost * tot_steps
            if best_plan is None or val > best_plan.value_score + 1e-9:
                best_plan = PlanResult(
                    best_action=full_actions[0],
                    meeting_found=True,
                    meeting_state=meet_s,
                    forward_steps=len(fwd_actions),
                    backward_steps=d_node.steps_to_goal,
                    total_steps=tot_steps,
                    path_reliability=round(tot_rel, 5),
                    value_score=round(val, 5),
                    action_plan=full_actions,
                    state_plan=full_states,
                    rule_chain=list(fwd_rules) + list(d_node.rule_chain),
                    demands_generated=len(demands),
                    forward_nodes_expanded=0,  # Final work count set after beam search.
                    backward_nodes_expanded=back_exp,
                    chosen_source=chosen_src,
                )

        # Direct demand hit at s0 (0 forward steps needed!)
        if s0 in demands and demands[s0].action_to_take is not None:
            _consider_meeting([s0], [], [], 1.0, "backward_demand")

        # 2. Forward Beam Search from s0 using Peer-Arbitrated Transitions
        # Frontier item: (priority, state, actions, states, rules, reliability, first_source)
        frontier: List[Tuple[float, StateKey, List[int], List[StateKey], List[str], float, str]] = [
            (0.0, s0, [], [s0], [], 1.0, "none")
        ]
        visited_best_rel: Dict[StateKey, float] = {s0: 1.0}
        fwd_exp = 0

        for depth in range(1, max_forward_depth + 1 if can_search else 1):
            next_frontier: List[Tuple[float, StateKey, List[int], List[StateKey], List[str], float, str]] = []
            for _, cur_s, path_a, path_s, path_r, cur_rel, first_src in frontier:
                fwd_exp += 1
                for a in actions:
                    ns, prob, _, trace = self.predict_transition(
                        cur_s, a, neural_predictor=neural_predictor, use_neural=use_neural,
                    )
                    if ns is None or prob <= 1e-4:
                        continue
                    if ns in path_s and ns not in goals:
                        continue  # Avoid useless non-goal cycles, while allowing goal-maintenance actions!
                    new_rel = cur_rel * prob
                    if new_rel <= visited_best_rel.get(ns, 0.0) * 0.999 and ns not in demands:
                        continue
                    src_tag = trace.get("chosen_source", "peer") if depth == 1 else first_src
                    r_obj = self.transition_kb.get_rule(cur_s, a)
                    r_tag = r_obj.rule_id if r_obj is not None else f"{src_tag}:a={a}"
                    new_a = path_a + [a]
                    new_s = path_s + [ns]
                    new_r = path_r + [r_tag]

                    if ns in demands:
                        _consider_meeting(new_s, new_a, new_r, new_rel, src_tag)
                    else:
                        visited_best_rel[ns] = max(visited_best_rel.get(ns, 0.0), new_rel)
                        # Neural heuristic ONLY guides beam ordering of non-meeting frontier nodes
                        h_bonus = 0.0
                        if use_neural and neural_heuristic is not None:
                            h_bonus = 0.15 * float(neural_heuristic(ns, a))
                        prio = new_rel - self.step_cost * depth + h_bonus
                        next_frontier.append((prio, ns, new_a, new_s, new_r, new_rel, src_tag))

            if not next_frontier:
                break
            next_frontier.sort(key=lambda item: item[0], reverse=True)
            frontier = next_frontier[:beam_width]

        if best_plan is not None:
            best_plan.forward_nodes_expanded = fwd_exp
            return best_plan

        # Fallback if no complete meeting path exists yet: pick highest-heuristic or first feasible action
        fallback_a = actions[0] if actions else None
        if use_neural and neural_heuristic is not None and actions:
            fallback_a = max(actions, key=lambda a: float(neural_heuristic(s0, a)))
        return PlanResult(
            best_action=fallback_a,
            meeting_found=False,
            meeting_state=None,
            forward_steps=0,
            backward_steps=0,
            total_steps=0,
            path_reliability=0.0,
            value_score=-1.0,
            action_plan=[fallback_a] if fallback_a is not None else [],
            state_plan=[s0],
            rule_chain=[],
            demands_generated=len(demands),
            forward_nodes_expanded=fwd_exp,
            backward_nodes_expanded=back_exp,
            chosen_source="fallback",
        )

    def operators_for_plan(self, plan: PlanResult):
        """Resolve a completed plan to reusable operators without awarding credit.

        A plan can depend on episodic predictions or a previous transition
        mode. Require every step to agree with today's qualified tables.
        """
        if (not plan.meeting_found or not plan.action_plan
                or len(plan.state_plan) != len(plan.action_plan) + 1):
            return ()
        available = {op.metadata["action"]: op for op in self.transition_kb.transition_operators()}
        if not available:
            return ()
        operators = []
        for state, action, successor in zip(plan.state_plan, plan.action_plan, plan.state_plan[1:]):
            op = available.get(discrete_action(action))
            if op is None:
                return ()
            result = op.apply(RuleBinding({"state": state}), None)
            if not result.success or result.bindings.get("next_state") != discrete_state(successor):
                return ()
            operators.append(op)
        return tuple(operators)

    def export_knowledge_json(self) -> str:
        """Serialize ONLY neural-independent planning knowledge (TransitionRuleKB + Arbiter)."""
        return json.dumps(
            {
                "transition_kb": self.transition_kb.to_dict(),
                "arbiter": self.arbiter.to_dict(),
                "step_cost": self.step_cost,
                "goal_reward": self.goal_reward,
                "min_demand_reliability": self.min_demand_reliability,
            },
            ensure_ascii=False,
        )

    @classmethod
    def from_knowledge_json(cls, raw_json: str) -> "BidirectionalPeerPlanner":
        data = json.loads(raw_json)
        return cls(
            transition_kb=TransitionRuleKB.from_dict(data["transition_kb"]),
            arbiter=PeerEvidenceArbiter.from_dict(data["arbiter"]),
            step_cost=float(data.get("step_cost", 0.08)),
            goal_reward=float(data.get("goal_reward", 1.0)),
            min_demand_reliability=float(data.get("min_demand_reliability", 0.45)),
        )
