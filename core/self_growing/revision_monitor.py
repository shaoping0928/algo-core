"""v3.8 Self-Monitored Local Revision & Proposal-Experience Feedback Channel.

Bridges the lean v2 learning & self-monitoring kernel (``AttentionSignals``,
``InternalTransitions``, ``LocalTransitionLearner``, ``NodeBank``) directly into v3's
``SelfGrowingRuntime`` and ``local_revision.local_edits``:

  1. **Passive Attention Screening** (v2 ``AttentionSignals``):
     Tracks scalar motion, surprise, and frequency shifts across committed observations
     (strictly read-only on preview; advances only on settled facts).
  2. **Proposal-Process Self-Monitoring** (v2 ``InternalTransitions``, prefix ``rev``):
     Observes every committed local revision attempt (edit kind, operator, before/after
     error, trial fraction) on the host ``NodeBank`` and learns local transition effects.
  3. **Royalty-Driven Candidate Prioritization**:
     Routes cross-round Royalty Credit from ``ProvenanceLedger`` back to the exact
     ``(edit_kind, op_name)`` that earned it, dynamically reordering future ``local_edits``
     so effective local revisions are found in far fewer trials.
"""
from __future__ import annotations

from collections import defaultdict
from math import asinh, isfinite
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from core.arch.attention_signals import AttentionSignals
from core.arch.internal_transitions import InternalTransitions
from core.arch.loop import SystemConfig
from core.arch.nodes import NodeBank
from core.arch.provenance import OperationRef
from core.arch.types import State

from .local_revision import Edit, local_edits
from .operators import AtomicOp, ExprNode

EDIT_KINDS: Tuple[str, ...] = ("rebind", "bypass", "operator", "extend")
_REV_FIELDS: Tuple[str, ...] = ("bias", "anchor_depth", "err_before", "err_after", "attn_hit", "trials_frac")
_REV_CONTEXT: Tuple[str, ...] = ("anchor_depth", "err_before", "err_after", "trials", "accepted")


def _edit_op_name(edit: Edit) -> str:
    if edit.after.kind == "call":
        return str(edit.after.value)
    return edit.kind


def _edit_touched_vars(edit: Edit) -> Tuple[str, ...]:
    return edit.after.referenced_vars()


class RevisionMonitor:
    """Self-monitoring & experience-guided prioritization layer for local rule revisions."""

    def __init__(self, bank: NodeBank, obs_names: Sequence[str], *, attn_width: int = 8) -> None:
        self.obs_names: Tuple[str, ...] = tuple(obs_names)
        self.attention = AttentionSignals(capacity=max(len(self.obs_names) * 4, 64), width=max(int(attn_width), 2))
        self.transitions = InternalTransitions(
            bank,
            SystemConfig(),
            prefix="rev",
            fields=_REV_FIELDS,
            actions=EDIT_KINDS,
            proposals=EDIT_KINDS,
            context=_REV_CONTEXT,
        )
        self._has_observed: bool = False
        self._last_attn_names: Tuple[str, ...] = ()
        self._last_attn_scores: Dict[str, float] = {}

        # Empirical edit-kind & (edit_kind, op_name) utility fed by real costs + cross-round royalties
        self.kind_value: Dict[str, float] = defaultdict(float)
        self.kind_counts: Dict[str, int] = defaultdict(int)
        self.kind_op_value: Dict[Tuple[str, str], float] = defaultdict(float)
        self.kind_op_wins: Dict[Tuple[str, str], int] = defaultdict(int)
        self._origin_to_edit: Dict[OperationRef, Tuple[str, str]] = {}
        self.total_revisions_run: int = 0
        self.total_revisions_accepted: int = 0

    def observe_committed_fact(
        self,
        obs_map: Mapping[str, float],
        *,
        formal_pred: Optional[float] = None,
        actual_y: Optional[float] = None,
        regime_reset: bool = False,
    ) -> Tuple[str, ...]:
        """Advance passive v2 AttentionSignals strictly on a committed fact."""
        clean: Dict[str, float] = {}
        for nm in self.obs_names:
            v = obs_map.get(nm)
            if v is not None and isfinite(float(v)):
                clean[nm] = float(v)
        preds: Dict[str, float] = {}
        if actual_y is not None and isfinite(float(actual_y)):
            clean["__target__"] = float(actual_y)
            if formal_pred is not None and isfinite(float(formal_pred)):
                preds["__target__"] = float(formal_pred)
        if not clean:
            return ()

        start = (not self._has_observed) or bool(regime_reset)
        noms = self.attention.preview(clean, predictions=preds, start=start)
        self.attention.observe(clean, predictions=preds, start=start)
        self._has_observed = True

        names: List[str] = []
        scores: Dict[str, float] = {}
        for item in noms:
            nm = str(item["name"])
            if nm != "__target__" and nm in obs_map:
                names.append(nm)
                scores[nm] = float(item["strength"])
        self._last_attn_names = tuple(names)
        self._last_attn_scores = scores
        return self._last_attn_names

    @property
    def recent_attention_names(self) -> Tuple[str, ...]:
        return self._last_attn_names

    def attention_score(self, name: str) -> float:
        return float(self._last_attn_scores.get(name, 0.0))

    def prioritize_edits(
        self,
        anchor_expr: ExprNode,
        focus_names: Sequence[str],
        atomics: Mapping[str, AtomicOp],
        *,
        var_scores: Optional[Mapping[str, float]] = None,
        limit: int = 48,
    ) -> List[Edit]:
        """Generate local edits around ``anchor_expr`` and order them by learned revision experience + attention."""
        # Restrict atomic ops to numeric transform/aggregate ops relevant to continuous prediction
        numeric_ops = {
            k: v for k, v in atomics.items() if k in ("add", "sub", "mul", "neg", "abs", "sq", "max2", "min2")
        }
        raw = list(local_edits(anchor_expr, focus_names, numeric_ops))
        if not raw:
            return []

        anchor_vars = set(anchor_expr.referenced_vars())
        vscores = var_scores or {}
        scored: List[Tuple[float, int, Edit]] = []
        for idx, ed in enumerate(raw):
            op_nm = _edit_op_name(ed)
            # 1. Empirical experience prior from committed revisions & cross-round Royalty Credit
            kv = self.kind_value.get(ed.kind, 0.0)
            kov = self.kind_op_value.get((ed.kind, op_nm), 0.0)
            exp_prior = 0.6 * asinh(kv) + 0.8 * asinh(kov)
            # 2. Mild preference for compact edits when experience is tied
            if self.kind_counts.get(ed.kind, 0) == 0:
                exp_prior += 0.15
            # 3. Attention + residual salience of newly introduced/rebound variables
            new_vars = [v for v in _edit_touched_vars(ed) if v not in anchor_vars]
            sal = 0.0
            for v in new_vars:
                sal = max(sal, float(vscores.get(v, 0.0)) + 0.25 * self.attention_score(v))
            # 4. Slight simplicity tie-breaker
            size_pen = 0.02 * ed.expression.size()
            total = exp_prior + 1.5 * sal - size_pen
            scored.append((total, idx, ed))

        scored.sort(key=lambda x: (-x[0], x[1]))
        return [ed for _, _, ed in scored[: max(int(limit), 1)]]

    def record_revision(
        self,
        state: State,
        *,
        edit_kind: str,
        op_name: str,
        anchor_depth: int,
        err_before: float,
        err_after: float,
        trials_used: int,
        budget: int,
        accepted: bool,
        immediate_net: float,
        attn_hit: bool,
        origin_ref: Optional[OperationRef] = None,
    ) -> Dict[str, Any]:
        """Commit one self-monitoring internal transition frame on ``rev.*`` and update empirical priors."""
        self.total_revisions_run += 1
        if accepted:
            self.total_revisions_accepted += 1
        action = edit_kind if edit_kind in EDIT_KINDS else "extend"
        trials_frac = min(float(trials_used) / max(float(budget), 1.0), 1.0)

        frame = self.transitions.frame(state)
        frame.begin(
            {
                "bias": 1.0,
                "anchor_depth": asinh(float(anchor_depth)),
                "err_before": asinh(max(float(err_before), 0.0)),
                "err_after": asinh(max(float(err_before), 0.0)),
                "attn_hit": 1.0 if attn_hit else 0.0,
                "trials_frac": 0.0,
            },
            action=action,
            proposal=action,
            review=False,
            shadow=False,
            expected=float(max(err_before - err_after, 0.0)),
            reason="local_revision",
            context={
                "anchor_depth": float(anchor_depth),
                "err_before": float(err_before),
                "err_after": float(err_after),
                "trials": float(trials_used),
                "accepted": 1.0 if accepted else 0.0,
            },
        )
        frame.finish(
            {
                "bias": 1.0,
                "anchor_depth": asinh(float(anchor_depth)),
                "err_before": asinh(max(float(err_before), 0.0)),
                "err_after": asinh(max(float(err_after), 0.0)),
                "attn_hit": 1.0 if attn_hit else 0.0,
                "trials_frac": trials_frac,
            }
        )
        rec = self.transitions.advance(frame)

        # Update empirical value with immediate cost/gain
        c = self.kind_counts[action]
        old = self.kind_value[action]
        self.kind_value[action] = immediate_net if c == 0 else (0.75 * old + 0.25 * immediate_net)
        self.kind_counts[action] = c + 1
        ko = (action, op_name)
        old_ko = self.kind_op_value[ko]
        self.kind_op_value[ko] = immediate_net if old_ko == 0.0 else (0.75 * old_ko + 0.25 * immediate_net)
        if accepted:
            self.kind_op_wins[ko] += 1
        if origin_ref is not None:
            self._origin_to_edit[origin_ref] = ko
        return rec if rec is not None else {}

    def apply_royalties(self, royalties: Sequence[Tuple[OperationRef, float]]) -> None:
        """Back-propagate real cross-round Royalty Credit to the exact (edit_kind, op_name) that earned it!"""
        for oref, share in royalties:
            if share <= 0.0:
                continue
            ko = self._origin_to_edit.get(oref)
            if ko is None:
                continue
            kind, op_name = ko
            self.kind_value[kind] = self.kind_value.get(kind, 0.0) + float(share)
            self.kind_op_value[ko] = self.kind_op_value.get(ko, 0.0) + float(share)
