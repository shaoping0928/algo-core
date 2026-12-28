"""Bounded, private rehearsal of subexpressions for the V4 graph editor.

Excitation buys computation only. A rehearsal has no graph id, prediction
authority or label of its own. The editor can compile a whole expression as
one Tape, then the usual independent shadow test decides its fate.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Optional

import numpy as np

from core.arch.provenance import OperationRef

from ..operators import ExprNode
from .graph import GraphNode
from .growth import meet
from .kernel import UnifiedKernel


@dataclass(frozen=True)
class ActivityConfig:
    """Limits apply per target, with a separate random stream from the edit scheduler."""

    capacity: int = 32
    trial_budget: int = 72
    rounds: int = 2
    decay: float = 0.96
    exploration: float = 0.15
    independent_growth: bool = False
    adaptive_history: bool = False

    def __post_init__(self) -> None:
        counts = (self.capacity, self.trial_budget, self.rounds)
        if any(type(n) is not int or n < 1 for n in counts) or self.rounds > self.trial_budget:
            raise ValueError("positive integer limits required, rounds cannot exceed trial_budget")
        if not 0 < self.decay < 1 or not 0 <= self.exploration <= 1:
            raise ValueError("decay must be in (0, 1) and exploration in [0, 1]")


@dataclass
class _Site:
    expr: ExprNode
    excitation: float = 0.0
    credit: float = 0.0
    effort: float = 0.0

    @property
    def plasticity(self) -> float:
        # Repeatedly expanding the same branch has diminishing priority.
        return 1.0 / (1.0 + self.effort + max(self.credit, 0.0))

    @property
    def priority(self) -> float:
        return self.excitation * (0.5 + 0.5 * self.plasticity) + self.credit


def _unit_rows(x: np.ndarray) -> np.ndarray:
    centered = x - x.mean(axis=1, keepdims=True)
    return centered / np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-10)


class ActivityField:
    """Transient expression graph. Only immutable expressions and scalars survive a search."""

    def __init__(self, config: ActivityConfig, seed: int = 0) -> None:
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.sites: dict[str, dict[tuple, _Site]] = {}
        self.unconfirmed: dict[str, float] = {}
        self.match_allowance: dict[str, float] = {}
        # At most the kernel's shadow quota. Rejections leave the graph before
        # the agent receives the outcome, so keep the exact node until then.
        self.pending: dict[str, tuple[GraphNode, OperationRef]] = {}
        self.searches = self.trials = self.recalled = self.expired = 0
        self.accepted = self.rejected = 0
        self.contexts = self.associations = self.transferred = self.match_searches = 0

    def _trim(self, pool: dict[tuple, _Site]) -> None:
        excess = len(pool) - self.config.capacity
        if excess > 0:
            for key in sorted(pool, key=lambda k: pool[k].priority)[:excess]:
                del pool[key]
            self.expired += excess

    def advance(self, port: str) -> None:
        """Age on observations of this target, never on reads or unrelated labels."""
        if port in self.unconfirmed:
            self.unconfirmed[port] *= self.config.decay
        pool = self.sites.get(port, {})
        for key, site in list(pool.items()):
            site.excitation *= self.config.decay
            site.effort *= self.config.decay
            site.credit *= self.config.decay ** 0.25
            if site.excitation + abs(site.credit) < 0.01:
                del pool[key]
                self.expired += 1

    def feedback(self, nid: str, accepted: bool, kernel: UnifiedKernel) -> None:
        """Distribute one real F4 outcome over the winning Tape's exact expression DAG."""
        issued = self.pending.pop(nid, None)
        if issued is None:
            return
        node, search_ref = issued
        # A packed Tape no longer has the original expression's external
        # dependencies. Never pay obsolete paths or unavailable predictions.
        if node.expr_tree is None or not node.shadow_trials:
            return
        pool = self.sites.setdefault(node.target_port, {})
        # No positive reward for an unconfirmed win, no fabricated losses for mere uncertainty.
        scale = max(node.shadow_ref_err_sum + node.shadow_err_sum, 1e-8)
        gain = max(-1.0, min(1.0, node.shadow_util_gain_sum / scale))
        if accepted:
            self.accepted += 1
            self.unconfirmed.pop(node.target_port, None)
        else:
            self.rejected += 1
            gain = min(gain, 0.0)
        kernel.ledger.record(
            kernel.step_clock - 1, "edit", "activity_feedback", target=nid,
            parents=(search_ref, node.origin_ref), status="accepted" if accepted else "rejected",
            details={"gain": gain, "trials": node.shadow_trials},
        )
        if gain == 0.0:
            return
        # Breadth-first traversal credits shared subexpressions once at their shortest distance.
        queue = [(node.expr_tree, gain)]
        seen = set()
        for expr, share in queue:
            key = expr.canonical_key()
            if key in seen or expr.kind == "const":
                continue
            seen.add(key)
            if share > 0 or key in pool:
                site = pool.setdefault(key, _Site(expr))
                site.credit = max(-1.0, min(1.0, site.credit + share))
                # A useful outcome reactivates its entire trace, even if a
                # constituent was displaced during the shadow window.
                site.excitation = max(site.excitation, gain)
            for child in expr.args:
                queue.append((child, share * kernel.config.royalty_share))
        self._trim(pool)

    def _shared_sites(self, port: str, mat: Mapping[str, np.ndarray], kernel: UnifiedKernel):
        """Read private computations, never the measured outputs of other ports."""
        for owner, pool in self.sites.items():
            if owner != port:
                for site in pool.values():
                    if site.credit > 0. and site.expr.kind == "call":
                        yield owner, site
        # The transient pool may have forgotten a useful constituent, even
        # though its parent is still paying for itself on real predictions.
        # Unpack only readable, used, consolidated programs. The view lives
        # for this edit and carries no local credit in the receiving port.
        for name in mat:
            node = kernel.graph.nodes.get(name)
            if (node is None or node.target_port == port or node.stateful
                    or node.status != "consolidated" or node.expr_tree is None
                    or sum(node.live_window_gains) <= 0.):
                continue
            stack = list(node.expr_tree.args)
            while stack:
                expr = stack.pop()
                if expr.kind == "call":
                    yield node.target_port, _Site(expr, excitation=1.)
                    stack.extend(expr.args)

    def expand(
        self,
        port: str,
        seeds: Mapping[ExprNode, np.ndarray],
        mat: Mapping[str, np.ndarray],
        target: np.ndarray,
        residual: np.ndarray,
        evaluate: Callable[[ExprNode, Mapping[str, np.ndarray]], Optional[np.ndarray]],
        kernel: UnifiedKernel,
    ) -> tuple[list[tuple[ExprNode, np.ndarray]], Optional[OperationRef]]:
        """Expand a bounded frontier using the fit slice only. No validation data here."""
        pool = self.sites.setdefault(port, {})
        cfg = self.config
        # Spending without a confirmed return reduces the next allocation. Idle
        # periods restore it, so an unproductive port can still discover a change.
        debt = self.unconfirmed.get(port, 0.0)
        budget = max(cfg.rounds, int(cfg.trial_budget / np.sqrt(1.0 + debt)))
        raw = [e for e in seeds if e.kind == "var"]
        if not raw or not seeds:
            return [], None
        values = {e.canonical_key(): (e, arr) for e, arr in seeds.items()}
        raw_arrs = np.stack([seeds[e] for e in raw])
        # Remove the strongest linear input contribution to expose unexplained variation.
        inputs = _unit_rows(raw_arrs)
        corr = inputs @ (target - target.mean())
        order = np.argsort(-np.abs(corr), kind="stable")
        rest = target - corr[order[0]] * inputs[order[0]]
        signals = _unit_rows(np.stack([target, residual, np.abs(residual), rest]))
        added: list[tuple[ExprNode, np.ndarray]] = []
        attempted = set(values)
        # Semantic feature deduplication: reject syntactically bloated equivalent forms
        # like sub(add(E, x), x) before they enter the working set or site pool.
        seed_keys = list(values)
        seen_unit = _unit_rows(np.stack([values[k][1] for k in seed_keys]))
        seen_sizes = [values[k][0].size() for k in seed_keys]
        trials = 0

        def attempt(expr: ExprNode) -> None:
            nonlocal trials, seen_unit
            sz = expr.size()
            if sz > 15 or expr.depth() > 5:
                return
            key = expr.canonical_key()
            if key in attempted:
                return
            attempted.add(key)
            trials += 1
            arr = evaluate(expr, mat)
            if arr is None:
                return
            u_vec = _unit_rows(arr[None, :])[0]
            sims = np.abs(seen_unit @ u_vec)
            if sims.size and float(np.max(sims)) >= 0.9999:
                best_j = int(np.argmax(sims))
                if seen_sizes[best_j] <= sz:
                    return
            seen_unit = np.vstack((seen_unit, u_vec[None, :]))
            seen_sizes.append(sz)
            values[key] = (expr, arr)
            added.append((expr, arr))

        # A verified constituent can be recomputed for another port, even
        # when the output of the whole old rule would be a poor predictor.
        sources = [(port, s) for s in pool.values()]
        if cfg.independent_growth:
            sources.extend(self._shared_sites(port, mat, kernel))
        # Recompute on this window. A disappeared or now forbidden input blocks replay.
        for owner, site in sorted(sources, key=lambda item: -item[1].priority):
            if trials >= budget // 4:
                break
            if site.expr.kind == "call" and all(v in mat for v in site.expr.referenced_vars()):
                before = len(added)
                attempt(site.expr)
                self.transferred += int(owner != port and len(added) > before)
        self.recalled += len(added)
        contexts = features = 0
        route = set()
        allowance = 0.
        if cfg.independent_growth:
            # Accumulate fractions instead of retiring an unproductive port.
            # Acceptance resets debt. Even repeated misses leave occasional
            # searches, without spending on a matrix match at every edit.
            allowance = self.match_allowance.get(port, 0.) + 1. / (1. + debt)
            self.match_allowance[port] = allowance % 1.
        if allowance >= 1.:
            # A sketch may direct part of the existing trial budget. Materialize
            # every intermediate through the normal evaluator before calibration.
            matches, contexts, features = meet(values, target, budget-trials, cfg.rounds)
            self.match_searches += int(contexts > 0)
            self.contexts += contexts
            self.associations += contexts * features
            limit = budget // 2
            for match in matches:
                for part in match.steps():
                    if trials >= limit:
                        break
                    attempt(part)
                    if part.canonical_key() in values:
                        route.add(part.canonical_key())
                if trials >= limit:
                    break
        expanded: set[tuple] = set()
        unit = np.empty((0, len(target)))
        strength = np.empty(0)
        scored = 0
        # Score the final children too, so even a single round can seed the next search.
        for depth in range(cfg.rounds + 1):
            keys = list(values)
            # Each distinct expression is scored and billed only once per search.
            if len(keys) > scored:
                arrays = np.stack([values[k][1] for k in keys[scored:]])
                new_unit = _unit_rows(arrays)
                magnitude = _unit_rows(np.abs(arrays))
                has_active_residual = float(np.std(residual)) < 0.85 * max(float(np.std(target)), 1e-8)
                if has_active_residual:
                    # Focus excitation on unexplained residual once active nodes explain part of target!
                    overlap_res = np.maximum(
                        np.abs(new_unit @ signals[1:3].T),
                        np.abs(magnitude @ signals[1:3].T),
                    ).max(axis=1)
                    overlap_tgt = 0.50 * np.maximum(
                        np.abs(new_unit @ signals[0]),
                        np.abs(magnitude @ signals[0]),
                    )
                    base_st = np.maximum(overlap_res, overlap_tgt)
                else:
                    overlap = np.maximum(np.abs(new_unit @ signals.T), np.abs(magnitude @ signals.T))
                    base_st = overlap.max(axis=1)
                # Multiplicative modulation potential: max_v max(|corr(u*v, sig)|, |corr(|u|*v, sig)|)
                prod_all = arrays[:, None, :] * raw_arrs[None, :, :]
                m_cnt, d_cnt, n_cnt = prod_all.shape
                prod_u = _unit_rows(prod_all.reshape(m_cnt * d_cnt, n_cnt))
                abs_prod_all = np.abs(arrays)[:, None, :] * raw_arrs[None, :, :]
                abs_prod_u = _unit_rows(abs_prod_all.reshape(m_cnt * d_cnt, n_cnt))
                mul_sig = np.maximum(
                    np.maximum(np.abs(prod_u @ signals[0]), np.abs(prod_u @ signals[1])),
                    np.maximum(np.abs(abs_prod_u @ signals[0]), np.abs(abs_prod_u @ signals[1])),
                ).reshape(m_cnt, d_cnt)
                is_call = np.asarray([values[k][0].kind == "call" for k in keys[scored:]], dtype=np.float64)
                st_batch = np.maximum(base_st, 0.85 * mul_sig.max(axis=1) * is_call)
                unit = np.concatenate((unit, new_unit))
                strength = np.concatenate((strength, st_batch))
            for i in range(scored, len(keys)):
                key = keys[i]
                expr = values[key][0]
                site = pool.setdefault(key, _Site(expr))
                parent = max((pool[k].excitation for k in (a.canonical_key() for a in expr.args)
                              if k in pool), default=0.0)
                site.excitation = max(0.75 * site.excitation, float(strength[i]) + 0.10 * parent)
                if key in route:
                    # Temporary attention only. Credit still requires fresh
                    # outcomes of a registered shadow in feedback().
                    site.excitation = max(site.excitation, 1.0)
            scored = len(keys)
            if depth == cfg.rounds:
                break
            frontier = [i for i, key in enumerate(keys)
                        if key not in expanded and values[key][0].kind == "call" and strength[i] > 0]
            frontier.sort(key=lambda i: -pool[keys[i]].priority)
            limit = budget * (depth + 1) // cfg.rounds
            while frontier and trials < limit:
                pick = int(self.rng.integers(len(frontier))) if self.rng.random() < cfg.exploration else 0
                i = frontier.pop(pick)
                # Lateral inhibition: suppress near-identical feature clusters so diverse parents expand
                frontier = [j for j in frontier if abs(unit[j] @ unit[i]) < 0.97]
                key = keys[i]
                expanded.add(key)
                site = pool[key]
                site.effort += 1
                u = site.expr
                u_arr = values[key][1]
                children = [ExprNode("call", op, (u,)) for op in ("sq", "abs")]

                # 1. Targeted additive partners (max 2 distinct partners, add/sub only -> ~6 children total per parent)
                rem_tgt = signals[0] - (unit[i] @ signals[0]) * unit[i]
                p_tgt = values[keys[int(np.argmax(np.abs(unit @ rem_tgt)))]][0]
                rem_res = signals[1] - (unit[i] @ signals[1]) * unit[i]
                p_res = values[keys[int(np.argmax(np.abs(unit @ rem_res)))]][0]
                partners: list[ExprNode] = []
                for p_cand in (p_tgt, p_res, raw[order[0]]):
                    if all(p_cand.canonical_key() != ex.canonical_key() for ex in partners):
                        partners.append(p_cand)
                    if len(partners) >= 2:
                        break
                for v in partners:
                    children.extend(ExprNode("call", op, (u, v)) for op in ("add", "sub"))
                children.append(ExprNode("call", "mul", (u, raw[order[0]])))

                # 2. General multiplicative modulation + co-factor partners
                prod_unit = _unit_rows(u_arr[None, :] * raw_arrs)
                mul_scores = np.maximum(
                    np.abs(prod_unit @ signals[0]),
                    np.abs(prod_unit @ signals[1]),
                )
                best_m = int(np.argmax(mul_scores))
                parent_tgt_corr = float(abs(unit[i] @ signals[0]))
                if float(mul_scores[best_m]) > max(0.20, parent_tgt_corr + 0.08):
                    m_expr = raw[best_m]
                    children.append(ExprNode("call", "mul", (u, m_expr)))
                    if len(raw) > 1:
                        uv_unit = prod_unit[best_m]
                        rem_uv = signals[0] - (uv_unit @ signals[0]) * uv_unit
                        cof_arrs = raw_arrs[best_m][None, :] * raw_arrs
                        cof_unit = _unit_rows(cof_arrs)
                        cof_scores = np.abs(cof_unit @ rem_uv)
                        cof_scores[best_m] = -1.0
                        best_w = int(np.argmax(cof_scores))
                        if float(cof_scores[best_w]) > 0.25:
                            w_expr = raw[best_w]
                            children.append(ExprNode("call", "add", (u, w_expr)))
                            children.append(ExprNode("call", "sub", (u, w_expr)))

                for child in children:
                    if trials >= limit:
                        break
                    attempt(child)
        # Cluster-deduplicate pool before capacity trimming
        if len(values) > 0:
            key_to_unit = {keys[idx]: unit[idx] for idx in range(len(keys))}
            kept_vecs: list[np.ndarray] = []
            for sk in sorted(pool, key=lambda k: (-pool[k].priority, pool[k].expr.size())):
                uv = key_to_unit.get(sk)
                if uv is None:
                    continue
                if kept_vecs and float(np.max(np.abs(np.stack(kept_vecs) @ uv))) >= 0.985:
                    del pool[sk]
                    self.expired += 1
                else:
                    kept_vecs.append(uv)
        self._trim(pool)
        self.unconfirmed[port] = debt + trials / cfg.trial_budget
        self.trials += trials
        self.searches += 1
        search_ref = kernel.charge_cost(
            trials * kernel.config.trial_cost + (scored + contexts + features) * kernel.config.tape_step_cost,
            phase="edit", kind="activity", target=port,
            details={"budget": budget, "trials": trials, "scored": scored, "expanded": len(expanded),
                     "contexts": contexts, "associations": contexts * features, "route": len(route)},
        )
        return added, search_ref

    def summary(self) -> dict:
        return {
            "searches": self.searches, "trials": self.trials, "recalled": self.recalled,
            "expired": self.expired, "accepted": self.accepted, "rejected": self.rejected,
            "contexts": self.contexts, "associations": self.associations, "transferred": self.transferred,
            "match_searches": self.match_searches,
            "pending": list(self.pending),
            "sites": {port: [
                {"expr": s.expr.format(), "excitation": s.excitation, "credit": s.credit,
                 "plasticity": s.plasticity}
                for s in sorted(pool.values(), key=lambda s: -s.priority)
            ] for port, pool in self.sites.items()},
        }
