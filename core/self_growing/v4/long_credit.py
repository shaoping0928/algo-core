"""Delayed receipts for the methods which produce deployed predictions.

The editor receives one bounded estimate of signed marginal utility per
discovery. Its original think window owns the same evidence, less its own
edit bill. Neither the promotion nor later windows can spend it again.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from math import isfinite

from .origin_credit import _version


@dataclass
class _Trial:
    action: str
    port: str
    version: list
    horizon: int
    observed: int = 0
    uses: int = 0
    gain: float = 0.
    scale: float = 0.

    def record(self, reference, actual, fee):
        net = reference - actual - fee
        scale = reference + actual + abs(fee)
        if not isfinite(self.gain + net) or not isfinite(self.scale + scale):
            return
        self.uses += 1
        self.gain += net
        self.scale += scale

    def effect(self):
        # Discount rare use by the fraction of the deployment window served.
        return (self.gain / self.scale) * (self.uses / self.horizon) if self.scale else 0.


@dataclass
class _Window:
    key: int
    sources: list[str]
    value: float
    remaining: int


class LongCreditBook:
    """Per-graph attribution. Only completed lessons enter the shared core."""

    def __init__(self):
        self.pending = {}
        self.windows = {}
        self.values = {}
        self.stats = Counter()
        self.tested_ports = set()

    def summary(self):
        return dict(dict.fromkeys(("promoted", "used", "unused", "live_uses", "net_gain",
                                   "meta_settled"), 0), **self.stats, pending=len(self.pending),
                    windows=sum(map(len, self.windows.values())))

    def to_dict(self):
        return dict(pending={k: asdict(v) for k, v in self.pending.items()},
                    windows={p: [asdict(w) for w in ws] for p, ws in self.windows.items()},
                    values={p: dict(v) for p, v in self.values.items()}, stats=dict(self.stats),
                    tested_ports=sorted(self.tested_ports))

    @classmethod
    def from_dict(cls, data):
        book = cls()
        book.pending = {k: _Trial(**v) for k, v in data["pending"].items()}
        book.windows = {p: [_Window(**w) for w in ws] for p, ws in data["windows"].items()}
        book.values = {p: dict(v) for p, v in data["values"].items()}
        book.stats.update(data["stats"])
        book.tested_ports.update(data.get("tested_ports", ()))
        return book

    @staticmethod
    def _horizon(agent):
        cfg = agent.kernel.config
        return max(1, cfg.consolidate_min_uses, cfg.min_shadow_trials)

    @staticmethod
    def _entity(graph, eid):
        return graph.nodes.get(eid) or graph.memory.policies.get(eid)

    def _live(self, kernel, frozen, targets, report):
        loss = kernel._selection_loss
        weight = kernel.config.cost_weight

        def matches(eid, port):
            trial = self.pending.get(eid)
            entity = self._entity(kernel.graph, eid)
            return (trial is not None and trial.port == port and entity is not None
                    and trial.version == _version(entity))

        for port in report["formal_errs"]:
            hit = frozen.chosen_memory_hits[port]
            # Decompose residual retrieval as fallback -> graph -> formal.
            # Absolute retrieval replaces the graph completely.
            if hit is not None and matches(hit.policy_id, port):
                self.pending[hit.policy_id].record(
                    loss(port, targets[port], frozen.rule_preds[port]),
                    report["formal_errs"][port], weight * hit.read_cost)
        for port, eid, alt, pred in frozen.alternatives:
            if port not in report["formal_errs"] or not matches(eid, port):
                continue
            hit = frozen.chosen_memory_hits[port]
            if frozen.chosen_nodes[port] != eid or (hit and hit.payload_kind != "residual"):
                continue
            cost = frozen.active_costs[port]
            if (eid not in frozen.active_preds[port] or eid not in cost
                    or (alt is not None and alt not in cost)):
                continue
            self.pending[eid].record(
                loss(port, targets[port], pred), loss(port, targets[port], frozen.rule_preds[port]),
                weight * (cost[eid] - cost.get(alt, 0.)))

    def observe(self, agent, frozen, targets, report, outcomes):
        """Called after F1 settlement and before scheduler and strategy updates."""
        earned = []
        if self.pending:
            self._live(agent.kernel, frozen, targets, report)
        for eid, trial in list(self.pending.items()):
            if trial.port not in report["formal_errs"]:
                continue
            trial.observed += 1
            entity = self._entity(agent.graph, eid)
            if (entity is not None and _version(entity) == trial.version
                    and entity.status != "archived" and trial.observed < trial.horizon):
                continue
            del self.pending[eid]
            self.stats["used" if trial.uses else "unused"] += 1
            self.stats["live_uses"] += trial.uses
            self.stats["net_gain"] += trial.gain
            earned.append((eid, trial.action, trial.port, trial.effect()))
            if agent.plasticity_ctrl is not None and trial.port in agent.plasticity_ctrl.monitors:
                self.values.setdefault(trial.port, {})[eid] = trial.effect()

        # New promotions were still shadows for this forecast. They may not
        # collect any part of their own validation gain.
        for eid, action, port, reward in outcomes:
            if eid not in report["promoted"]:
                earned.append((eid, action, port, min(0., reward)))
                continue
            entity = self._entity(agent.graph, eid)
            self.stats["promoted"] += 1
            if entity is None or entity.status == "archived":
                self.stats["unused"] += 1
                earned.append((eid, action, port, 0.))
            else:
                self.pending[eid] = _Trial(action, port, _version(entity), self._horizon(agent))
        report["long_credit_records"] = earned
        return earned

    def finish_window(self, ctrl, port, edit_cost, allow_meta_edits):
        """Tie realized utility to exactly one original frozen think decision."""
        cfg, meta, mon = ctrl.config, ctrl.meta, ctrl.monitors[port]
        waiting = self.windows.setdefault(port, [])
        proposed = ctrl._win_proposed[port]
        task = ctrl._win_task_bonus[port]
        if edit_cost or task or proposed:
            obs = ctrl._win_obs[port]
            _, _, key = meta._take_window(port, obs, edit_cost)
            meta._long_keys.add(key)
            cost = meta.config.cost_weight * (edit_cost + cfg.window_think_rent)
            # Unresolved proposals expire at a bounded number of labelled
            # windows, even if their shadows stop receiving observations.
            lifetime = 1 + (ctrl.agent.graph.max_history + self._horizon(ctrl.agent)) // max(1, cfg.window_steps)
            waiting.append(_Window(key, sorted(proposed), task - cost, lifetime))
        elif ctrl.plasticity[port] < .2:
            mon.record_rest()
        else:
            ctrl.skipped_zero_work_windows += 1
        ctrl._win_task_bonus[port] = 0.
        proposed.clear()
        pending = set(self.pending)
        pending.update(ctrl.agent.graph.shadow_nodes(port))
        pending.update(ctrl.agent.graph.memory.shadow_policies(port))
        values = self.values.setdefault(port, {})
        for window in list(waiting):
            window.remaining -= 1
            for eid in window.sources:
                if eid in values:
                    window.value += cfg.royalty_horizon * values.pop(eid)
                    ctrl.total_promotions_credited += 1
            window.sources = [eid for eid in window.sources if eid in pending]
            if window.sources and window.remaining > 0:
                continue
            waiting.remove(window)
            meta._long_keys.remove(window.key)
            if window.sources:
                meta.meta_agent.kernel.discard_deferred(window.key)
                self.stats["meta_expired"] += 1
                continue
            frame = meta.meta_agent.kernel.resume_delayed(window.key)
            meta.settle_decision(frame, did_think=True, realized_voc=window.value,
                                 allow_meta_edits=allow_meta_edits)
            mon.record_think_outcome(window.value > 0.)
            self.stats["meta_settled"] += 1
            self.tested_ports.add(port)
            self.stats["meta_positive"] += int(window.value > 0.)
        values.clear()
