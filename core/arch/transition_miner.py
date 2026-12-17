"""Episode-based candidate transition mining (opt-in, no auto-credit).

Mines the unified ``TransitionKernel`` episode/feedback log for failed or
negative-outcome transitions and proposes same-interface replacement
candidates.  Proposals remain ``candidate`` records; this module never
modifies transition evidence or auto-promotes anything.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from .transition_kernel import TransitionKernel, TransitionSpec


@dataclass(frozen=True)
class TransitionOutcomeSummary:
    transition_id: str
    version: int
    attempts: int
    successes: int
    failures: int
    failure_reasons: Mapping[str, int] = field(default_factory=dict)
    failed_episode_ids: tuple[int, ...] = ()
    successful_episode_ids: tuple[int, ...] = ()
    feedback_count: int = 0
    mean_gain: float = 0.0
    positive_rate: float = 0.0
    negative_feedback: int = 0
    negative_feedback_episode_ids: tuple[int, ...] = ()

    @property
    def success_rate(self) -> float:
        return self.successes / self.attempts if self.attempts else 0.0

    def to_dict(self) -> dict:
        return {
            "transition_id": self.transition_id,
            "version": self.version,
            "attempts": self.attempts,
            "successes": self.successes,
            "failures": self.failures,
            "success_rate": self.success_rate,
            "failure_reasons": dict(self.failure_reasons),
            "failed_episode_ids": list(self.failed_episode_ids),
            "successful_episode_ids": list(self.successful_episode_ids),
            "feedback_count": self.feedback_count,
            "mean_gain": self.mean_gain,
            "positive_rate": self.positive_rate,
            "negative_feedback": self.negative_feedback,
            "negative_feedback_episode_ids": list(
                self.negative_feedback_episode_ids
            ),
        }


@dataclass(frozen=True)
class TransitionProposal:
    kind: str
    source_transition_id: str
    source_version: int
    replacement_transition_id: str
    replacement_version: int
    source_episodes: tuple[int, ...]
    replacement_episodes: tuple[int, ...]
    evidence: Mapping[str, object]
    reason: str
    status: str = "candidate"
    metadata: Mapping[str, object] = field(default_factory=dict)

    def summary(self) -> dict:
        return {
            "kind": self.kind,
            "source_transition_id": self.source_transition_id,
            "source_version": self.source_version,
            "replacement_transition_id": self.replacement_transition_id,
            "replacement_version": self.replacement_version,
            "source_episodes": list(self.source_episodes),
            "replacement_episodes": list(self.replacement_episodes),
            "evidence": dict(self.evidence),
            "reason": self.reason,
            "status": self.status,
            "metadata": dict(self.metadata),
        }


def _normalized_kinds(spec: TransitionSpec, inputs: bool) -> tuple[str, ...]:
    names = spec.inputs if inputs else spec.outputs
    kinds = spec.input_kinds if inputs else spec.output_kinds
    if kinds:
        return tuple(kinds)
    return tuple("value" for _ in names)


class TransitionEpisodeMiner:
    def __init__(self, kernel: TransitionKernel):
        if not isinstance(kernel, TransitionKernel):
            raise TypeError("kernel must be TransitionKernel")
        self.kernel = kernel

    def summarize(self) -> dict[tuple[str, int], TransitionOutcomeSummary]:
        grouped = {}
        for episode in self.kernel.episodes:
            key = (episode.transition_id, episode.version)
            row = grouped.setdefault(key, {
                "attempts": 0,
                "successes": 0,
                "failures": 0,
                "reasons": {},
                "failed": [],
                "successful": [],
            })
            row["attempts"] += 1
            if episode.result.success:
                row["successes"] += 1
                row["successful"].append(episode.episode_id)
            else:
                row["failures"] += 1
                row["failed"].append(episode.episode_id)
                reason = episode.result.reason or "failed"
                row["reasons"][reason] = row["reasons"].get(reason, 0) + 1
        feedback_groups = {}
        for item in self.kernel.feedback:
            key = (item.transition_id, item.version)
            feedback_groups.setdefault(key, []).append(item)
        for key, items in feedback_groups.items():
            if key not in grouped:
                grouped[key] = {
                    "attempts": 0, "successes": 0, "failures": 0,
                    "reasons": {}, "failed": [], "successful": [],
                }
            row = grouped[key]
            row["feedback"] = items
        summaries = {}
        for key, row in grouped.items():
            items = row.get("feedback", ())
            feedback_count = len(items)
            gains = [item.gain for item in items]
            mean_gain = (
                sum(gains) / feedback_count if feedback_count else 0.0
            )
            positive = sum(1 for gain in gains if gain > 0.0)
            decisive = sum(1 for gain in gains if gain != 0.0)
            positive_rate = positive / decisive if decisive else 0.0
            negative_episodes = tuple(sorted(
                item.episode_id for item in items if item.gain < 0.0
            ))
            summaries[key] = TransitionOutcomeSummary(
                transition_id=key[0],
                version=key[1],
                attempts=row["attempts"],
                successes=row["successes"],
                failures=row["failures"],
                failure_reasons=dict(row["reasons"]),
                failed_episode_ids=tuple(sorted(row["failed"])),
                successful_episode_ids=tuple(sorted(row["successful"])),
                feedback_count=feedback_count,
                mean_gain=mean_gain,
                positive_rate=positive_rate,
                negative_feedback=len(negative_episodes),
                negative_feedback_episode_ids=negative_episodes,
            )
        return summaries

    def _spec_for(self, key):
        try:
            return self.kernel.get_spec(key[0], key[1])
        except KeyError:
            return None

    def _is_bad(self, summary: TransitionOutcomeSummary) -> bool:
        return summary.failures > 0 or (
            summary.feedback_count > 0 and summary.mean_gain < 0.0
        )

    def _is_good(self, summary: TransitionOutcomeSummary) -> bool:
        if summary.attempts == 0 or summary.successes <= summary.failures:
            return False
        if summary.feedback_count > 0 and summary.mean_gain <= 0.0:
            return False
        return True

    def _better(self, source, replacement) -> bool:
        if replacement.success_rate > source.success_rate:
            return True
        if replacement.success_rate < source.success_rate:
            return False
        if source.feedback_count or replacement.feedback_count:
            return replacement.mean_gain > source.mean_gain
        return replacement.attempts > source.attempts

    def propose_replacements(self) -> tuple[TransitionProposal, ...]:
        summaries = self.summarize()
        specs = {}
        for key in summaries:
            spec = self._spec_for(key)
            if spec is not None:
                specs[key] = spec
        proposals = []
        for source_key, source in sorted(summaries.items()):
            if not self._is_bad(source):
                continue
            source_spec = specs.get(source_key)
            if source_spec is None:
                continue
            source_inputs = _normalized_kinds(source_spec, True)
            source_outputs = _normalized_kinds(source_spec, False)
            candidates = []
            for replacement_key, replacement in summaries.items():
                if replacement_key == source_key:
                    continue
                if not self._is_good(replacement):
                    continue
                if not self._better(source, replacement):
                    continue
                replacement_spec = specs.get(replacement_key)
                if replacement_spec is None:
                    continue
                if (
                    _normalized_kinds(replacement_spec, True)
                    != source_inputs
                    or _normalized_kinds(replacement_spec, False)
                    != source_outputs
                ):
                    continue
                candidates.append((replacement, replacement_key))
            if not candidates:
                continue
            candidates.sort(
                key=lambda item: (
                    item[0].success_rate,
                    item[0].mean_gain,
                    item[0].attempts,
                    item[1],
                ),
                reverse=True,
            )
            replacement, replacement_key = candidates[0]
            source_episodes = tuple(sorted(set(
                source.failed_episode_ids
                + source.negative_feedback_episode_ids
            )))
            reason_bits = []
            if source.failures:
                reason_bits.append(f"failures={source.failures}")
            if source.negative_feedback:
                reason_bits.append(
                    f"negative_feedback={source.negative_feedback}"
                )
            proposals.append(TransitionProposal(
                kind="substitute",
                source_transition_id=source.transition_id,
                source_version=source.version,
                replacement_transition_id=replacement.transition_id,
                replacement_version=replacement.version,
                source_episodes=source_episodes,
                replacement_episodes=replacement.successful_episode_ids,
                evidence={
                    "source": source.to_dict(),
                    "replacement": replacement.to_dict(),
                    "same_input_kinds": list(source_inputs),
                    "same_output_kinds": list(source_outputs),
                },
                reason="replace_bad_outcome:" + ",".join(reason_bits),
                metadata={
                    "operator": "outcome_substitution",
                    "source_key": [source.transition_id, source.version],
                    "replacement_key": [
                        replacement.transition_id, replacement.version,
                    ],
                },
            ))
        return tuple(proposals)

    def propose_from_outcomes(self) -> tuple[TransitionProposal, ...]:
        return self.propose_replacements()
