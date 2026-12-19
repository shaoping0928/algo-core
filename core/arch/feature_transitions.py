"""Meta transitions for feature-library proposal/composition/rejection.

These adapters expose the existing ``FeatureProposalEngine`` lifecycle as
unified transitions over system artifacts (feature library / engine / streams)
without changing the default probe paths.
"""
from __future__ import annotations

from typing import Mapping

from .feature_proposal import FeatureProposalEngine
from .transition_kernel import (
    ArtifactChange,
    TransitionResult,
    TransitionSpec,
    TransitionState,
    TransitionTrace,
)


def _feature_library_snapshot(library):
    return {
        "nodes": tuple(
            (
                item.feature_id, item.version, item.status,
                item.evidence.evaluations, item.evidence.rejections,
                round(item.evidence.mean_gain, 12),
            )
            for item in library.nodes()
        ),
    }


def _feature_engine_snapshot(engine: FeatureProposalEngine):
    return {
        "history": len(engine.history),
        "composition_decisions": len(engine.composition_decisions),
        "attempted_pairs": len(engine._attempted_pairs),
    }


def _failure(
    state: TransitionState, reason: str, *,
    failure_kind: str = "execution",
    metadata: Mapping[str, object] | None = None,
) -> TransitionResult:
    return TransitionResult(
        False,
        state,
        reason=reason,
        confidence=0.0,
        failure_kind=failure_kind,
        metadata=metadata or {},
    )


def _streams(state: TransitionState):
    train = state.artifacts.get(
        "train_stream", state.values.get("train_stream"),
    )
    discovery = state.artifacts.get(
        "discovery_stream", state.values.get("discovery_stream"),
    )
    return train, discovery


class FeatureScanTransition:
    """Meta transition: run primitive scanning/proposing on a feature engine."""

    def __init__(
        self, engine: FeatureProposalEngine | None = None, *,
        transition_id: str = "meta.feature_primitive_scan",
        version: int = 1,
    ):
        if engine is not None and not isinstance(
            engine, FeatureProposalEngine,
        ):
            raise TypeError("engine must be FeatureProposalEngine or None")
        if not isinstance(transition_id, str) or not transition_id:
            raise ValueError("transition_id must be a nonempty string")
        if type(version) is not int or version < 1:
            raise ValueError("version must be a positive integer")
        self.engine = engine
        self.spec = TransitionSpec(
            transition_id=transition_id,
            version=version,
            level=1,
            inputs=("train_stream", "discovery_stream"),
            outputs=("proposed_ids", "selected_ids", "selected_count"),
            input_kinds=("stream", "stream"),
            output_kinds=("symbol_list", "symbol_list", "number"),
            metadata={
                "adapter": "feature_proposal",
                "layer": "meta",
                "operator": "propose_primitives",
                "target": "feature_library",
            },
        )

    def apply(self, state: TransitionState) -> TransitionResult:
        if not isinstance(state, TransitionState):
            raise TypeError("state must be TransitionState")
        engine = self.engine or state.artifacts.get("feature_engine")
        if not isinstance(engine, FeatureProposalEngine):
            return _failure(
                state, "missing_feature_engine",
                failure_kind="applicability",
                metadata={"adapter": "feature_proposal"},
            )
        train, discovery = _streams(state)
        if train is None or discovery is None:
            return _failure(
                state, "missing_feature_streams",
                failure_kind="applicability",
                metadata={"adapter": "feature_proposal"},
            )
        before_library = _feature_library_snapshot(engine.library)
        before_engine = _feature_engine_snapshot(engine)
        try:
            proposals = engine.propose_primitives(
                train, discovery,
                base_train_logits=state.artifacts.get("base_train_logits"),
                base_val_logits=state.artifacts.get("base_val_logits"),
                top_k=state.values.get("top_k"),
            )
        except Exception as exc:
            return _failure(
                state, f"proposal_failed:{type(exc).__name__}:{exc}",
                failure_kind="proposal",
                metadata={"adapter": "feature_proposal"},
            )
        after_library = _feature_library_snapshot(engine.library)
        after_engine = _feature_engine_snapshot(engine)
        proposals = tuple(proposals)
        proposed_ids = tuple(item.feature_id for item in proposals)
        selected_ids = tuple(
            item.feature_id for item in proposals if item.selected
        )
        outputs = {
            "proposed_ids": proposed_ids,
            "selected_ids": selected_ids,
            "selected_count": len(selected_ids),
        }
        next_state = state.with_artifacts({
            "feature_engine": engine,
            "feature_library": engine.library,
            "last_feature_proposals": proposals,
        })
        trace = (TransitionTrace(
            self.spec.transition_id,
            self.spec.version,
            True,
            "proposed",
            metadata={
                "proposed_count": len(proposed_ids),
                "selected_count": len(selected_ids),
            },
        ),)
        return TransitionResult(
            True,
            next_state,
            outputs=outputs,
            reason="proposed",
            trace=trace,
            artifact_changes=(
                ArtifactChange(
                    "feature_library", before_library, after_library,
                ),
                ArtifactChange(
                    "feature_engine", before_engine, after_engine,
                ),
            ),
            metadata={
                "adapter": "feature_proposal",
                "layer": "meta",
                "operator": "propose_primitives",
                "proposed_count": len(proposed_ids),
                "selected_count": len(selected_ids),
            },
        )


class FeatureCompositionTransition:
    """Meta transition: propose one feature composition round."""

    def __init__(
        self, engine: FeatureProposalEngine | None = None, *,
        active_nodes=None, round_index: int | None = None,
        transition_id: str = "meta.feature_composition_round",
        version: int = 1,
    ):
        if engine is not None and not isinstance(
            engine, FeatureProposalEngine,
        ):
            raise TypeError("engine must be FeatureProposalEngine or None")
        if round_index is not None and (
            type(round_index) is not int or round_index < 1
        ):
            raise ValueError("round_index must be a positive integer or None")
        if not isinstance(transition_id, str) or not transition_id:
            raise ValueError("transition_id must be a nonempty string")
        if type(version) is not int or version < 1:
            raise ValueError("version must be a positive integer")
        self.engine = engine
        self.active_nodes = (
            tuple(active_nodes) if active_nodes is not None else None
        )
        self.round_index = round_index
        self.spec = TransitionSpec(
            transition_id=transition_id,
            version=version,
            level=1,
            inputs=("train_stream", "discovery_stream"),
            outputs=(
                "round_index", "proposed_ids", "selected_ids",
                "selected_count",
            ),
            input_kinds=("stream", "stream"),
            output_kinds=(
                "number", "symbol_list", "symbol_list", "number",
            ),
            metadata={
                "adapter": "feature_proposal",
                "layer": "meta",
                "operator": "propose_compositions",
                "target": "feature_library",
            },
        )

    def apply(self, state: TransitionState) -> TransitionResult:
        if not isinstance(state, TransitionState):
            raise TypeError("state must be TransitionState")
        engine = self.engine or state.artifacts.get("feature_engine")
        if not isinstance(engine, FeatureProposalEngine):
            return _failure(
                state, "missing_feature_engine",
                failure_kind="applicability",
                metadata={"adapter": "feature_proposal"},
            )
        train, discovery = _streams(state)
        if train is None or discovery is None:
            return _failure(
                state, "missing_feature_streams",
                failure_kind="applicability",
                metadata={"adapter": "feature_proposal"},
            )
        round_index = (
            self.round_index if self.round_index is not None
            else state.values.get("round_index", 1)
        )
        if type(round_index) is not int or round_index < 1:
            return _failure(
                state, "invalid_round_index",
                failure_kind="applicability",
                metadata={"adapter": "feature_proposal"},
            )
        active_nodes = self.active_nodes
        if active_nodes is None:
            active_nodes = state.artifacts.get("active_feature_nodes")
        if active_nodes is None:
            active_nodes = engine.library.active_nodes()
        before_library = _feature_library_snapshot(engine.library)
        before_engine = _feature_engine_snapshot(engine)
        try:
            proposals = engine.propose_compositions(
                tuple(active_nodes), train, discovery,
                round_index=round_index,
                base_train_logits=state.artifacts.get("base_train_logits"),
                base_val_logits=state.artifacts.get("base_val_logits"),
            )
        except Exception as exc:
            return _failure(
                state, f"composition_failed:{type(exc).__name__}:{exc}",
                failure_kind="proposal",
                metadata={"adapter": "feature_proposal"},
            )
        after_library = _feature_library_snapshot(engine.library)
        after_engine = _feature_engine_snapshot(engine)
        proposals = tuple(proposals)
        proposed_ids = tuple(item.feature_id for item in proposals)
        selected_ids = tuple(
            item.feature_id for item in proposals if item.selected
        )
        outputs = {
            "round_index": round_index,
            "proposed_ids": proposed_ids,
            "selected_ids": selected_ids,
            "selected_count": len(selected_ids),
        }
        next_state = state.with_artifacts({
            "feature_engine": engine,
            "feature_library": engine.library,
            "last_feature_proposals": proposals,
            "last_composition_round": round_index,
        })
        trace = (TransitionTrace(
            self.spec.transition_id,
            self.spec.version,
            True,
            "proposed",
            metadata={
                "round_index": round_index,
                "proposed_count": len(proposed_ids),
                "selected_count": len(selected_ids),
            },
        ),)
        return TransitionResult(
            True,
            next_state,
            outputs=outputs,
            reason="proposed",
            trace=trace,
            artifact_changes=(
                ArtifactChange(
                    "feature_library", before_library, after_library,
                ),
                ArtifactChange(
                    "feature_engine", before_engine, after_engine,
                ),
            ),
            metadata={
                "adapter": "feature_proposal",
                "layer": "meta",
                "operator": "propose_compositions",
                "round_index": round_index,
            },
        )


class FeatureRejectionTransition:
    """Meta transition: record a content/validation rejection for a feature."""

    def __init__(
        self, library=None, *,
        transition_id: str = "meta.feature_rejection",
        version: int = 1,
    ):
        if library is not None and not hasattr(
            library, "record_rejection",
        ):
            raise TypeError(
                "library must be ContextFeatureLibrary or None"
            )
        if not isinstance(transition_id, str) or not transition_id:
            raise ValueError("transition_id must be a nonempty string")
        if type(version) is not int or version < 1:
            raise ValueError("version must be a positive integer")
        self.library = library
        self.spec = TransitionSpec(
            transition_id=transition_id,
            version=version,
            level=1,
            inputs=("feature_id", "reason"),
            outputs=("feature_id", "status", "rejections"),
            input_kinds=("symbol", "symbol"),
            output_kinds=("symbol", "symbol", "number"),
            metadata={
                "adapter": "feature_library",
                "layer": "meta",
                "operator": "record_rejection",
                "target": "feature_library",
            },
        )

    def apply(self, state: TransitionState) -> TransitionResult:
        if not isinstance(state, TransitionState):
            raise TypeError("state must be TransitionState")
        library = self.library or state.artifacts.get("feature_library")
        if library is None or not hasattr(library, "record_rejection"):
            return _failure(
                state, "missing_feature_library",
                failure_kind="applicability",
                metadata={"adapter": "feature_library"},
            )
        feature_id = state.values.get("feature_id")
        reason = state.values.get("reason")
        if not isinstance(feature_id, str) or not feature_id:
            return _failure(
                state, "missing_feature_id",
                failure_kind="applicability",
                metadata={"adapter": "feature_library"},
            )
        if not isinstance(reason, str) or not reason:
            return _failure(
                state, "missing_rejection_reason",
                failure_kind="applicability",
                metadata={"adapter": "feature_library"},
            )
        before = _feature_library_snapshot(library)
        try:
            node = library.record_rejection(feature_id, reason, version=state.values.get("version"))
            after = _feature_library_snapshot(library)
        except Exception as exc:
            return _failure(
                state, f"rejection_failed:{type(exc).__name__}:{exc}",
                failure_kind="validation",
                metadata={"adapter": "feature_library"},
            )
        outputs = {
            "feature_id": node.feature_id,
            "status": node.status,
            "rejections": node.evidence.rejections,
        }
        next_state = state.with_artifacts({
            "feature_library": library,
            "last_rejected_feature": node,
        })
        trace = (TransitionTrace(
            self.spec.transition_id,
            self.spec.version,
            True,
            "rejected",
            metadata={
                "feature_id": node.feature_id,
                "reason": reason,
            },
        ),)
        return TransitionResult(
            True,
            next_state,
            outputs=outputs,
            reason="rejected",
            trace=trace,
            artifact_changes=(ArtifactChange(
                "feature_library", before, after,
            ),),
            metadata={
                "adapter": "feature_library",
                "layer": "meta",
                "operator": "record_rejection",
                "reason": reason,
            },
        )
