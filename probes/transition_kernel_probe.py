"""Opt-in diagnostic of the unified transition kernel and legacy adapters.

The probe is mechanism-focused and task-agnostic: it demonstrates a meta
proposal transition, a composed base-rule transition, feature validation as
a meta transition, and unified episode/feedback records.  It does not alter
the default prediction stack.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.arch import (  # noqa: E402
    AtomicRule,
    ContextFeatureLibrary,
    ContextFeatureNode,
    FeatureValidationTransition,
    MacroChainProposalTransition,
    RuleLibrary,
    RuleOutcomeTransition,
    RuleTransition,
    StepResult,
    TransitionKernel,
    TransitionSession,
    TransitionState,
)


def _inc(inputs, context):
    return StepResult({"y": inputs.get("x") + 1})


def _double(inputs, context):
    return StepResult({"z": inputs.get("y") * 2})


def run():
    library = RuleLibrary(min_confirmations=1)
    library.register_atomic(AtomicRule(
        "inc", ("x",), ("y",), _inc,
        input_kinds=("number",), output_kinds=("number",),
    ))
    library.register_atomic(AtomicRule(
        "double", ("y",), ("z",), _double,
        input_kinds=("number",), output_kinds=("number",),
    ))
    kernel = TransitionKernel()

    # 1. Meta transition: propose/register a chain candidate.
    proposal = MacroChainProposalTransition(
        library, "inc", "double", rule_id="probe_chain",
    )
    kernel.register(proposal)
    proposal_result = kernel.run(
        proposal,
        TransitionState(artifacts={"rule_library": library}),
    )

    # 2. Base transition composition: inc then double as a new atom.
    inc_transition = kernel.register(RuleTransition(library, "inc"))
    double_transition = kernel.register(RuleTransition(library, "double"))
    composed = kernel.compose(
        (inc_transition, double_transition),
        transition_id="probe_inc_then_double",
    )
    base_result = kernel.run(
        composed, TransitionState(values={"x": 3}),
    )
    base_episode = kernel.episodes[-1]
    expected_correct = base_result.outputs.get("z") == 8
    kernel.observe_feedback(
        base_episode.episode_id, 1.0 if expected_correct else -1.0,
    )

    # 3. Meta transition over system-owned feature validation state.
    feature_library = ContextFeatureLibrary(
        max_nodes=8, vocab_size=4, promotion_gain=0.0,
    )
    feature_library.register(ContextFeatureNode(
        "probe_offset", "symbol_offset", {"offset": 1}, level=2,
    ))
    validation = FeatureValidationTransition()
    kernel.register(validation)
    validation_result = kernel.run(
        validation,
        TransitionState(
            values={
                "feature_id": "probe_offset",
                "nll_before": 1.0,
                "nll_after": 0.95,
                "tokens": 100,
            },
            artifacts={"feature_library": feature_library},
        ),
    )

    # 4. Meta composition: propose a rule, then record its outcome as one
    #    new meta atom via TransitionSession.
    lifecycle_library = RuleLibrary(min_confirmations=1)
    lifecycle_library.register_atomic(AtomicRule(
        "inc", ("x",), ("y",), _inc,
        input_kinds=("number",), output_kinds=("number",),
    ))
    lifecycle_library.register_atomic(AtomicRule(
        "double", ("y",), ("z",), _double,
        input_kinds=("number",), output_kinds=("number",),
    ))
    meta_proposal = MacroChainProposalTransition(
        lifecycle_library, "inc", "double",
        rule_id="probe_meta_lifecycle",
        transition_id="meta.macro_chain_proposal",
        version=2,
    )
    meta_outcome = RuleOutcomeTransition()
    kernel.register(meta_proposal)
    kernel.register(meta_outcome)
    meta_lifecycle = kernel.compose(
        (meta_proposal, meta_outcome),
        transition_id="meta.propose_and_record",
    )
    session = TransitionSession(kernel=kernel)
    lifecycle_result = session.run(
        meta_lifecycle,
        TransitionState(
            values={"gain": 1.0},
            artifacts={"rule_library": lifecycle_library},
        ),
    )
    session.feedback(1.0)

    return {
        "meta_proposal": {
            "success": proposal_result.success,
            "reason": proposal_result.reason,
            "outputs": proposal_result.outputs,
            "candidate_registered": library.get_rule(
                proposal_result.outputs["rule_id"],
            ).status,
            "candidate_evidence_tries": library.evidence_for(
                proposal_result.outputs["rule_id"],
            ).tries,
        },
        "base_composition": {
            "spec": {
                "transition_id": composed.spec.transition_id,
                "version": composed.spec.version,
                "level": composed.spec.level,
                "inputs": list(composed.spec.inputs),
                "outputs": list(composed.spec.outputs),
                "sources": [
                    list(item) for item in composed.spec.metadata["sources"]
                ],
            },
            "success": base_result.success,
            "outputs": base_result.outputs,
            "state_values": dict(base_result.state.values),
            "trace": [
                {
                    "transition_id": item.transition_id,
                    "version": item.version,
                    "step_id": item.step_id,
                    "success": item.success,
                }
                for item in base_result.trace
            ],
        },
        "feature_validation": {
            "success": validation_result.success,
            "outputs": validation_result.outputs,
            "status": feature_library.get("probe_offset").status,
        },
        "meta_composed_lifecycle": {
            "success": lifecycle_result.success,
            "outputs": lifecycle_result.outputs,
            "trace": [
                {
                    "transition_id": item.transition_id,
                    "version": item.version,
                    "success": item.success,
                    "reason": item.reason,
                }
                for item in lifecycle_result.trace
            ],
            "rule_status": lifecycle_library.get_rule(
                "probe_meta_lifecycle",
            ).status,
            "evidence": {
                "tries": lifecycle_library.evidence_for(
                    "probe_meta_lifecycle",
                ).tries,
                "hits": lifecycle_library.evidence_for(
                    "probe_meta_lifecycle",
                ).hits,
            },
            "session_last_episode": session.last_episode_id,
            "session_state_artifacts": sorted(
                session.state.artifacts.keys(),
            ),
        },
        "episodes": [
            {
                "episode_id": episode.episode_id,
                "transition_id": episode.transition_id,
                "version": episode.version,
                "success": episode.result.success,
                "reason": episode.result.reason,
                "outputs": dict(episode.result.outputs),
            }
            for episode in kernel.episodes
        ],
        "stats": {
            "probe_inc_then_double": {
                "attempts": kernel.stats("probe_inc_then_double").attempts,
                "successes": kernel.stats("probe_inc_then_double").successes,
                "feedback_count": kernel.stats(
                    "probe_inc_then_double",
                ).feedback_count,
                "mean_gain": kernel.stats(
                    "probe_inc_then_double",
                ).mean_gain,
            },
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    result = run()
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(result, indent=2, ensure_ascii=False),
            encoding="utf8",
        )


if __name__ == "__main__":
    main()
