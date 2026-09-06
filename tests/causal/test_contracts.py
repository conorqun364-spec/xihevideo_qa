from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone

import pytest

from xihevideo_causal_qa.contracts import (
    Phase0AuthorityRoot,
    create_phase0_authority_root,
)
from xihevideo_causal_qa.query.causal.contracts import (
    ActionObservation,
    ActionPhase,
    AnswerEnvelope,
    AnswerStatus,
    BoundaryPrecision,
    CausalTransitionController,
    CausalRole,
    EventOccurrence,
    OccurrenceVerificationAuthority,
    OccurrenceFreshness,
    OccurrenceVerificationStatus,
    ObservationStatus,
    PolicySnapshot,
    QueryRequest,
    VisibilityScope,
    build_query_snapshot,
    resolve_canonical_tool_name,
    validate_tool_observation,
)
from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan

from tests.media.test_revision_scope_contract import make_scope
from tests.causal.test_phase_transition_contract import (
    advance_model_actions,
    make_snapshot,
)


def make_occurrence_authority(snapshot: object) -> OccurrenceVerificationAuthority:
    root = create_phase0_authority_root(
        root_id="phase0-contract-occurrence-root-1",
        provenance=("composition-root:v1",),
    )
    return root.create_occurrence_verification_authority(
        snapshot,
        trace_id="trace-1",
        authority_id="occurrence-verifier-1",
        provenance=("verification-controller:v1",),
    )


def issue_occurrence(authority: OccurrenceVerificationAuthority) -> EventOccurrence:
    return authority.issue_confirmed_occurrence(
        occurrence_revision=1,
        canonical_event_id=None,
        span=GlobalTimeSpan(1_000, 2_000),
        action_type="vehicle_stop",
        subject_refs=("vehicle-1",),
        object_refs=(),
        member_observation_ids=("observation-1",),
        supporting_evidence_ids=("evidence-1",),
        contradicting_evidence_ids=(),
        verification_aggregate_id="verification-1",
        boundary_refinement_result_id=None,
        boundary_precision=BoundaryPrecision.COARSE,
        created_at=datetime(2026, 9, 5, 11, 5, tzinfo=timezone.utc),
    )


def make_answer_context() -> tuple[object, object, object, EventOccurrence]:
    snapshot = make_snapshot()
    authority = make_occurrence_authority(snapshot)
    controller = CausalTransitionController(
        snapshot,
        controller_id="controller-1",
        trace_id="trace-1",
        occurrence_authority=authority,
        provenance=("query-engine:controller-1",),
    )
    evidence_assemble = advance_model_actions(
        controller,
        controller.initial_state(),
        "localization_planning",
        "anchor_localize",
        "anchor_rank",
        "embedding_decision",
        "anchor_confirm",
        "selected_anchor",
        "temporal_expand",
        "evidence_assemble",
    )
    sufficiency, receipt = controller.record_sufficiency(
        evidence_assemble,
        passed=True,
        reason_code="minimum_evidence_satisfied",
        evidence_refs=("evidence-1",),
        claim_audit_digest="sha256:claim-audit",
        final_gate_digest="sha256:final-gate",
        decided_at=datetime(2026, 9, 5, 11, 10, tzinfo=timezone.utc),
    )
    assert sufficiency.next_state is not None
    assert receipt is not None
    answer_compose = controller.compose_answer(sufficiency.next_state, receipt)
    assert answer_compose.next_state is not None
    return controller, answer_compose.next_state, receipt, issue_occurrence(authority)


def test_query_snapshot_preserves_original_query_and_keeps_rewrites_auxiliary() -> None:
    request = QueryRequest(
        run_id="run-1",
        original_user_query_text="Why did the vehicle stop?",
        optional_query_rewrites=("vehicle braking reason",),
        scope=make_scope(),
        search_span=GlobalTimeSpan(0, 60_000),
        media_fingerprint="sha256:media-a",
        base_index_revision="base-7",
        index_generations=("generation-7",),
        created_at=datetime(2026, 9, 5, 11, 0, tzinfo=timezone.utc),
    )
    policy = PolicySnapshot(
        policy_version="policy-v1",
        retrieval_profile_version="retrieval-v1",
        adaptive_candidate_policy_id="adaptive-v1",
        adaptive_candidate_policy_version="1",
        sufficiency_policy_version="sufficiency-v1",
        main_model_id="model-main",
        main_model_version="1",
        allowed_tools_digest="sha256:tools",
        deadline=datetime(2026, 9, 5, 12, 0, tzinfo=timezone.utc),
        budget={"tool_calls": 12},
    )

    snapshot = build_query_snapshot(request, policy)

    assert snapshot.original_user_query_text == "Why did the vehicle stop?"
    assert snapshot.optional_query_rewrites == ("vehicle braking reason",)
    assert snapshot.original_user_query_digest != snapshot.rewrite_digests[0]
    assert snapshot.base_index_revision == "base-7"


def test_query_snapshot_rejects_divergent_text_digests_and_snapshot_id() -> None:
    request = QueryRequest(
        run_id="run-1",
        original_user_query_text="Why did the vehicle stop?",
        optional_query_rewrites=("vehicle braking reason",),
        scope=make_scope(),
        search_span=GlobalTimeSpan(0, 60_000),
        media_fingerprint="sha256:media-a",
        base_index_revision="base-7",
        index_generations=("generation-7",),
        created_at=datetime(2026, 9, 5, 11, 0, tzinfo=timezone.utc),
    )
    policy = PolicySnapshot(
        policy_version="policy-v1",
        retrieval_profile_version="retrieval-v1",
        adaptive_candidate_policy_id="adaptive-v1",
        adaptive_candidate_policy_version="1",
        sufficiency_policy_version="sufficiency-v1",
        main_model_id="model-main",
        main_model_version="1",
        allowed_tools_digest="sha256:tools",
        deadline=datetime(2026, 9, 5, 12, 0, tzinfo=timezone.utc),
        budget={"tool_calls": 12},
    )
    snapshot = build_query_snapshot(request, policy)

    with pytest.raises(ValueError) as changed_text:
        replace(snapshot, original_user_query_text="tampered")
    assert getattr(changed_text.value, "code", None) is ErrorCode.CONTRACT_INVALID

    with pytest.raises(ValueError) as changed_id:
        replace(snapshot, query_snapshot_id="snapshot-forged")
    assert getattr(changed_id.value, "code", None) is ErrorCode.CONTRACT_INVALID


def test_success_status_cannot_advance_without_role_specific_fields() -> None:
    validation = validate_tool_observation(
        CausalRole.LOCALIZATION,
        {"status": "succeeded", "coverage": {"complete": True}},
    )

    assert not validation.valid
    assert set(validation.missing_fields) == {
        "localization_observations",
        "provenance",
        "retrieval_seeds",
        "source_refs",
    }


def test_localization_observation_cannot_claim_confirmation_or_answer() -> None:
    validation = validate_tool_observation(
        CausalRole.LOCALIZATION,
        {
            "status": "succeeded",
            "localization_observations": [],
            "retrieval_seeds": [],
            "coverage": {"complete": True},
            "provenance": ["locator:action"],
            "source_refs": ["frame:1"],
            "confirmed": True,
            "answer": "It stopped.",
        },
    )

    assert not validation.valid
    assert set(validation.forbidden_fields) == {"answer", "confirmed"}


def test_tool_observation_status_uses_closed_execution_vocabulary() -> None:
    invalid = validate_tool_observation(
        CausalRole.LOCALIZATION,
        {"status": "completed_successfully"},
    )
    retryable = validate_tool_observation(
        CausalRole.LOCALIZATION,
        {"status": "failed_retryable"},
    )

    assert not invalid.valid
    assert invalid.error_code is ErrorCode.OBSERVATION_INVALID
    assert retryable.valid


def test_action_observation_is_append_only_and_cannot_be_answered_directly() -> None:
    observation = ActionObservation(
        observation_id="observation-1",
        scope=make_scope(),
        span=GlobalTimeSpan(1_000, 2_000),
        processing_shard_id="shard-1",
        analysis_window_id="window-1",
        physical_segment_id=None,
        action_type="vehicle stop",
        normalized_action_type="vehicle_stop",
        action_phase=ActionPhase.ONGOING,
        subject_refs=("vehicle-1",),
        object_refs=(),
        source_model="locator-model",
        model_version="1",
        evidence_refs=("frame:1",),
        root_evidence_family_ids=("root:1",),
        status=ObservationStatus.OBSERVED,
        visibility_scope=VisibilityScope.BASE_REVISION,
        run_id=None,
        provenance=("tool-call:1",),
        created_at=datetime(2026, 9, 5, 11, 0, tzinfo=timezone.utc),
    )

    with pytest.raises(FrozenInstanceError):
        observation.status = ObservationStatus.INVALID  # type: ignore[misc]

    with pytest.raises(ValueError) as raw_observation:
        AnswerEnvelope(
            answer_status=AnswerStatus.ANSWERED,
            occurrences=(observation,),  # type: ignore[arg-type]
            scope=make_scope(),
            base_index_revision="base-7",
            index_generations=("generation-7",),
            sufficiency_decision_id="sufficiency-1",
            provenance=("answer-gate:1",),
        )
    assert getattr(raw_observation.value, "code", None) is ErrorCode.SUFFICIENCY_FAILED


def test_answer_envelope_accepts_only_confirmed_fresh_event_occurrences() -> None:
    controller, answer_state, receipt, occurrence = make_answer_context()

    envelope = controller.issue_answer_envelope(
        answer_state,
        receipt,
        answer_status=AnswerStatus.ANSWERED,
        occurrences=(occurrence,),
        provenance=("answer-gate:1",),
    )
    assert envelope.occurrences == (occurrence,)
    assert occurrence.verification_status is OccurrenceVerificationStatus.CONFIRMED
    assert occurrence.stale_status is OccurrenceFreshness.FRESH


def test_answered_envelope_requires_at_least_one_occurrence() -> None:
    controller, answer_state, receipt, _ = make_answer_context()

    with pytest.raises(ValueError) as exc_info:
        controller.issue_answer_envelope(
            answer_state,
            receipt,
            answer_status=AnswerStatus.ANSWERED,
            occurrences=(),
            provenance=("answer-gate:1",),
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.CANDIDATE_UNVERIFIED


@pytest.mark.parametrize("answer_status", [AnswerStatus.INSUFFICIENT_EVIDENCE, AnswerStatus.UNRESOLVED])
def test_unsupported_terminal_statuses_cannot_issue_answer_envelopes(
    answer_status: AnswerStatus,
) -> None:
    controller, answer_state, receipt, occurrence = make_answer_context()

    with pytest.raises(ValueError) as exc_info:
        controller.issue_answer_envelope(
            answer_state,
            receipt,
            answer_status=answer_status,
            occurrences=(occurrence,),
            provenance=("answer-gate:1",),
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.SUFFICIENCY_FAILED


def test_event_absent_rejects_occurrences() -> None:
    controller, answer_state, receipt, occurrence = make_answer_context()

    with pytest.raises(ValueError) as exc_info:
        controller.issue_answer_envelope(
            answer_state,
            receipt,
            answer_status=AnswerStatus.EVENT_ABSENT,
            occurrences=(occurrence,),
            provenance=("answer-gate:1",),
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.CANDIDATE_UNVERIFIED


def test_event_absent_envelope_requires_a_typed_proof_reference() -> None:
    controller, answer_state, receipt, _ = make_answer_context()

    with pytest.raises(ValueError) as exc_info:
        controller.issue_answer_envelope(
            answer_state,
            receipt,
            answer_status=AnswerStatus.EVENT_ABSENT,
            occurrences=(),
            provenance=("answer-gate:1",),
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.INVALID_SEMANTIC_CONVERSION


def test_answer_envelope_binds_occurrences_to_one_scope_and_index_snapshot() -> None:
    required_fields = {
        "query_snapshot_id",
        "run_id",
        "trace_id",
        "scope",
        "base_index_revision",
        "index_generations",
        "event_absence_proof",
    }
    assert required_fields.issubset(AnswerEnvelope.__dataclass_fields__)
    controller, answer_state, receipt, occurrence = make_answer_context()
    envelope = controller.issue_answer_envelope(
        answer_state,
        receipt,
        answer_status=AnswerStatus.ANSWERED,
        occurrences=(occurrence,),
        provenance=("answer-gate:1",),
    )

    assert envelope.query_snapshot_id == occurrence.query_snapshot_id
    assert envelope.run_id == occurrence.run_id
    assert envelope.trace_id == occurrence.trace_id
    assert envelope.scope == occurrence.scope
    assert envelope.base_index_revision == occurrence.base_index_revision
    assert envelope.index_generations == occurrence.index_generations


def test_canonical_alias_resolution_is_explicit_and_fails_closed() -> None:
    assert resolve_canonical_tool_name("locate_candidate") == "locate_video_candidates"
    assert resolve_canonical_tool_name("verify_video_candidate") == "verify_video_candidate"

    with pytest.raises(ValueError) as unknown:
        resolve_canonical_tool_name("search_events")

    assert getattr(unknown.value, "code", None) is ErrorCode.UNKNOWN_TOOL_ALIAS
