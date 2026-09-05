from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone

import pytest

from xihevideo_causal_qa.query.causal.contracts import (
    ActionObservation,
    ActionPhase,
    AnswerEnvelope,
    AnswerStatus,
    BoundaryPrecision,
    CausalRole,
    EventOccurrence,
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


def make_occurrence(**overrides: object) -> EventOccurrence:
    values: dict[str, object] = {
        "occurrence_id": "occurrence-1",
        "occurrence_revision_id": "occurrence-revision-1",
        "occurrence_revision": 1,
        "canonical_event_id": None,
        "scope": make_scope(),
        "span": GlobalTimeSpan(1_000, 2_000),
        "action_type": "vehicle_stop",
        "subject_refs": ("vehicle-1",),
        "object_refs": (),
        "member_observation_ids": ("observation-1",),
        "supporting_evidence_ids": ("evidence-1",),
        "contradicting_evidence_ids": (),
        "verification_aggregate_id": "verification-1",
        "boundary_refinement_result_id": None,
        "boundary_precision": BoundaryPrecision.COARSE,
        "verification_status": OccurrenceVerificationStatus.CONFIRMED,
        "stale_status": OccurrenceFreshness.FRESH,
        "base_index_revision": "base-7",
        "index_generations": ("generation-7",),
        "provenance": ("aggregator:1",),
        "created_at": datetime(2026, 9, 5, 11, 5, tzinfo=timezone.utc),
    }
    values.update(overrides)
    return EventOccurrence(**values)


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
    assert getattr(raw_observation.value, "code", None) is ErrorCode.CANDIDATE_UNVERIFIED


def test_answer_envelope_accepts_only_confirmed_fresh_event_occurrences() -> None:
    occurrence = EventOccurrence(
        occurrence_id="occurrence-1",
        occurrence_revision_id="occurrence-revision-1",
        occurrence_revision=1,
        canonical_event_id=None,
        scope=make_scope(),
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
        verification_status=OccurrenceVerificationStatus.CONFIRMED,
        stale_status=OccurrenceFreshness.FRESH,
        base_index_revision="base-7",
        index_generations=("generation-7",),
        provenance=("aggregator:1",),
        created_at=datetime(2026, 9, 5, 11, 5, tzinfo=timezone.utc),
    )

    envelope = AnswerEnvelope(
        answer_status=AnswerStatus.ANSWERED,
        occurrences=(occurrence,),
        scope=make_scope(),
        base_index_revision="base-7",
        index_generations=("generation-7",),
        sufficiency_decision_id="sufficiency-1",
        provenance=("answer-gate:1",),
    )
    assert envelope.occurrences == (occurrence,)

    with pytest.raises(ValueError) as unconfirmed:
        AnswerEnvelope(
            answer_status=AnswerStatus.ANSWERED,
            occurrences=(
                replace(
                    occurrence,
                    verification_status=OccurrenceVerificationStatus.CANDIDATE,
                ),
            ),
            scope=make_scope(),
            base_index_revision="base-7",
            index_generations=("generation-7",),
            sufficiency_decision_id="sufficiency-1",
            provenance=("answer-gate:1",),
        )
    assert getattr(unconfirmed.value, "code", None) is ErrorCode.CANDIDATE_UNVERIFIED


def test_answered_envelope_requires_at_least_one_occurrence() -> None:
    with pytest.raises(ValueError) as exc_info:
        AnswerEnvelope(
            answer_status=AnswerStatus.ANSWERED,
            occurrences=(),
            scope=make_scope(),
            base_index_revision="base-7",
            index_generations=("generation-7",),
            sufficiency_decision_id="sufficiency-1",
            provenance=("answer-gate:1",),
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.CANDIDATE_UNVERIFIED


@pytest.mark.parametrize(
    "answer_status",
    [
        AnswerStatus.INSUFFICIENT_EVIDENCE,
        AnswerStatus.UNRESOLVED,
        AnswerStatus.EVENT_ABSENT,
    ],
)
def test_non_answer_terminal_statuses_reject_occurrences(
    answer_status: AnswerStatus,
) -> None:
    with pytest.raises(ValueError) as exc_info:
        AnswerEnvelope(
            answer_status=answer_status,
            occurrences=(make_occurrence(),),
            scope=make_scope(),
            base_index_revision="base-7",
            index_generations=("generation-7",),
            sufficiency_decision_id="sufficiency-1",
            provenance=("answer-gate:1",),
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.CANDIDATE_UNVERIFIED


def test_event_absent_envelope_requires_a_typed_proof_reference() -> None:
    with pytest.raises(ValueError) as exc_info:
        AnswerEnvelope(
            answer_status=AnswerStatus.EVENT_ABSENT,
            occurrences=(),
            scope=make_scope(),
            base_index_revision="base-7",
            index_generations=("generation-7",),
            sufficiency_decision_id="sufficiency-1",
            provenance=("answer-gate:1",),
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.INVALID_SEMANTIC_CONVERSION


def test_answer_envelope_binds_occurrences_to_one_scope_and_index_snapshot() -> None:
    required_fields = {
        "scope",
        "base_index_revision",
        "index_generations",
        "event_absence_proof_id",
    }
    assert required_fields.issubset(AnswerEnvelope.__dataclass_fields__)

    values: dict[str, object] = {
        "answer_status": AnswerStatus.ANSWERED,
        "occurrences": (make_occurrence(),),
        "scope": make_scope(),
        "base_index_revision": "base-7",
        "index_generations": ("generation-7",),
        "sufficiency_decision_id": "sufficiency-1",
        "event_absence_proof_id": None,
        "provenance": ("answer-gate:1",),
    }
    envelope = AnswerEnvelope(**values)
    assert envelope.occurrences == (make_occurrence(),)

    for mismatched in (
        make_occurrence(scope=make_scope(revision_id="revision-2")),
        make_occurrence(base_index_revision="base-8"),
        make_occurrence(index_generations=("generation-8",)),
    ):
        with pytest.raises(ValueError):
            AnswerEnvelope(**{**values, "occurrences": (mismatched,)})


def test_canonical_alias_resolution_is_explicit_and_fails_closed() -> None:
    assert resolve_canonical_tool_name("locate_candidate") == "locate_video_candidates"
    assert resolve_canonical_tool_name("verify_video_candidate") == "verify_video_candidate"

    with pytest.raises(ValueError) as unknown:
        resolve_canonical_tool_name("search_events")

    assert getattr(unknown.value, "code", None) is ErrorCode.UNKNOWN_TOOL_ALIAS
