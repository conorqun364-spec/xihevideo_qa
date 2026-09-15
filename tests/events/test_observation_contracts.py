from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import pytest

from xihevideo_causal_qa.events.observation import (
    ActionObservation,
    BoundaryPrecision,
    BoundaryRefinementResult,
    BoundaryRefinementStatus,
    Coverage,
    ObservationContext,
    VerificationAggregate,
)
from xihevideo_causal_qa.media.timeline import (
    AnalysisWindowMapping,
    LocalTimeSpan,
    TimelineContext,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan,
    OriginalVideoRevision,
    TimeBasis,
)
from xihevideo_causal_qa.services.schema import (
    validate_boundary_refiner_payload,
    validate_observation_payload,
    validate_verifier_payload,
)


NOW = datetime(2026, 9, 14, 8, 0, tzinfo=timezone.utc)
CHECKSUM = "sha256:" + "a" * 64


def make_revision() -> OriginalVideoRevision:
    return OriginalVideoRevision(
        revision_id="revision-1",
        video_id="video-1",
        source_checksum=CHECKSUM,
        media_fingerprint="sha256:media-1",
        timeline_version="timeline-v1",
        provenance=("upload:source-1",),
    )


def make_mapping() -> AnalysisWindowMapping:
    return AnalysisWindowMapping(
        physical_segment_id="segment-1",
        context=TimelineContext("revision-1", CHECKSUM, "timeline-v1"),
        local_range=LocalTimeSpan(0, 1_000, TimeBasis.ANALYSIS_WINDOW_LOCAL),
        global_range=GlobalTimeSpan(10_000, 11_000),
        timestamp_mapping_version="mapping-v1",
        policy_config_hash="sha256:policy-1",
    )


def make_context() -> ObservationContext:
    return ObservationContext(
        revision=make_revision(),
        mapping=make_mapping(),
        processing_shard_id="shard-1",
        analysis_window_id="window-1",
        physical_segment_id="segment-1",
        requested_start_ms=10_000,
        requested_end_ms=11_000,
        actual_first_pts_ms=10_000,
        actual_last_pts_ms=11_000,
        timeline_origin_ms=10_000,
        source_timebase="1/90000",
        source_model="action-model",
        model_version="1.2.0",
        evidence_refs=("evidence-1",),
        root_evidence_family_ids=("root-family-1",),
        provenance=("provider-call:1",),
        created_at=NOW,
    )


def make_observation(**overrides: object) -> ActionObservation:
    payload: dict[str, object] = {
        "action_type": "vehicle stop",
        "normalized_action_type": "vehicle_stop",
        "action_phase": "ongoing",
        "subject_refs": ("vehicle-1",),
        "object_refs": (),
        "track_refs": ("track-1",),
        "local_start_ms": 100,
        "local_end_ms": 300,
        "confidence": 0.8,
        "status": "observed",
        "idempotency_key": "observation-key-1",
    }
    payload.update(overrides)
    return ActionObservation.from_provider(payload, make_context())


def test_observation_requires_global_half_open_range() -> None:
    observation = make_observation()

    assert (observation.global_start_ms, observation.global_end_ms) == (10_100, 10_300)
    assert observation.global_span == GlobalTimeSpan(10_100, 10_300)
    with pytest.raises(ContractError) as exc_info:
        replace(observation, global_end_ms=observation.global_start_ms)

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID
    assert exc_info.value.details["field"] == "global_range"


def test_observation_rejects_stale_checksum_or_mapping_version() -> None:
    observation = make_observation()
    revision = make_revision()
    mapping = make_mapping()

    for stale in (
        replace(observation, source_checksum="sha256:stale"),
        replace(observation, timestamp_mapping_version="mapping-stale"),
    ):
        with pytest.raises(ContractError) as exc_info:
            stale.validate_fresh(revision, mapping)
        assert exc_info.value.code in {
            ErrorCode.REVISION_MISMATCH,
            ErrorCode.MAPPING_INVALID,
        }
        assert exc_info.value.details["mismatched_fields"]


def test_confidence_is_not_event_confidence_or_causal_probability() -> None:
    observation = make_observation()

    assert observation.confidence == 0.8
    assert not hasattr(observation, "event_confidence")
    assert not hasattr(observation, "causal_probability")
    with pytest.raises(ContractError) as exc_info:
        validate_observation_payload(
            {
                "confidence": 0.8,
                "event_confidence": 0.9,
                "causal_probability": 0.7,
            }
        )

    assert exc_info.value.details["forbidden_fields"] == (
        "causal_probability",
        "event_confidence",
    )


def test_verifier_contract_cannot_write_start_or_end() -> None:
    coverage = Coverage.complete((GlobalTimeSpan(10_000, 11_000),))
    aggregate = VerificationAggregate.confirm(
        ("observation-1",),
        ("evidence-1",),
        coverage,
        action_type="vehicle_stop",
        subject_refs=("vehicle-1",),
        verifier_model_version="verifier-v1",
    )

    assert aggregate.verification_status.value == "confirmed"
    assert not hasattr(aggregate, "start_ms")
    with pytest.raises(ContractError) as exc_info:
        validate_verifier_payload(
            {
                "verification_status": "confirmed",
                "action_type": "vehicle_stop",
                "start_ms": 10_100,
                "end_ms": 10_300,
            }
        )

    assert exc_info.value.details["forbidden_fields"] == ("end_ms", "start_ms")


def test_refiner_contract_cannot_write_action_or_verification_status() -> None:
    result = BoundaryRefinementResult.coarse(
        GlobalTimeSpan(10_100, 10_300),
        reason_code="refiner_unavailable",
    )

    assert result.boundary_precision.value == "coarse"
    assert result.refined_span == GlobalTimeSpan(10_100, 10_300)
    with pytest.raises(ContractError) as exc_info:
        validate_boundary_refiner_payload(
            {
                "refined_start_ms": 10_120,
                "refined_end_ms": 10_280,
                "action_type": "vehicle_stop",
                "verification_status": "confirmed",
            }
        )

    assert exc_info.value.details["forbidden_fields"] == (
        "action_type",
        "verification_status",
    )


def test_refined_boundary_must_remain_inside_original_coarse_range() -> None:
    coarse = BoundaryRefinementResult.coarse(
        GlobalTimeSpan(10_100, 10_300),
        reason_code="refiner_unavailable",
    )

    with pytest.raises(ContractError) as exc_info:
        replace(
            coarse,
            refined_start_ms=10_099,
            refined_end_ms=10_301,
            boundary_precision=BoundaryPrecision.REFINED,
            status=BoundaryRefinementStatus.SUCCEEDED,
            temporal_evidence_refs=("evidence-1",),
        )

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID
    assert exc_info.value.details["reason_code"] == "boundary_outside_original_range"


@pytest.mark.parametrize(
    "provider_status",
    ("provider_unavailable", "failed_retryable", "excluded", "no_seed", "reject"),
)
def test_provider_failure_does_not_create_excluded_observation(
    provider_status: str,
) -> None:
    with pytest.raises(ContractError) as exc_info:
        make_observation(status=provider_status)

    assert exc_info.value.code is ErrorCode.OBSERVATION_INVALID
    assert (
        exc_info.value.details["reason_code"]
        == "provider_status_does_not_create_observation"
    )
    assert exc_info.value.details["provider_status"] == provider_status
