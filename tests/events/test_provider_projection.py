from __future__ import annotations

import pytest

from xihevideo_causal_qa.events.observation import CoverageStatus
from xihevideo_causal_qa.events.provider_projection import (
    ProjectionStatus,
    ProviderStatus,
    project_provider_payload,
)
from xihevideo_causal_qa.services.video_analysis_service import VideoAnalysisService
from xihevideo_causal_qa.storage.object_store import InMemoryObjectStore

from tests.events.projection_support import (
    RecordingProjectionRepository,
    make_context,
    make_raw_artifact,
)


def test_malformed_payload_retains_raw_artifact_but_writes_no_observation() -> None:
    payload = {
        "status": "succeeded",
        "actions": [
            {
                "action_type": "vehicle_stop",
                "normalized_action_type": "vehicle_stop",
                "local_start_ms": 100,
            }
        ],
    }
    raw = make_raw_artifact(payload)
    store = InMemoryObjectStore()
    repository = RecordingProjectionRepository()
    service = VideoAnalysisService(store, repository)

    commit = service.process_provider_artifact(
        raw,
        make_context(artifact_ref=raw.reference),
    )

    assert store.contains(raw.reference.storage_key)
    assert commit.projection.status is ProjectionStatus.PROJECTION_INVALID
    assert commit.projection.action_observations == ()
    assert commit.projection.evidence_spans == ()
    assert "projection_invalid" in commit.projection.reason_codes


def test_provider_unavailable_is_not_empty_detection() -> None:
    context = make_context()
    unavailable = project_provider_payload(
        "action",
        {"status": "provider_unavailable", "error_code": "model_offline"},
        context,
    )
    empty = project_provider_payload(
        "action",
        {"status": "succeeded", "actions": []},
        context,
    )

    assert unavailable.provider_status is ProviderStatus.PROVIDER_UNAVAILABLE
    assert unavailable.status is ProjectionStatus.PROVIDER_UNAVAILABLE
    assert unavailable.coverage.status is CoverageStatus.PROVIDER_UNAVAILABLE
    assert empty.provider_status is ProviderStatus.SUCCEEDED
    assert empty.status is ProjectionStatus.PROJECTED
    assert empty.coverage.status is CoverageStatus.SEARCHED_COMPLETE


def test_projection_retry_is_idempotent_after_db_timeout() -> None:
    payload = {
        "status": "succeeded",
        "actions": [
            {
                "action_type": "vehicle_stop",
                "normalized_action_type": "vehicle_stop",
                "action_phase": "ongoing",
                "subject_refs": ["vehicle-1"],
                "local_start_ms": 1_000,
                "local_end_ms": 2_000,
                "idempotency_key": "retry-observation-1",
            }
        ],
    }
    raw = make_raw_artifact(payload, idempotency_key="projection-retry-1")
    store = InMemoryObjectStore()
    repository = RecordingProjectionRepository(failures_remaining=1)
    service = VideoAnalysisService(store, repository)
    context = make_context(artifact_ref=raw.reference)

    with pytest.raises(TimeoutError):
        service.process_provider_artifact(raw, context)
    assert store.contains(raw.reference.storage_key)

    committed = service.process_provider_artifact(raw, context)
    replayed = service.process_provider_artifact(raw, context)

    assert committed.projection.projection_id == replayed.projection.projection_id
    assert committed.projection.digest() == replayed.projection.digest()
    assert not committed.idempotent_replay
    assert replayed.idempotent_replay
    assert len(repository.by_key) == 1
