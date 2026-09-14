from __future__ import annotations

import pytest

from xihevideo_causal_qa.events.evidence_projector import project_evidence
from xihevideo_causal_qa.events.observation import EvidenceModality, ObservationStatus
from xihevideo_causal_qa.events.provider_projection import (
    ProjectionStatus,
    project_action_observations,
    project_provider_payload,
)

from tests.events.projection_support import make_context


def action_payload() -> dict[str, object]:
    return {
        "status": "succeeded",
        "schema_version": "provider-v2",
        "actions": [
            {
                "action_type": "vehicle stop",
                "normalized_action_type": "vehicle_stop",
                "action_phase": "ongoing",
                "subject_refs": ["vehicle-7"],
                "object_refs": [],
                "track_refs": ["track-7"],
                "local_start_ms": 4_000,
                "local_end_ms": 7_000,
                "confidence": 0.91,
                "idempotency_key": "action-observation-1",
            }
        ],
    }


def test_action_provider_local_times_are_mapped_to_global_pts() -> None:
    result = project_provider_payload("action", action_payload(), make_context())

    assert result.status is ProjectionStatus.PROJECTED
    assert len(result.action_observations) == 1
    observation = result.action_observations[0]
    assert (observation.local_start_ms, observation.local_end_ms) == (4_000, 7_000)
    assert (observation.global_start_ms, observation.global_end_ms) == (
        183_520,
        186_520,
    )
    assert observation.requested_start_ms == 180_000
    assert observation.actual_first_pts_ms == 179_520
    assert observation.timeline_origin_ms == 179_520
    assert observation.timestamp_mapping_version == "pts-stream-copy-v1"


@pytest.mark.parametrize(
    "modality",
    ("asr", "ocr", "audio", "frame", "action", "object", "track", "sound"),
)
def test_asr_ocr_audio_and_frame_evidence_share_common_span_contract(
    modality: str,
) -> None:
    context = make_context(provider_name=modality)
    spans = project_evidence(
        modality,
        {
            "status": "succeeded",
            "evidence": [
                {
                    "modality": modality,
                    "local_start_ms": 500,
                    "local_end_ms": 1_500,
                    "root_family_seed": "shared-source-fragment",
                }
            ],
        },
        context,
    )

    assert len(spans) == 1
    span = spans[0]
    assert span.modality is EvidenceModality(modality)
    assert (span.global_start_ms, span.global_end_ms) == (180_020, 181_020)
    assert span.artifact_id == context.raw_artifact_ref.artifact_id
    assert span.source_digest == context.raw_artifact_ref.content_digest
    assert span.original_video_revision_id == context.revision.revision_id
    assert span.timestamp_mapping_version == context.mapping.timestamp_mapping_version


def test_legacy_candidate_segments_are_adapted_without_confirmed_status() -> None:
    observations = project_action_observations(
        {
            "status": "succeeded",
            "candidate_segments": [
                {
                    "label": "collision",
                    "start_ms": 2_000,
                    "end_ms": 2_600,
                    "status": "confirmed",
                    "confidence": 0.7,
                }
            ],
        },
        make_context(source_schema_version="legacy-candidate-segments-v1"),
    )

    assert len(observations) == 1
    observation = observations[0]
    assert observation.normalized_action_type == "collision"
    assert observation.status is ObservationStatus.UNRESOLVED
    assert observation.source_schema_version == "legacy-candidate-segments-v1"
    assert not hasattr(observation, "verification_status")
