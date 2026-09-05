from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan,
    OriginalVideoRevision,
    ProcessingPolicySnapshot,
    RevisionMismatchError,
    ScopeContext,
    TimeBasis,
    validate_revision_identity,
    validate_revision_scope,
)


def make_scope(**overrides: object) -> ScopeContext:
    values: dict[str, object] = {
        "tenant_id": "tenant-1",
        "organization_id": "org-1",
        "video_id": "video-1",
        "source_checksum": "sha256:source-a",
        "revision_id": "revision-1",
        "timeline_version": "timeline-v1",
        "provenance": ("upload:source-a",),
    }
    values.update(overrides)
    return ScopeContext(**values)


def test_global_span_is_half_open_and_rejects_local_answer_time() -> None:
    span = GlobalTimeSpan(start_ms=100, end_ms=200)

    assert span.contains(100)
    assert span.contains(199)
    assert not span.contains(200)

    with pytest.raises(ValueError) as exc_info:
        GlobalTimeSpan(
            start_ms=100,
            end_ms=200,
            time_basis=TimeBasis.PHYSICAL_SEGMENT_LOCAL,
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.CONTRACT_INVALID


@pytest.mark.parametrize(
    ("start_ms", "end_ms"),
    [(-1, 1), (1, 1), (2, 1)],
)
def test_global_span_rejects_negative_or_empty_ranges(
    start_ms: int,
    end_ms: int,
) -> None:
    with pytest.raises(ValueError) as exc_info:
        GlobalTimeSpan(start_ms=start_ms, end_ms=end_ms)

    assert getattr(exc_info.value, "code", None) is ErrorCode.CONTRACT_INVALID


def test_scope_requires_timeline_and_rejects_cross_revision_merge() -> None:
    with pytest.raises(ValueError) as exc_info:
        make_scope(timeline_version="")
    assert getattr(exc_info.value, "code", None) is ErrorCode.CONTRACT_INVALID

    expected = make_scope()
    for field, value in (
        ("source_checksum", "sha256:source-b"),
        ("revision_id", "revision-2"),
        ("timeline_version", "timeline-v2"),
    ):
        with pytest.raises(RevisionMismatchError) as mismatch:
            validate_revision_scope(expected, make_scope(**{field: value}))
        assert mismatch.value.code is ErrorCode.REVISION_MISMATCH
        assert field in mismatch.value.details["mismatched_fields"]


def test_revision_is_immutable_and_id_cannot_be_reused_for_new_content() -> None:
    revision = OriginalVideoRevision(
        revision_id="revision-1",
        video_id="video-1",
        source_checksum="sha256:source-a",
        media_fingerprint="sha256:media-a",
        timeline_version="timeline-v1",
        provenance=("upload:source-a",),
    )

    with pytest.raises(FrozenInstanceError):
        revision.timeline_version = "timeline-v2"  # type: ignore[misc]

    changed = OriginalVideoRevision(
        revision_id="revision-1",
        video_id="video-1",
        source_checksum="sha256:source-b",
        media_fingerprint="sha256:media-b",
        timeline_version="timeline-v2",
        provenance=("upload:source-b",),
    )
    with pytest.raises(RevisionMismatchError):
        validate_revision_identity(revision, changed)


def test_policy_snapshot_digest_is_stable_and_rejects_unsupported_strategy() -> None:
    first = ProcessingPolicySnapshot.freeze(
        {
            "frame_sampling_method": "fps_change",
            "max_frames": 120,
            "scan_step_ms": 500,
        }
    )
    reordered = ProcessingPolicySnapshot.freeze(
        {
            "scan_step_ms": 500,
            "max_frames": 120,
            "frame_sampling_method": "fps_change",
        }
    )

    assert first.config_hash == reordered.config_hash
    assert first.sampling_profile_hash == reordered.sampling_profile_hash

    for method in ("auto", "hybrid", "xiherag"):
        with pytest.raises(ValueError) as exc_info:
            ProcessingPolicySnapshot.freeze({"frame_sampling_method": method})
        assert getattr(exc_info.value, "code", None) is ErrorCode.CONTRACT_INVALID
