from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.storage.artifact_contracts import (
    ARTIFACT_SCHEMA_DIGEST,
    ARTIFACT_SCHEMA_VERSION,
    ArtifactKind,
    ArtifactLease,
    ArtifactRef,
    CleanupReport,
)

from tests.media.test_revision_scope_contract import make_scope


def test_artifact_ref_is_content_addressed_and_scope_bound() -> None:
    created_at = datetime(2026, 9, 5, 1, 0, tzinfo=timezone.utc)
    first = ArtifactRef.create(
        kind=ArtifactKind.MEDIA_SEGMENT,
        scope=make_scope(),
        storage_key="derived/video-1/segment-1.mp4",
        content_digest="sha256:segment-1",
        size_bytes=1024,
        media_type="video/mp4",
        source_refs=("revision-1",),
        provenance=("segment-producer:v1",),
        created_at=created_at,
    )
    second = ArtifactRef.create(
        kind=ArtifactKind.MEDIA_SEGMENT,
        scope=make_scope(),
        storage_key="derived/video-1/segment-1.mp4",
        content_digest="sha256:segment-1",
        size_bytes=1024,
        media_type="video/mp4",
        source_refs=("revision-1",),
        provenance=("segment-producer:v1",),
        created_at=created_at + timedelta(minutes=1),
    )

    assert first.artifact_id == second.artifact_id
    assert first.scope == make_scope()


def test_artifact_contract_has_a_versioned_schema_digest() -> None:
    assert ARTIFACT_SCHEMA_VERSION == "2.0.0"
    assert ARTIFACT_SCHEMA_DIGEST.startswith("sha256:")


def test_artifact_ref_rejects_untrusted_identity_fields() -> None:
    with pytest.raises(ValueError) as exc_info:
        ArtifactRef.create(
            kind=ArtifactKind.RUNTIME_OBSERVATION,
            scope=make_scope(),
            storage_key="",
            content_digest="sha256:observation-1",
            size_bytes=-1,
            media_type="application/json",
            source_refs=(),
            provenance=("runtime:run-1",),
            created_at=datetime(2026, 9, 5, 1, 0),
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.CONTRACT_INVALID


def test_artifact_lease_is_explicitly_released_and_never_extended_in_place() -> None:
    acquired_at = datetime(2026, 9, 5, 1, 0, tzinfo=timezone.utc)
    lease = ArtifactLease.create(
        artifact_id="artifact-1",
        owner_id="run-1",
        acquired_at=acquired_at,
        expires_at=acquired_at + timedelta(minutes=5),
    )
    released = lease.release(acquired_at + timedelta(minutes=1))

    assert lease.released_at is None
    assert released.lease_id == lease.lease_id
    assert released.released_at == acquired_at + timedelta(minutes=1)
    with pytest.raises(ValueError):
        released.release(acquired_at + timedelta(minutes=2))


def test_cleanup_report_preserves_retryable_failures() -> None:
    report = CleanupReport(
        attempted_artifact_ids=("artifact-1", "artifact-2"),
        deleted_artifact_ids=("artifact-1",),
        skipped_artifact_ids=(),
        failed_artifacts={"artifact-2": "object_delete_failed"},
        completed_at=datetime(2026, 9, 5, 1, 0, tzinfo=timezone.utc),
    )

    assert report.retryable_artifact_ids == ("artifact-2",)
