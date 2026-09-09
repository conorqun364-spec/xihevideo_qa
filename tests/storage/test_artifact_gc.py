from __future__ import annotations

import hashlib
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from xihevideo_causal_qa.media.timeline import GlobalTimeSpan
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.migrations import MigrationRunner
from xihevideo_causal_qa.services.revision_contracts import ScopeContext
from xihevideo_causal_qa.storage.artifact_gc import (
    ArtifactGC,
    PhysicalSegmentKey,
    ProducedArtifact,
)
from xihevideo_causal_qa.storage.media_repository import MediaRepository
from xihevideo_causal_qa.storage.object_store import InMemoryObjectStore


NOW = datetime(2026, 9, 8, 12, 0, tzinfo=timezone.utc)
CHECKSUM = f"sha256:{'a' * 64}"


def checksum(payload: bytes) -> str:
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def make_repository() -> tuple[MediaRepository, sqlite3.Connection]:
    connection = sqlite3.connect(":memory:")
    MigrationRunner().apply(connection)
    connection.execute(
        "INSERT INTO processing_policy_snapshots VALUES (?, ?, ?, ?, ?, ?)",
        ("policy-1", "1.0.0", "{}", "sha256:policy", "sha256:sample", NOW.isoformat()),
    )
    connection.execute(
        "INSERT INTO original_videos(tenant_id, organization_id, video_id, created_at, updated_at) "
        "VALUES (?, ?, ?, ?, ?)",
        ("tenant-1", "org-1", "video-1", NOW.isoformat(), NOW.isoformat()),
    )
    connection.execute(
        "INSERT INTO original_video_revisions("
        "revision_id, tenant_id, organization_id, video_id, source_checksum, storage_checksum, "
        "media_fingerprint, timeline_version, policy_snapshot_id, policy_config_hash, "
        "sampling_profile_hash, storage_key, duration_ms, source_timebase, status, "
        "provenance_json, created_at, status_updated_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "revision-1", "tenant-1", "org-1", "video-1", CHECKSUM, CHECKSUM,
            "sha256:fingerprint", "timeline-1", "policy-1", "sha256:policy",
            "sha256:sample", "original/video-1.mp4", 10_000, "1/90000", "staged",
            '["fixture"]', NOW.isoformat(), NOW.isoformat(),
        ),
    )
    connection.commit()
    repository = MediaRepository(connection, storage_checksum_reader=lambda _: CHECKSUM)
    return repository, connection


def make_scope() -> ScopeContext:
    return ScopeContext(
        tenant_id="tenant-1",
        organization_id="org-1",
        video_id="video-1",
        source_checksum=CHECKSUM,
        revision_id="revision-1",
        timeline_version="timeline-1",
        provenance=("fixture",),
    )


def make_key(**overrides: object) -> PhysicalSegmentKey:
    values: dict[str, object] = {
        "scope": make_scope(),
        "policy_config_hash": "sha256:policy",
        "plan_version": "plan-1",
        "requested_range": GlobalTimeSpan(100, 500),
        "timestamp_mapping_version": "pts-map-1",
    }
    values.update(overrides)
    return PhysicalSegmentKey(**values)


def make_gc(
    *,
    repository: MediaRepository,
    store: InMemoryObjectStore,
) -> ArtifactGC:
    return ArtifactGC(repository, store, clock=lambda: NOW)


def producer(payload: bytes = b"segment-bytes") -> ProducedArtifact:
    return ProducedArtifact(
        payload=payload,
        actual_range=GlobalTimeSpan(120, 480),
        timeline_origin_ms=120,
        source_timebase="1/90000",
        expires_at=NOW - timedelta(seconds=1),
        provenance=("producer:test",),
    )


def test_cache_hit_rejects_wrong_policy_or_timeline() -> None:
    repository, _ = make_repository()
    store = InMemoryObjectStore()
    gc = make_gc(repository=repository, store=store)
    first = gc.get_or_create_physical_segment(make_key(), lambda: producer())

    with pytest.raises(ContractError) as wrong_policy:
        gc.get_or_create_physical_segment(
            make_key(policy_config_hash="sha256:other"),
            lambda: producer(b"must-not-run"),
        )
    assert wrong_policy.value.code is ErrorCode.REVISION_MISMATCH

    with pytest.raises(ContractError) as wrong_mapping:
        gc.get_or_create_physical_segment(
            make_key(timestamp_mapping_version="pts-map-2"),
            lambda: producer(b"must-not-run"),
        )
    assert wrong_mapping.value.code is ErrorCode.MAPPING_INVALID
    assert first.artifact.storage_key in store.keys()


def test_lease_prevents_cleanup_until_release() -> None:
    repository, _ = make_repository()
    store = InMemoryObjectStore()
    gc = make_gc(repository=repository, store=store)
    segment = gc.get_or_create_physical_segment(make_key(), lambda: producer())
    lease = gc.acquire_artifact_lease(
        artifact_id=segment.artifact.artifact_id,
        owner_id="worker-1",
        ttl_seconds=60,
    )

    protected = gc.collect_expired_artifacts(NOW)
    assert segment.artifact.artifact_id in protected.skipped_artifact_ids
    assert segment.artifact.storage_key in store.keys()

    gc.release_artifact_lease(lease)
    cleaned = gc.collect_expired_artifacts(NOW)
    assert segment.artifact.artifact_id in cleaned.deleted_artifact_ids
    assert segment.artifact.storage_key not in store.keys()


def test_answer_trace_reference_blocks_ttl_cleanup() -> None:
    repository, _ = make_repository()
    store = InMemoryObjectStore()
    gc = make_gc(repository=repository, store=store)
    segment = gc.get_or_create_physical_segment(make_key(), lambda: producer())
    gc.add_active_reference(
        segment.artifact.artifact_id,
        reference_type="answer_trace",
        owner_id="trace-1",
    )

    report = gc.collect_expired_artifacts(NOW)
    assert segment.artifact.artifact_id in report.skipped_artifact_ids
    assert segment.artifact.storage_key in store.keys()


def test_object_delete_failure_keeps_lineage_and_marks_retryable() -> None:
    repository, connection = make_repository()
    store = InMemoryObjectStore(fail_delete=True)
    gc = make_gc(repository=repository, store=store)
    segment = gc.get_or_create_physical_segment(make_key(), lambda: producer())

    report = gc.collect_expired_artifacts(NOW)
    assert report.failed_artifacts[segment.artifact.artifact_id] == "cleanup_failed"
    assert connection.execute(
        "SELECT cleanup_status FROM physical_artifacts WHERE artifact_id = ?",
        (segment.artifact.artifact_id,),
    ).fetchone() == ("cleanup_failed",)
    assert connection.execute(
        "SELECT COUNT(*) FROM physical_segments WHERE physical_segment_id = ?",
        (segment.physical_segment_id,),
    ).fetchone() == (1,)


def test_rebuild_uses_revision_checksum_in_storage_key() -> None:
    repository, _ = make_repository()
    store = InMemoryObjectStore()
    gc = make_gc(repository=repository, store=store)
    segment = gc.get_or_create_physical_segment(make_key(), lambda: producer())
    assert f"/{CHECKSUM}/" in segment.artifact.storage_key
