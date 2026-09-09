from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from xihevideo_causal_qa.media.ffprobe_timestamps import FfprobeResult, RawTimestamp
from xihevideo_causal_qa.media.pts_mapping import build_pts_mapping
from xihevideo_causal_qa.media.readiness import MappingCoverage, MediaReadiness
from xihevideo_causal_qa.media.timeline import TimestampPair
from xihevideo_causal_qa.runtime.errors import CausalQAError, ErrorCode
from xihevideo_causal_qa.services.migrations import MigrationRunner
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan,
    ProcessingPolicySnapshot,
    ScopeContext,
)
from xihevideo_causal_qa.services.revision_service import (
    MediaRevisionKey,
    RevisionService,
    RevisionReadiness,
    RevisionStageStatus,
)
from xihevideo_causal_qa.storage.artifact_gc import (
    ArtifactGC,
    PhysicalSegmentKey,
    ProducedArtifact,
)
from xihevideo_causal_qa.storage.media_repository import MediaRepository, RevisionMetadata
from xihevideo_causal_qa.storage.object_store import InMemoryObjectStore


CREATED_AT = datetime(2026, 9, 8, 12, 0, tzinfo=timezone.utc)
FIXTURE_PATH = Path(__file__).parents[1] / "fixtures" / "media" / "cfr.json"


class FixtureRunner:
    def run(
        self,
        command: tuple[str, ...],
        *,
        idempotency_key: str,
    ) -> FfprobeResult:
        return FfprobeResult(returncode=0, stdout=FIXTURE_PATH.read_text("utf-8"))


def checksum(payload: bytes) -> str:
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def policy() -> ProcessingPolicySnapshot:
    return ProcessingPolicySnapshot.freeze(
        {
            "frame_sampling_method": "fps_change",
            "max_frames": 120,
            "mapping_max_error_ms": 1,
        },
        policy_snapshot_id="policy-3a6",
    )


def make_service(
    connection: sqlite3.Connection,
    storage_paths: dict[str, Path],
) -> tuple[RevisionService, ProcessingPolicySnapshot]:
    MigrationRunner().apply(connection)
    repository = MediaRepository(
        connection,
        storage_checksum_reader=lambda storage_key: checksum(
            storage_paths[storage_key].read_bytes()
        ),
    )
    frozen_policy = policy()
    return (
        RevisionService(
            repository,
            policy_snapshot=frozen_policy,
            probe_runner=FixtureRunner(),
            clock=lambda: CREATED_AT,
        ),
        frozen_policy,
    )


def create_revision(
    service: RevisionService,
    tmp_path: Path,
    storage_paths: dict[str, Path],
    name: str,
    payload: bytes,
):
    source_path = tmp_path / f"{name}-source.mp4"
    stored_path = tmp_path / f"{name}-stored.mp4"
    source_path.write_bytes(payload)
    stored_path.write_bytes(payload)
    storage_key = f"original/tenant-1/org-1/video-1/{name}.mp4"
    storage_paths[storage_key] = stored_path
    key = MediaRevisionKey(
        tenant_id="tenant-1",
        organization_id="org-1",
        video_id="video-1",
        source_checksum=checksum(payload),
    )
    return service.create_or_get_source_revision(key, str(source_path), storage_key)


def full_mapping(record, frozen_policy: ProcessingPolicySnapshot):
    source_checksum = record.revision.source_checksum
    pairs = (
        (0, 0, 90_000),
        (90_000, 90_000, 90_180),
    )
    timestamps = tuple(
        TimestampPair(
            local=RawTimestamp(0, local_pts, "1/90000", duration_pts),
            original=RawTimestamp(0, original_pts, "1/90000", duration_pts),
            source_checksum=source_checksum,
        )
        for local_pts, original_pts, duration_pts in pairs
    )
    return build_pts_mapping(
        timestamps,
        record.revision,
        policy=frozen_policy,
    )


def scope_for(record) -> ScopeContext:
    return ScopeContext(
        tenant_id="tenant-1",
        organization_id="org-1",
        video_id="video-1",
        source_checksum=record.revision.source_checksum,
        revision_id=record.revision.revision_id,
        timeline_version=record.revision.timeline_version,
        provenance=("test:integration",),
    )


def active_revision_id(connection: sqlite3.Connection) -> str | None:
    row = connection.execute(
        "SELECT active_original_revision_id FROM original_videos "
        "WHERE tenant_id = 'tenant-1' AND organization_id = 'org-1' "
        "AND video_id = 'video-1'"
    ).fetchone()
    return None if row is None else row[0]


def test_integration_requires_checksum_timeline_and_mapping_coverage(
    tmp_path: Path,
) -> None:
    connection = sqlite3.connect(":memory:")
    storage_paths: dict[str, Path] = {}
    service, frozen_policy = make_service(connection, storage_paths)
    record = create_revision(
        service,
        tmp_path,
        storage_paths,
        "candidate",
        b"candidate source",
    )

    before = service.validate_media_revision(record.revision.revision_id)

    assert isinstance(before, MediaReadiness)
    assert before.checksum_ok
    assert before.timeline_ok
    assert not before.mapping_coverage.complete
    assert before.artifact_integrity
    assert not before.publishable
    assert (
        before.required_stage_status["mapping_coverage"]
        is RevisionStageStatus.PENDING
    )

    service.commit_mapping(
        record.revision.revision_id,
        full_mapping(record, frozen_policy),
    )
    after = service.validate_media_revision(record.revision.revision_id)

    assert after.mapping_coverage.complete
    assert after.publishable
    assert all(
        status is RevisionStageStatus.READY
        for status in after.required_stage_status.values()
    )


def test_partial_mapping_cannot_publish_active_revision(tmp_path: Path) -> None:
    connection = sqlite3.connect(":memory:")
    storage_paths: dict[str, Path] = {}
    service, frozen_policy = make_service(connection, storage_paths)
    first = create_revision(service, tmp_path, storage_paths, "first", b"first")
    second = create_revision(service, tmp_path, storage_paths, "second", b"second")
    first_id = first.revision.revision_id
    second_id = second.revision.revision_id

    service.commit_mapping(first_id, full_mapping(first, frozen_policy))
    assert service.publish_if_ready(first_id, None).published

    partial = full_mapping(second, frozen_policy)
    partial = replace(partial, rows=partial.rows[:-1])
    with pytest.raises(CausalQAError) as exc_info:
        service.commit_mapping(second_id, partial)
    assert exc_info.value.code is ErrorCode.MAPPING_INVALID

    result = service.publish_if_ready(second_id, first_id)
    assert not result.published
    assert result.error_code is ErrorCode.REVISION_NOT_READY
    assert active_revision_id(connection) == first_id


def test_publish_failure_keeps_previous_revision_queryable(tmp_path: Path) -> None:
    connection = sqlite3.connect(":memory:")
    storage_paths: dict[str, Path] = {}
    service, frozen_policy = make_service(connection, storage_paths)
    first = create_revision(service, tmp_path, storage_paths, "first", b"first")
    second = create_revision(service, tmp_path, storage_paths, "second", b"second")
    first_id = first.revision.revision_id
    second_id = second.revision.revision_id

    service.commit_mapping(first_id, full_mapping(first, frozen_policy))
    service.commit_mapping(second_id, full_mapping(second, frozen_policy))
    assert service.publish_if_ready(first_id, None).published

    conflict = service.publish_if_ready(second_id, None)

    assert not conflict.published
    assert conflict.error_code is ErrorCode.CAS_CONFLICT
    assert conflict.active_revision_id == first_id
    assert active_revision_id(connection) == first_id
    assert service.get_revision(scope_for(first)) == first


def test_new_revision_does_not_mutate_old_mapping_or_artifact_references(
    tmp_path: Path,
) -> None:
    connection = sqlite3.connect(":memory:")
    storage_paths: dict[str, Path] = {}
    service, frozen_policy = make_service(connection, storage_paths)
    first = create_revision(service, tmp_path, storage_paths, "first", b"first")
    second = create_revision(service, tmp_path, storage_paths, "second", b"second")
    first_mapping = full_mapping(first, frozen_policy)
    second_mapping = full_mapping(second, frozen_policy)
    service.commit_mapping(first.revision.revision_id, first_mapping)
    service.commit_mapping(second.revision.revision_id, second_mapping)

    store = InMemoryObjectStore()
    gc = ArtifactGC(
        MediaRepository(
            connection,
            storage_checksum_reader=lambda storage_key: checksum(
                storage_paths[storage_key].read_bytes()
            ),
        ),
        store,
        clock=lambda: CREATED_AT,
    )
    first_scope = scope_for(first)
    key = PhysicalSegmentKey(
        scope=first_scope,
        policy_config_hash=frozen_policy.config_hash,
        plan_version="plan-1",
        requested_range=GlobalTimeSpan(0, 1000),
        timestamp_mapping_version=first_mapping.timestamp_mapping_version,
        source_timebase="1/90000",
    )
    segment = gc.get_or_create_physical_segment(
        key,
        lambda: ProducedArtifact(
            payload=b"first-segment",
            actual_range=GlobalTimeSpan(0, 1000),
            timeline_origin_ms=0,
            source_timebase="1/90000",
            provenance=("test:integration",),
        ),
    )

    old_rows = tuple(
        connection.execute(
            "SELECT timestamp_mapping_version, local_ms, global_ms "
            "FROM original_pts_mappings "
            "WHERE original_video_revision_id = ? ORDER BY local_pts",
            (first.revision.revision_id,),
        )
    )
    old_artifact = connection.execute(
        "SELECT artifact_id, storage_key, original_video_revision_id "
        "FROM physical_artifacts WHERE artifact_id = ?",
        (segment.artifact.artifact_id,),
    ).fetchone()

    assert old_rows
    assert old_artifact == (
        segment.artifact.artifact_id,
        segment.artifact.storage_key,
        first.revision.revision_id,
    )
    assert connection.execute(
        "SELECT COUNT(*) FROM original_pts_mappings "
        "WHERE original_video_revision_id = ?",
        (second.revision.revision_id,),
    ).fetchone() == (len(second_mapping.rows),)
    assert tuple(
        connection.execute(
            "SELECT timestamp_mapping_version, local_ms, global_ms "
            "FROM original_pts_mappings "
            "WHERE original_video_revision_id = ? ORDER BY local_pts",
            (first.revision.revision_id,),
        )
    ) == old_rows


def test_readiness_requires_every_required_stage_status() -> None:
    readiness = MediaReadiness(
        revision_id="revision-1",
        checksum_ok=True,
        timeline_ok=True,
        mapping_coverage=MappingCoverage(
            complete=True,
            status="ready",
            row_count=2,
            covered_local_start_ms=0,
            covered_local_end_ms=100,
            expected_duration_ms=100,
            timestamp_mapping_version="pts-1",
        ),
        artifact_integrity=True,
        required_stage_status={"source_checksum": RevisionStageStatus.READY},
    )

    assert not readiness.publishable


def test_readiness_requires_media_mapping_and_artifact_stages() -> None:
    readiness = MediaReadiness(
        revision_id="revision-1",
        checksum_ok=True,
        timeline_ok=True,
        mapping_coverage=MappingCoverage(
            complete=True,
            status="ready",
            row_count=2,
            covered_local_start_ms=0,
            covered_local_end_ms=100,
            expected_duration_ms=100,
            timestamp_mapping_version="pts-1",
        ),
        artifact_integrity=True,
        required_stage_status={
            "source_checksum": RevisionStageStatus.READY,
            "media_probe": RevisionStageStatus.READY,
            "timeline": RevisionStageStatus.READY,
        },
    )

    assert not readiness.publishable
    assert readiness.incomplete_stages == (
        "artifact_integrity",
        "mapping_coverage",
    )


def test_committed_mapping_restores_exact_fractional_coordinates(
    tmp_path: Path,
) -> None:
    connection = sqlite3.connect(":memory:")
    storage_paths: dict[str, Path] = {}
    service, frozen_policy = make_service(connection, storage_paths)
    record = create_revision(service, tmp_path, storage_paths, "fractional", b"fractional")
    mapping = build_pts_mapping(
        (
            TimestampPair(
                RawTimestamp(0, 0, "1/3000"),
                RawTimestamp(0, 2, "1/3000"),
                record.revision.source_checksum,
            ),
            TimestampPair(
                RawTimestamp(0, 1000, "1/3000"),
                RawTimestamp(0, 1002, "1/3000"),
                record.revision.source_checksum,
            ),
        ),
        record.revision,
        policy=frozen_policy,
    )

    service.commit_mapping(record.revision.revision_id, mapping)
    stored = service._repository.list_pts_mappings(record.revision.revision_id)

    assert stored[0].rows[0].global_ms == mapping.rows[0].global_ms
    assert stored[0].rows[1].local_ms == mapping.rows[1].local_ms
    assert connection.execute(
        "SELECT typeof(local_ms), typeof(global_ms) FROM original_pts_mappings "
        "WHERE original_video_revision_id = ? ORDER BY local_pts LIMIT 1",
        (record.revision.revision_id,),
    ).fetchone() == ("text", "text")


def test_readiness_rejects_revision_identity_tampering_even_when_storage_checksum_matches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = sqlite3.connect(":memory:")
    storage_paths: dict[str, Path] = {}
    service, _ = make_service(connection, storage_paths)
    record = create_revision(service, tmp_path, storage_paths, "tampered", b"original")

    storage_path = storage_paths[record.storage_key]
    replacement = b"replacement bytes"
    replacement_checksum = checksum(replacement)
    storage_path.write_bytes(replacement)
    tampered_record = replace(
        record,
        revision=replace(record.revision, source_checksum=replacement_checksum),
    )
    original_metadata = service._repository.get_revision_metadata(
        record.revision.revision_id
    )
    tampered_metadata = RevisionMetadata(
        record=tampered_record,
        tenant_id="tenant-1",
        organization_id="org-1",
        storage_checksum=replacement_checksum,
        status=original_metadata.status,
        stale_reason_code=None,
    )
    monkeypatch.setattr(
        service._repository,
        "get_revision_metadata",
        lambda _revision_id: tampered_metadata,
    )

    readiness = service.validate_media_revision(record.revision.revision_id)

    assert readiness.checksum_ok
    assert not readiness.timeline_ok
    assert "timeline_identity_mismatch" in readiness.failure_reasons
