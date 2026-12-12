from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from xihevideo_causal_qa.media.ffprobe_timestamps import FfprobeResult
from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.services.media_fingerprint import compute_source_checksum
from xihevideo_causal_qa.services.migrations import MigrationRunner
from xihevideo_causal_qa.services.revision_contracts import (
    ProcessingPolicySnapshot,
    RevisionMismatchError,
    ScopeContext,
)
from xihevideo_causal_qa.services.revision_service import (
    MediaRevisionKey,
    RevisionService,
)
from xihevideo_causal_qa.storage.media_repository import MediaRepository


CREATED_AT = datetime(2026, 9, 6, 12, 0, tzinfo=timezone.utc)
FIXTURE_PATH = Path(__file__).parents[1] / "fixtures" / "media" / "cfr.json"


class FixtureRunner:
    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    def run(
        self,
        command: tuple[str, ...],
        *,
        idempotency_key: str,
    ) -> FfprobeResult:
        assert idempotency_key.startswith("sha256:")
        self.calls.append(command)
        return FfprobeResult(returncode=0, stdout=FIXTURE_PATH.read_text("utf-8"))


def source_checksum(payload: bytes) -> str:
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def make_policy() -> ProcessingPolicySnapshot:
    return ProcessingPolicySnapshot.freeze(
        {
            "frame_sampling_method": "fps_change",
            "max_frames": 120,
            "scan_step_ms": 500,
        },
        policy_snapshot_id="policy-1",
    )


def make_service(
    connection: sqlite3.Connection,
    storage_paths: dict[str, Path],
) -> tuple[RevisionService, FixtureRunner, list[str]]:
    MigrationRunner().apply(connection)
    checksum_reads: list[str] = []

    def read_storage_checksum(storage_key: str) -> str:
        checksum_reads.append(storage_key)
        return compute_source_checksum(str(storage_paths[storage_key]))

    repository = MediaRepository(
        connection,
        storage_checksum_reader=read_storage_checksum,
    )
    runner = FixtureRunner()
    service = RevisionService(
        repository,
        policy_snapshot=make_policy(),
        probe_runner=runner,
        clock=lambda: CREATED_AT,
    )
    return service, runner, checksum_reads


def write_source(
    tmp_path: Path,
    storage_paths: dict[str, Path],
    name: str,
    payload: bytes,
    *,
    tenant_id: str = "tenant-1",
    organization_id: str = "org-1",
    video_id: str = "video-1",
) -> tuple[Path, str, MediaRevisionKey]:
    source_path = tmp_path / f"{name}-source.mp4"
    stored_path = tmp_path / f"{name}-stored.mp4"
    source_path.write_bytes(payload)
    stored_path.write_bytes(payload)
    storage_key = f"original/{tenant_id}/{organization_id}/{video_id}/{name}.mp4"
    storage_paths[storage_key] = stored_path
    return source_path, storage_key, MediaRevisionKey(
        tenant_id=tenant_id,
        organization_id=organization_id,
        video_id=video_id,
        source_checksum=source_checksum(payload),
    )


def scope_for(key: MediaRevisionKey, revision_id: str, timeline_version: str) -> ScopeContext:
    return ScopeContext(
        tenant_id=key.tenant_id,
        organization_id=key.organization_id,
        video_id=key.video_id,
        source_checksum=key.source_checksum,
        revision_id=revision_id,
        timeline_version=timeline_version,
        provenance=("test:revision-read",),
    )


def test_same_checksum_is_idempotent_and_does_not_duplicate_revision(
    tmp_path: Path,
) -> None:
    connection = sqlite3.connect(":memory:")
    storage_paths: dict[str, Path] = {}
    service, runner, checksum_reads = make_service(connection, storage_paths)
    source_path, storage_key, key = write_source(
        tmp_path,
        storage_paths,
        "source-a",
        b"same immutable source",
    )

    first = service.create_or_get_source_revision(key, str(source_path), storage_key)
    second = service.create_or_get_source_revision(key, str(source_path), storage_key)

    assert second == first
    assert len(runner.calls) == 1
    assert checksum_reads == [storage_key, storage_key]
    assert connection.execute(
        "SELECT COUNT(*) FROM original_video_revisions"
    ).fetchone() == (1,)
    assert connection.execute(
        "SELECT COUNT(*) FROM processing_policy_snapshots"
    ).fetchone() == (1,)


def test_reused_source_registers_new_policy_without_changing_source_identity(tmp_path: Path) -> None:
    connection = sqlite3.connect(":memory:")
    storage_paths: dict[str, Path] = {}
    service, runner, _ = make_service(connection, storage_paths)
    source_path, storage_key, key = write_source(tmp_path, storage_paths, "source-a", b"source")
    first = service.create_or_get_source_revision(key, str(source_path), storage_key)
    policy = ProcessingPolicySnapshot.freeze({**dict(make_policy().settings),
                                             "frame_sampling_method": "curvestream"})
    second_service = RevisionService(MediaRepository(connection, storage_checksum_reader=lambda name:
        compute_source_checksum(str(storage_paths[name]))), policy_snapshot=policy,
        probe_runner=runner, clock=lambda: CREATED_AT)
    second = second_service.create_or_get_source_revision(key, str(source_path), storage_key)
    assert second == first
    assert len(runner.calls) == 1
    assert connection.execute("SELECT config_hash FROM processing_policy_snapshots WHERE policy_snapshot_id=?",
                              (policy.policy_snapshot_id,)).fetchone() == (policy.config_hash,)
    assert connection.execute("SELECT COUNT(*) FROM original_video_revisions").fetchone() == (1,)


def test_reused_source_rejects_conflicting_policy_identity_and_releases_transaction(tmp_path: Path) -> None:
    connection = sqlite3.connect(":memory:")
    storage_paths: dict[str, Path] = {}
    service, runner, _ = make_service(connection, storage_paths)
    source_path, storage_key, key = write_source(tmp_path, storage_paths, "source-a", b"source")
    service.create_or_get_source_revision(key, str(source_path), storage_key)
    policy = ProcessingPolicySnapshot.freeze({**dict(make_policy().settings), "max_frames": 20},
                                             policy_snapshot_id=make_policy().policy_snapshot_id)
    second_service = RevisionService(MediaRepository(connection, storage_checksum_reader=lambda name:
        compute_source_checksum(str(storage_paths[name]))), policy_snapshot=policy,
        probe_runner=runner, clock=lambda: CREATED_AT)
    with pytest.raises(RevisionMismatchError, match="policy_snapshot_id"):
        second_service.create_or_get_source_revision(key, str(source_path), storage_key)
    assert not connection.in_transaction


def test_changed_content_creates_new_revision_without_overwriting_old_row(
    tmp_path: Path,
) -> None:
    connection = sqlite3.connect(":memory:")
    storage_paths: dict[str, Path] = {}
    service, _, _ = make_service(connection, storage_paths)
    source_a, storage_a, key_a = write_source(
        tmp_path,
        storage_paths,
        "source-a",
        b"source revision a",
    )
    source_b, storage_b, key_b = write_source(
        tmp_path,
        storage_paths,
        "source-b",
        b"source revision b",
    )

    first = service.create_or_get_source_revision(key_a, str(source_a), storage_a)
    second = service.create_or_get_source_revision(key_b, str(source_b), storage_b)

    assert first.revision.revision_id != second.revision.revision_id
    assert first.revision.source_checksum != second.revision.source_checksum
    assert service.get_revision(
        scope_for(
            key_a,
            first.revision.revision_id,
            first.revision.timeline_version,
        )
    ) == first
    assert connection.execute(
        "SELECT COUNT(*) FROM original_video_revisions"
    ).fetchone() == (2,)


def test_source_identity_is_scoped_by_tenant_and_organization(tmp_path: Path) -> None:
    connection = sqlite3.connect(":memory:")
    storage_paths: dict[str, Path] = {}
    service, _, _ = make_service(connection, storage_paths)
    payload = b"same bytes in separate organizations"
    source_a, storage_a, key_a = write_source(
        tmp_path,
        storage_paths,
        "org-a",
        payload,
        organization_id="org-a",
    )
    source_b, storage_b, key_b = write_source(
        tmp_path,
        storage_paths,
        "org-b",
        payload,
        organization_id="org-b",
    )

    first = service.create_or_get_source_revision(key_a, str(source_a), storage_a)
    second = service.create_or_get_source_revision(key_b, str(source_b), storage_b)

    assert first.revision.revision_id != second.revision.revision_id
    assert first.revision.source_checksum == second.revision.source_checksum
    assert connection.execute(
        "SELECT COUNT(*) FROM original_video_revisions"
    ).fetchone() == (2,)


def test_revision_read_requires_explicit_checksum_and_timeline(tmp_path: Path) -> None:
    connection = sqlite3.connect(":memory:")
    storage_paths: dict[str, Path] = {}
    service, _, _ = make_service(connection, storage_paths)
    source_path, storage_key, key = write_source(
        tmp_path,
        storage_paths,
        "source-a",
        b"revision identity",
    )
    record = service.create_or_get_source_revision(key, str(source_path), storage_key)
    scope = scope_for(
        key,
        record.revision.revision_id,
        record.revision.timeline_version,
    )

    assert service.get_revision(scope) == record

    mismatches = (
        (replace(scope, revision_id="revision-missing"), ErrorCode.REVISION_MISMATCH),
        (
            replace(scope, source_checksum=source_checksum(b"other source")),
            ErrorCode.REVISION_MISMATCH,
        ),
        (replace(scope, timeline_version="timeline-other"), ErrorCode.TIMELINE_MISMATCH),
    )
    for mismatched_scope, expected_code in mismatches:
        with pytest.raises(RevisionMismatchError) as exc_info:
            service.get_revision(mismatched_scope)
        assert exc_info.value.code is expected_code


def test_idempotent_create_and_get_revalidate_storage_checksum(tmp_path: Path) -> None:
    connection = sqlite3.connect(":memory:")
    storage_paths: dict[str, Path] = {}
    service, _, _ = make_service(connection, storage_paths)
    source_path, storage_key, key = write_source(
        tmp_path,
        storage_paths,
        "source-a",
        b"stored source",
    )
    record = service.create_or_get_source_revision(key, str(source_path), storage_key)
    storage_paths[storage_key].write_bytes(b"tampered stored source")

    with pytest.raises(RevisionMismatchError) as duplicate_error:
        service.create_or_get_source_revision(key, str(source_path), storage_key)
    assert duplicate_error.value.code is ErrorCode.REVISION_MISMATCH
    assert "storage_checksum" in duplicate_error.value.details["mismatched_fields"]

    with pytest.raises(RevisionMismatchError) as read_error:
        service.get_revision(
            scope_for(
                key,
                record.revision.revision_id,
                record.revision.timeline_version,
            )
        )
    assert read_error.value.code is ErrorCode.REVISION_MISMATCH
    assert "storage_checksum" in read_error.value.details["mismatched_fields"]


def test_source_path_checksum_must_match_the_declared_revision_key(
    tmp_path: Path,
) -> None:
    connection = sqlite3.connect(":memory:")
    storage_paths: dict[str, Path] = {}
    service, runner, _ = make_service(connection, storage_paths)
    source_path, storage_key, key = write_source(
        tmp_path,
        storage_paths,
        "source-a",
        b"declared source",
    )
    source_path.write_bytes(b"different local source")

    with pytest.raises(RevisionMismatchError) as exc_info:
        service.create_or_get_source_revision(key, str(source_path), storage_key)

    assert exc_info.value.code is ErrorCode.REVISION_MISMATCH
    assert "source_checksum" in exc_info.value.details["mismatched_fields"]
    assert runner.calls == []
    assert connection.execute(
        "SELECT COUNT(*) FROM original_video_revisions"
    ).fetchone() == (0,)


def test_storage_checksum_must_match_before_revision_creation(tmp_path: Path) -> None:
    connection = sqlite3.connect(":memory:")
    storage_paths: dict[str, Path] = {}
    service, runner, _ = make_service(connection, storage_paths)
    source_path, storage_key, key = write_source(
        tmp_path,
        storage_paths,
        "source-a",
        b"declared source",
    )
    storage_paths[storage_key].write_bytes(b"different stored source")

    with pytest.raises(RevisionMismatchError) as exc_info:
        service.create_or_get_source_revision(key, str(source_path), storage_key)

    assert exc_info.value.code is ErrorCode.REVISION_MISMATCH
    assert "storage_checksum" in exc_info.value.details["mismatched_fields"]
    assert runner.calls == []
    assert connection.execute(
        "SELECT COUNT(*) FROM original_video_revisions"
    ).fetchone() == (0,)
