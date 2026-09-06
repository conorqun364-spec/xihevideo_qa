from __future__ import annotations

import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Barrier

import pytest

from xihevideo_causal_qa.media.ffprobe_timestamps import FfprobeResult
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.media_fingerprint import compute_source_checksum
from xihevideo_causal_qa.services.migrations import MigrationRunner
from xihevideo_causal_qa.services.revision_contracts import ProcessingPolicySnapshot
from xihevideo_causal_qa.services.revision_service import (
    MediaRevisionKey,
    RevisionReadiness,
    RevisionService,
    RevisionStageStatus,
)
from xihevideo_causal_qa.storage.media_repository import MediaRepository


CREATED_AT = datetime(2026, 9, 6, 12, 0, tzinfo=timezone.utc)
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
        {"frame_sampling_method": "fps_change", "max_frames": 120},
        policy_snapshot_id="policy-1",
    )


def readiness(revision_id: str, **overrides: RevisionStageStatus) -> RevisionReadiness:
    statuses = {
        "source_checksum": RevisionStageStatus.READY,
        "media_probe": RevisionStageStatus.READY,
        "timeline": RevisionStageStatus.READY,
    }
    statuses.update(overrides)
    return RevisionReadiness(
        revision_id=revision_id,
        required_stage_status=statuses,
    )


def make_service(
    connection: sqlite3.Connection,
    storage_paths: dict[str, Path],
) -> RevisionService:
    repository = MediaRepository(
        connection,
        storage_checksum_reader=lambda storage_key: compute_source_checksum(
            str(storage_paths[storage_key])
        ),
    )
    return RevisionService(
        repository,
        policy_snapshot=policy(),
        probe_runner=FixtureRunner(),
        clock=lambda: CREATED_AT,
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


def active_pointer(connection: sqlite3.Connection) -> str | None:
    row = connection.execute(
        "SELECT active_original_revision_id FROM original_videos "
        "WHERE tenant_id = 'tenant-1' AND organization_id = 'org-1' "
        "AND video_id = 'video-1'"
    ).fetchone()
    return None if row is None else row[0]


def active_pointer_state(
    connection: sqlite3.Connection,
) -> tuple[str | None, str | None] | None:
    return connection.execute(
        "SELECT active_original_revision_id, expected_previous_revision_id "
        "FROM original_videos "
        "WHERE tenant_id = 'tenant-1' AND organization_id = 'org-1' "
        "AND video_id = 'video-1'"
    ).fetchone()


def revision_status(connection: sqlite3.Connection, revision_id: str) -> tuple[str, str | None]:
    row = connection.execute(
        "SELECT status, stale_reason_code FROM original_video_revisions "
        "WHERE revision_id = ?",
        (revision_id,),
    ).fetchone()
    assert row is not None
    return row[0], row[1]


def test_repository_enables_sqlite_foreign_keys_before_use() -> None:
    connection = sqlite3.connect(":memory:")
    assert connection.execute("PRAGMA foreign_keys").fetchone() == (0,)

    MediaRepository(connection, storage_checksum_reader=lambda _: "unused")

    assert connection.execute("PRAGMA foreign_keys").fetchone() == (1,)


def test_repository_fails_closed_when_open_transaction_blocks_fk_enforcement() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("BEGIN")

    with pytest.raises(ContractError) as exc_info:
        MediaRepository(connection, storage_checksum_reader=lambda _: "unused")

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID
    assert exc_info.value.details == {
        "foreign_keys": 0,
        "in_transaction": True,
    }
    assert connection.in_transaction
    assert connection.execute("PRAGMA foreign_keys").fetchone() == (0,)


def test_repository_allows_open_transaction_when_foreign_keys_are_enabled() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("BEGIN")

    repository = MediaRepository(
        connection,
        storage_checksum_reader=lambda _: "storage-checksum",
    )

    assert repository.read_storage_checksum("storage-key") == "storage-checksum"
    assert connection.in_transaction
    assert connection.execute("PRAGMA foreign_keys").fetchone() == (1,)


def test_publish_requires_all_required_stages(tmp_path: Path) -> None:
    connection = sqlite3.connect(":memory:")
    MigrationRunner().apply(connection)
    storage_paths: dict[str, Path] = {}
    service = make_service(connection, storage_paths)
    candidate = create_revision(service, tmp_path, storage_paths, "candidate", b"candidate")

    result = service.publish_revision(
        candidate.revision.revision_id,
        expected_active_revision_id=None,
        readiness=readiness(
            candidate.revision.revision_id,
            timeline=RevisionStageStatus.PENDING,
        ),
    )

    assert not result.published
    assert result.error_code is ErrorCode.REVISION_NOT_READY
    assert result.active_revision_id is None
    assert active_pointer(connection) is None
    assert revision_status(connection, candidate.revision.revision_id) == ("staged", None)
    assert connection.execute(
        "SELECT COUNT(*) FROM media_revision_publications"
    ).fetchone() == (0,)


def test_publish_cas_conflict_preserves_previous_active_pointer(tmp_path: Path) -> None:
    connection = sqlite3.connect(":memory:")
    MigrationRunner().apply(connection)
    storage_paths: dict[str, Path] = {}
    service = make_service(connection, storage_paths)
    first = create_revision(service, tmp_path, storage_paths, "first", b"first")
    second = create_revision(service, tmp_path, storage_paths, "second", b"second")
    first_id = first.revision.revision_id
    second_id = second.revision.revision_id
    published = service.publish_revision(first_id, None, readiness(first_id))
    assert published.published

    conflict = service.publish_revision(second_id, None, readiness(second_id))

    assert not conflict.published
    assert conflict.error_code is ErrorCode.CAS_CONFLICT
    assert conflict.active_revision_id == first_id
    assert conflict.previous_revision_id == first_id
    assert active_pointer(connection) == first_id
    assert active_pointer_state(connection) == (first_id, None)
    assert revision_status(connection, first_id) == ("active", None)
    assert revision_status(connection, second_id) == ("staged", None)
    assert connection.execute(
        "SELECT COUNT(*) FROM media_revision_publications"
    ).fetchone() == (1,)


def test_successful_publish_updates_status_and_preserves_lineage(tmp_path: Path) -> None:
    connection = sqlite3.connect(":memory:")
    MigrationRunner().apply(connection)
    storage_paths: dict[str, Path] = {}
    service = make_service(connection, storage_paths)
    first = create_revision(service, tmp_path, storage_paths, "first", b"first")
    second = create_revision(service, tmp_path, storage_paths, "second", b"second")
    first_id = first.revision.revision_id
    second_id = second.revision.revision_id
    assert service.publish_revision(first_id, None, readiness(first_id)).published

    result = service.publish_revision(second_id, first_id, readiness(second_id))

    assert result.published
    assert result.active_revision_id == second_id
    assert result.previous_revision_id == first_id
    assert active_pointer(connection) == second_id
    assert active_pointer_state(connection) == (second_id, first_id)
    assert revision_status(connection, first_id) == ("stale", "superseded")
    assert revision_status(connection, second_id) == ("active", None)
    lineage = tuple(
        connection.execute(
            "SELECT previous_revision_id, active_revision_id "
            "FROM media_revision_publications ORDER BY publication_sequence"
        )
    )
    assert lineage == ((None, first_id), (first_id, second_id))
    assert connection.execute(
        "SELECT COUNT(*) FROM original_video_revisions"
    ).fetchone() == (2,)


def test_publication_lineage_insert_failure_rolls_back_pointer_and_statuses(
    tmp_path: Path,
) -> None:
    connection = sqlite3.connect(":memory:")
    MigrationRunner().apply(connection)
    storage_paths: dict[str, Path] = {}
    service = make_service(connection, storage_paths)
    first = create_revision(service, tmp_path, storage_paths, "first", b"first")
    second = create_revision(service, tmp_path, storage_paths, "second", b"second")
    first_id = first.revision.revision_id
    second_id = second.revision.revision_id
    assert service.publish_revision(first_id, None, readiness(first_id)).published
    connection.execute(
        "CREATE TRIGGER inject_publication_lineage_failure "
        "BEFORE INSERT ON media_revision_publications "
        "BEGIN SELECT RAISE(ABORT, 'injected publication lineage failure'); END"
    )

    with pytest.raises(
        sqlite3.IntegrityError,
        match="injected publication lineage failure",
    ):
        service.publish_revision(second_id, first_id, readiness(second_id))

    assert active_pointer_state(connection) == (first_id, None)
    assert revision_status(connection, first_id) == ("active", None)
    assert revision_status(connection, second_id) == ("staged", None)
    assert tuple(
        connection.execute(
            "SELECT previous_revision_id, active_revision_id "
            "FROM media_revision_publications ORDER BY publication_sequence"
        )
    ) == ((None, first_id),)
    assert not connection.in_transaction


def test_rollback_repoints_to_previous_revision_and_preserves_rows(
    tmp_path: Path,
) -> None:
    connection = sqlite3.connect(":memory:")
    MigrationRunner().apply(connection)
    storage_paths: dict[str, Path] = {}
    service = make_service(connection, storage_paths)
    first = create_revision(service, tmp_path, storage_paths, "first", b"first")
    second = create_revision(service, tmp_path, storage_paths, "second", b"second")
    first_id = first.revision.revision_id
    second_id = second.revision.revision_id
    assert service.publish_revision(first_id, None, readiness(first_id)).published
    assert service.publish_revision(second_id, first_id, readiness(second_id)).published

    rolled_back = service.publish_revision(first_id, second_id, readiness(first_id))

    assert rolled_back.published
    assert rolled_back.active_revision_id == first_id
    assert rolled_back.previous_revision_id == second_id
    assert active_pointer_state(connection) == (first_id, second_id)
    assert revision_status(connection, first_id) == ("active", None)
    assert revision_status(connection, second_id) == ("stale", "superseded")
    assert connection.execute(
        "SELECT COUNT(*) FROM original_video_revisions"
    ).fetchone() == (2,)
    assert tuple(
        connection.execute(
            "SELECT previous_revision_id, active_revision_id "
            "FROM media_revision_publications ORDER BY publication_sequence"
        )
    ) == ((None, first_id), (first_id, second_id), (second_id, first_id))


def test_mark_revision_stale_is_metadata_only_and_does_not_move_pointer(
    tmp_path: Path,
) -> None:
    connection = sqlite3.connect(":memory:")
    MigrationRunner().apply(connection)
    storage_paths: dict[str, Path] = {}
    service = make_service(connection, storage_paths)
    candidate = create_revision(service, tmp_path, storage_paths, "candidate", b"candidate")
    revision_id = candidate.revision.revision_id
    assert service.publish_revision(revision_id, None, readiness(revision_id)).published

    service.mark_revision_stale(revision_id, "mapping_invalid")

    assert active_pointer(connection) == revision_id
    assert active_pointer_state(connection) == (revision_id, None)
    assert revision_status(connection, revision_id) == ("stale", "mapping_invalid")
    assert connection.execute(
        "SELECT storage_key, source_checksum FROM original_video_revisions "
        "WHERE revision_id = ?",
        (revision_id,),
    ).fetchone() == (candidate.storage_key, candidate.revision.source_checksum)


def test_concurrent_publish_has_one_winner_and_one_cas_conflict(tmp_path: Path) -> None:
    database_path = tmp_path / "media.db"
    setup_connection = sqlite3.connect(database_path)
    MigrationRunner().apply(setup_connection)
    storage_paths: dict[str, Path] = {}
    setup_service = make_service(setup_connection, storage_paths)
    first = create_revision(setup_service, tmp_path, storage_paths, "first", b"first")
    second = create_revision(setup_service, tmp_path, storage_paths, "second", b"second")
    third = create_revision(setup_service, tmp_path, storage_paths, "third", b"third")
    first_id = first.revision.revision_id
    assert setup_service.publish_revision(first_id, None, readiness(first_id)).published
    setup_connection.close()

    barrier = Barrier(2)

    def publish(candidate_id: str):
        connection = sqlite3.connect(database_path, timeout=5)
        try:
            service = make_service(connection, storage_paths)
            barrier.wait(timeout=5)
            return service.publish_revision(
                candidate_id,
                first_id,
                readiness(candidate_id),
            )
        finally:
            connection.close()

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = tuple(
            executor.map(
                publish,
                (second.revision.revision_id, third.revision.revision_id),
            )
        )

    assert sorted(result.published for result in results) == [False, True]
    assert sorted(
        result.error_code.value if result.error_code is not None else "published"
        for result in results
    ) == ["cas_conflict", "published"]
    winner = next(result for result in results if result.published)
    loser = next(result for result in results if not result.published)
    assert loser.active_revision_id == winner.active_revision_id

    verification_connection = sqlite3.connect(database_path)
    try:
        assert active_pointer(verification_connection) == winner.active_revision_id
        assert verification_connection.execute(
            "SELECT COUNT(*) FROM media_revision_publications"
        ).fetchone() == (2,)
        assert revision_status(verification_connection, first_id) == ("stale", "superseded")
        assert revision_status(
            verification_connection,
            winner.active_revision_id,
        ) == ("active", None)
    finally:
        verification_connection.close()
