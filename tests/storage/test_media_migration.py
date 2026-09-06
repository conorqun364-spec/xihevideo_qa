from __future__ import annotations

import sqlite3

import pytest

from xihevideo_causal_qa.services.migrations import MigrationRunner, discover_migrations


EXPECTED_MEDIA_TABLES = {
    "active_artifact_references",
    "artifact_leases",
    "analysis_window_mappings",
    "media_revision_publications",
    "original_pts_mappings",
    "original_video_revisions",
    "original_videos",
    "physical_artifacts",
    "physical_segments",
    "processing_policy_snapshots",
}


def table_names(connection: sqlite3.Connection) -> set[str]:
    return {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }


def table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}


def table_column_types(connection: sqlite3.Connection, table: str) -> dict[str, str]:
    return {
        row[1]: row[2].upper()
        for row in connection.execute(f"PRAGMA table_info({table})")
    }


def unique_indexes(connection: sqlite3.Connection, table: str) -> set[tuple[str, ...]]:
    indexes: set[tuple[str, ...]] = set()
    for row in connection.execute(f"PRAGMA index_list({table})"):
        if not row[2]:
            continue
        indexes.add(
            tuple(
                column[2]
                for column in connection.execute(f"PRAGMA index_info({row[1]})")
            )
        )
    return indexes


def test_media_migration_applies_after_0001_and_is_repeatable() -> None:
    migrations = discover_migrations()
    assert [migration.name for migration in migrations] == [
        "0001_contract_baseline.sql",
        "0002_media_timeline.sql",
    ]
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys = ON")

    baseline = MigrationRunner(migrations[:1]).apply(connection)
    upgraded = MigrationRunner(migrations).apply(connection)
    repeated = MigrationRunner(migrations).apply(connection)

    assert baseline.applied_versions == ("0001",)
    assert upgraded.applied_versions == ("0002",)
    assert upgraded.already_applied_versions == ("0001",)
    assert repeated.applied_versions == ()
    assert repeated.already_applied_versions == ("0001", "0002")
    assert EXPECTED_MEDIA_TABLES <= table_names(connection)


def test_media_migration_contains_complete_phase_owned_metadata_schema() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys = ON")
    MigrationRunner().apply(connection)

    required_columns = {
        "original_videos": {
            "tenant_id",
            "organization_id",
            "video_id",
            "active_original_revision_id",
            "expected_previous_revision_id",
        },
        "processing_policy_snapshots": {
            "policy_snapshot_id",
            "policy_version",
            "settings_json",
            "config_hash",
            "sampling_profile_hash",
            "created_at",
        },
        "original_video_revisions": {
            "revision_id",
            "tenant_id",
            "organization_id",
            "video_id",
            "source_checksum",
            "storage_checksum",
            "media_fingerprint",
            "timeline_version",
            "policy_snapshot_id",
            "policy_config_hash",
            "sampling_profile_hash",
            "storage_key",
            "duration_ms",
            "source_timebase",
            "status",
            "stale_reason_code",
            "provenance_json",
            "created_at",
            "status_updated_at",
        },
        "media_revision_publications": {
            "publication_id",
            "publication_sequence",
            "tenant_id",
            "organization_id",
            "video_id",
            "expected_previous_revision_id",
            "previous_revision_id",
            "active_revision_id",
            "published_at",
        },
        "original_pts_mappings": {
            "pts_mapping_id",
            "original_video_revision_id",
            "physical_segment_id",
            "analysis_window_id",
            "local_pts",
            "local_timebase",
            "original_pts",
            "source_timebase",
            "local_ms",
            "global_ms",
            "requested_start_ms",
            "actual_first_decode_pts_ms",
            "mapping_error_ms",
            "timestamp_mapping_version",
            "mapping_status",
            "provenance_json",
            "created_at",
        },
        "analysis_window_mappings": {
            "analysis_window_mapping_id",
            "original_video_revision_id",
            "physical_segment_id",
            "analysis_window_id",
            "local_start_ms",
            "local_end_ms",
            "global_start_ms",
            "global_end_ms",
            "timeline_origin_ms",
            "source_checksum",
            "timeline_version",
            "source_timebase",
            "timestamp_mapping_version",
            "mapping_status",
            "provenance_json",
            "created_at",
        },
        "physical_artifacts": {
            "artifact_id",
            "artifact_kind",
            "tenant_id",
            "organization_id",
            "video_id",
            "original_video_revision_id",
            "source_checksum",
            "timeline_version",
            "storage_key",
            "content_digest",
            "size_bytes",
            "media_type",
            "source_refs_json",
            "provenance_json",
            "ref_count",
            "retention_until",
            "cleanup_status",
            "created_at",
            "status_updated_at",
        },
        "physical_segments": {
            "physical_segment_id",
            "artifact_id",
            "original_video_revision_id",
            "analysis_window_id",
            "processing_shard_id",
            "policy_snapshot_id",
            "plan_version",
            "source_checksum",
            "timeline_version",
            "storage_key",
            "requested_start_ms",
            "requested_end_ms",
            "actual_first_pts_ms",
            "actual_last_pts_ms",
            "timeline_origin_ms",
            "source_timebase",
            "timestamp_mapping_version",
            "content_hash",
            "ref_count",
            "expires_at",
            "cache_status",
            "provenance_json",
            "created_at",
            "status_updated_at",
        },
        "artifact_leases": {
            "lease_id",
            "artifact_id",
            "owner_id",
            "acquired_at",
            "expires_at",
            "released_at",
        },
        "active_artifact_references": {
            "reference_id",
            "artifact_id",
            "reference_type",
            "owner_id",
            "created_at",
            "released_at",
        },
    }
    for table, columns in required_columns.items():
        assert columns <= table_columns(connection, table)

    assert (
        "tenant_id",
        "organization_id",
        "video_id",
        "source_checksum",
    ) in unique_indexes(connection, "original_video_revisions")

    for table in EXPECTED_MEDIA_TABLES:
        for column, declared_type in table_column_types(connection, table).items():
            assert "BLOB" not in declared_type
            assert "VECTOR" not in column.upper()


def insert_revision(
    connection: sqlite3.Connection,
    *,
    revision_id: str,
    organization_id: str,
    source_checksum: str,
) -> None:
    connection.execute(
        "INSERT INTO original_videos("
        "tenant_id, organization_id, video_id, created_at, updated_at"
        ") VALUES (?, ?, ?, ?, ?)",
        ("tenant-1", organization_id, "video-1", "created", "created"),
    )
    connection.execute(
        "INSERT INTO original_video_revisions("
        "revision_id, tenant_id, organization_id, video_id, source_checksum, "
        "storage_checksum, media_fingerprint, timeline_version, "
        "policy_snapshot_id, policy_config_hash, sampling_profile_hash, "
        "storage_key, duration_ms, source_timebase, status, provenance_json, "
        "created_at, status_updated_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            revision_id,
            "tenant-1",
            organization_id,
            "video-1",
            source_checksum,
            source_checksum,
            f"sha256:fingerprint-{revision_id}",
            f"timeline-{revision_id}",
            "policy-1",
            "sha256:policy",
            "sha256:sampling",
            f"original/tenant-1/{organization_id}/video-1/source.mp4",
            1000,
            "1/90000",
            "staged",
            "[]",
            "created",
            "created",
        ),
    )


def test_media_revision_source_identity_is_scope_qualified_and_immutable() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys = ON")
    MigrationRunner().apply(connection)
    connection.execute(
        "INSERT INTO processing_policy_snapshots("
        "policy_snapshot_id, policy_version, settings_json, config_hash, "
        "sampling_profile_hash, created_at"
        ") VALUES (?, ?, ?, ?, ?, ?)",
        ("policy-1", "1.0.0", "{}", "sha256:policy", "sha256:sampling", "created"),
    )
    checksum = f"sha256:{'a' * 64}"

    insert_revision(
        connection,
        revision_id="revision-org-a",
        organization_id="org-a",
        source_checksum=checksum,
    )
    insert_revision(
        connection,
        revision_id="revision-org-b",
        organization_id="org-b",
        source_checksum=checksum,
    )

    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "INSERT INTO original_video_revisions("
            "revision_id, tenant_id, organization_id, video_id, source_checksum, "
            "storage_checksum, media_fingerprint, timeline_version, "
            "policy_snapshot_id, policy_config_hash, sampling_profile_hash, "
            "storage_key, duration_ms, source_timebase, status, provenance_json, "
            "created_at, status_updated_at"
            ") SELECT ?, tenant_id, organization_id, video_id, source_checksum, "
            "storage_checksum, media_fingerprint, timeline_version, "
            "policy_snapshot_id, policy_config_hash, sampling_profile_hash, "
            "storage_key, duration_ms, source_timebase, status, provenance_json, "
            "created_at, status_updated_at FROM original_video_revisions "
            "WHERE revision_id = ?",
            ("revision-duplicate", "revision-org-a"),
        )

    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "UPDATE original_video_revisions SET media_fingerprint = ? "
            "WHERE revision_id = ?",
            ("sha256:mutated", "revision-org-a"),
        )

    connection.execute(
        "UPDATE original_video_revisions "
        "SET status = 'stale', stale_reason_code = 'superseded' "
        "WHERE revision_id = 'revision-org-a'"
    )
    assert connection.execute(
        "SELECT COUNT(*) FROM original_video_revisions"
    ).fetchone() == (2,)
