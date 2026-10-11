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


def foreign_key_shapes(
    connection: sqlite3.Connection,
    table: str,
) -> set[tuple[str, tuple[str, ...], tuple[str, ...]]]:
    grouped: dict[int, list[tuple[int, str, str, str]]] = {}
    for row in connection.execute(f"PRAGMA foreign_key_list({table})"):
        grouped.setdefault(row[0], []).append((row[1], row[2], row[3], row[4]))

    shapes: set[tuple[str, tuple[str, ...], tuple[str, ...]]] = set()
    for columns in grouped.values():
        ordered = sorted(columns)
        shapes.add(
            (
                ordered[0][1],
                tuple(column[2] for column in ordered),
                tuple(column[3] for column in ordered),
            )
        )
    return shapes


def test_media_migration_applies_after_0001_and_is_repeatable() -> None:
    migrations = discover_migrations()
    assert [migration.name for migration in migrations] == [
        "0001_contract_baseline.sql",
        "0002_media_timeline.sql",
        "0003_agent_runtime.sql",
        "0004_preprocessing.sql",
        "0005_occurrences.sql",
        "0006_vector_index.sql",
        "0007_causal_query.sql",
        "0008_scheduler.sql",
        "0009_rollout.sql",
        "0010_application.sql",
    ]
    media_migrations = migrations[:2]
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys = ON")

    baseline = MigrationRunner(media_migrations[:1]).apply(connection)
    upgraded = MigrationRunner(media_migrations).apply(connection)
    repeated = MigrationRunner(media_migrations).apply(connection)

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
            "tenant_id",
            "organization_id",
            "video_id",
            "original_video_revision_id",
            "source_checksum",
            "timeline_version",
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
            "tenant_id",
            "organization_id",
            "video_id",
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
            "tenant_id",
            "organization_id",
            "video_id",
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
            "tenant_id",
            "organization_id",
            "video_id",
            "owner_id",
            "acquired_at",
            "expires_at",
            "released_at",
        },
        "active_artifact_references": {
            "reference_id",
            "artifact_id",
            "tenant_id",
            "organization_id",
            "video_id",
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


def test_media_migration_uses_full_revision_identity_for_derived_foreign_keys() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys = ON")
    MigrationRunner().apply(connection)
    scope_columns = ("tenant_id", "organization_id", "video_id")
    revision_identity = (
        *scope_columns,
        "original_video_revision_id",
        "source_checksum",
        "timeline_version",
    )

    expected_shapes = {
        "media_revision_publications": {
            (
                "original_video_revisions",
                (*scope_columns, "expected_previous_revision_id"),
                (*scope_columns, "revision_id"),
            ),
        },
        "physical_segments": {
            (
                "physical_artifacts",
                (*revision_identity, "artifact_id"),
                (*revision_identity, "artifact_id"),
            ),
        },
        "analysis_window_mappings": {
            (
                "physical_segments",
                (*revision_identity, "physical_segment_id"),
                (*revision_identity, "physical_segment_id"),
            ),
        },
        "original_pts_mappings": {
            (
                "physical_segments",
                (*revision_identity, "physical_segment_id"),
                (*revision_identity, "physical_segment_id"),
            ),
            (
                "analysis_window_mappings",
                (*revision_identity, "analysis_window_id", "timestamp_mapping_version"),
                (*revision_identity, "analysis_window_id", "timestamp_mapping_version"),
            ),
        },
        "artifact_leases": {
            (
                "physical_artifacts",
                (*scope_columns, "artifact_id"),
                (*scope_columns, "artifact_id"),
            ),
        },
        "active_artifact_references": {
            (
                "physical_artifacts",
                (*scope_columns, "artifact_id"),
                (*scope_columns, "artifact_id"),
            ),
        },
    }
    for table, expected in expected_shapes.items():
        assert expected <= foreign_key_shapes(connection, table)

    assert (*scope_columns, "artifact_id") in unique_indexes(
        connection,
        "physical_artifacts",
    )
    assert (*revision_identity, "artifact_id") in unique_indexes(
        connection,
        "physical_artifacts",
    )
    assert (*revision_identity, "physical_segment_id") in unique_indexes(
        connection,
        "physical_segments",
    )
    assert (
        *revision_identity,
        "analysis_window_id",
        "timestamp_mapping_version",
    ) in unique_indexes(connection, "analysis_window_mappings")
    assert (
        *revision_identity,
        "analysis_window_id",
        "local_pts",
        "timestamp_mapping_version",
    ) in unique_indexes(connection, "original_pts_mappings")


def insert_revision(
    connection: sqlite3.Connection,
    *,
    revision_id: str,
    organization_id: str,
    source_checksum: str,
    tenant_id: str = "tenant-1",
    video_id: str = "video-1",
) -> None:
    connection.execute(
        "INSERT INTO original_videos("
        "tenant_id, organization_id, video_id, created_at, updated_at"
        ") VALUES (?, ?, ?, ?, ?) "
        "ON CONFLICT(tenant_id, organization_id, video_id) DO NOTHING",
        (tenant_id, organization_id, video_id, "created", "created"),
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
            tenant_id,
            organization_id,
            video_id,
            source_checksum,
            source_checksum,
            f"sha256:fingerprint-{revision_id}",
            f"timeline-{revision_id}",
            "policy-1",
            "sha256:policy",
            "sha256:sampling",
            f"original/{tenant_id}/{organization_id}/{video_id}/{revision_id}.mp4",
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


def insert_artifact(
    connection: sqlite3.Connection,
    *,
    scope: tuple[str, str, str],
    revision_id: str,
    source_checksum: str,
    artifact_id: str,
) -> None:
    connection.execute(
        "INSERT INTO physical_artifacts("
        "artifact_id, artifact_kind, tenant_id, organization_id, video_id, "
        "original_video_revision_id, source_checksum, timeline_version, "
        "storage_key, content_digest, size_bytes, media_type, source_refs_json, "
        "provenance_json, cleanup_status, created_at, status_updated_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            artifact_id,
            "source_video",
            *scope,
            revision_id,
            source_checksum,
            f"timeline-{revision_id}",
            f"artifacts/{artifact_id}.mp4",
            f"sha256:{'d' * 64}",
            128,
            "video/mp4",
            "[]",
            "[]",
            "retained",
            "created",
            "created",
        ),
    )


def insert_segment(
    connection: sqlite3.Connection,
    *,
    scope: tuple[str, str, str],
    revision_id: str,
    source_checksum: str,
    physical_segment_id: str,
    artifact_id: str | None,
) -> None:
    connection.execute(
        "INSERT INTO physical_segments("
        "physical_segment_id, artifact_id, tenant_id, organization_id, video_id, "
        "original_video_revision_id, policy_snapshot_id, plan_version, "
        "source_checksum, timeline_version, storage_key, requested_start_ms, "
        "requested_end_ms, source_timebase, timestamp_mapping_version, "
        "cache_status, provenance_json, created_at, status_updated_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            physical_segment_id,
            artifact_id,
            *scope,
            revision_id,
            "policy-1",
            "plan-1",
            source_checksum,
            f"timeline-{revision_id}",
            f"segments/{physical_segment_id}.mp4",
            0,
            1000,
            "1/90000",
            "mapping-1",
            "ready",
            "[]",
            "created",
            "created",
        ),
    )


def insert_analysis_window_mapping(
    connection: sqlite3.Connection,
    *,
    scope: tuple[str, str, str],
    revision_id: str,
    source_checksum: str,
    mapping_id: str,
    physical_segment_id: str | None,
    analysis_window_id: str,
) -> None:
    connection.execute(
        "INSERT INTO analysis_window_mappings("
        "analysis_window_mapping_id, tenant_id, organization_id, video_id, "
        "original_video_revision_id, physical_segment_id, analysis_window_id, "
        "local_start_ms, local_end_ms, global_start_ms, global_end_ms, "
        "timeline_origin_ms, source_checksum, timeline_version, source_timebase, "
        "timestamp_mapping_version, mapping_status, provenance_json, created_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            mapping_id,
            *scope,
            revision_id,
            physical_segment_id,
            analysis_window_id,
            0,
            1000,
            0,
            1000,
            0,
            source_checksum,
            f"timeline-{revision_id}",
            "1/90000",
            "mapping-1",
            "ready",
            "[]",
            "created",
        ),
    )


def insert_pts_mapping(
    connection: sqlite3.Connection,
    *,
    scope: tuple[str, str, str],
    revision_id: str,
    source_checksum: str,
    pts_mapping_id: str,
    physical_segment_id: str | None,
    analysis_window_id: str | None,
    local_pts: int,
) -> None:
    columns = [
        "pts_mapping_id",
        "tenant_id",
        "organization_id",
        "video_id",
        "original_video_revision_id",
    ]
    values: list[object] = [pts_mapping_id, *scope, revision_id]
    if "source_checksum" in table_columns(connection, "original_pts_mappings"):
        columns.extend(("source_checksum", "timeline_version"))
        values.extend((source_checksum, f"timeline-{revision_id}"))
    columns.extend(
        (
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
        )
    )
    values.extend(
        (
            physical_segment_id,
            analysis_window_id,
            local_pts,
            "1/90000",
            local_pts,
            "1/90000",
            0,
            0,
            0,
            0,
            0,
            "mapping-1",
            "exact",
            "[]",
            "created",
        )
    )
    placeholders = ", ".join("?" for _ in columns)
    connection.execute(
        f"INSERT INTO original_pts_mappings({', '.join(columns)}) "
        f"VALUES ({placeholders})",
        values,
    )


def migrated_scoped_graph(
    connection: sqlite3.Connection,
) -> tuple[
    tuple[str, str, str],
    str,
    str,
    tuple[tuple[tuple[str, str, str], str, str], ...],
]:
    connection.execute("PRAGMA foreign_keys = ON")
    MigrationRunner().apply(connection)
    connection.execute(
        "INSERT INTO processing_policy_snapshots("
        "policy_snapshot_id, policy_version, settings_json, config_hash, "
        "sampling_profile_hash, created_at"
        ") VALUES (?, ?, ?, ?, ?, ?)",
        ("policy-1", "1.0.0", "{}", "sha256:policy", "sha256:sampling", "created"),
    )

    source_scope = ("tenant-a", "org-a", "video-a")
    source_revision_id = "revision-source"
    source_checksum = f"sha256:{'a' * 64}"
    insert_revision(
        connection,
        revision_id=source_revision_id,
        tenant_id=source_scope[0],
        organization_id=source_scope[1],
        video_id=source_scope[2],
        source_checksum=source_checksum,
    )
    insert_artifact(
        connection,
        scope=source_scope,
        revision_id=source_revision_id,
        source_checksum=source_checksum,
        artifact_id="artifact-source",
    )
    insert_segment(
        connection,
        scope=source_scope,
        revision_id=source_revision_id,
        source_checksum=source_checksum,
        physical_segment_id="segment-source",
        artifact_id="artifact-source",
    )
    insert_analysis_window_mapping(
        connection,
        scope=source_scope,
        revision_id=source_revision_id,
        source_checksum=source_checksum,
        mapping_id="window-mapping-source",
        physical_segment_id="segment-source",
        analysis_window_id="window-source",
    )
    insert_pts_mapping(
        connection,
        scope=source_scope,
        revision_id=source_revision_id,
        source_checksum=source_checksum,
        pts_mapping_id="pts-source",
        physical_segment_id="segment-source",
        analysis_window_id="window-source",
        local_pts=0,
    )
    connection.execute(
        "INSERT INTO artifact_leases("
        "lease_id, tenant_id, organization_id, video_id, artifact_id, owner_id, "
        "acquired_at, expires_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        ("lease-source", *source_scope, "artifact-source", "worker-1", "now", "later"),
    )
    connection.execute(
        "INSERT INTO active_artifact_references("
        "reference_id, tenant_id, organization_id, video_id, artifact_id, "
        "reference_type, owner_id, created_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "reference-source",
            *source_scope,
            "artifact-source",
            "analysis_window",
            "window-source",
            "created",
        ),
    )

    foreign_scopes = (
        (("tenant-b", "org-a", "video-a"), "revision-tenant-b", f"sha256:{'b' * 64}"),
        (("tenant-a", "org-b", "video-a"), "revision-org-b", f"sha256:{'c' * 64}"),
        (("tenant-a", "org-a", "video-b"), "revision-video-b", f"sha256:{'e' * 64}"),
    )
    for scope, revision_id, checksum in foreign_scopes:
        insert_revision(
            connection,
            revision_id=revision_id,
            tenant_id=scope[0],
            organization_id=scope[1],
            video_id=scope[2],
            source_checksum=checksum,
        )
    connection.commit()
    return source_scope, source_revision_id, source_checksum, foreign_scopes


def test_valid_scope_qualified_media_graph_has_no_foreign_key_violations() -> None:
    connection = sqlite3.connect(":memory:")
    migrated_scoped_graph(connection)

    assert tuple(connection.execute("PRAGMA foreign_key_check")) == ()


@pytest.mark.parametrize(
    "relationship",
    (
        "segment_to_artifact",
        "mapping_to_segment",
        "pts_to_segment",
        "pts_to_window",
    ),
)
def test_same_scope_cross_revision_metadata_references_are_rejected(
    relationship: str,
) -> None:
    connection = sqlite3.connect(":memory:")
    scope, _, _, _ = migrated_scoped_graph(connection)
    second_revision_id = "revision-same-scope-second"
    second_checksum = f"sha256:{'f' * 64}"
    insert_revision(
        connection,
        revision_id=second_revision_id,
        tenant_id=scope[0],
        organization_id=scope[1],
        video_id=scope[2],
        source_checksum=second_checksum,
    )
    connection.commit()

    with pytest.raises(sqlite3.IntegrityError):
        if relationship == "segment_to_artifact":
            insert_segment(
                connection,
                scope=scope,
                revision_id=second_revision_id,
                source_checksum=second_checksum,
                physical_segment_id="segment-cross-revision",
                artifact_id="artifact-source",
            )
        elif relationship == "mapping_to_segment":
            insert_analysis_window_mapping(
                connection,
                scope=scope,
                revision_id=second_revision_id,
                source_checksum=second_checksum,
                mapping_id="window-mapping-cross-revision",
                physical_segment_id="segment-source",
                analysis_window_id="window-cross-revision",
            )
        elif relationship == "pts_to_segment":
            insert_pts_mapping(
                connection,
                scope=scope,
                revision_id=second_revision_id,
                source_checksum=second_checksum,
                pts_mapping_id="pts-segment-cross-revision",
                physical_segment_id="segment-source",
                analysis_window_id=None,
                local_pts=40,
            )
        else:
            insert_pts_mapping(
                connection,
                scope=scope,
                revision_id=second_revision_id,
                source_checksum=second_checksum,
                pts_mapping_id="pts-window-cross-revision",
                physical_segment_id=None,
                analysis_window_id="window-source",
                local_pts=41,
            )

    assert tuple(connection.execute("PRAGMA foreign_key_check")) == ()


@pytest.mark.parametrize("foreign_scope_index", range(3))
def test_cross_scope_media_metadata_references_are_rejected(
    foreign_scope_index: int,
) -> None:
    connection = sqlite3.connect(":memory:")
    _, source_revision_id, _, foreign_scopes = migrated_scoped_graph(connection)
    foreign_scope, foreign_revision_id, foreign_checksum = foreign_scopes[
        foreign_scope_index
    ]
    suffix = str(foreign_scope_index)

    with pytest.raises(sqlite3.IntegrityError):
        insert_segment(
            connection,
            scope=foreign_scope,
            revision_id=foreign_revision_id,
            source_checksum=foreign_checksum,
            physical_segment_id=f"segment-cross-artifact-{suffix}",
            artifact_id="artifact-source",
        )

    with pytest.raises(sqlite3.IntegrityError):
        insert_analysis_window_mapping(
            connection,
            scope=foreign_scope,
            revision_id=foreign_revision_id,
            source_checksum=foreign_checksum,
            mapping_id=f"window-cross-segment-{suffix}",
            physical_segment_id="segment-source",
            analysis_window_id=f"window-cross-segment-{suffix}",
        )

    with pytest.raises(sqlite3.IntegrityError):
        insert_pts_mapping(
            connection,
            scope=foreign_scope,
            revision_id=foreign_revision_id,
            source_checksum=foreign_checksum,
            pts_mapping_id=f"pts-cross-segment-{suffix}",
            physical_segment_id="segment-source",
            analysis_window_id=None,
            local_pts=10 + foreign_scope_index,
        )

    with pytest.raises(sqlite3.IntegrityError):
        insert_pts_mapping(
            connection,
            scope=foreign_scope,
            revision_id=foreign_revision_id,
            source_checksum=foreign_checksum,
            pts_mapping_id=f"pts-cross-window-{suffix}",
            physical_segment_id=None,
            analysis_window_id="window-source",
            local_pts=20 + foreign_scope_index,
        )

    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "INSERT INTO artifact_leases("
            "lease_id, tenant_id, organization_id, video_id, artifact_id, "
            "owner_id, acquired_at, expires_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                f"lease-cross-{suffix}",
                *foreign_scope,
                "artifact-source",
                "worker-cross",
                "now",
                "later",
            ),
        )

    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "INSERT INTO active_artifact_references("
            "reference_id, tenant_id, organization_id, video_id, artifact_id, "
            "reference_type, owner_id, created_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                f"reference-cross-{suffix}",
                *foreign_scope,
                "artifact-source",
                "analysis_window",
                "window-cross",
                "created",
            ),
        )

    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "INSERT INTO media_revision_publications("
            "publication_id, publication_sequence, tenant_id, organization_id, "
            "video_id, expected_previous_revision_id, previous_revision_id, "
            "active_revision_id, published_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                f"publication-cross-{suffix}",
                100 + foreign_scope_index,
                *foreign_scope,
                source_revision_id,
                None,
                foreign_revision_id,
                "published",
            ),
        )

    assert tuple(connection.execute("PRAGMA foreign_key_check")) == ()
