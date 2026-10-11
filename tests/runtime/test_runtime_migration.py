from __future__ import annotations

import sqlite3

import pytest

from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.services.migrations import (
    Migration,
    MigrationError,
    MigrationRunner,
    discover_migrations,
)


RUNTIME_TABLES = {
    "run_id_reservations",
    "agent_definitions",
    "agent_runs",
    "agent_ledger",
    "tool_calls",
    "tool_attempts",
    "provider_calls",
    "transcript_entries",
    "observation_artifact_refs",
}


def runtime_branch_migrations() -> tuple[Migration, ...]:
    migrations = {
        migration.name: migration for migration in discover_migrations()
    }
    return (
        migrations["0001_contract_baseline.sql"],
        migrations["0003_agent_runtime.sql"],
    )


def test_branch_migration_applies_0001_then_0003_cleanly_and_repeats() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys = ON")
    runner = MigrationRunner(runtime_branch_migrations())

    first = runner.apply(connection)
    second = runner.apply(connection)

    assert first.applied_versions == ("0001", "0003")
    assert second.applied_versions == ()
    assert second.already_applied_versions == ("0001", "0003")
    table_names = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }
    assert RUNTIME_TABLES.issubset(table_names)
    assert "0002" not in {
        row[0] for row in connection.execute("SELECT version FROM schema_migrations")
    }


def test_branch_migration_checksum_mismatch_fails_closed() -> None:
    connection = sqlite3.connect(":memory:")
    runner = MigrationRunner(runtime_branch_migrations())
    runner.apply(connection)
    connection.execute(
        "UPDATE schema_migrations SET checksum = ? WHERE version = ?",
        ("sha256:tampered", "0003"),
    )

    with pytest.raises(MigrationError) as mismatch:
        runner.apply(connection)

    assert mismatch.value.code is ErrorCode.MIGRATION_CHECKSUM_MISMATCH


def test_runtime_schema_contains_later_phase4a_metadata_columns() -> None:
    connection = sqlite3.connect(":memory:")
    MigrationRunner(runtime_branch_migrations()).apply(connection)

    required_columns = {
        "agent_runs": {
            "run_id",
            "request_id",
            "query_snapshot_id",
            "query_snapshot_digest",
            "definition_hash",
            "trace_id",
            "parent_run_id",
            "reexecutes_run_id",
            "status",
            "input_digest",
            "output_digest",
            "schema_version",
            "budget_before_json",
            "budget_after_json",
            "retry_count",
            "lease_id",
            "deadline_at",
            "heartbeat_at",
            "cancel_requested_at",
            "finished_at",
        },
        "agent_ledger": {
            "entry_id",
            "run_id",
            "sequence_no",
            "subject_kind",
            "subject_id",
            "phase_id",
            "tool_call_id",
            "attempt_id",
            "provider_call_id",
            "resource_id",
            "input_digest",
            "output_digest",
            "schema_version",
            "budget_before_json",
            "budget_after_json",
            "retry_count",
            "lease_id",
            "previous_entry_digest",
            "entry_digest",
        },
        "tool_calls": {
            "tool_call_id",
            "run_id",
            "budget_ceiling_json",
            "budget_before_json",
            "budget_after_json",
            "deadline_at",
        },
        "tool_attempts": {
            "attempt_id",
            "tool_call_id",
            "run_id",
            "phase_id",
            "provider_call_id",
            "resource_id",
            "status",
            "input_digest",
            "output_digest",
            "schema_version",
            "budget_ceiling_json",
            "budget_before_json",
            "budget_after_json",
            "retry_count",
            "lease_id",
            "reason_code",
            "error_code",
            "started_at",
            "deadline_at",
            "finished_at",
        },
        "provider_calls": {
            "run_id",
            "provider_name",
            "provider_call_id",
            "tool_call_id",
            "attempt_id",
            "status",
            "input_digest",
            "output_digest",
            "schema_version",
            "budget_ceiling_json",
            "budget_before_json",
            "budget_after_json",
            "retry_count",
            "lease_id",
            "started_at",
            "deadline_at",
            "finished_at",
        },
        "transcript_entries": {
            "transcript_entry_id",
            "run_id",
            "trace_id",
            "sequence_no",
            "entry_kind",
            "phase_id",
            "tool_call_id",
            "attempt_id",
            "artifact_id",
            "content_digest",
            "schema_version",
            "projection_version",
            "payload_json",
            "provenance_json",
        },
        "observation_artifact_refs": {
            "observation_ref_id",
            "run_id",
            "trace_id",
            "tool_call_id",
            "attempt_id",
            "artifact_id",
            "artifact_kind",
            "content_digest",
            "schema_version",
            "projection_version",
            "scope_digest",
            "lease_id",
            "storage_key",
            "media_type",
            "size_bytes",
            "source_refs_json",
            "provenance_json",
        },
    }

    for table, expected in required_columns.items():
        actual = {
            row[1] for row in connection.execute(f"PRAGMA table_info({table})")
        }
        assert expected.issubset(actual), (table, expected.difference(actual))


def test_runtime_migration_has_no_0002_foreign_key_or_binary_vector_storage() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys = ON")
    migrations = runtime_branch_migrations()
    MigrationRunner(migrations).apply(connection)
    existing_tables = {
        row[0]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }

    foreign_key_targets = {
        row[2]
        for table in RUNTIME_TABLES
        for row in connection.execute(f"PRAGMA foreign_key_list({table})")
    }
    assert foreign_key_targets.issubset(existing_tables)
    assert not foreign_key_targets.difference(RUNTIME_TABLES)

    runtime_sql = migrations[1].sql.lower()
    declared_types = {
        str(row[2]).upper()
        for table in RUNTIME_TABLES
        for row in connection.execute(f"PRAGMA table_info({table})")
    }
    assert "BLOB" not in declared_types
    assert "float[]" not in runtime_sql
    assert "vector" not in runtime_sql
    assert "media_bytes" not in runtime_sql


def test_provider_identity_is_unique_and_ledger_uses_a_composite_foreign_key() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys = ON")
    MigrationRunner(runtime_branch_migrations()).apply(connection)

    unique_indexes = []
    for index in connection.execute("PRAGMA index_list(provider_calls)"):
        if index[2]:
            unique_indexes.append(
                tuple(
                    row[2]
                    for row in connection.execute(
                        f"PRAGMA index_info({index[1]})"
                    )
                )
            )
    assert (
        "run_id",
        "provider_name",
        "provider_call_id",
    ) in unique_indexes

    provider_fk_rows = [
        row
        for row in connection.execute("PRAGMA foreign_key_list(agent_ledger)")
        if row[2] == "provider_calls"
    ]
    provider_fk_rows.sort(key=lambda row: row[1])
    assert [(row[3], row[4]) for row in provider_fk_rows] == [
        ("run_id", "run_id"),
        ("provider_name", "provider_name"),
        ("provider_call_id", "provider_call_id"),
    ]


def test_composite_foreign_keys_reject_cross_run_ledger_dimensions() -> None:
    from tests.runtime.test_ledger_lifecycle import (
        create_persisted_run,
        make_repository,
    )
    from tests.runtime.test_tool_attempt_lifecycle import make_tool_call

    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys = ON")
    repository = make_repository(connection)
    run_a = create_persisted_run(repository, "raw-owner-a")
    run_b = create_persisted_run(repository, "raw-owner-b")
    attempt = repository.begin_attempt(
        make_tool_call(run_a.run_id, tool_call_id="tool-call-raw-owner-a")
    )
    running = repository.start_attempt(
        attempt.attempt_id,
        provider_call_id="provider-call-raw-owner-a",
    )

    dimensions = (
        (
            "tool_call",
            running.tool_call_id,
            running.tool_call_id,
            None,
            None,
            None,
        ),
        (
            "attempt",
            running.attempt_id,
            running.tool_call_id,
            running.attempt_id,
            None,
            None,
        ),
        (
            "provider_call",
            running.provider_call_id,
            running.tool_call_id,
            running.attempt_id,
            running.provider_name,
            running.provider_call_id,
        ),
    )
    for sequence_no, values in enumerate(dimensions, start=100):
        subject_kind, subject_id, tool_call_id, attempt_id, provider_name, provider_call_id = values
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(
                """
                INSERT INTO agent_ledger(
                    entry_id, run_id, sequence_no, subject_kind, subject_id,
                    event_type, status, phase, phase_id, tool_name, tool_call_id,
                    attempt_id, provider_name, provider_call_id, input_digest,
                    schema_version, budget_before_json, budget_after_json,
                    retry_count, metadata_json, entry_digest, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                    ?, ?, ?, ?, ?)
                """,
                (
                    f"raw-cross-run-{sequence_no}",
                    run_b.run_id,
                    sequence_no,
                    subject_kind,
                    subject_id,
                    f"{subject_kind}_pending",
                    "pending",
                    running.phase.value,
                    running.phase_id,
                    running.tool_name,
                    tool_call_id,
                    attempt_id,
                    provider_name,
                    provider_call_id,
                    running.input_digest,
                    running.schema_version,
                    "{}",
                    "{}",
                    running.retry_count,
                    "{}",
                    f"sha256:raw-cross-run-{sequence_no}",
                    "2026-09-07T00:00:00+00:00",
                ),
            )
        connection.rollback()

    assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


def test_runtime_append_only_tables_reject_update_and_delete() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys = ON")
    MigrationRunner(runtime_branch_migrations()).apply(connection)
    connection.execute(
        "INSERT INTO run_id_reservations "
        "(run_id, request_id, schema_version, reserved_at) VALUES (?, ?, ?, ?)",
        ("run-1", "request-1", "1.0.0", "2026-09-06T10:00:00+00:00"),
    )
    connection.execute(
        "INSERT INTO agent_definitions "
        "(definition_hash, name, version, schema_version, definition_json, "
        "scope_digest, permission_policy_id, model_id, model_version, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "sha256:definition",
            "test-agent",
            "1",
            "1.0.0",
            "{}",
            "sha256:scope",
            "read-only",
            "model",
            "1",
            "2026-09-06T10:00:00+00:00",
        ),
    )
    connection.execute(
        "INSERT INTO agent_runs "
        "(run_id, request_id, query_snapshot_id, query_snapshot_digest, "
        "query_snapshot_json, definition_hash, trace_id, status, input_digest, "
        "schema_version, budget_before_json, budget_after_json, retry_count, "
        "created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "run-1",
            "request-1",
            "snapshot-1",
            "sha256:snapshot",
            "{}",
            "sha256:definition",
            "trace-1",
            "pending",
            "sha256:snapshot",
            "1.0.0",
            "{}",
            "{}",
            0,
            "2026-09-06T10:00:00+00:00",
        ),
    )
    connection.execute(
        "INSERT INTO agent_ledger "
        "(entry_id, run_id, sequence_no, subject_kind, subject_id, event_type, "
        "status, input_digest, schema_version, budget_before_json, "
        "budget_after_json, retry_count, metadata_json, entry_digest, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "entry-1",
            "run-1",
            1,
            "run",
            "run-1",
            "run_pending",
            "pending",
            "sha256:snapshot",
            "1.0.0",
            "{}",
            "{}",
            0,
            "{}",
            "sha256:entry",
            "2026-09-06T10:00:00+00:00",
        ),
    )

    with pytest.raises(sqlite3.IntegrityError):
        connection.execute(
            "UPDATE agent_ledger SET event_type = 'changed' WHERE entry_id = 'entry-1'"
        )
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute("DELETE FROM agent_ledger WHERE entry_id = 'entry-1'")


def test_packaged_migration_discovery_is_lexical_after_merge() -> None:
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
