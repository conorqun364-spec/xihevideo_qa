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


def test_packaged_migration_applies_to_clean_database_and_is_repeatable() -> None:
    connection = sqlite3.connect(":memory:")
    runner = MigrationRunner()
    expected_versions = tuple(migration.version for migration in discover_migrations())

    first = runner.apply(connection)
    second = runner.apply(connection)

    assert first.applied_versions == expected_versions
    assert second.applied_versions == ()
    assert second.already_applied_versions == expected_versions
    assert connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='contract_catalog'"
    ).fetchone() == ("contract_catalog",)


def test_historical_upgrade_applies_only_new_lexical_migration() -> None:
    connection = sqlite3.connect(":memory:")
    first = Migration.from_sql("0001_first.sql", "CREATE TABLE first_table (id TEXT PRIMARY KEY);")
    second = Migration.from_sql("0002_second.sql", "CREATE TABLE second_table (id TEXT PRIMARY KEY);")

    MigrationRunner((first,)).apply(connection)
    report = MigrationRunner((first, second)).apply(connection)

    assert report.applied_versions == ("0002",)
    assert report.already_applied_versions == ("0001",)


def test_applied_history_must_be_an_exact_lexical_prefix() -> None:
    connection = sqlite3.connect(":memory:")
    first = Migration.from_sql(
        "0001_first.sql",
        "CREATE TABLE first_table (id TEXT PRIMARY KEY);",
    )
    second = Migration.from_sql(
        "0002_second.sql",
        "CREATE TABLE second_table (id TEXT PRIMARY KEY);",
    )
    MigrationRunner((second,)).apply(connection)

    with pytest.raises(MigrationError) as exc_info:
        MigrationRunner((first, second)).apply(connection)

    assert exc_info.value.code is ErrorCode.UNKNOWN_MIGRATION
    assert exc_info.value.details["expected_prefix"] == ("0001",)
    assert exc_info.value.details["actual_history"] == ("0002",)


def test_checksum_mismatch_and_unknown_applied_version_fail_closed() -> None:
    connection = sqlite3.connect(":memory:")
    runner = MigrationRunner()
    runner.apply(connection)
    connection.execute(
        "UPDATE schema_migrations SET checksum = ? WHERE version = ?",
        ("sha256:tampered", "0001"),
    )

    with pytest.raises(MigrationError) as mismatch:
        runner.apply(connection)
    assert mismatch.value.code is ErrorCode.MIGRATION_CHECKSUM_MISMATCH

    connection = sqlite3.connect(":memory:")
    runner.apply(connection)
    connection.execute(
        "INSERT INTO schema_migrations(version, name, checksum, applied_at) VALUES (?, ?, ?, ?)",
        ("9999", "9999_unknown.sql", "sha256:unknown", "2026-09-05T00:00:00Z"),
    )

    with pytest.raises(MigrationError) as unknown:
        runner.apply(connection)
    assert unknown.value.code is ErrorCode.UNKNOWN_MIGRATION


def test_discovery_is_lexical_and_sql_never_declares_vector_payload_columns() -> None:
    migrations = discover_migrations()
    names = [migration.name for migration in migrations]
    sql = "\n".join(migration.sql.lower() for migration in migrations)

    assert names
    assert names == sorted(names)
    assert names[0] == "0001_contract_baseline.sql"
    assert "float[]" not in sql
    assert "vector_json" not in sql
    assert "vector bytea" not in sql


def test_contract_fixture_foreign_key_targets_the_versioned_contract_key() -> None:
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys = ON")
    MigrationRunner().apply(connection)

    primary_key_columns = tuple(
        row[1]
        for row in sorted(
            connection.execute("PRAGMA table_info(contract_catalog)"),
            key=lambda row: row[5],
        )
        if row[5] > 0
    )
    fixture_foreign_key = {
        row[3]: row[4]
        for row in connection.execute(
            "PRAGMA foreign_key_list(contract_fixture_digests)"
        )
        if row[2] == "contract_catalog"
    }

    assert primary_key_columns == ("contract_name", "schema_version")
    assert fixture_foreign_key == {
        "contract_name": "contract_name",
        "schema_version": "schema_version",
    }
