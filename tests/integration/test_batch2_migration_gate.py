"""Post-merge gates; branch databases are disposable, not upgrade inputs."""

import sqlite3
from contextlib import closing

import pytest

from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.services.migrations import (
    MigrationError,
    MigrationRunner,
    discover_migrations,
)


def batch2_migrations():
    migrations = tuple(item for item in discover_migrations() if item.version <= "0003")
    assert tuple(item.version for item in migrations) == ("0001", "0002", "0003")
    return migrations


def test_merged_migrations_apply_from_empty_database_and_repeat():
    runner = MigrationRunner(batch2_migrations())
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        assert runner.apply(connection).applied_versions == ("0001", "0002", "0003")
        repeated = runner.apply(connection)
        assert repeated.applied_versions == ()
        assert repeated.already_applied_versions == ("0001", "0002", "0003")
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)


@pytest.mark.parametrize("version", ("0001", "0002", "0003"))
def test_merged_history_rejects_each_tampered_checksum(version):
    runner = MigrationRunner(batch2_migrations())
    with closing(sqlite3.connect(":memory:")) as connection:
        runner.apply(connection)
        connection.execute(
            "UPDATE schema_migrations SET checksum = ? WHERE version = ?",
            ("sha256:tampered", version),
        )
        with pytest.raises(MigrationError) as error:
            runner.apply(connection)
        assert error.value.code is ErrorCode.MIGRATION_CHECKSUM_MISMATCH
        assert error.value.details["version"] == version


def test_runtime_branch_is_independent_but_cannot_be_upgraded_after_merge():
    migrations = batch2_migrations()
    runtime_only = tuple(item for item in migrations if item.version != "0002")
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        runner = MigrationRunner(runtime_only)
        assert runner.apply(connection).applied_versions == ("0001", "0003")
        assert runner.apply(connection).already_applied_versions == ("0001", "0003")
        tables = {
            row[0]
            for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        for table in tables:
            quoted = table.replace('"', '""')
            foreign_keys = connection.execute(f'PRAGMA foreign_key_list("{quoted}")')
            assert all(row[2] in tables for row in foreign_keys)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []

        with pytest.raises(MigrationError) as error:
            MigrationRunner(migrations).apply(connection)
        assert error.value.code is ErrorCode.UNKNOWN_MIGRATION
        assert error.value.details["actual_history"] == ("0001", "0003")
        assert error.value.details["expected_prefix"] == ("0001", "0002")
        assert connection.execute(
            "SELECT version FROM schema_migrations ORDER BY version"
        ).fetchall() == [("0001",), ("0003",)]
