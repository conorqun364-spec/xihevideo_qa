import sqlite3

import pytest

from xihevideo_causal_qa.services.migrations import MigrationRunner, discover_migrations, MigrationError
from xihevideo_causal_qa.runtime.errors import ErrorCode


def test_upgrade_from_batch4_preserves_history_and_applies_all_new_migrations():
    migrations = discover_migrations()
    assert tuple(m.version for m in migrations) == tuple(f"{i:04d}" for i in range(1, 11))
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys=ON")
    MigrationRunner(migrations[:5]).apply(connection)
    previous = connection.execute("SELECT version,checksum FROM schema_migrations ORDER BY version").fetchall()
    result = MigrationRunner().apply(connection)
    assert result.applied_versions == ("0006", "0007", "0008", "0009", "0010")
    assert connection.execute("SELECT version,checksum FROM schema_migrations WHERE version<='0005' ORDER BY version").fetchall() == previous
    assert MigrationRunner().apply(connection).applied_versions == ()
    assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)
    assert connection.execute("PRAGMA foreign_key_check").fetchall() == []


@pytest.mark.parametrize("version", ["0006", "0007", "0008", "0009", "0010"])
def test_each_new_migration_checksum_is_enforced(version):
    connection = sqlite3.connect(":memory:")
    MigrationRunner().apply(connection)
    connection.execute("UPDATE schema_migrations SET checksum='tampered' WHERE version=?", (version,))
    with pytest.raises(MigrationError) as error:
        MigrationRunner().apply(connection)
    assert error.value.code is ErrorCode.MIGRATION_CHECKSUM_MISMATCH
