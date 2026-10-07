from dataclasses import replace
import sqlite3

import pytest

from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.migrations import MigrationRunner, discover_migrations
from xihevideo_causal_qa.runtime.repository import SQLiteRuntimeRepository
from tests.runtime.test_ledger_lifecycle import ticking_clock, SequenceFactory
from tests.runtime.test_queryengine_runtime_integration import _make_runtime_service, _agent_service_values


def test_populated_upgrade_allows_two_video_scopes_and_keeps_definition_immutability():
    connection = sqlite3.connect(":memory:")
    connection.execute("PRAGMA foreign_keys=ON")
    migrations = discover_migrations()
    before = tuple(m for m in migrations if m.version < "0008")
    MigrationRunner(before).apply(connection)
    runtime = SQLiteRuntimeRepository(connection, clock=ticking_clock(), id_factory=SequenceFactory())
    service = _make_runtime_service(runtime)
    values = _agent_service_values()
    first = service.start_run(**values)
    original_rows = tuple(tuple(row) for row in connection.execute("SELECT * FROM agent_definitions"))
    original_history = tuple(tuple(row) for row in connection.execute("SELECT version,checksum FROM schema_migrations"))
    MigrationRunner().apply(connection)
    other = {**values, "scope": replace(values["scope"], video_id="video-2", revision_id="revision-2"),
             "request_id": "request-video-2", "idempotency_key": "key-video-2"}
    second = service.start_run(**other)
    assert first.definition_hash != second.definition_hash
    assert runtime.get_run(first.run_id) == first
    assert tuple(tuple(row) for row in connection.execute("SELECT * FROM agent_definitions WHERE definition_hash=?", (first.definition_hash,))) == original_rows
    assert tuple(tuple(row) for row in connection.execute("SELECT version,checksum FROM schema_migrations WHERE version < '0008'")) == original_history
    assert not connection.execute("PRAGMA foreign_key_check").fetchall()
    assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert MigrationRunner().apply(connection).applied_versions == ()
    assert service.start_run(**other).run_id == second.run_id
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        connection.execute("UPDATE agent_definitions SET name='mutated'")
    connection.rollback()
    with pytest.raises(sqlite3.IntegrityError, match="immutable"):
        connection.execute("DELETE FROM agent_definitions")
    connection.rollback()
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute("INSERT INTO agent_definitions SELECT 'different-hash',name,version,schema_version,definition_json,scope_digest,permission_policy_id,model_id,model_version,created_at FROM agent_definitions LIMIT 1")
    connection.rollback()


def test_definition_upgrade_rolls_back_on_preexisting_foreign_key_corruption():
    connection = sqlite3.connect(":memory:")
    migrations = discover_migrations()
    before = tuple(m for m in migrations if m.version < "0008")
    MigrationRunner(before).apply(connection)
    runtime = SQLiteRuntimeRepository(connection, clock=ticking_clock(), id_factory=SequenceFactory())
    service = _make_runtime_service(runtime)
    service.start_run(**_agent_service_values())
    connection.execute("PRAGMA foreign_keys=OFF")
    connection.execute("DROP TRIGGER agent_definitions_no_delete")
    connection.execute("DELETE FROM agent_definitions")
    connection.commit()
    connection.execute("PRAGMA foreign_keys=ON")
    from xihevideo_causal_qa.services.migrations import MigrationError
    with pytest.raises(MigrationError):
        MigrationRunner().apply(connection)
    assert connection.execute("SELECT count(*) FROM schema_migrations WHERE version='0008'").fetchone()[0] == 0
    assert connection.execute("SELECT count(*) FROM sqlite_master WHERE name='scheduler_work'").fetchone()[0] == 0
