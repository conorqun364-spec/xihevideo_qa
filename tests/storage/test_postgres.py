"""Opt-in PostgreSQL tests; every test gets an isolated, disposable schema."""
from __future__ import annotations

import importlib
import os
import sqlite3
import subprocess
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Barrier, Event

import pytest

psycopg = pytest.importorskip("psycopg")
pytest.importorskip("sqlglot")
from psycopg import sql


@pytest.fixture
def adapter():
    return importlib.import_module("xihevideo_causal_qa.storage.postgres")


@pytest.fixture
def database(adapter):
    url = os.environ.get("XIHE_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("XIHE_TEST_POSTGRES_URL not configured")
    namespace = "xihe_test_" + uuid.uuid4().hex
    admin = psycopg.connect(url, autocommit=True)
    admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(namespace)))
    scoped_url = psycopg.conninfo.make_conninfo(url, options=f"-c search_path={namespace},public")
    connections = []

    def connect(initialize=True):
        connection = adapter.connect(scoped_url)
        connections.append(connection)
        if initialize:
            adapter.initialize_schema(connection)
        return connection

    try:
        yield connect, scoped_url
    finally:
        for connection in connections:
            connection.close()
        admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(namespace)))
        admin.close()


def test_checked_in_baseline_matches_final_sqlite_schema_and_source_hashes(adapter):
    baseline = Path(adapter.__file__).parents[1] / "migrations/postgres/0001_baseline.sql"
    assert baseline.read_text(encoding="utf-8") == adapter.generate_baseline()
    text = baseline.read_text(encoding="utf-8")
    assert "0010_application.sql" in text
    assert "BIGINT" in text and "DOUBLE PRECISION" in text
    assert "trg_original_revision_immutable_update" in text


def test_sql_translation_preserves_literals_parameter_order_and_nullable_is(adapter):
    query, values = adapter.translate("SELECT '?' AS question, '100%' AS percent, ? AS first, ? AS second WHERE ? IS ?", (11, 12, None, None))
    assert "'?'" in query and "'100%'" in query
    assert values == (11, 12, None, None)
    assert "$1" in query and "$4" in query
    assert "IS NOT DISTINCT FROM" in query
    named, values = adapter.translate("SELECT :a, :b, :a", {"a": "one", "b": "two"})
    assert values == ("one", "two", "one")
    assert "$3" in named


def test_scalar_min_max_preserve_sqlite_null_semantics(database):
    connect, _ = database
    connection = connect()
    assert connection.execute("SELECT MAX(?, ?), MIN(?, ?)", (None, 1, None, 1)).fetchone() == (None, None)
    assert connection.execute("SELECT MAX(?, ?), MIN(?, ?)", (2, 1, 2, 1)).fetchone() == (2, 1)


@pytest.mark.parametrize("statement", ["ATTACH DATABASE 'x' AS y", "VACUUM", "INSERT OR REPLACE INTO t VALUES (1)", "SELECT 1; SELECT 2", "PRAGMA journal_mode=WAL"])
def test_unsupported_sql_is_explicit(adapter, database, statement):
    connect, _ = database
    connection = connect()
    with pytest.raises((NotImplementedError, sqlite3.NotSupportedError)):
        connection.execute(statement)


def test_dbapi_rows_cursors_context_and_bigint(database):
    connect, _ = database
    connection = connect()
    assert isinstance(connection, sqlite3.Connection)
    assert not connection.in_transaction
    connection.row_factory = sqlite3.Row
    row = connection.execute("SELECT ? AS amount, '?' AS literal, '100%' AS percentage", (2**45,)).fetchone()
    assert row[0] == row["amount"] == 2**45
    assert row.keys() == ["amount", "literal", "percentage"]
    assert dict(row) == {"amount": 2**45, "literal": "?", "percentage": "100%"}
    assert tuple(row) == (2**45, "?", "100%")
    assert not connection.in_transaction
    with connection:
        connection.execute("CREATE TABLE sample(id INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
        cursor = connection.executemany("INSERT INTO sample VALUES (?,?)", [(1, "a"), (2, "b")])
        assert cursor.rowcount == 2
        assert connection.in_transaction
    cursor = connection.cursor()
    cursor.execute("SELECT * FROM sample ORDER BY id")
    assert cursor.description[0][0] == "id"
    assert len(cursor.fetchmany(1)) == 1
    assert tuple(cursor.fetchone()) == (2, "b")
    assert cursor.fetchone() is None
    connection.row_factory = lambda cursor, row: dict(zip([column[0] for column in cursor.description], row))
    assert connection.execute("SELECT 3 AS value").fetchone() == {"value": 3}
    connection.row_factory = None
    assert connection.execute("SELECT 4").fetchone() == (4,)


def test_failed_statement_recovers_savepoint_and_ddl_rolls_back(database):
    connect, _ = database
    connection = connect()
    with connection:
        connection.execute("CREATE TABLE recover(id INTEGER PRIMARY KEY, value TEXT NOT NULL)")
    connection.execute("BEGIN IMMEDIATE")
    connection.execute("INSERT INTO recover VALUES(1,'first')")
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute("INSERT INTO recover VALUES(1,'duplicate')")
    assert connection.in_transaction
    connection.execute("INSERT INTO recover VALUES(2,'second')")
    connection.execute("SAVEPOINT user_savepoint")
    connection.execute("INSERT INTO recover VALUES(3,'rolled back')")
    connection.execute("ROLLBACK TO SAVEPOINT user_savepoint")
    connection.execute("RELEASE SAVEPOINT user_savepoint")
    connection.commit()
    assert connection.execute("SELECT count(*) FROM recover").fetchone()[0] == 2
    with pytest.raises(RuntimeError):
        with connection:
            connection.execute("CREATE TABLE rollback_ddl(value TEXT)")
            raise RuntimeError("rollback")
    assert connection.execute("PRAGMA table_info(rollback_ddl)").fetchall() == []


def test_real_pragma_capabilities_and_foreign_keys(database):
    connect, _ = database
    connection = connect()
    assert connection.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    connection.execute("PRAGMA foreign_keys=ON")
    with pytest.raises(sqlite3.NotSupportedError):
        connection.execute("PRAGMA foreign_keys=OFF")
    connection.execute("PRAGMA busy_timeout=1000")
    assert connection.execute("PRAGMA busy_timeout").fetchone()[0] == 1000
    connection.row_factory = sqlite3.Row
    columns = connection.execute("PRAGMA table_info(app_videos)").fetchall()
    assert {row["name"] for row in columns} >= {"id", "size_bytes", "revision_id"}
    assert next(row for row in columns if row["name"] == "size_bytes")["type"] == "BIGINT"
    assert next(row for row in columns if row["name"] == "id")["pk"] == 1
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute("INSERT INTO app_evidence(id,video_id,start_ms,end_ms,description) VALUES(?,?,?,?,?)", ("bad", "missing", 0, 10, "x"))
    connection.rollback()
    assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
    with pytest.raises(sqlite3.NotSupportedError, match="integrity"):
        connection.execute("PRAGMA integrity_check")


def test_initialization_idempotent_checksum_guard_and_transaction_ownership(adapter, database):
    connect, _ = database
    connection = connect()
    adapter.initialize_schema(connection)
    assert connection.execute("SELECT count(*) FROM schema_migrations").fetchone()[0] == 10
    assert connection.execute("SELECT count(*) FROM postgres_schema_migrations").fetchone()[0] == 2
    connection.execute("BEGIN IMMEDIATE")
    with pytest.raises(sqlite3.OperationalError):
        adapter.initialize_schema(connection)
    connection.rollback()
    connection.execute("UPDATE postgres_schema_migrations SET checksum='tampered'")
    connection.commit()
    with pytest.raises(sqlite3.DatabaseError, match="checksum"):
        adapter.initialize_schema(connection)


def test_initialization_rejects_changed_migration_identity(adapter, database):
    connect, _ = database
    connection = connect()
    connection.execute("UPDATE schema_migrations SET version='9999' WHERE version='0010'")
    connection.commit()
    with pytest.raises(sqlite3.DatabaseError, match="history|checksum"):
        adapter.initialize_schema(connection)


def test_advisory_transaction_lock_is_real_and_serializes_connections(database):
    connect, _ = database
    first, second = connect(), connect()
    first.execute("BEGIN IMMEDIATE")
    entered, acquired = Event(), Event()

    def contend():
        entered.set()
        second.execute("BEGIN IMMEDIATE")
        acquired.set()
        second.rollback()

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(contend)
        assert entered.wait(2)
        assert not acquired.wait(.2)
        first.rollback()
        future.result(timeout=5)
    assert acquired.is_set()


def test_application_session_lock_is_exclusive_idempotent_and_separate_from_writes(database):
    connect, _ = database
    first, second = connect(), connect()
    assert first.acquire_application_lock() is True
    assert first.acquire_application_lock() is True
    assert second.acquire_application_lock() is False
    assert not first.in_transaction and not second.in_transaction
    second.execute("BEGIN IMMEDIATE")
    second.commit()
    first.execute("BEGIN IMMEDIATE")
    first.rollback()
    assert second.acquire_application_lock() is False
    assert first.release_application_lock() is True
    assert first.release_application_lock() is False
    assert second.acquire_application_lock() is True
    second.close()
    assert first.acquire_application_lock() is True
    assert first.release_application_lock() is True


def test_application_lock_is_exclusive_across_processes(database):
    connect, url = database
    first = connect()
    assert first.acquire_application_lock() is True
    code = "from xihevideo_causal_qa.storage.postgres import connect; import os; c=connect(os.environ['XIHE_TEST_POSTGRES_URL']); print(c.acquire_application_lock()); c.close()"
    environment = dict(os.environ, XIHE_TEST_POSTGRES_URL=url, PYTHONPATH=str(Path(__file__).parents[2] / "src"))
    result = subprocess.run([sys.executable, "-c", code], env=environment, capture_output=True, text=True, timeout=20, check=True)
    assert result.stdout.strip() == "False"
    first.close()
    result = subprocess.run([sys.executable, "-c", code], env=environment, capture_output=True, text=True, timeout=20, check=True)
    assert result.stdout.strip() == "True"


def test_application_lock_requires_idle_connection(database):
    connect, _ = database
    connection = connect()
    connection.execute("BEGIN IMMEDIATE")
    with pytest.raises(sqlite3.OperationalError, match="idle"):
        connection.acquire_application_lock()
    with pytest.raises(sqlite3.OperationalError, match="idle"):
        connection.release_application_lock()
    connection.rollback()


def test_application_lock_assertion_checks_actual_ownership_without_reacquiring(database):
    connect, _ = database
    first, second = connect(), connect()
    with pytest.raises(sqlite3.OperationalError, match="ownership"):
        first.assert_application_lock()
    assert first.acquire_application_lock()
    assert first.assert_application_lock() is None
    first._raw.execute("SELECT pg_advisory_unlock_all()")
    assert second.acquire_application_lock()
    with pytest.raises(sqlite3.OperationalError, match="ownership"):
        first.assert_application_lock()
    assert second.assert_application_lock() is None
    second.release_application_lock()


def test_compatibility_connection_has_no_underlying_sqlite_database(database):
    connect, _ = database
    connection = connect()
    with pytest.raises(sqlite3.ProgrammingError, match="not called|uninitialized"):
        sqlite3.Connection.execute(connection, "SELECT 1")


def test_media_repository_persistence_identity_and_append_only_triggers(database, tmp_path):
    from tests.media.test_revision_service import make_policy, FixtureRunner, write_source, scope_for
    from xihevideo_causal_qa.services.revision_service import RevisionService
    from xihevideo_causal_qa.storage.media_repository import MediaRepository
    from xihevideo_causal_qa.services.media_fingerprint import compute_source_checksum

    connect, _ = database
    connection = connect()
    paths = {}
    source, key, media_key = write_source(tmp_path, paths, "pg", b"actual stored source")
    reader = lambda name: compute_source_checksum(str(paths[name]))
    repository = MediaRepository(connection, storage_checksum_reader=reader)
    service = RevisionService(repository, policy_snapshot=make_policy(), probe_runner=FixtureRunner(), clock=lambda: datetime.now(timezone.utc))
    staged = service.create_or_get_source_revision(media_key, str(source), key)
    scope = scope_for(media_key, staged.revision.revision_id, staged.revision.timeline_version)
    reopened = MediaRepository(connect(), storage_checksum_reader=reader)
    assert reopened.get_revision(scope).revision == staged.revision
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute("UPDATE original_video_revisions SET storage_key=storage_key WHERE revision_id=?", (scope.revision_id,))
    connection.rollback()
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute("DELETE FROM original_video_revisions WHERE revision_id=?", (scope.revision_id,))
    connection.rollback()
    assert reopened.get_revision(scope).revision == staged.revision


def test_runtime_repository_persistence_and_ledger_immutability(database):
    from xihevideo_causal_qa.runtime.repository import SQLiteRuntimeRepository
    from tests.runtime.test_ledger_lifecycle import create_persisted_run, ticking_clock

    connect, _ = database
    connection = connect()
    repository = SQLiteRuntimeRepository(connection, clock=ticking_clock())
    run = create_persisted_run(repository, "postgres")
    running = repository.start_run(run.run_id)
    restored = SQLiteRuntimeRepository(connect())
    assert restored.get_run(run.run_id) == running
    assert restored.list_ledger(run_id=run.run_id)
    with pytest.raises(sqlite3.IntegrityError):
        connection.execute("DELETE FROM agent_ledger WHERE run_id=?", (run.run_id,))
    connection.rollback()
    assert restored.list_ledger(run_id=run.run_id)


def test_media_fractional_pts_round_trip_after_reopen(database, tmp_path):
    from fractions import Fraction
    from tests.media.test_revision_service import FixtureRunner, write_source
    from xihevideo_causal_qa.media.ffprobe_timestamps import RawTimestamp
    from xihevideo_causal_qa.media.pts_mapping import build_pts_mapping
    from xihevideo_causal_qa.services.revision_contracts import ProcessingPolicySnapshot
    from xihevideo_causal_qa.services.revision_service import RevisionService
    from xihevideo_causal_qa.storage.media_repository import MediaRepository
    from xihevideo_causal_qa.services.media_fingerprint import compute_source_checksum

    connect, _ = database
    connection = connect()
    paths = {}
    source, key, media_key = write_source(tmp_path, paths, "fractional", b"fractional pts source")
    reader = lambda name: compute_source_checksum(str(paths[name]))
    repository = MediaRepository(connection, storage_checksum_reader=reader)
    policy = ProcessingPolicySnapshot.freeze({"frame_sampling_method": "fps_change", "mapping_max_error_ms": 2})
    service = RevisionService(repository, policy_snapshot=policy, probe_runner=FixtureRunner(),
                              clock=lambda: datetime.now(timezone.utc))
    record = service.create_or_get_source_revision(media_key, str(source), key)
    mapping = build_pts_mapping(
        (RawTimestamp(0, 0, "1/90000", 3003), RawTimestamp(0, 3003, "1/90000", 3003)),
        record.revision, policy=policy,
    )
    service.commit_mapping(record.revision.revision_id, mapping)
    service.commit_mapping(record.revision.revision_id, mapping)
    reopened = MediaRepository(connect(), storage_checksum_reader=reader)
    stored = reopened.list_pts_mappings(record.revision.revision_id)
    assert len(stored) == 1
    assert stored[0].rows == mapping.rows
    assert any(row.global_ms == Fraction(1001, 30) for row in stored[0].rows)
    raw = connection.execute("SELECT local_ms, global_ms, actual_first_decode_pts_ms, mapping_error_ms "
                             "FROM original_pts_mappings ORDER BY local_pts").fetchall()
    assert raw[0] == ("0/1", "0/1", "0/1", "0/1")
    columns = {row[1]: row[2] for row in connection.execute("PRAGMA table_info(physical_segments)")}
    assert columns["timeline_origin_ms"] == "TEXT"


def test_fractional_migration_upgrades_frozen_baseline_and_checks_history(adapter, database):
    import hashlib
    import json
    from xihevideo_causal_qa.services.migrations import discover_migrations

    connect, _ = database
    connection = connect(initialize=False)
    baseline = (Path(adapter.__file__).parents[1] / "migrations/postgres/0001_baseline.sql").read_text(encoding="utf-8")
    sources = {migration.name: migration.checksum for migration in discover_migrations()}
    now = datetime.now(timezone.utc).isoformat()
    with connection._raw.transaction():
        connection._raw.execute(baseline, prepare=False)
        connection._raw.execute("CREATE TABLE postgres_schema_migrations(name TEXT PRIMARY KEY, checksum TEXT NOT NULL, source_hashes TEXT NOT NULL, applied_at TEXT NOT NULL)")
        connection._raw.execute("INSERT INTO postgres_schema_migrations VALUES(%s,%s,%s,%s)",
                                ("0001_baseline.sql", "sha256:" + hashlib.sha256(baseline.encode()).hexdigest(), json.dumps(sources, sort_keys=True), now))
        for migration in discover_migrations():
            connection._raw.execute("INSERT INTO schema_migrations VALUES(%s,%s,%s,%s)",
                                    (migration.version, migration.name, migration.checksum, now))
    adapter.initialize_schema(connection)
    adapter.initialize_schema(connection)
    assert connection.execute("SELECT name FROM postgres_schema_migrations ORDER BY name").fetchall() == [
        ("0001_baseline.sql",), ("0002_fractional_media_timestamps.sql",)]
    assert {row[1]: row[2] for row in connection.execute("PRAGMA table_info(original_pts_mappings)")}["local_ms"] == "TEXT"
    with connection:
        connection.execute("UPDATE postgres_schema_migrations SET checksum='tampered' WHERE name=?",
                           ("0002_fractional_media_timestamps.sql",))
    with pytest.raises(sqlite3.DatabaseError, match="checksum|history"):
        adapter.initialize_schema(connection)


def test_schema_matches_final_sqlite_columns_foreign_keys_indexes_and_triggers(database):
    from xihevideo_causal_qa.services.migrations import MigrationRunner

    connect, _ = database
    pg = connect()
    local = sqlite3.connect(":memory:")
    try:
        MigrationRunner().apply(local)
        tables = local.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'").fetchall()
        for (table,) in tables:
            sqlite_columns = local.execute(f'PRAGMA table_info("{table}")').fetchall()
            pg_columns = pg.execute(f'PRAGMA table_info("{table}")').fetchall()
            assert [row[1] for row in pg_columns] == [row[1] for row in sqlite_columns], table
            for original, actual in zip(sqlite_columns, pg_columns):
                fractional = {("original_pts_mappings", name) for name in
                              ("local_ms", "global_ms", "actual_first_decode_pts_ms", "mapping_error_ms")}
                fractional.add(("physical_segments", "timeline_origin_ms"))
                if (table, original[1]) in fractional:
                    assert actual[2] == "TEXT", (table, original[1])
                elif original[2] == "INTEGER":
                    assert actual[2] == "BIGINT", (table, original[1])
                elif original[2] == "REAL":
                    assert actual[2] == "DOUBLE PRECISION", (table, original[1])
            expected_fks = len({row[0] for row in local.execute(f'PRAGMA foreign_key_list("{table}")')})
            actual_fks = pg.execute("SELECT count(*) FROM pg_constraint WHERE conrelid=to_regclass(?) AND contype='f'", (table,)).fetchone()[0]
            assert actual_fks == expected_fks, table
        expected_triggers = {row[0] for row in local.execute("SELECT name FROM sqlite_master WHERE type='trigger'")}
        actual_triggers = {row[0] for row in pg.execute("SELECT tgname FROM pg_trigger t JOIN pg_class c ON c.oid=t.tgrelid JOIN pg_namespace n ON n.oid=c.relnamespace WHERE NOT t.tgisinternal AND n.nspname=current_schema()")}
        assert actual_triggers == expected_triggers
        expected_indexes = {row[0] for row in local.execute("SELECT name FROM sqlite_master WHERE type='index' AND sql IS NOT NULL")}
        actual_indexes = {row[0] for row in pg.execute("SELECT indexname FROM pg_indexes WHERE schemaname=current_schema()")}
        assert expected_indexes <= actual_indexes
    finally:
        local.close()


def test_statement_errors_and_upserts_preserve_transaction_usability(database):
    connect, _ = database
    connection = connect()
    with connection:
        connection.execute("CREATE TABLE counts(name TEXT PRIMARY KEY, count INTEGER NOT NULL)")
        connection.execute("INSERT INTO counts VALUES (?,?)", ("a", 2**40))
        connection.execute("INSERT INTO counts VALUES (?,?) ON CONFLICT(name) DO UPDATE SET count=count+excluded.count", ("a", 1))
        with pytest.raises(sqlite3.ProgrammingError):
            connection.execute("SELECT missing_column FROM counts")
        assert connection.execute("SELECT count FROM counts WHERE name IS ?", ("a",)).fetchone()[0] == 2**40 + 1
        connection.execute("INSERT OR IGNORE INTO counts VALUES (?,?)", ("a", 4))
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("INSERT OR IGNORE INTO counts VALUES (?,?)", ("b", None))
    assert connection.execute("SELECT count(*) FROM counts").fetchone()[0] == 1


def test_batch_repository_claim_cas_and_restart(database):
    from xihevideo_causal_qa.batch.repository import BatchRepository
    from xihevideo_causal_qa.batch.contracts import SchedulerLimits
    from xihevideo_causal_qa.batch.checkpoint import StageResult
    from tests.runtime.test_batch_contracts import item, submit, NOW

    connect, _ = database
    limits = SchedulerLimits(max_running=1, max_per_tenant=1, max_per_video=1, max_per_shard=1, queue_capacity=10, capacities={"cpu": 1})
    repositories = [BatchRepository(connect(), limits) for _ in range(2)]
    work = item()
    submit(repositories[0], work)
    barrier = Barrier(2)

    def claim(index):
        barrier.wait(timeout=5)
        return repositories[index].claim_next(f"worker-{index}", now=NOW)

    with ThreadPoolExecutor(max_workers=2) as pool:
        claims = list(pool.map(claim, range(2)))
    assert sum(value is not None for value in claims) == 1
    index = next(i for i, claim in enumerate(claims) if claim is not None)
    repositories[index].complete(claims[index], StageResult(output_digest="sha256:complete"), now=NOW)
    restored = BatchRepository(connect(), limits)
    assert restored.get_work(work.work_id).status.value == "succeeded"
    assert restored.claim_next("again", now=NOW) is None


def test_index_repository_publication_cas_and_restart(database):
    from xihevideo_causal_qa.storage.index_repository import IndexRepository
    from xihevideo_causal_qa.services.index_manifest_contracts import BaseIndexRevision, BaseIndexStatus
    from tests.media.test_revision_scope_contract import make_scope

    connect, _ = database
    repositories = [IndexRepository(connect()) for _ in range(2)]
    barrier = Barrier(2)

    def publish(index):
        candidate = BaseIndexRevision(base_index_revision=f"base-{index}", scope=make_scope(), required_manifest_ids=(f"manifest-{index}",), index_generations=(f"generation-{index}",), canonical_evidence_revision="evidence-1", coverage_digest="sha256:coverage", predecessor=None, status=BaseIndexStatus.ACTIVE, provenance=("pg-test",))
        barrier.wait(timeout=5)
        return repositories[index].publish(candidate, None, lambda current, value: (value, ()))

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(publish, range(2)))
    assert sum(result.published for result in results) == 1
    restored = IndexRepository(connect())
    assert restored.get_active(make_scope()).base_index_revision in {"base-0", "base-1"}
    assert restored.connection.execute("SELECT count(*) FROM index_publication_history").fetchone()[0] == 1
