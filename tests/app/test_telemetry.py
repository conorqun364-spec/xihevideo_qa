import importlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from threading import Barrier

import pytest

from xihevideo_causal_qa.app.repository import AppRepository


def telemetry_module():
    name = "xihevideo_causal_qa.app.telemetry"
    assert importlib.util.find_spec(name) is not None, "Per-query telemetry is not implemented"
    return importlib.import_module(name)


def stages(summary):
    return {item["name"]: item for item in summary["stages"]}


def test_live_stage_nested_measurements_and_atomic_summary(tmp_path, monkeypatch):
    module = telemetry_module()
    now = [100.0]
    monkeypatch.setattr(module, "monotonic", lambda: now[0])
    directory = tmp_path / "query-metrics"
    metrics = module.QueryTelemetry("query-one", directory, admitted_at=99.0)
    assert module.CURRENT_TELEMETRY.get() is None
    assert module.read_telemetry(directory, "query-one")["stage"] == "admitted"
    with metrics as active:
        assert active is metrics
        assert module.CURRENT_TELEMETRY.get() is metrics
        metrics.stage("workflow")
        with metrics.measure("workflow"):
            with metrics.measure("model.request"):
                now[0] += 0.25
            now[0] += 0.25
        live = module.read_telemetry(directory, "query-one")
        assert live == metrics.snapshot()
        assert live["stage"] == "workflow"
        assert live["elapsed_ms"] == 1500.0
        assert live["complete"] is False
        assert stages(live)["workflow"] == {"name": "workflow", "total_ms": 500.0, "count": 1}
        assert stages(live)["model.request"]["total_ms"] == 250.0
        assert not (directory / "query-one.json").exists()
    assert module.CURRENT_TELEMETRY.get() is None
    result = module.read_telemetry(directory, "query-one")
    assert result == {**live, "complete": True}
    assert json.loads((directory / "query-one.json").read_text()) == result
    assert set(result) == {"stage", "elapsed_ms", "stages", "complete"}
    assert str(tmp_path) not in json.dumps(result)
    assert list(directory.iterdir()) == [directory / "query-one.json"]


def test_nested_query_context_restores_parent_even_on_error(tmp_path):
    module = telemetry_module()
    with module.QueryTelemetry("outer", tmp_path) as outer:
        with pytest.raises(RuntimeError, match="query failure"):
            with module.QueryTelemetry("inner", tmp_path) as inner:
                assert module.CURRENT_TELEMETRY.get() is inner
                with inner.measure("workflow"):
                    raise RuntimeError("query failure")
        assert module.CURRENT_TELEMETRY.get() is outer
        assert outer.snapshot()["stages"] == []
        assert stages(inner.snapshot())["workflow"]["count"] == 1
    assert module.CURRENT_TELEMETRY.get() is None
    assert module.read_telemetry(tmp_path, "inner")["complete"] is True


def test_concurrent_queries_have_separate_contexts_and_timings(tmp_path):
    module = telemetry_module()
    barrier = Barrier(2)

    def run(query_id, name):
        assert module.CURRENT_TELEMETRY.get() is None
        with module.QueryTelemetry(query_id, tmp_path) as metrics:
            with metrics.measure(name):
                barrier.wait(timeout=5)
                assert module.CURRENT_TELEMETRY.get() is metrics
        assert module.CURRENT_TELEMETRY.get() is None
        return metrics.snapshot()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(run, "first", "evidence")
        second = pool.submit(run, "second", "index")
        assert set(stages(first.result())) == {"evidence"}
        assert set(stages(second.result())) == {"index"}
    assert module.CURRENT_TELEMETRY.get() is None


def test_explicit_object_collects_parallel_thread_measurements(tmp_path):
    module = telemetry_module()
    barrier = Barrier(8)
    with module.QueryTelemetry("parallel", tmp_path) as metrics:
        def measure():
            assert module.CURRENT_TELEMETRY.get() is None
            barrier.wait(timeout=5)
            for _ in range(50):
                with metrics.measure("model.request"):
                    pass
                metrics.snapshot()

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda _: measure(), range(8)))
    record = stages(metrics.snapshot())["model.request"]
    assert record["count"] == 400
    assert record["total_ms"] >= 0


def test_registry_is_scoped_by_diagnostics_directory_and_snapshots_are_copies(tmp_path):
    module = telemetry_module()
    first = module.QueryTelemetry("same-id", tmp_path / "first")
    second = module.QueryTelemetry("same-id", tmp_path / "second")
    try:
        first.stage("index")
        second.stage("evidence")
        with first.measure("index"):
            pass
        snapshot = module.read_telemetry(tmp_path / "first", "same-id")
        snapshot["stages"][0]["name"] = "mutated"
        assert stages(first.snapshot()).keys() == {"index"}
        assert module.read_telemetry(tmp_path / "first", "same-id")["stage"] == "index"
        assert module.read_telemetry(tmp_path / "second", "same-id")["stage"] == "evidence"
    finally:
        first.finish()
        second.finish()


def test_finish_is_idempotent_and_freezes_elapsed_time(tmp_path, monkeypatch):
    module = telemetry_module()
    now = [10.0]
    monkeypatch.setattr(module, "monotonic", lambda: now[0])
    metrics = module.QueryTelemetry("finished", tmp_path)
    now[0] = 11.0
    metrics.finish()
    summary = metrics.snapshot()
    now[0] = 20.0
    metrics.stage("late")
    with metrics.measure("late"):
        now[0] = 30.0
    metrics.finish()
    assert summary["elapsed_ms"] == 1000.0
    assert metrics.snapshot() == summary
    assert module.read_telemetry(tmp_path, "finished") == summary


@pytest.mark.parametrize("name", ["", "prompt with spaces", "https://model.invalid", "C:/private",
                                 "../secret", "api_key=secret", "x" * 65, None, 17])
def test_invalid_labels_are_ignored_without_affecting_results(tmp_path, name):
    module = telemetry_module()
    with module.QueryTelemetry("safe-labels", tmp_path) as metrics:
        metrics.stage(name)
        with metrics.measure(name):
            value = "result"
    assert value == "result"
    assert metrics.snapshot()["stage"] == "admitted"
    assert metrics.snapshot()["stages"] == []


def test_unique_metric_names_and_persisted_bytes_are_bounded(tmp_path):
    module = telemetry_module()
    with module.QueryTelemetry("bounded", tmp_path) as metrics:
        for index in range(1000):
            with metrics.measure(f"phase{index}"):
                pass
        with metrics.measure("phase0"):
            pass
    summary = module.read_telemetry(tmp_path, "bounded")
    assert 1 <= len(summary["stages"]) <= 64
    assert stages(summary)["phase0"]["count"] == 2
    assert (tmp_path / "bounded.json").stat().st_size <= 16384


@pytest.mark.parametrize("query_id", ["", "..", "../outside", "..\\outside", "/root", "C:\\private",
                                      "id.json", "id:stream", "NUL", "con", "lpt1", "x" * 129, None])
def test_unsafe_ids_cannot_read_or_write_outside_diagnostics(tmp_path, query_id):
    module = telemetry_module()
    with pytest.raises(ValueError, match="query ID"):
        module.QueryTelemetry(query_id, tmp_path)
    assert module.read_telemetry(tmp_path, query_id) is None
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("content", [
    b"{", b"[]", b"null", b"\xff", b" " * 16385,
    b'{"stage":"workflow","elapsed_ms":NaN,"stages":[],"complete":true}',
    b'{"stage":"workflow","elapsed_ms":-1,"stages":[],"complete":true}',
    b'{"stage":"workflow","elapsed_ms":true,"stages":[],"complete":true}',
    b'{"stage":"workflow","elapsed_ms":1e999,"stages":[],"complete":true}',
    b'{"stage":"C:/private","elapsed_ms":1,"stages":[],"complete":true}',
    b'{"stage":"workflow","elapsed_ms":1,"stages":[],"complete":"yes"}',
    b'{"stage":"workflow","elapsed_ms":1,"stages":[],"complete":true,"prompt":"private"}',
    b'{"stage":"workflow","elapsed_ms":1,"stages":[{"name":"db.execute","total_ms":1,"count":-1}],"complete":true}',
    b'{"stage":"workflow","elapsed_ms":1,"stages":[{"name":"db.execute","total_ms":1,"count":true}],"complete":true}',
    b'{"stage":"workflow","elapsed_ms":1,"stages":[{"name":"db.execute","total_ms":1,"count":1,"sql":"private"}],"complete":true}',
])
def test_corrupt_metrics_are_unavailable_without_echoing_contents(tmp_path, content, caplog, capsys):
    module = telemetry_module()
    (tmp_path / "corrupt.json").write_bytes(content)
    assert module.read_telemetry(tmp_path, "corrupt") is None
    assert not caplog.records
    assert capsys.readouterr() == ("", "")


def test_missing_metrics_are_unavailable(tmp_path):
    assert telemetry_module().read_telemetry(tmp_path, "missing") is None


def test_persistence_failure_does_not_mask_result_or_exception(tmp_path, caplog, capsys):
    module = telemetry_module()
    blocked = tmp_path / "blocked"
    blocked.write_bytes(b"not a directory")
    with module.QueryTelemetry("success", blocked) as metrics:
        value = "answer"
    assert value == "answer"
    assert metrics.snapshot()["complete"] is True
    assert module.CURRENT_TELEMETRY.get() is None
    assert module.read_telemetry(blocked, "success") is None
    with pytest.raises(RuntimeError, match="original failure"):
        with module.QueryTelemetry("failure", blocked):
            raise RuntimeError("original failure")
    assert module.CURRENT_TELEMETRY.get() is None
    assert not caplog.records
    assert capsys.readouterr() == ("", "")


def test_atomic_publication_failure_preserves_previous_file_and_removes_temporary(tmp_path, monkeypatch):
    module = telemetry_module()
    previous = {"stage": "admitted", "elapsed_ms": 0.0, "stages": [], "complete": True}
    target = tmp_path / "query.json"
    target.write_text(json.dumps(previous))
    attempts = []

    def replace(source, destination):
        attempts.append((source, destination, json.loads(target.read_text()), json.loads(source.read_text())))
        raise OSError("private path or credential must not be logged")

    monkeypatch.setattr(module.os, "replace", replace)
    with module.QueryTelemetry("query", tmp_path) as metrics:
        metrics.stage("workflow")
    assert len(attempts) == 1
    source, destination, old, new = attempts[0]
    assert old == previous
    assert new["stage"] == "workflow" and new["complete"] is True
    assert source.parent == destination.parent == tmp_path
    assert module.read_telemetry(tmp_path, "query") == previous
    assert list(tmp_path.iterdir()) == [target]


def test_repository_collects_execution_and_context_exit_commit_without_sql_values(tmp_path):
    module = telemetry_module()
    repository = AppRepository(tmp_path / "app.sqlite3")
    directory = repository.database_path.parent / "query-metrics"
    with module.QueryTelemetry("database", directory) as metrics:
        video = repository.create_video(name="private prompt", storage_key="private/path",
                                       checksum="secret-token", size_bytes=1)
    summary = module.read_telemetry(directory, "database")
    assert stages(summary)["db.execute"]["count"] >= 2
    assert stages(summary)["db.commit"]["count"] == 1
    assert repository.get_video(video["id"])["name"] == "private prompt"
    assert metrics.snapshot() == summary
    rendered = json.dumps(summary)
    assert all(value not in rendered for value in ("private prompt", "private/path", "secret-token", "INSERT", str(tmp_path)))


def test_sqlite_explicit_commits_cursors_and_rollback_keep_original_semantics(tmp_path):
    module = telemetry_module()
    repository = AppRepository(tmp_path / "app.sqlite3")
    with closing(repository.connection()) as connection:
        connection.execute("CREATE TABLE timing_probe(value INTEGER)")
        with module.QueryTelemetry("explicit", tmp_path) as metrics:
            connection.executemany("INSERT INTO timing_probe VALUES (?)", [(1,), (2,)])
            connection.commit()
            cursor = connection.cursor()
            cursor.execute("SELECT * FROM timing_probe")
            assert len(cursor.fetchall()) == 2
            cursor.executemany("INSERT INTO timing_probe VALUES (?)", [(3,), (4,)])
            connection.commit()
        summary = stages(metrics.snapshot())
        assert summary["db.execute"]["count"] == 3
        assert summary["db.commit"]["count"] == 2
        with module.QueryTelemetry("rollback", tmp_path) as rollback:
            with pytest.raises(RuntimeError):
                with connection:
                    connection.execute("INSERT INTO timing_probe VALUES (5)")
                    raise RuntimeError("original")
        assert "db.commit" not in stages(rollback.snapshot())
        assert connection.execute("SELECT COUNT(*) FROM timing_probe").fetchone()[0] == 4
        with module.QueryTelemetry("read-only", tmp_path) as read_only:
            with connection:
                connection.execute("SELECT 1")
        assert "db.commit" not in stages(read_only.snapshot())


def test_failed_implicit_commit_is_timed_and_rolled_back(tmp_path):
    module = telemetry_module()
    repository = AppRepository(tmp_path / "app.sqlite3")
    with closing(repository.connection()) as connection:
        connection.executescript("CREATE TABLE parent(id PRIMARY KEY); "
                                 "CREATE TABLE child(id REFERENCES parent(id) DEFERRABLE INITIALLY DEFERRED);")
        with module.QueryTelemetry("failed-commit", tmp_path) as metrics:
            with pytest.raises(sqlite3.IntegrityError):
                with connection:
                    connection.execute("INSERT INTO child VALUES (1)")
        assert stages(metrics.snapshot())["db.commit"]["count"] == 1
        assert connection.in_transaction is False
        assert connection.execute("SELECT COUNT(*) FROM child").fetchone()[0] == 0


def test_repository_returned_cursor_remains_instrumented(tmp_path):
    module = telemetry_module()
    repository = AppRepository(tmp_path / "app.sqlite3")
    with closing(repository.connection()) as connection:
        with module.QueryTelemetry("returned-cursor", tmp_path) as metrics:
            cursor = connection.execute("SELECT 1")
            cursor.execute("SELECT 2")
            assert cursor.fetchone()[0] == 2
    assert stages(metrics.snapshot())["db.execute"]["count"] == 2


@pytest.mark.parametrize("as_string", [True, False])
def test_persisted_admission_time_includes_queue_delay_and_then_uses_monotonic(tmp_path, monkeypatch, as_string):
    module = telemetry_module()
    now = [100.0]
    monkeypatch.setattr(module, "monotonic", lambda: now[0])
    admitted = datetime.now(timezone.utc) - timedelta(seconds=5)
    with module.QueryTelemetry("queued", tmp_path, admitted_at=admitted.isoformat() if as_string else admitted) as metrics:
        initial = metrics.snapshot()["elapsed_ms"]
        assert 4900 <= initial < 6000
        now[0] += 2
        assert metrics.snapshot()["elapsed_ms"] == pytest.approx(initial + 2000, abs=0.001)
        metrics.stage("completed")
    assert module.read_telemetry(tmp_path, "queued")["stage"] == "completed"


def test_reentering_same_scope_does_not_finish_it_early(tmp_path):
    module = telemetry_module()
    with module.QueryTelemetry("reentered", tmp_path) as metrics:
        with metrics:
            assert module.CURRENT_TELEMETRY.get() is metrics
        assert module.CURRENT_TELEMETRY.get() is metrics
        assert metrics.snapshot()["complete"] is False
    assert metrics.snapshot()["complete"] is True
    assert module.CURRENT_TELEMETRY.get() is None


@pytest.mark.parametrize("phase", ["enter", "exit"])
def test_broken_telemetry_cannot_block_database_operations_or_mask_errors(tmp_path, monkeypatch, phase):
    module = telemetry_module()
    repository = AppRepository(tmp_path / "app.sqlite3")

    class BrokenMeasurement:
        def __enter__(self):
            if phase == "enter":
                raise RuntimeError("diagnostic failure")

        def __exit__(self, *args):
            if phase == "exit":
                raise RuntimeError("diagnostic failure")

    with module.QueryTelemetry("broken-measure", tmp_path) as metrics:
        monkeypatch.setattr(metrics, "measure", lambda name: BrokenMeasurement())
        with closing(repository.connection()) as connection, connection:
            assert connection.execute("SELECT 1").fetchone()[0] == 1
            with pytest.raises(sqlite3.OperationalError):
                connection.execute("SELECT * FROM missing_table")


def test_reader_rejects_linked_metric_file(tmp_path):
    module = telemetry_module()
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"stage": "completed", "elapsed_ms": 1, "stages": [], "complete": True}))
    directory = tmp_path / "metrics"
    directory.mkdir()
    try:
        (directory / "linked.json").symlink_to(outside)
    except OSError:
        pytest.skip("Host cannot create symbolic links")
    assert module.read_telemetry(directory, "linked") is None


def test_sqlite_timings_include_execution_and_implicit_commit_duration(tmp_path, monkeypatch):
    module = telemetry_module()
    repository = AppRepository(tmp_path / "app.sqlite3")
    now = [100.0]
    monkeypatch.setattr(module, "monotonic", lambda: now[0])
    with closing(repository.connection()) as connection:
        connection.execute("CREATE TABLE duration_probe(value)")

        def simulated_operation(seconds):
            now[0] += seconds
            return 1

        connection.create_function("work", 1, simulated_operation)
        # Only synthetic statements are observed; production never installs a trace callback.
        connection.set_trace_callback(lambda sql: simulated_operation(0.5) if sql == "COMMIT" else None)
        with module.QueryTelemetry("durations", tmp_path) as metrics:
            with connection:
                connection.execute("INSERT INTO duration_probe VALUES (work(0.25))")
    summary = stages(metrics.snapshot())
    assert summary["db.execute"]["total_ms"] == 250.0
    assert summary["db.commit"]["total_ms"] == 500.0


def test_completed_scopes_do_not_accumulate_context_variables(tmp_path):
    from contextvars import Context, copy_context
    import gc

    module = telemetry_module()
    blocked = tmp_path / "blocked"
    blocked.write_bytes(b"not a directory")

    def run():
        before = set(copy_context())
        for index in range(250):
            with module.QueryTelemetry(f"query-{index}", blocked):
                pass
        gc.collect()
        assert set(copy_context()) == before
        assert module.CURRENT_TELEMETRY.get() is None

    Context().run(run)


def test_activation_can_move_between_threads_without_finishing_metrics(tmp_path):
    module = telemetry_module()
    metrics = module.QueryTelemetry("recoverable", tmp_path)
    assert callable(getattr(metrics, "activate", None)), "Job recovery needs a non-finalizing context"
    with metrics.activate() as active:
        assert active is metrics
        assert module.CURRENT_TELEMETRY.get() is metrics
        with metrics.measure("workflow"):
            pass
    assert module.CURRENT_TELEMETRY.get() is None
    assert metrics.snapshot()["complete"] is False

    def recover():
        with metrics.activate():
            assert module.CURRENT_TELEMETRY.get() is metrics
            metrics.stage("failed")
            metrics.finish()
        assert module.CURRENT_TELEMETRY.get() is None

    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(recover).result()
    assert module.read_telemetry(tmp_path, "recoverable")["complete"] is True
    assert module.read_telemetry(tmp_path, "recoverable")["stage"] == "failed"
