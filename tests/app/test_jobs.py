from threading import Event
from contextlib import closing
import sqlite3
from time import monotonic, sleep

import pytest

from xihevideo_causal_qa.app.jobs import JobManager
from xihevideo_causal_qa.app.repository import AppRepository
from test_repository import postgres_url  # Shared opt-in isolated-schema fixture.


def wait_for(fn, timeout=5):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        value = fn()
        if value:
            return value
        sleep(0.01)
    raise AssertionError("Background state did not settle")


@pytest.fixture
def repo(tmp_path):
    repository = AppRepository(tmp_path / "app.sqlite")
    repository.create_video(video_id="v", name="v.mp4", storage_key="v", checksum="abc", size_bytes=1)
    return repository


def test_callbacks_run_async_and_results_persist(repo):
    started, release = Event(), Event()
    def analyze(video_id, job_id, cancel_event):
        assert video_id == "v"
        assert repo.get_job(job_id)["status"] == "running"
        started.set()
        release.wait(3)
        return {"duration_ms": 100, "revision_id": "r", "status": "ready",
                "evidence": [{"id": "ev", "start_ms": 0, "end_ms": 100, "description": "frame"}]}
    manager = JobManager(repo, analyze, lambda q, e: {"status": "completed", "answer": "Because", "citations": [], "gaps": [], "run_id": "run"})
    try:
        job = manager.submit_analysis("v")
        assert started.wait(2)
        assert manager.submit_analysis("v")["id"] == job["id"]
        release.set()
        wait_for(lambda: repo.get_job(job["id"])["status"] == "completed")
        assert repo.get_video("v")["revision_id"] == "r"
        assert repo.list_evidence("v")[0]["id"] == "ev"
        query = repo.create_query(video_id="v", question="Why?")
        job = manager.submit_query(query["id"])
        wait_for(lambda: repo.get_job(job["id"])["status"] == "completed")
        assert repo.get_query(query["id"])["answer"] == "Because"
        assert repo.get_query(query["id"])["run_id"] == "run"
    finally:
        release.set()
        manager.close()


def test_cancel_wins_over_late_callback_result_and_is_durable(repo):
    started, release, observed = Event(), Event(), Event()
    def answer(query_id, cancel_event):
        started.set()
        if cancel_event.wait(3):
            observed.set()
        release.wait(3)
        return {"answer": "late"}
    manager = JobManager(repo, lambda *args: None, answer)
    try:
        query = repo.create_query(video_id="v", question="Why?")
        job = manager.submit_query(query["id"])
        assert started.wait(2)
        manager.cancel(job["id"])
        assert observed.wait(2)
        assert repo.get_job(job["id"])["cancel_requested"] is True
        assert repo.get_job(job["id"])["status"] == "running"
        release.set()
        wait_for(lambda: repo.get_job(job["id"])["status"] == "cancelled")
        assert repo.get_query(query["id"])["status"] == "cancelled"
        assert repo.get_query(query["id"])["answer"] is None
    finally:
        release.set()
        manager.close()


def test_failure_message_never_persists_exception_secrets(repo):
    def analyze(*args):
        raise RuntimeError("Bearer top-secret http://secret-host")
    manager = JobManager(repo, analyze, lambda *args: {})
    try:
        job = manager.submit_analysis("v")
        wait_for(lambda: repo.get_job(job["id"])["status"] == "failed")
        failed = repo.get_job(job["id"])
        assert failed["error"] == "analysis_failed"
        assert failed["retryable"] is True
        assert "secret" not in str(repo.list_jobs())
        assert repo.get_video("v")["status"] == "failed"
    finally:
        manager.close()


def test_exclusive_recovery_marks_running_interrupted_and_requeues_pending(repo):
    query = repo.create_query(video_id="v", question="Interrupted?")
    old = repo.create_job(video_id="v", kind="query", query_id=query["id"])
    repo.update_job(old["id"], status="running")
    repo.update_query(query["id"], status="running")
    pending = repo.create_job(video_id="v", kind="analysis")
    manager = JobManager(repo, lambda *args: {"status": "ready"}, lambda *args: {})
    other = JobManager(repo, lambda *args: {}, lambda *args: {})
    try:
        manager.start()
        assert repo.get_job(old["id"])["status"] == "interrupted"
        assert repo.get_job(old["id"])["retryable"] is True
        assert repo.get_query(query["id"])["status"] == "interrupted"
        wait_for(lambda: repo.get_job(pending["id"])["status"] == "completed")
        with pytest.raises(RuntimeError, match="already"):
            other.start()
    finally:
        manager.close()
    other.start()
    other.close()


def test_queue_bounded_and_shutdown_returns_with_uncooperative_callback(repo):
    started, release = Event(), Event()
    def answer(*args):
        started.set()
        release.wait(5)
        return {"answer": "late"}
    manager = JobManager(repo, lambda *args: {}, answer, max_workers=1, queue_size=1)
    try:
        queries = [repo.create_query(video_id="v", question=f"Why {n}?") for n in range(5)]
        jobs = [manager.submit_query(q["id"]) for q in queries]
        assert started.wait(2)
        assert sum(j["status"] == "running" for j in repo.list_jobs()) == 1
        before = monotonic()
        drained = manager.close(timeout=0.05)
        assert drained is False
        assert monotonic() - before < 0.8
        assert all(repo.get_job(j["id"])["cancel_requested"] for j in jobs)
        assert repo.get_job(jobs[0]["id"])["status"] == "running"
        assert all(repo.get_query(q["id"])["status"] == "cancelled" for q in queries[1:])
    finally:
        release.set()
        assert manager.close() is True
    assert repo.get_job(jobs[0]["id"])["status"] == "cancelled"


@pytest.mark.parametrize("result", [None, {}, {"status": "failed"}])
def test_analysis_requires_explicit_ready_result(repo, result):
    manager = JobManager(repo, lambda *args: result, lambda *args: {})
    try:
        job = manager.submit_analysis("v")
        wait_for(lambda: repo.get_job(job["id"])["status"] not in {"pending", "running"})
        assert repo.get_job(job["id"])["status"] == "failed"
        assert repo.get_video("v")["status"] == "failed"
    finally:
        manager.close()


@pytest.mark.parametrize("status,job_status", [("failed", "failed"), ("unresolved", "completed"), ("succeeded", "completed")])
def test_explicit_query_result_status(repo, status, job_status):
    manager = JobManager(repo, lambda *args: {}, lambda *args: {"status": status, "gaps": ["Insufficient evidence"]})
    try:
        query = repo.create_query(video_id="v", question="Why?")
        job = manager.submit_query(query["id"])
        wait_for(lambda: repo.get_job(job["id"])["status"] not in {"pending", "running"})
        assert repo.get_job(job["id"])["status"] == job_status
        assert repo.get_query(query["id"])["status"] == status
    finally:
        manager.close()


def test_core_error_preserves_safe_code_only(repo):
    from xihevideo_causal_qa.runtime.errors import CausalQAError, ErrorCode
    def analyze(*args):
        raise CausalQAError(ErrorCode.PROVIDER_UNAVAILABLE, "Bearer secret", details={"key": "secret"})
    manager = JobManager(repo, analyze, lambda *args: {})
    try:
        job = manager.submit_analysis("v")
        wait_for(lambda: repo.get_job(job["id"])["status"] == "failed")
        assert repo.get_job(job["id"])["error"] == "provider_unavailable"
        assert "secret" not in str(repo.list_jobs())
    finally:
        manager.close()


def test_durable_cancellation_flag_suppresses_result(repo):
    entered, release = Event(), Event()
    def analyze(*args):
        entered.set()
        release.wait(3)
        return {"status": "ready"}
    manager = JobManager(repo, analyze, lambda *args: {})
    try:
        job = manager.submit_analysis("v")
        assert entered.wait(2)
        repo.update_job(job["id"], cancel_requested=True)
        release.set()
        wait_for(lambda: repo.get_job(job["id"])["status"] == "cancelled")
        assert repo.get_video("v")["status"] == "cancelled"
    finally:
        release.set()
        manager.close()


def test_late_shutdown_result_keeps_exclusive_lease_until_cleanup(repo):
    entered, release = Event(), Event()
    def analyze(*args):
        entered.set()
        release.wait(3)
        return {"status": "ready"}
    manager = JobManager(repo, analyze, lambda *args: {})
    replacement = JobManager(repo, lambda *args: {"status": "ready"}, lambda *args: {})
    try:
        job = manager.submit_analysis("v")
        assert entered.wait(2)
        manager.close(timeout=0)
        with pytest.raises(RuntimeError, match="already"):
            replacement.start()
        assert repo.get_job(job["id"])["status"] == "running"
        release.set()
        manager.close()
        replacement.start()
        assert repo.get_job(job["id"])["status"] == "cancelled"
    finally:
        release.set()
        manager.close()
        replacement.close()


def test_query_submission_is_idempotent_after_automatic_pending_recovery(repo):
    query = repo.create_query(video_id="v", question="Recovered?")
    manager = JobManager(repo, lambda *args: {"status": "ready"}, lambda *args: {"status": "completed", "answer": "yes"})
    try:
        manager.start()
        wait_for(lambda: repo.get_query(query["id"])["status"] == "completed")
        original = repo.list_jobs()[0]
        assert manager.submit_query(query["id"])["id"] == original["id"]
        assert len(repo.list_jobs()) == 1
    finally:
        manager.close()


def test_ingestion_failure_preserves_allowlisted_stage_code(repo):
    from xihevideo_causal_qa.batch.retry import WorkFailure
    def analyze(*args):
        error = WorkFailure("ingestion_captions_failed", retryable=True)
        error.code = error.reason
        raise error
    manager = JobManager(repo, analyze, lambda *args: {})
    try:
        job = manager.submit_analysis("v")
        wait_for(lambda: repo.get_job(job["id"])["status"] == "failed")
        assert repo.get_job(job["id"])["error"] == "ingestion_captions_failed"
    finally:
        manager.close()


def test_postgres_lease_blocks_other_data_directory_until_callback_drains(tmp_path, postgres_url):
    repo = AppRepository(tmp_path / "host-a" / "local.sqlite", database_url=postgres_url)
    other_repo = AppRepository(tmp_path / "host-b" / "local.sqlite", database_url=postgres_url)
    repo.create_video(video_id="v", name="v.mp4", storage_key="v", checksum="abc", size_bytes=1)
    entered, release = Event(), Event()
    callback_pids = []
    def analyze(*args):
        with closing(repo.connection()) as conn:
            callback_pids.append(conn.execute("SELECT pg_backend_pid()").fetchone()[0])
        entered.set()
        release.wait(10)
        return {"status": "ready"}
    manager = JobManager(repo, analyze, lambda *args: {})
    other = JobManager(other_repo, lambda *args: {"status": "ready"}, lambda *args: {})
    try:
        job = manager.submit_analysis("v")
        assert entered.wait(5)
        with pytest.raises(RuntimeError, match="already"):
            other.start()
        assert other_repo.get_job(job["id"])["status"] == "running"
        assert manager.close(timeout=0) is False
        with pytest.raises(RuntimeError, match="already"):
            other.start()
        assert repo.get_job(job["id"])["status"] == "running"
        release.set()
        assert manager.close() is True
        other.start()
        assert other_repo.get_job(job["id"])["status"] == "cancelled"
        assert callback_pids
    finally:
        release.set()
        manager.close()
        other.close()


def test_postgres_recovery_and_callback_queries_use_fresh_connections(tmp_path, postgres_url):
    repo = AppRepository(tmp_path / "local.sqlite", database_url=postgres_url)
    repo.create_video(video_id="v", name="v.mp4", storage_key="v", checksum="abc", size_bytes=1)
    old = repo.create_job(video_id="v", kind="analysis")
    repo.update_job(old["id"], status="running")
    query = repo.create_query(video_id="v", question="Why?")
    connections = []
    def answer(query_id, event):
        with closing(repo.connection()) as first, closing(repo.connection()) as second:
            connections.extend([first.execute("SELECT pg_backend_pid()").fetchone()[0],
                                second.execute("SELECT pg_backend_pid()").fetchone()[0]])
            assert first.execute("SELECT question FROM app_queries WHERE id = ?", (query_id,)).fetchone()[0] == "Why?"
        return {"status": "succeeded", "answer": "Evidence"}
    manager = JobManager(repo, lambda *args: {"status": "ready"}, answer)
    try:
        manager.start()
        wait_for(lambda: repo.get_query(query["id"])["status"] == "succeeded", timeout=10)
        assert repo.get_job(old["id"])["status"] == "interrupted"
        assert repo.get_job(old["id"])["retryable"] is True
        assert len(set(connections)) == 2
    finally:
        manager.close()


def test_postgres_lost_lease_cancels_workers_and_fences_late_result(tmp_path, postgres_url):
    import psycopg
    repo = AppRepository(tmp_path / "host-a" / "local.sqlite", database_url=postgres_url)
    other_repo = AppRepository(tmp_path / "host-b" / "local.sqlite", database_url=postgres_url)
    repo.create_video(video_id="v", name="v.mp4", storage_key="v", checksum="abc", size_bytes=1)
    entered, cancelled, release = Event(), Event(), Event()
    def analyze(video_id, job_id, event):
        entered.set()
        if event.wait(8):
            cancelled.set()
        release.wait(8)
        return {"status": "ready", "metadata": {"late": True}}
    manager = JobManager(repo, analyze, lambda *args: {})
    other = JobManager(other_repo, lambda *args: {"status": "ready"}, lambda *args: {})
    try:
        job = manager.submit_analysis("v")
        assert entered.wait(5)
        with manager._lock:
            pid = manager._database_lease.execute("SELECT pg_backend_pid()").fetchone()[0]
        with psycopg.connect(postgres_url, autocommit=True) as conn:
            assert conn.execute("SELECT pg_terminate_backend(%s)", (pid,)).fetchone()[0] is True
        assert cancelled.wait(3)
        other.start()
        assert repo.get_job(job["id"])["status"] == "interrupted"
        release.set()
        assert manager.close() is True
        assert repo.get_job(job["id"])["status"] == "interrupted"
        assert repo.get_video("v")["metadata"] == {}
    finally:
        release.set()
        manager.close()
        other.close()


@pytest.mark.parametrize("point", ["claim", "video_status", "completion", "dispatcher"])
def test_database_failure_does_not_kill_worker_or_strand_running_job(repo, monkeypatch, point):
    calls, injected = [], Event()
    manager = JobManager(repo, lambda *args: calls.append(args[0]) or {"status": "ready"},
                         lambda *args: {"status": "succeeded", "answer": "done"}, max_workers=1)
    manager.start()
    method = {"claim": "update_job", "video_status": "update_video",
              "completion": "finish_job", "dispatcher": "list_jobs"}[point]
    original = getattr(repo, method)
    def fail_once(*args, **kwargs):
        if not injected.is_set():
            injected.set()
            raise sqlite3.OperationalError("database is locked with private diagnostic")
        return original(*args, **kwargs)
    monkeypatch.setattr(repo, method, fail_once)
    try:
        first = manager.submit_analysis("v")
        assert injected.wait(2)
        wait_for(lambda: repo.get_job(first["id"])["status"] not in {"pending", "running"})
        result = repo.get_job(first["id"])
        if point != "dispatcher":
            assert result["status"] in {"failed", "interrupted"}
            assert result["retryable"] is True
            assert "private" not in str(result)
        repo.create_video(video_id="second", name="second", storage_key="second", checksum="b", size_bytes=1)
        second = manager.submit_analysis("second")
        wait_for(lambda: repo.get_job(second["id"])["status"] == "completed")
        assert calls.count("v") <= 1
        assert calls.count("second") == 1
    finally:
        manager.close()


def test_recovery_write_failure_is_retried_without_rerunning_callback(repo, monkeypatch):
    attempts, calls = [], []
    original = repo.finish_job
    def fail_twice(*args, **kwargs):
        attempts.append(1)
        if len(attempts) <= 2:
            raise sqlite3.OperationalError("database is locked")
        return original(*args, **kwargs)
    monkeypatch.setattr(repo, "finish_job", fail_twice)
    manager = JobManager(repo, lambda *args: calls.append(1) or {"status": "ready"}, lambda *args: {}, max_workers=1)
    try:
        job = manager.submit_analysis("v")
        wait_for(lambda: repo.get_job(job["id"])["status"] not in {"pending", "running"})
        assert repo.get_job(job["id"])["status"] in {"failed", "interrupted"}
        assert repo.get_job(job["id"])["retryable"] is True
        assert calls == [1]
    finally:
        manager.close()


@pytest.mark.parametrize("result", [
    {}, {"answer": "unstated success"}, {"status": "running"},
    {"error": "provider_unavailable"},
    {"status": "completed", "error": "provider_unavailable", "answer": "unsafe success"},
])
def test_query_requires_explicit_valid_success_and_error_cannot_complete(repo, result):
    manager = JobManager(repo, lambda *args: {"status": "ready"}, lambda *args: result)
    try:
        query = repo.create_query(video_id="v", question="Why?")
        job = manager.submit_query(query["id"])
        wait_for(lambda: repo.get_job(job["id"])["status"] not in {"pending", "running"})
        assert repo.get_job(job["id"])["status"] == "failed"
        assert repo.get_query(query["id"])["status"] == "failed"
        assert repo.get_query(query["id"])["answer"] is None
        if "error" in result:
            assert repo.get_job(job["id"])["error"] == "provider_unavailable"
    finally:
        manager.close()


def test_real_sqlite_contention_recovers_terminal_write_without_duplicate_work(repo, monkeypatch):
    entered, release = Event(), Event()
    calls = []
    connect = repo.connection
    def short_wait_connection():
        conn = connect()
        conn.execute("PRAGMA busy_timeout = 20")
        return conn
    monkeypatch.setattr(repo, "connection", short_wait_connection)
    def job_status(job_id):
        with closing(connect()) as connection:
            return connection.execute("SELECT status FROM app_jobs WHERE id = ?", (job_id,)).fetchone()[0]
    def analyze(*args):
        calls.append(1)
        entered.set()
        release.wait(5)
        return {"status": "ready"}
    manager = JobManager(repo, analyze, lambda *args: {}, max_workers=1)
    try:
        job = manager.submit_analysis("v")
        assert entered.wait(2)
        with closing(connect()) as blocked:
            blocked.execute("BEGIN IMMEDIATE")
            release.set()
            wait_for(lambda: manager.health()["status"] == "degraded")
            assert job_status(job["id"]) == "running"
            blocked.rollback()
        wait_for(lambda: job_status(job["id"]) == "failed")
        assert repo.get_job(job["id"])["error"] == "database_unavailable"
        assert calls == [1]
        next_job = manager.submit_analysis("v")
        wait_for(lambda: job_status(next_job["id"]) == "completed")
        assert calls == [1, 1]
    finally:
        release.set()
        manager.close()


def test_shutdown_database_failure_still_drains_and_releases_worker_threads(repo, monkeypatch):
    manager = JobManager(repo, lambda *args: {"status": "ready"}, lambda *args: {})
    manager.start()
    def unavailable():
        raise sqlite3.OperationalError("private database exception")
    monkeypatch.setattr(repo, "request_shutdown", unavailable)
    assert manager.close(timeout=1) is True
    replacement = JobManager(repo, lambda *args: {"status": "ready"}, lambda *args: {})
    try:
        replacement.start()
    finally:
        replacement.close()


def test_query_metrics_finish_only_after_terminal_commit_and_include_commit_delay(repo, monkeypatch):
    from xihevideo_causal_qa.app import telemetry

    query = repo.create_query(video_id="v", question="Why?")
    job = repo.create_job(video_id="v", kind="query", query_id=query["id"])
    directory = repo.database_path.parent / "query-metrics"
    clock = [100.0]
    monkeypatch.setattr(telemetry, "monotonic", lambda: clock[0])
    before_commit, seen = [], []
    original_connect = repo.connection

    def connect():
        connection = original_connect()

        def trace(sql):
            if sql == "COMMIT":
                before_commit.append(telemetry.read_telemetry(directory, query["id"]))
                clock[0] += 1

        connection.set_trace_callback(trace)
        return connection

    monkeypatch.setattr(repo, "connection", connect)

    def answer(query_id, event):
        active = telemetry.CURRENT_TELEMETRY.get()
        seen.append(active)
        if active:
            active.stage("workflow")
            with active.measure("query.workflow"):
                clock[0] += 2
        return {"status": "succeeded", "answer": "done"}

    manager = JobManager(repo, lambda *args: None, answer)
    try:
        manager._execute(job["id"])
        summary = telemetry.read_telemetry(directory, query["id"])
        assert seen[0] is not None
        assert all(value is not None and value["complete"] is False for value in before_commit)
        assert before_commit[-1]["stage"] == "publishing"
        assert summary["complete"] is True
        assert summary["stage"] == "completed"
        records = {row["name"]: row for row in summary["stages"]}
        assert records["db.commit"]["count"] == len(before_commit) == 3
        assert records["db.commit"]["total_ms"] == 3000
        assert summary["elapsed_ms"] >= 5000
        assert telemetry.CURRENT_TELEMETRY.get() is None
        original = (directory / f'{query["id"]}.json').read_bytes()
        manager._execute(job["id"])
        assert (directory / f'{query["id"]}.json').read_bytes() == original
        assert len(seen) == 1
    finally:
        manager.close()


@pytest.mark.parametrize("failure", ["event_cancel", "durable_cancel", "callback", "publication"])
def test_query_metrics_report_published_cancellation_or_failure(repo, monkeypatch, failure):
    from xihevideo_causal_qa.app.telemetry import CURRENT_TELEMETRY, read_telemetry

    query = repo.create_query(video_id="v", question="Why?")
    job = repo.create_job(video_id="v", kind="query", query_id=query["id"])
    directory = repo.database_path.parent / "query-metrics"
    original_finish = repo.finish_job
    attempts = []

    def finish(*args, **kwargs):
        attempts.append(1)
        if failure == "publication" and len(attempts) == 1:
            raise sqlite3.OperationalError("synthetic failed commit")
        return original_finish(*args, **kwargs)

    monkeypatch.setattr(repo, "finish_job", finish)

    def answer(query_id, event):
        if failure == "callback":
            raise RuntimeError("synthetic provider failure")
        if failure == "event_cancel":
            event.set()
        if failure == "durable_cancel":
            repo.update_job(job["id"], cancel_requested=True)
        return {"status": "succeeded", "answer": "late answer"}

    manager = JobManager(repo, lambda *args: None, answer)
    try:
        manager._execute(job["id"])
        status = "cancelled" if failure.endswith("cancel") else "failed"
        assert repo.get_job(job["id"])["status"] == repo.get_query(query["id"])["status"] == status
        summary = read_telemetry(directory, query["id"])
        assert summary is not None
        assert summary["stage"] == status and summary["complete"] is True
        assert CURRENT_TELEMETRY.get() is None
    finally:
        manager.close()


def test_query_metrics_remain_live_until_recovery_publishes_terminal_state(repo, monkeypatch):
    from xihevideo_causal_qa.app import telemetry

    directory = repo.database_path.parent / "query-metrics"
    query = repo.create_query(video_id="v", question="Why?")
    blocked, release, callback_done = Event(), Event(), Event()
    original_finish = repo.finish_job
    contexts, calls = [], []

    def finish(*args, **kwargs):
        if not release.is_set():
            blocked.set()
            raise sqlite3.OperationalError("synthetic publication outage")
        contexts.append(telemetry.CURRENT_TELEMETRY.get())
        return original_finish(*args, **kwargs)

    monkeypatch.setattr(repo, "finish_job", finish)

    def answer(query_id, event):
        calls.append(query_id)
        callback_done.set()
        return {"status": "succeeded", "answer": "unpublished"}

    manager = JobManager(repo, lambda *args: None, answer, max_workers=1)
    try:
        job = manager.submit_query(query["id"])
        assert callback_done.wait(3) and blocked.wait(3)
        wait_for(lambda: manager.health()["status"] == "degraded")
        summary = telemetry.read_telemetry(directory, query["id"])
        assert summary is not None
        assert summary["complete"] is False and summary["stage"] == "publishing"
        assert not (directory / f'{query["id"]}.json').exists()
        assert repo.get_query(query["id"])["status"] == "running"
        release.set()
        result = wait_for(lambda: (value if (value := telemetry.read_telemetry(directory, query["id"]))
                                  and value["complete"] else None))
        assert result["stage"] == "failed"
        assert repo.get_job(job["id"])["status"] == "failed"
        assert contexts and all(value is not None for value in contexts)
        assert calls == [query["id"]]
    finally:
        release.set()
        manager.close()


def test_query_service_reuses_managed_metrics_and_replay_preserves_them(tmp_path, monkeypatch):
    from tests.app.test_query_service import fixture
    from xihevideo_causal_qa.app.telemetry import CURRENT_TELEMETRY, read_telemetry

    fixture = fixture.__wrapped__(tmp_path, monkeypatch)
    repo = fixture.repository
    query_id = fixture.query["id"]
    directory = repo.database_path.parent / "query-metrics"
    job = repo.create_job(video_id=fixture.video["id"], kind="query", query_id=query_id)
    before_publication = []

    def answer(query_id, event):
        active = CURRENT_TELEMETRY.get()
        result = fixture.service.answer(query_id, event)
        before_publication.append((active, read_telemetry(directory, query_id)))
        return result

    manager = JobManager(repo, lambda *args: None, answer)
    try:
        manager._execute(job["id"])
        active, snapshot = before_publication[0]
        assert active is not None
        assert snapshot is not None and snapshot["complete"] is False
        assert "query.workflow" in {row["name"] for row in snapshot["stages"]}
        final = read_telemetry(directory, query_id)
        assert final["stage"] == "completed" and final["complete"] is True
        assert active.snapshot() == final
        calls = list(fixture.models.calls)
        fixture.service.answer(query_id, Event())
        assert fixture.models.calls == calls
        assert read_telemetry(directory, query_id) == final
    finally:
        manager.close()


def test_query_metrics_reconcile_commit_that_succeeded_before_connection_error(repo, monkeypatch):
    from xihevideo_causal_qa.app.telemetry import read_telemetry

    query = repo.create_query(video_id="v", question="Why?")
    job = repo.create_job(video_id="v", kind="query", query_id=query["id"])
    directory = repo.database_path.parent / "query-metrics"
    finished = Event()
    original_finish, original_get = repo.finish_job, repo.get_job

    def finish(*args, **kwargs):
        original_finish(*args, **kwargs)
        finished.set()
        raise sqlite3.OperationalError("synthetic connection loss after publication")

    def get(job_id):
        if finished.is_set():
            raise sqlite3.OperationalError("synthetic read outage")
        return original_get(job_id)

    monkeypatch.setattr(repo, "finish_job", finish)
    monkeypatch.setattr(repo, "get_job", get)
    manager = JobManager(repo, lambda *args: None, lambda *args: {"status": "succeeded", "answer": "done"})
    try:
        with pytest.raises(sqlite3.OperationalError):
            manager._execute(job["id"])
        assert read_telemetry(directory, query["id"])["complete"] is False
        monkeypatch.setattr(repo, "get_job", original_get)
        manager._recovering[job["id"]] = ("database_unavailable", True, False)
        manager._retry_failures()
        assert original_get(job["id"])["status"] == "completed"
        summary = read_telemetry(directory, query["id"])
        assert summary["complete"] is True and summary["stage"] == "completed"
        assert not manager._query_metrics
    finally:
        manager.close()
