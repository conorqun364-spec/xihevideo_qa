import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from uuid import uuid4

import pytest

from xihevideo_causal_qa.app.repository import AppRepository


@pytest.fixture
def postgres_url():
    url = os.environ.get("XIHE_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("XIHE_TEST_POSTGRES_URL not configured")
    psycopg = pytest.importorskip("psycopg")
    from psycopg import sql
    namespace = "xihe_app_test_" + uuid4().hex
    class PrivateURL(str):
        def __repr__(self):
            return "<isolated PostgreSQL test connection>"

    with psycopg.connect(url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(namespace)))
        scoped = psycopg.conninfo.make_conninfo(url, options=f"-c search_path={namespace},public")
        try:
            yield PrivateURL(scoped)
        finally:
            admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(namespace)))


def video(repo, **extra):
    return repo.create_video(name="clip.mp4", storage_key="videos/clip.mp4",
                             checksum="sha256:abc", size_bytes=12, **extra)


def test_durable_records_migrations_and_connection_contract(tmp_path):
    path = tmp_path / "app.sqlite"
    repo = AppRepository(path)
    item = video(repo, metadata={"width": 320})
    repo.update_video(item["id"], duration_ms=1200, status="ready", revision_id="rev")
    query = repo.create_query(video_id=item["id"], question="What happened?")
    repo.update_query(query["id"], status="completed", answer="A turn", citations=[{"start_ms": 0}], gaps=[])
    job = repo.create_job(video_id=item["id"], kind="analysis")
    repo.update_job(job["id"], status="running", progress=0.5, stage="frames")
    repo.save_evidence(item["id"], [{"id": "ev", "start_ms": 0, "end_ms": 500,
                                  "description": "turn", "thumbnail_key": "thumbs/1.jpg",
                                  "artifact_id": "artifact", "modality": "video"}])
    reopened = AppRepository(path)
    assert reopened.get_video(item["id"])["duration_ms"] == 1200
    assert reopened.list_videos()[0]["metadata"] == {"width": 320}
    assert reopened.get_job(job["id"])["progress"] == 0.5
    assert reopened.list_queries(item["id"])[0]["citations"] == [{"start_ms": 0}]
    assert reopened.list_evidence(item["id"])[0]["thumbnail_key"] == "thumbs/1.jpg"
    json.dumps([reopened.list_videos(), reopened.list_jobs(), reopened.list_queries(item["id"])])
    with closing(reopened.connection()) as conn:
        assert isinstance(conn, sqlite3.Connection)
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] >= 1000
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert conn.execute("SELECT version FROM schema_migrations ORDER BY version DESC").fetchone()[0] == "0010"


def test_foreign_keys_scope_and_atomic_evidence(tmp_path):
    repo = AppRepository(tmp_path / "app.sqlite")
    first = video(repo)
    second = repo.create_video(name="b", storage_key="b", checksum="b", size_bytes=1)
    with pytest.raises(sqlite3.IntegrityError):
        repo.create_query(video_id="missing", question="Why?")
    repo.save_evidence(first["id"], [{"id": "one", "start_ms": 0, "end_ms": 10, "description": "one"}])
    with pytest.raises((ValueError, sqlite3.IntegrityError)):
        repo.save_evidence(second["id"], [{"id": "one", "start_ms": 0, "end_ms": 10, "description": "stolen"}])
    assert repo.list_evidence(second["id"]) == []
    assert repo.list_evidence(first["id"])[0]["description"] == "one"
    with pytest.raises((ValueError, sqlite3.IntegrityError)):
        repo.save_evidence(first["id"], [{"id": "bad", "start_ms": 20, "end_ms": 10, "description": "bad"}])
    assert repo.list_evidence(first["id"])[0]["id"] == "one"
    with pytest.raises(ValueError):
        repo.update_video(first["id"], storage_key="other")
    assert repo.get_video("missing") is None


def test_concurrent_jobs_deduplicate_until_terminal(tmp_path):
    repo = AppRepository(tmp_path / "app.sqlite")
    item = video(repo)
    with ThreadPoolExecutor(max_workers=6) as pool:
        ids = list(pool.map(lambda _: repo.create_job(video_id=item["id"], kind="analysis")["id"], range(12)))
    assert len(set(ids)) == 1
    repo.update_job(ids[0], status="failed", error="analysis_failed", retryable=True)
    assert repo.create_job(video_id=item["id"], kind="analysis")["id"] != ids[0]


def test_query_job_cannot_cross_video_scope(tmp_path):
    repo = AppRepository(tmp_path / "app.sqlite")
    first = video(repo)
    second = repo.create_video(name="b", storage_key="b", checksum="b", size_bytes=1)
    query = repo.create_query(video_id=first["id"], question="Why?")
    with pytest.raises((ValueError, sqlite3.IntegrityError)):
        repo.create_job(video_id=second["id"], kind="query", query_id=query["id"])


def test_failed_evidence_publication_does_not_complete_job(tmp_path):
    repo = AppRepository(tmp_path / "app.sqlite")
    item = video(repo)
    job = repo.create_job(video_id=item["id"], kind="analysis")
    repo.update_job(job["id"], status="running")
    with pytest.raises(sqlite3.IntegrityError):
        repo.finish_job(job["id"], status="completed", video_values={"status": "ready"},
                        evidence=[{"id": "bad", "start_ms": 10, "end_ms": 1, "description": "bad"}])
    assert repo.get_job(job["id"])["status"] == "running"
    assert repo.get_video(item["id"])["status"] == "uploaded"


def test_durable_cancellation_fences_atomic_result_publication(tmp_path):
    repo = AppRepository(tmp_path / "app.sqlite")
    item = video(repo)
    query = repo.create_query(video_id=item["id"], question="Why?")
    job = repo.create_job(video_id=item["id"], kind="query", query_id=query["id"])
    repo.update_job(job["id"], status="running", cancel_requested=True)
    repo.finish_job(job["id"], status="completed", query_values={"status": "succeeded", "answer": "late"})
    assert repo.get_job(job["id"])["status"] == "cancelled"
    assert repo.get_query(query["id"])["status"] == "cancelled"
    assert repo.get_query(query["id"])["answer"] is None


def test_explicit_default_sqlite_keeps_independent_connections(tmp_path):
    repo = AppRepository(tmp_path / "default.sqlite", database_url=None)
    assert repo.uses_postgres is False
    with closing(repo.connection()) as first, closing(repo.connection()) as second:
        assert first is not second
        assert first.row_factory is sqlite3.Row
        assert second.execute("PRAGMA journal_mode").fetchone()[0] == "wal"


def test_postgres_application_records_and_transactions(tmp_path, postgres_url):
    repo = AppRepository(tmp_path / "host-a" / "local.sqlite", database_url=postgres_url)
    assert repo.uses_postgres is True
    assert not repo.database_path.exists()
    item = video(repo, metadata={"width": 320})
    query = repo.create_query(video_id=item["id"], question="Why?")
    job = repo.create_job(video_id=item["id"], kind="query", query_id=query["id"])
    repo.update_job(job["id"], status="running", retryable=True, cancel_requested=False)
    repo.finish_job(job["id"], status="completed", query_values={"answer": "A turn", "citations": [{"start_ms": 0}]})
    repo.save_evidence(item["id"], [{"id": "ev", "start_ms": 0, "end_ms": 100, "description": "turn"}])
    restarted = AppRepository(tmp_path / "host-b" / "local.sqlite", database_url=postgres_url)
    assert restarted.get_video(item["id"])["metadata"] == {"width": 320}
    assert restarted.get_job(job["id"])["retryable"] is False
    assert restarted.get_query(query["id"])["answer"] == "A turn"
    with pytest.raises(sqlite3.IntegrityError):
        restarted.save_evidence(item["id"], [{"id": "invalid", "start_ms": 10, "end_ms": 1, "description": "bad"}])
    assert restarted.list_evidence(item["id"])[0]["id"] == "ev"
    with closing(repo.connection()) as first, closing(repo.connection()) as second:
        assert first is not second
        assert first.row_factory is sqlite3.Row
        assert first.execute("SELECT pg_backend_pid()").fetchone()[0] != second.execute("SELECT pg_backend_pid()").fetchone()[0]
    json.dumps([restarted.list_jobs(), restarted.list_queries(item["id"]), restarted.list_videos()])


def test_postgres_concurrent_job_deduplication_and_cancellation(tmp_path, postgres_url):
    repo = AppRepository(tmp_path / "local.sqlite", database_url=postgres_url)
    item = video(repo)
    with ThreadPoolExecutor(max_workers=4) as pool:
        ids = list(pool.map(lambda _: repo.create_job(video_id=item["id"], kind="analysis")["id"], range(8)))
    assert len(set(ids)) == 1
    repo.update_job(ids[0], status="running", cancel_requested=True)
    repo.finish_job(ids[0], status="completed", video_values={"status": "ready"})
    assert repo.get_job(ids[0])["status"] == "cancelled"
    assert repo.get_video(item["id"])["status"] == "cancelled"
    query = repo.create_query(video_id=item["id"], question="Pending")
    pending = repo.create_job(video_id=item["id"], kind="query", query_id=query["id"])
    repo.request_shutdown()
    assert repo.get_job(pending["id"])["status"] == "cancelled"
    assert repo.get_query(query["id"])["status"] == "cancelled"


def test_callback_completion_requires_expected_running_state(tmp_path):
    repo = AppRepository(tmp_path / "app.sqlite")
    item = video(repo)
    job = repo.create_job(video_id=item["id"], kind="analysis")
    assert repo.finish_job(job["id"], status="completed", expected_status="running",
                            video_values={"status": "ready"})["status"] == "pending"
    repo.update_job(job["id"], status="running")
    repo.finish_job(job["id"], status="interrupted")
    assert repo.finish_job(job["id"], status="completed", expected_status="running",
                            video_values={"status": "ready"})["status"] == "interrupted"
    assert repo.get_video(item["id"])["status"] == "interrupted"


@pytest.mark.parametrize("cancellation", ["durable_flag", "explicit", "shutdown"])
def test_cancellation_clears_previous_result_but_preserves_trace(tmp_path, cancellation):
    repo = AppRepository(tmp_path / "app.sqlite")
    item = video(repo)
    query = repo.create_query(video_id=item["id"], question="Why?")
    job = repo.create_job(video_id=item["id"], kind="query", query_id=query["id"])
    repo.update_query(query["id"], answer="unpublished success", citations=[{"id": "evidence"}],
                      gaps=["previous gap"], run_id="core-run")
    if cancellation == "shutdown":
        repo.request_shutdown()
    else:
        repo.update_job(job["id"], status="running", cancel_requested=cancellation == "durable_flag")
        repo.finish_job(job["id"], status="completed" if cancellation == "durable_flag" else "cancelled",
                        query_values={"status": "succeeded", "answer": "late success",
                                      "citations": [{"id": "late"}], "gaps": ["late"], "run_id": "core-run"})
    result = repo.get_query(query["id"])
    assert repo.get_job(job["id"])["status"] == result["status"] == "cancelled"
    assert result["answer"] is None
    assert result["citations"] == result["gaps"] == []
    assert result["run_id"] == "core-run"
    repo.finish_job(job["id"], status="completed", query_values={"status": "succeeded", "answer": "replay"})
    assert repo.get_query(query["id"]) == result


def test_durable_cancel_keeps_new_callback_run_id_for_trace(tmp_path):
    repo = AppRepository(tmp_path / "app.sqlite")
    item = video(repo)
    query = repo.create_query(video_id=item["id"], question="Why?")
    job = repo.create_job(video_id=item["id"], kind="query", query_id=query["id"])
    repo.update_job(job["id"], status="running", cancel_requested=True)
    repo.finish_job(job["id"], status="completed",
                    query_values={"status": "succeeded", "answer": "late", "run_id": "new-core-run"})
    result = repo.get_query(query["id"])
    assert result["status"] == "cancelled"
    assert result["answer"] is None
    assert result["run_id"] == "new-core-run"
