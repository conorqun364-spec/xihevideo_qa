"""Durable application read models; core repositories share connection()."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from xihevideo_causal_qa.services.migrations import MigrationRunner
from xihevideo_causal_qa.app.telemetry import CURRENT_TELEMETRY


@contextmanager
def _measure_database(name):
    telemetry = CURRENT_TELEMETRY.get()
    if telemetry is None:
        yield
        return
    try:
        measurement = telemetry.measure(name)
        measurement.__enter__()
    except Exception:
        measurement = None
    try:
        yield
    finally:
        if measurement is not None:
            try:
                measurement.__exit__(None, None, None)
            except Exception:
                pass


class _TimedCursor(sqlite3.Cursor):
    def execute(self, *args, **kwargs):
        with _measure_database("db.execute"):
            return super().execute(*args, **kwargs)

    def executemany(self, *args, **kwargs):
        with _measure_database("db.execute"):
            return super().executemany(*args, **kwargs)

    def executescript(self, *args, **kwargs):
        with _measure_database("db.execute"):
            return super().executescript(*args, **kwargs)


class _TimedConnection(sqlite3.Connection):
    def cursor(self, factory=None):
        return super().cursor(factory or _TimedCursor)

    def execute(self, *args, **kwargs):
        return self.cursor().execute(*args, **kwargs)

    def executemany(self, *args, **kwargs):
        return self.cursor().executemany(*args, **kwargs)

    def executescript(self, *args, **kwargs):
        return self.cursor().executescript(*args, **kwargs)

    def commit(self):
        with _measure_database("db.commit"):
            return super().commit()

    def __exit__(self, exc_type, exc_value, traceback):
        # sqlite3's context exit commits in C without calling self.commit().
        # Retain its rollback-on-failure behavior and count only real commits.
        if exc_type is None and self.in_transaction:
            with _measure_database("db.commit"):
                return super().__exit__(exc_type, exc_value, traceback)
        return super().__exit__(exc_type, exc_value, traceback)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _record(row):
    if row is None:
        return None
    value = dict(row)
    for key in ("metadata", "citations", "gaps", "answer"):
        if key in value and value[key] is not None:
            value[key] = json.loads(value[key])
    for key in ("retryable", "cancel_requested"):
        if key in value:
            value[key] = bool(value[key])
    return value


class AppRepository:
    def __init__(self, database_path, *, database_url=None):
        if str(database_path) == ":memory:":
            raise ValueError("Application storage requires a durable database path")
        self.database_path = Path(database_path).resolve()
        self._database_url = database_url or None
        self.uses_postgres = self._database_url is not None
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connection()) as conn:
            if self.uses_postgres:
                from xihevideo_causal_qa.storage.postgres import initialize_schema
                initialize_schema(conn)
            else:
                conn.execute("PRAGMA journal_mode = WAL")
                MigrationRunner().apply(conn)

    def connection(self) -> sqlite3.Connection:
        """Return a fresh connection owned and closed by the caller."""
        if self.uses_postgres:
            from xihevideo_causal_qa.storage.postgres import connect
            conn = connect(self._database_url, timeout=15)
        else:
            conn = sqlite3.connect(str(self.database_path), timeout=15, factory=_TimedConnection)
        conn.row_factory = sqlite3.Row
        if not self.uses_postgres:
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA busy_timeout = 15000")
        return conn

    def _get(self, table, record_id):
        with closing(self.connection()) as conn:
            return _record(conn.execute(f"SELECT * FROM {table} WHERE id = ? AND {self._visible(table)}", (record_id,)).fetchone())

    @staticmethod
    def _visible(table):
        if table == 'app_videos':
            return "status != 'deleted'"
        return (f"EXISTS (SELECT 1 FROM app_videos WHERE app_videos.id = {table}.video_id "
                "AND app_videos.status != 'deleted')")

    @staticmethod
    def _guard_deleted_video(conn, video_id):
        row = conn.execute('SELECT status FROM app_videos WHERE id = ?', (video_id,)).fetchone()
        if row is not None and row['status'] == 'deleted':
            raise KeyError(video_id)

    def _list(self, table, *, video_id=None, query_id=None, status=None, limit=None):
        terms, args = [self._visible(table)], []
        for key, value in (("video_id", video_id), ("query_id", query_id), ("status", status)):
            if value is not None:
                terms.append(f"{key} = ?")
                args.append(value)
        clause = " WHERE " + " AND ".join(terms) if terms else ""
        order = "start_ms, id" if table == "app_evidence" else "created_at, id"
        sql = f"SELECT * FROM {table}{clause} ORDER BY {order}"
        if limit is not None:
            sql += " LIMIT ?"
            args.append(max(0, int(limit)))
        with closing(self.connection()) as conn:
            return [_record(row) for row in conn.execute(sql, args)]

    @contextmanager
    def _write(self, connection=None):
        if connection is not None:
            yield connection
        else:
            with closing(self.connection()) as conn, conn:
                yield conn

    def _update(self, table, record_id, values, allowed, *, connection=None):
        if set(values) - allowed:
            raise ValueError("Unsupported update fields")
        values = dict(values)
        for key in ("retryable", "cancel_requested"):
            if key in values and isinstance(values[key], bool):
                values[key] = int(values[key])
        for key in ("metadata", "citations", "gaps", "answer"):
            if key in values:
                values[key] = json.dumps(values[key], ensure_ascii=False, allow_nan=False)
        values["updated_at"] = _now()
        assignments = ", ".join(f"{key} = ?" for key in values)
        with self._write(connection) as conn:
            cursor = conn.execute(f"UPDATE {table} SET {assignments} WHERE id = ? AND {self._visible(table)}", (*values.values(), record_id))
            if cursor.rowcount == 0:
                raise KeyError(record_id)
            return _record(conn.execute(f"SELECT * FROM {table} WHERE id = ?", (record_id,)).fetchone())

    def create_video(self, *, name, storage_key, checksum, size_bytes, video_id=None, metadata=None):
        record_id, now = video_id or uuid4().hex, _now()
        with closing(self.connection()) as conn, conn:
            conn.execute(
                "INSERT INTO app_videos(id, name, storage_key, checksum, size_bytes, metadata, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (record_id, name, storage_key, checksum, size_bytes,
                 json.dumps(metadata or {}, ensure_ascii=False, allow_nan=False), now, now),
            )
        return self.get_video(record_id)

    def get_video(self, video_id):
        return self._get("app_videos", video_id)

    def list_videos(self):
        return self._list("app_videos")

    def update_video(self, video_id, **values):
        return self._update("app_videos", video_id, values, {"duration_ms", "status", "revision_id", "metadata"})

    def delete_video(self, video_id):
        """Remove an idle video from the workspace, retaining immutable history.

        The write lock is shared with query/job admission. Pending queries also
        fence the gap between creation and JobManager dispatch. Repeated removal
        succeeds; neither source objects nor core audit identities are erased.
        """
        with closing(self.connection()) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute('SELECT status FROM app_videos WHERE id = ?', (video_id,)).fetchone()
            if row is None:
                return False
            if row['status'] == 'deleted':
                return True
            if (row['status'] in {'pending', 'running', 'processing', 'analyzing'} or
                    conn.execute("SELECT 1 FROM app_jobs WHERE video_id = ? AND status IN ('pending', 'running') LIMIT 1", (video_id,)).fetchone() or
                    conn.execute("SELECT 1 FROM app_queries WHERE video_id = ? AND status IN ('pending', 'running') LIMIT 1", (video_id,)).fetchone()):
                raise ValueError('video_busy')
            conn.execute("UPDATE app_videos SET status = 'deleted', updated_at = ? WHERE id = ?", (_now(), video_id))
            return True

    def save_evidence(self, video_id, items, *, _connection=None):
        """Atomically replace a video's evidence, rejecting IDs owned elsewhere."""
        with self._write(_connection) as conn:
            if _connection is None:
                conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT id FROM app_videos WHERE id = ?", (video_id,)).fetchone() is None:
                raise KeyError(video_id)
            self._guard_deleted_video(conn, video_id)
            conn.execute("DELETE FROM app_evidence WHERE video_id = ?", (video_id,))
            for item in items:
                if item.get("video_id", video_id) != video_id:
                    raise ValueError("Evidence video scope mismatch")
                conn.execute(
                    "INSERT INTO app_evidence VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (item.get("id") or uuid4().hex, video_id, item["start_ms"], item["end_ms"],
                     item["description"], item.get("thumbnail_key"), item.get("artifact_id"),
                     item.get("modality", "video")),
                )
            return [_record(row) for row in conn.execute(
                "SELECT * FROM app_evidence WHERE video_id = ? ORDER BY start_ms, id", (video_id,))]

    def list_evidence(self, video_id):
        return self._list("app_evidence", video_id=video_id)

    def get_evidence(self, evidence_id):
        return self._get("app_evidence", evidence_id)

    def create_query(self, *, video_id, question, query_id=None):
        record_id, now = query_id or uuid4().hex, _now()
        with closing(self.connection()) as conn, conn:
            conn.execute('BEGIN IMMEDIATE')
            self._guard_deleted_video(conn, video_id)
            conn.execute(
                "INSERT INTO app_queries(id, video_id, question, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (record_id, video_id, question, now, now),
            )
        return self.get_query(record_id)

    def get_query(self, query_id):
        return self._get("app_queries", query_id)

    def list_queries(self, video_id):
        return self._list("app_queries", video_id=video_id)

    def update_query(self, query_id, **values):
        return self._update("app_queries", query_id, values,
                            {"status", "answer", "citations", "gaps", "run_id", "error"})

    def create_job(self, *, video_id, kind, query_id=None, job_id=None):
        record_id, now = job_id or uuid4().hex, _now()
        with closing(self.connection()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            self._guard_deleted_video(conn, video_id)
            existing = conn.execute(
                "SELECT * FROM app_jobs WHERE video_id = ? AND kind = ? AND query_id IS ? "
                "AND status IN ('pending', 'running')", (video_id, kind, query_id),
            ).fetchone()
            if existing is not None:
                return _record(existing)
            conn.execute(
                "INSERT INTO app_jobs(id, video_id, kind, query_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
                (record_id, video_id, kind, query_id, now, now),
            )
        return self.get_job(record_id)

    def get_job(self, job_id):
        return self._get("app_jobs", job_id)

    def list_jobs(self, video_id=None, *, query_id=None, status=None, limit=None):
        return self._list("app_jobs", video_id=video_id, query_id=query_id, status=status, limit=limit)

    def update_job(self, job_id, **values):
        return self._update("app_jobs", job_id, values,
                            {"status", "stage", "progress", "error", "retryable", "cancel_requested"})

    def finish_job(self, job_id, *, status, error=None, retryable=False,
                   video_values=None, query_values=None, evidence=None, expected_status=None):
        """Publish the job and its read models in one database transaction."""
        if status not in {"completed", "failed", "cancelled", "interrupted"}:
            raise ValueError("A terminal job status is required")
        with closing(self.connection()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            job = _record(conn.execute("SELECT * FROM app_jobs WHERE id = ?", (job_id,)).fetchone())
            if job is None:
                raise KeyError(job_id)
            if job["status"] not in {"pending", "running"}:
                return job
            if expected_status is not None and job["status"] != expected_status:
                return job
            if job["cancel_requested"]:
                status, error, retryable = "cancelled", None, False
                video_values = evidence = None
            if job["kind"] == "query":
                values = {"status": status, "error": error, **(query_values or {})}
                if status == "cancelled":
                    # Keep the core run for trace, without exposing a losing result.
                    values.update(status="cancelled", error=None, answer=None, citations=[], gaps=[])
                self._update("app_queries", job["query_id"], values,
                             {"status", "error", "answer", "citations", "gaps", "run_id"}, connection=conn)
            else:
                values = {"status": "ready" if status == "completed" else status, **(video_values or {})}
                self._update("app_videos", job["video_id"], values,
                             {"status", "duration_ms", "revision_id", "metadata"}, connection=conn)
                if evidence is not None:
                    self.save_evidence(job["video_id"], evidence, _connection=conn)
            values = {"status": status, "stage": status, "error": error, "retryable": retryable}
            if status == "completed":
                values["progress"] = 1
            return self._update("app_jobs", job_id, values, set(values), connection=conn)

    def request_shutdown(self):
        """Cancel queued work atomically; running work remains until cleanup."""
        now = _now()
        with closing(self.connection()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("UPDATE app_queries SET status = 'cancelled', error = NULL, answer = NULL, "
                         "citations = '[]', gaps = '[]', updated_at = ? "
                         "WHERE id IN (SELECT query_id FROM app_jobs WHERE status = 'pending' AND kind = 'query')", (now,))
            conn.execute("UPDATE app_videos SET status = 'cancelled', updated_at = ? "
                         "WHERE id IN (SELECT video_id FROM app_jobs WHERE status = 'pending' AND kind = 'analysis')", (now,))
            conn.execute("UPDATE app_jobs SET cancel_requested = 1, updated_at = ? "
                         "WHERE status IN ('pending', 'running')", (now,))
            conn.execute("UPDATE app_jobs SET status = 'cancelled', stage = 'cancelled', error = NULL, retryable = 0 "
                         "WHERE status = 'pending'")
