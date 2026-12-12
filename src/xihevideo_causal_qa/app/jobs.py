"""Bounded background dispatch backed by durable application jobs."""

from __future__ import annotations

import os
import logging
import sqlite3
from contextlib import nullcontext, suppress
from queue import Empty, Full, Queue
from threading import Event, RLock, Thread
from time import monotonic

from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.app.telemetry import QueryTelemetry, CURRENT_TELEMETRY


_SAFE_CODES = {code.value for code in ErrorCode} | {
    "not_configured", "invalid_configuration", "http_error", "response_too_large",
    "invalid_response", "timeout", "transport_error", "invalid_audio_size",
    "audio_unreadable", "input_unreadable", "input_too_large", "binary_unavailable",
    "process_timeout", "process_output_limit", "output_size_limit", "process_failed",
    "invalid_metadata", "no_video", "duration_limit", "resolution_limit",
    "ingestion_preprocessing_failed", "ingestion_captions_failed", "ingestion_transcription_failed",
    "ingestion_indexing_failed", "ingestion_publication_failed", "ingestion_incomplete",
    "source_revision_not_ready", "media_publish_conflict", "index_build_failed",
    "query_provider_failed", "query_source_invalid",
}
_LOG = logging.getLogger(__name__)


def safe_error_code(error, fallback):
    if isinstance(error, sqlite3.Error):
        return "database_unavailable"
    code = getattr(error, "code", getattr(error, "reason", error))
    code = getattr(code, "value", code)
    return code if isinstance(code, str) and code in _SAFE_CODES else fallback


class _CallbackFailure(Exception):
    def __init__(self, code):
        self.code = code
        super().__init__(code)


class JobManager:
    def __init__(self, repository, analyze, answer, max_workers=2, *, queue_size=None):
        if max_workers < 1 or (queue_size is not None and queue_size < 1):
            raise ValueError("Worker and queue limits must be positive")
        self.repository = repository
        self.analyze = analyze
        self.answer = answer
        self.max_workers = max_workers
        self._queue = Queue(maxsize=queue_size or max_workers * 4)
        self._lock = RLock()
        self._stop = Event()
        self._wake = Event()
        self._events = {}
        self._scheduled = set()
        self._threads = []
        self._live_threads = 0
        self._started = False
        self._closed = False
        self._lease = None
        self._database_lease = None
        self._lease_lost = False
        self._recovering = {}
        self._query_metrics = {}
        self._database_degraded = False

    def _acquire_lease(self):
        path = self.repository.database_path.with_suffix(self.repository.database_path.suffix + ".jobs.lock")
        handle = open(path, "a+b")
        try:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            raise RuntimeError("Application jobs are already owned by another process") from None
        self._lease = handle
        if getattr(self.repository, "uses_postgres", False):
            try:
                self._database_lease = self.repository.connection()
                acquired = self._database_lease.acquire_application_lock()
            except Exception:
                self._release_lease()
                raise RuntimeError("Application database lease is unavailable") from None
            if not acquired:
                self._release_lease()
                raise RuntimeError("Application jobs are already owned by another process")

    def _release_lease(self):
        if self._database_lease is not None:
            lease, self._database_lease = self._database_lease, None
            try:
                lease.release_application_lock()
            except Exception:
                _LOG.warning("Application database lease release failed")
            finally:
                lease.close()
        if self._lease is not None:
            self._lease.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self._lease.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._lease.fileno(), fcntl.LOCK_UN)
            self._lease.close()
            self._lease = None

    def _terminal(self, job, status, *, error=None, retryable=False):
        self._finish_job(job["id"], status=status, error=error, retryable=retryable)

    def _finish_job(self, job_id, **values):
        metrics = self._query_metrics.get(job_id)
        with metrics.activate() if metrics is not None else nullcontext():
            if metrics is not None:
                metrics.stage("publishing")
            saved = self.repository.finish_job(job_id, **values)
            self._complete_metrics(saved)
            return saved

    def _complete_metrics(self, job):
        if job["status"] not in {"pending", "running"}:
            metrics = self._query_metrics.pop(job["id"], None)
            if metrics is not None:
                with suppress(Exception):
                    metrics.stage(job["status"])
                    metrics.finish()

    def _check_lease(self):
        if self._lease_lost:
            return False
        if self._database_lease is None:
            return True
        try:
            self._database_lease.assert_application_lock()
            return True
        except Exception:
            pass
        # A replacement host may now own recovery. This manager must stop
        # dispatching and must not publish results or cancel the new owner's jobs.
        self._lease_lost = True
        self._closed = True
        self._stop.set()
        self._wake.set()
        for event in self._events.values():
            event.set()
        _LOG.warning("Application database lease lost")
        return False

    def health(self):
        """Return local lifecycle state without a remote database health call."""
        with self._lock:
            state = "lease_lost" if self._lease_lost else "stopped" if self._closed else "running" if self._started else "pending"
            if state == "running" and (self._recovering or self._database_degraded):
                state = "degraded"
            return {"status": state, "coordination": "single_process"}

    def start(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("Job manager is closed")
            if self._started:
                return self
            self._acquire_lease()
            try:
                from xihevideo_causal_qa.app.ingestion_recovery import recover_abandoned_ingestion
                recover_abandoned_ingestion(self.repository,
                    owns_application=lambda: self._lease is not None and self._check_lease())
                for job in self.repository.list_jobs(status="running"):
                    self._terminal(job, "cancelled" if job["cancel_requested"] else "interrupted",
                                   error="interrupted", retryable=not job["cancel_requested"])
                # Repair a crash between query creation and queue registration.
                for video in self.repository.list_videos():
                    for query in self.repository.list_queries(video["id"]):
                        if query["status"] == "pending":
                            self.repository.create_job(video_id=video["id"], kind="query", query_id=query["id"])
                self._started = True
                targets = [self._dispatch] + [self._worker] * self.max_workers
                self._live_threads = len(targets)
                for index, target in enumerate(targets):
                    thread = Thread(target=self._thread_entry, args=(target,),
                                    name=f"application-job-{index}", daemon=True)
                    self._threads.append(thread)
                    thread.start()
            except BaseException:
                self._release_lease()
                raise
        self._wake.set()
        return self

    def _thread_entry(self, target):
        try:
            target()
        finally:
            with self._lock:
                self._live_threads -= 1
                if self._closed and self._live_threads == 0:
                    self._release_lease()

    def submit_analysis(self, video_id):
        self.start()
        with self._lock:
            self._ensure_open()
            if self.repository.get_video(video_id) is None:
                raise KeyError(video_id)
            job = self.repository.create_job(video_id=video_id, kind="analysis")
            if job['id'] not in self._query_metrics:
                with suppress(Exception):
                    self._query_metrics[job['id']] = QueryTelemetry(job['id'],
                        self.repository.database_path.parent / 'analysis-metrics', admitted_at=job['created_at'])
                    self._query_metrics[job['id']].stage('queued')
            self._wake.set()
            return job

    def submit_query(self, query_id):
        self.start()
        with self._lock:
            self._ensure_open()
            query = self.repository.get_query(query_id)
            if query is None:
                raise KeyError(query_id)
            if query["status"] not in {"pending", "running"}:
                previous = self.repository.list_jobs(query_id=query_id)
                if previous:
                    return previous[-1]
                raise ValueError("Query is already terminal")
            job = self.repository.create_job(video_id=query["video_id"], kind="query", query_id=query_id)
            self._wake.set()
            return job

    def _ensure_open(self):
        if self._closed or not self._check_lease():
            raise RuntimeError("Job manager is closed")

    def cancel(self, job_id):
        with self._lock:
            self._ensure_open()
            job = self.repository.get_job(job_id)
            if job is None:
                raise KeyError(job_id)
            if job["status"] not in {"pending", "running"}:
                return job
            self.repository.update_job(job_id, cancel_requested=True)
            event = self._events.get(job_id)
            if event:
                event.set()
            if job["status"] == "pending":
                self._terminal(job, "cancelled")
            self._wake.set()
            return self.repository.get_job(job_id)

    def _dispatch(self):
        while not self._stop.is_set():
            self._wake.clear()
            try:
                with self._lock:
                    if self._stop.is_set() or not self._check_lease():
                        break
                    self._retry_failures()
                    # Pause dispatch while terminal writes need recovery. Never
                    # re-execute a callback after an uncertain completion write.
                    if not self._recovering:
                        limit = self._queue.maxsize + self.max_workers
                        for job in self.repository.list_jobs(status="pending", limit=limit):
                            if job["id"] in self._scheduled:
                                continue
                            if job["cancel_requested"]:
                                self._terminal(job, "cancelled")
                                continue
                            try:
                                self._queue.put_nowait(job["id"])
                            except Full:
                                break
                            self._scheduled.add(job["id"])
                        self._database_degraded = False
            except Exception:
                self._database_degraded = True
                _LOG.warning("Background dispatch unavailable; retrying")
            self._wake.wait(0.2)

    def _retry_failures(self):
        for job_id, (code, retryable, requested) in list(self._recovering.items()):
            try:
                job = self.repository.get_job(job_id)
                if job is not None and job["status"] in {"pending", "running"}:
                    cancelled = requested or self._closed or job["cancel_requested"]
                    self._terminal(job, "cancelled" if cancelled else "failed",
                                   error=None if cancelled else code, retryable=retryable and not cancelled)
                elif job is not None:
                    self._complete_metrics(job)
                self._recovering.pop(job_id, None)
            except Exception:
                self._database_degraded = True
                return

    def _worker(self):
        while not self._stop.is_set():
            try:
                job_id = self._queue.get(timeout=0.1)
            except Empty:
                continue
            try:
                self._execute(job_id)
            except Exception as exc:
                with self._lock:
                    if self._check_lease():
                        event = self._events.get(job_id)
                        self._recovering[job_id] = (
                            safe_error_code(exc, "job_failed"), bool(getattr(exc, "retryable", True)),
                            bool(event and event.is_set()),
                        )
                        self._retry_failures()
            finally:
                with self._lock:
                    self._scheduled.discard(job_id)
                    self._events.pop(job_id, None)
                self._queue.task_done()
                self._wake.set()

    def _execute(self, job_id):
        with self._lock:
            if not self._check_lease():
                return
            job = self.repository.get_job(job_id)
            if self._stop.is_set() or job["status"] != "pending":
                return
            metrics = self._query_metrics.get(job_id)
            if job['kind'] == 'analysis' and metrics is None:
                with suppress(Exception):
                    metrics = QueryTelemetry(job['id'], self.repository.database_path.parent / 'analysis-metrics',
                                             admitted_at=job['created_at'])
                    self._query_metrics[job_id] = metrics
            if job["kind"] == "query" and metrics is None:
                query = self.repository.get_query(job["query_id"])
                if query is not None and query["status"] in {"pending", "running"}:
                    with suppress(Exception):
                        metrics = QueryTelemetry(query["id"], self.repository.database_path.parent / "query-metrics",
                                                 admitted_at=query["created_at"])
                        self._query_metrics[job_id] = metrics
        with metrics.activate() if metrics is not None else nullcontext():
            self._execute_job(job_id)

    def _execute_job(self, job_id):
        with self._lock:
            if not self._check_lease():
                return
            job = self.repository.get_job(job_id)
            if self._stop.is_set() or job["status"] != "pending":
                return
            if job["cancel_requested"]:
                self._terminal(job, "cancelled")
                return
            event = self._events[job_id] = Event()
            self.repository.update_job(job_id, status="running", stage="starting")
            if job["kind"] == "query":
                self.repository.update_query(job["query_id"], status="running")
            else:
                self.repository.update_video(job["video_id"], status="processing")
        try:
            if job["kind"] == "analysis":
                metrics = CURRENT_TELEMETRY.get()
                if metrics is not None:
                    metrics.stage('starting')
                with metrics.measure('ingestion.total') if metrics is not None else nullcontext():
                    result = self.analyze(job["video_id"], job_id, event)
            else:
                result = self.answer(job["query_id"], event)
                if not isinstance(result, dict):
                    raise ValueError("Query callback must return a result")
            with self._lock:
                if not self._check_lease():
                    return
                current = self.repository.get_job(job_id)
                if event.is_set() or current["cancel_requested"] or self._closed:
                    self._terminal(job, "cancelled")
                    return
                if (isinstance(result, dict) and result.get("error")
                        and result.get("status") not in {"failed", "cancelled", "unresolved"}):
                    raise _CallbackFailure(safe_error_code(result["error"], f"{job['kind']}_failed"))
                if job["kind"] == "analysis":
                    if result is None and self.repository.get_video(job["video_id"])["status"] == "ready":
                        result = {"status": "ready"}
                    if not isinstance(result, dict) or result.get("status") != "ready":
                        raise ValueError("Analysis must explicitly publish a ready result")
                    values = {k: v for k, v in result.items() if k in {"duration_ms", "status", "revision_id", "metadata"}}
                    self._finish_job(job_id, status="completed", video_values=values,
                                     evidence=result.get("evidence"), expected_status="running")
                else:
                    values = {k: v for k, v in result.items() if k in {"status", "answer", "citations", "gaps", "run_id"}}
                    if values.get("status") not in {"completed", "succeeded", "answered", "unresolved", "failed", "cancelled"}:
                        raise ValueError("Invalid query result status")
                    # Unresolved is a valid audited outcome, not an execution failure.
                    state = values["status"] if values["status"] in {"failed", "cancelled"} else "completed"
                    error = safe_error_code(result.get("error"), "query_failed") if state == "failed" else None
                    self._finish_job(job_id, status=state, query_values=values,
                                     error=error, retryable=state == "failed", expected_status="running")
        except Exception as exc:
            with self._lock:
                if not self._check_lease():
                    return
                current = self.repository.get_job(job_id)
                cancelled = event.is_set() or current["cancel_requested"] or self._closed
                code = safe_error_code(exc, f"{job['kind']}_failed")
                if not cancelled:
                    _LOG.warning("Background job failed: %s", code)
                self._terminal(job, "cancelled" if cancelled else "failed",
                               error=None if cancelled else code,
                               retryable=not cancelled and bool(getattr(exc, "retryable", True)))

    def close(self, timeout=5):
        """Request shutdown and return whether all workers drained by the deadline."""
        deadline = monotonic() + max(0, timeout)
        with self._lock:
            self._check_lease()
            if not self._closed:
                self._closed = True
                self._stop.set()
                self._wake.set()
                if self._started:
                    for event in self._events.values():
                        event.set()
                    try:
                        self.repository.request_shutdown()
                        # Queued jobs terminate in the bulk shutdown transaction;
                        # running callbacks retain metrics until their drain ends.
                        for job_id in tuple(self._query_metrics):
                            job = self.repository.get_job(job_id)
                            if job is not None:
                                self._complete_metrics(job)
                    except Exception:
                        self._database_degraded = True
                        _LOG.warning("Shutdown state could not be persisted; recovery required")
                    self._retry_failures()
            if self._live_threads == 0:
                self._release_lease()
        for thread in self._threads:
            thread.join(max(0, deadline - monotonic()))
        with self._lock:
            return self._live_threads == 0


__all__ = ["JobManager"]
