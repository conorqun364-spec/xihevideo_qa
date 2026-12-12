import hashlib
import io
import sqlite3
import subprocess
from contextlib import closing
from dataclasses import replace
from datetime import datetime, timezone
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from xihevideo_causal_qa.app.api import create_app
from xihevideo_causal_qa.app.jobs import JobManager
from xihevideo_causal_qa.app.media import MediaProcessor
from xihevideo_causal_qa.app.repository import AppRepository
from xihevideo_causal_qa.app.settings import Settings
from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("api-media") / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=green:s=64x64:r=10",
                    "-t", "0.5", "-an", "-c:v", "mpeg4", str(path)], check=True, timeout=20,
                   capture_output=True)
    return path.read_bytes()


@pytest.fixture
def context(tmp_path):
    settings = Settings(data_dir=tmp_path, api_token="api-secret", max_upload_bytes=1024 * 1024)
    repo = AppRepository(tmp_path / "app.sqlite")
    objects = FileSystemObjectStore(tmp_path / "objects")
    calls = []
    jobs = JobManager(repo, lambda *args: {"status": "ready"},
                      lambda *args: {"status": "unresolved", "gaps": ["Need evidence"]})
    def status(*, live=False):
        calls.append(live)
        return {"status": "degraded", "providers": [{"service": "vlm", "status": "not_configured",
                "api_key": "provider-secret", "endpoint": "https://secret.example"}]}
    return SimpleNamespace(settings=settings, repository=repo, objects=objects, jobs=jobs,
                           media=MediaProcessor(settings), status=status, calls=calls)


def client_for(context, **overrides):
    args = {k: getattr(context, k) for k in ("repository", "jobs", "objects", "media", "status")}
    args.update(overrides)
    return TestClient(create_app(context.settings, **args), base_url="http://127.0.0.1")


def login(client):
    response = client.post("/api/session", json={"token": "api-secret"}, headers={"Origin": "http://127.0.0.1"})
    assert response.status_code == 200
    return response


def upload(client, clip, **kwargs):
    return client.post("/api/videos", files={"files": ("clip.mp4", clip, "video/mp4")}, **kwargs)


def test_auth_session_origin_and_minimal_public_status(context):
    with client_for(context) as client:
        response = client.get("/api/status")
        assert response.status_code == 200
        assert response.json()["authentication_required"] is True
        assert "providers" not in response.json()
        assert client.get("/api/videos").status_code == 401
        wrong = client.post("/api/session", json={"token": "wrong"})
        assert wrong.status_code == 401
        response = login(client)
        assert "api-secret" not in response.text
        assert "HttpOnly" in response.headers["set-cookie"]
        assert "samesite=strict" in response.headers["set-cookie"].lower()
        assert client.get("/api/videos").json() == {"items": []}
        assert client.post("/api/session", json={"token": "api-secret"},
                           headers={"Origin": "https://evil.example"}).status_code == 403
        assert client.post("/api/videos", headers={"Origin": "https://evil.example"}).status_code == 403
        assert client.delete("/api/session", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
        assert client.delete("/api/session").status_code == 200
        assert client.get("/api/videos").status_code == 401


def test_upload_probe_playback_ranges_evidence_and_no_auto_analysis(context, clip):
    with client_for(context) as client:
        login(client)
        response = upload(client, clip)
        assert response.status_code == 201, response.text
        item = response.json()["items"][0]
        assert item["duration_ms"] == 500
        assert item["status"] == "uploaded"
        assert "storage_key" not in item
        assert context.repository.list_jobs() == []
        assert client.get(f"/api/videos/{item['id']}").status_code == 200
        response = client.get(f"/api/videos/{item['id']}/media", headers={"Range": "bytes=0-15"})
        assert response.status_code == 206
        assert response.content == clip[:16]
        assert response.headers["content-range"] == f"bytes 0-15/{len(clip)}"
        context.objects.put("thumb.jpg", b"thumbnail")
        context.repository.save_evidence(item["id"], [{"id": "ev", "start_ms": 0, "end_ms": 100,
             "description": "frame", "thumbnail_key": "thumb.jpg", "artifact_id": "artifact", "modality": "video"}])
        evidence = client.get(f"/api/videos/{item['id']}/evidence").json()["items"][0]
        assert "thumbnail_key" not in evidence
        assert client.get(evidence["thumbnail_url"]).content == b"thumbnail"
        client.delete("/api/session")
        assert client.get(evidence["thumbnail_url"]).status_code == 401


@pytest.mark.parametrize("name,payload,mime,code", [
    ("clip.mp4", b"", "video/mp4", "empty_upload"),
    ("clip.mp4", b"not media", "video/mp4", "invalid_media"),
    ("clip.exe", b"data", "application/octet-stream", "unsupported_media_type"),
    ("../../clip.mp4", b"data", "video/mp4", "invalid_filename"),
])
def test_upload_validation_and_cleanup(context, name, payload, mime, code):
    with client_for(context) as client:
        login(client)
        response = client.post("/api/videos", files={"files": (name, payload, mime)})
        assert response.status_code in {400, 415, 422}
        assert response.json()["code"] == code
        assert context.repository.list_videos() == []
        assert not [p for p in context.objects.root.rglob("*") if p.is_file()]
        assert client.post("/api/videos", json={"url": "http://127.0.0.1/private"}).status_code == 415


def test_size_limits_cover_declared_and_chunked_request_bodies(context):
    context.settings = replace(context.settings, max_upload_bytes=32)
    with client_for(context) as client:
        login(client)
        response = upload(client, b"x" * 33)
        assert response.status_code == 413
        body = b"x" * (70 * 1024)
        response = client.post("/api/videos", content=iter([body[:35000], body[35000:]]),
                               headers={"Content-Type": "multipart/form-data; boundary=test"})
        assert response.status_code == 413
        assert context.repository.list_videos() == []


def test_queries_are_queued_and_persist_actual_async_callback(context, clip):
    entered, release = Event(), Event()
    def answer(query_id, cancel_event):
        entered.set()
        release.wait(3)
        return {"status": "unresolved", "answer": "", "citations": [], "gaps": ["Need evidence"], "run_id": "r"}
    context.jobs = JobManager(context.repository, lambda *args: {"status": "ready"}, answer)
    try:
        with client_for(context) as client:
            login(client)
            item = upload(client, clip).json()["items"][0]
            context.repository.update_video(item["id"], status="ready")
            response = client.post(f"/api/videos/{item['id']}/queries", json={"question": "Why?"})
            assert response.status_code == 202
            query = response.json()
            assert query["status"] == "pending"
            assert entered.wait(2)
            assert client.get(f"/api/queries/{query['id']}").json()["status"] == "running"
            release.set()
            deadline = monotonic() + 3
            while client.get(f"/api/queries/{query['id']}").json()["status"] == "running" and monotonic() < deadline:
                sleep(0.02)
            result = client.get(f"/api/queries/{query['id']}").json()
            assert result["status"] == "unresolved"
            assert result["run_id"] == "r"
            assert client.get(f"/api/videos/{item['id']}/queries").json()["items"][0]["id"] == query["id"]
            assert client.post(f"/api/videos/{item['id']}/queries", json={"question": "  "}).status_code == 422
            assert client.post("/api/videos/missing/analyze").status_code == 404
    finally:
        release.set()
        context.jobs.close()


@pytest.mark.parametrize("status", ["uploaded", "pending", "running", "processing", "failed", "cancelled", "interrupted"])
def test_queries_reject_non_ready_video_without_creating_work(context, status):
    video = context.repository.create_video(name="clip.mp4", storage_key="clip.mp4", size_bytes=1,
                                            checksum="sha256:test", metadata={})
    context.repository.update_video(video["id"], status=status)
    with client_for(context) as client:
        login(client)
        response = client.post(f"/api/videos/{video['id']}/queries", json={"question": "Why?"})
        assert response.status_code == 409
        assert response.json()["code"] == "index_not_ready"
        assert context.repository.list_queries(video["id"]) == []
        assert context.repository.list_jobs() == []


def test_query_endpoints_use_public_presentation_and_strip_private_details(context):
    video = context.repository.create_video(name="clip.mp4", storage_key="clip.mp4", size_bytes=1,
                                            checksum="sha256:test", metadata={})
    context.repository.update_video(video["id"], status="ready")
    presented, submitted = [], []

    def present(query):
        presented.append(query["id"])
        return {**query, "answer_status": "answered_with_limitations", "failure_code": None,
                "answer": "Approximately 4-5s", "gaps": ["coarse_boundary"],
                "citations": [{"evidence_id": "ev", "start_ms": 4000, "end_ms": 4100,
                               "provider_response": "private-secret"}],
                "error": "private-secret /private/path", "envelope": {"prompt": "private-secret"},
                "diagnostics": {"stage": "verification", "elapsed_ms": 12500, "complete": False,
                                "details": "private-secret", "stages": [
                                    {"name": "retrieval", "total_ms": 250, "count": 1,
                                     "prompt": "private-secret"}]}}

    jobs = SimpleNamespace(start=lambda: None, close=lambda: None, submit_query=submitted.append)
    with client_for(context, jobs=jobs, query_service=SimpleNamespace(present=present)) as client:
        login(client)
        created = client.post(f"/api/videos/{video['id']}/queries", json={"question": "When?"})
        assert created.status_code == 202
        query_id = created.json()["id"]
        responses = [created, client.get(f"/api/queries/{query_id}"),
                     client.get(f"/api/videos/{video['id']}/queries")]
        for response in responses:
            assert "private-secret" not in response.text
            body = response.json()
            public = body["items"][0] if "items" in body else body
            assert public["answer_status"] == "answered_with_limitations"
            assert public["failure_code"] is None
            assert public["answer"] == "Approximately 4-5s"
            assert public["gaps"] == ["coarse_boundary"]
            assert public["citations"] == [{"evidence_id": "ev", "start_ms": 4000, "end_ms": 4100}]
            assert public["diagnostics"] == {
                "stage": "verification", "elapsed_ms": 12500, "complete": False,
                "stages": [{"name": "retrieval", "total_ms": 250, "count": 1}]}
        assert presented == [query_id] * 3
        assert submitted == [query_id]


@pytest.mark.parametrize("code", ["provider_unavailable", "deadline_exceeded", "budget_exhausted", "database_unavailable"])
def test_query_api_projects_historical_failures_without_rewriting_history(context, code):
    from xihevideo_causal_qa.app.query_outcomes import project_outcome

    video = context.repository.create_video(name="clip.mp4", storage_key="clip.mp4", size_bytes=1,
                                            checksum="sha256:test", metadata={})
    query = context.repository.create_query(video_id=video["id"], question="Why?")
    context.repository.update_query(query["id"], status="unresolved", gaps=[code])
    stored = context.repository.get_query(query["id"])
    with client_for(context, query_service=SimpleNamespace(present=project_outcome)) as client:
        login(client)
        single = client.get(f"/api/queries/{query['id']}").json()
        listing = client.get(f"/api/videos/{video['id']}/queries").json()["items"][0]
        for public in (single, listing):
            assert public["status"] == "failed"
            assert public["failure_code"] == public["error"] == code
            assert public["diagnostics"]["complete"] is True
            assert public["diagnostics"]["elapsed_ms"] >= 0
        assert context.repository.get_query(query["id"]) == stored


def test_status_poll_never_checks_remote_and_secrets_are_removed(context):
    with client_for(context) as client:
        login(client)
        for _ in range(3):
            response = client.get("/api/status")
            assert response.status_code == 200
            assert "secret" not in response.text
            assert "version" in response.json()
        assert context.calls == [False] * 3
        assert client.post("/api/status/check").status_code == 200
        assert context.calls[-1] is True


def test_external_binding_requires_token_and_loopback_rejects_remote_hosts(context):
    settings = replace(context.settings, api_token="", host="0.0.0.0")
    with pytest.raises(ValueError, match="token"):
        create_app(settings, repository=context.repository, jobs=context.jobs, objects=context.objects)
    context.settings = replace(context.settings, api_token="")
    with client_for(context) as client:
        assert client.get("/api/videos").status_code == 200
        assert client.get("/api/videos", headers={"Host": "evil.example"}).status_code == 403


def test_lifespan_composes_services_lazily_and_closes(context, monkeypatch):
    from xihevideo_causal_qa.app import bootstrap
    builds, closed = [], []
    def build(settings):
        builds.append(settings)
        return SimpleNamespace(**{k: getattr(context, k) for k in
                                  ("repository", "jobs", "objects", "media", "status")},
                               models=None, close=lambda: (context.jobs.close(), closed.append(True)))
    monkeypatch.setattr(bootstrap, "build_services", build)
    app = create_app(context.settings)
    assert builds == []
    with TestClient(app, base_url="http://127.0.0.1") as client:
        assert len(builds) == 1
        login(client)
        assert client.get("/api/jobs").status_code == 200
    assert closed == [True]


def test_multiple_uploads_reject_invalid_batch_and_isolate_history(context, clip):
    with client_for(context) as client:
        login(client)
        response = client.post("/api/videos", files=[("files", ("a.mp4", clip, "video/mp4")),
                               ("files", ("b.mp4", b"bad", "video/mp4"))])
        assert response.status_code == 422
        assert context.repository.list_videos() == []
        assert not [p for p in context.objects.root.rglob("*") if p.is_file()]
        response = client.post("/api/videos", files=[("files", ("a.mp4", clip, "video/mp4")),
                               ("files", ("b.mp4", clip, "video/mp4"))])
        assert response.status_code == 201
        first, second = response.json()["items"]
        context.repository.create_query(video_id=first["id"], question="First only")
        assert client.get(f"/api/videos/{second['id']}/queries").json() == {"items": []}
        assert client.get(f"/api/videos/{second['id']}/evidence").json() == {"items": []}


def test_http_cancel_waits_for_callback_cleanup(context, clip):
    entered, release, cancelled = Event(), Event(), Event()
    def analyze(video_id, job_id, event):
        entered.set()
        if event.wait(3):
            cancelled.set()
        release.wait(3)
        return {"status": "ready"}
    context.jobs = JobManager(context.repository, analyze, lambda *args: {})
    try:
        with client_for(context) as client:
            login(client)
            video = upload(client, clip).json()["items"][0]
            job = client.post(f"/api/videos/{video['id']}/analyze").json()
            assert entered.wait(2)
            again = client.post(f"/api/videos/{video['id']}/analyze").json()
            assert again["id"] == job["id"]
            response = client.post(f"/api/jobs/{job['id']}/cancel")
            assert response.status_code == 200
            assert response.json()["status"] == "running"
            assert response.json()["cancel_requested"] is True
            assert cancelled.wait(2)
            release.set()
            deadline = monotonic() + 3
            while context.repository.get_job(job["id"])["status"] == "running" and monotonic() < deadline:
                sleep(0.02)
            assert context.repository.get_job(job["id"])["status"] == "cancelled"
            assert client.post("/api/jobs/missing/cancel").status_code == 404
    finally:
        release.set()
        context.jobs.close()


def test_sessions_invalidate_on_restart_bearer_works_and_errors_are_sanitized(context):
    with client_for(context) as client:
        login(client)
        cookie = client.cookies.get("xihe_session")
    context.jobs = JobManager(context.repository, lambda *args: {"status": "ready"}, lambda *args: {})
    with client_for(context) as client:
        assert client.get("/api/videos", headers={"Cookie": f"xihe_session={cookie}"}).status_code == 401
        assert client.get("/api/videos", headers={"Authorization": "Bearer api-secret"}).status_code == 200
        response = client.post("/api/session", json={"token": {"password": "leak-secret"}})
        assert response.status_code == 422
        assert "leak-secret" not in response.text


def test_media_range_errors_are_stable_and_sanitized(context, clip):
    with client_for(context) as client:
        login(client)
        video = upload(client, clip).json()["items"][0]
        response = client.get(f"/api/videos/{video['id']}/media", headers={"Range": "bytes=999999999-"})
        assert response.status_code == 416
        assert response.json()["code"] == "invalid_range"
        assert client.get("/api/artifacts/missing").status_code == 404


def test_filenames_reject_windows_device_and_trailing_dot(context, clip):
    with client_for(context) as client:
        login(client)
        for name in ("CON.mp4", "NUL.mp4", "clip.mp4 "):
            response = client.post("/api/videos", files={"files": (name, clip, "video/mp4")})
            assert response.status_code == 422
            assert response.json()["code"] == "invalid_filename"


def test_unexpected_http_failure_is_sanitized_without_reraising(context):
    def unavailable(*, live=False):
        raise RuntimeError("Bearer provider-secret https://private-host")
    with client_for(context, status=unavailable) as client:
        login(client)
        response = client.get("/api/status")
        assert response.status_code == 500
        assert response.json() == {"code": "internal_error", "detail": "The operation could not be completed."}


def test_missing_real_model_configuration_fails_analysis_safely(context, clip):
    from xihevideo_causal_qa.app.providers import ModelClient
    models = ModelClient(context.settings)
    def analyze(*args):
        models.chat([{"role": "user", "content": "Analyze"}])
    context.jobs = JobManager(context.repository, analyze, lambda *args: {})
    try:
        with client_for(context) as client:
            login(client)
            video = upload(client, clip).json()["items"][0]
            job = client.post(f"/api/videos/{video['id']}/analyze").json()
            deadline = monotonic() + 3
            while context.repository.get_job(job["id"])["status"] in {"pending", "running"} and monotonic() < deadline:
                sleep(0.02)
            response = client.get("/api/jobs")
            assert response.json()["items"][0]["status"] == "failed"
            assert response.json()["items"][0]["error"] == "not_configured"
            assert "secret" not in response.text
    finally:
        models.close()


def test_same_origin_browser_mutation_and_null_origin_rejection(context, clip):
    with client_for(context) as client:
        login(client)
        assert upload(client, clip, headers={"Origin": "http://127.0.0.1:80", "Sec-Fetch-Site": "same-origin"}).status_code == 201
        response = upload(client, clip, headers={"Origin": "null"})
        assert response.status_code == 403
        assert response.json()["code"] == "origin_rejected"


def test_upload_uses_object_publish_file_before_database_registration(context, clip):
    class PublishingStore(FileSystemObjectStore):
        def __init__(self, root):
            super().__init__(root)
            self.published = []

        def publish_file(self, source, key):
            assert context.repository.list_videos() == []
            self.put(key, source.read_bytes())
            self.published.append(key)

    objects = PublishingStore(context.settings.data_dir / "published")
    with client_for(context, objects=objects) as client:
        login(client)
        response = upload(client, clip)
        assert response.status_code == 201
        video = context.repository.get_video(response.json()["items"][0]["id"])
        assert objects.published == [video["storage_key"]]
        assert objects.read(video["storage_key"]) == clip


def test_publish_file_failure_never_registers_video(context, clip):
    class UnavailableStore(FileSystemObjectStore):
        def publish_file(self, source, key):
            raise RuntimeError("S3 secret-key failure")

    objects = UnavailableStore(context.settings.data_dir / "unavailable")
    with client_for(context, objects=objects) as client:
        login(client)
        response = upload(client, clip)
        assert response.status_code == 500
        assert "secret-key" not in response.text
        assert context.repository.list_videos() == []
        assert not [p for p in objects.root.rglob("*") if p.is_file()]


def test_query_trace_exposes_only_execution_summary(context, clip):
    calls = []
    class History:
        def history(self, query_id):
            calls.append(query_id)
            return {"query_id": query_id, "run_id": "run", "complete": True, "status": "succeeded",
                    "trace": [{"phase": "verification", "tool_name": "verify", "status": "succeeded",
                               "created_at": "2026-10-11T00:00:00Z", "content": "private-thought-secret",
                               "arguments": {"token": "private-token"}}],
                    "ledger": [{"tool_name": "localize", "status": "succeeded", "duration_ms": 100,
                                "result": "private-provider-response"}], "envelope": {"internal": "private-envelope"}}
    with client_for(context, query_service=History()) as client:
        login(client)
        video = upload(client, clip).json()["items"][0]
        query = context.repository.create_query(video_id=video["id"], question="Why?")
        response = client.get(f"/api/queries/{query['id']}/trace")
        assert response.status_code == 200
        assert "private" not in response.text
        assert response.json()["trace"][0]["phase"] == "verification"
        assert response.json()["ledger"][0]["duration_ms"] == 100
        assert calls == [query["id"]]
        assert client.get("/api/queries/missing/trace").status_code == 404
        client.delete("/api/session")
        assert client.get(f"/api/queries/{query['id']}/trace").status_code == 401


def test_video_metadata_exposes_safe_fields_without_stored_secrets(context, clip):
    with client_for(context) as client:
        login(client)
        item = upload(client, clip).json()["items"][0]
        context.repository.update_video(item["id"], metadata={
            "width": 64, "height": 64, "fps": 10, "has_audio": False,
            "frame_count": 3, "boundary_precision": "coarse", "coverage_status": "partial",
            "gaps": ["bounded_frame_sampling", "asr_unavailable"],
            "asr": {"status": "unavailable", "error_code": "timeout", "required": False, "http_status": 503,
                    "api_key": "private-asr-secret", "url": "https://private-asr"},
            "scope": {"tenant_id": "private-scope"}, "api_key": "private-secret", "path": "C:/private/media",
            "encoder_contract": {"model": "private-model-config"},
        })
        for response in (client.get(f"/api/videos/{item['id']}"), client.get("/api/videos")):
            assert response.status_code == 200
            assert "private" not in response.text
            value = response.json().get("items", [response.json()])[0]
            assert value["metadata"] == {"width": 64, "height": 64, "fps": 10, "has_audio": False,
                "frame_count": 3, "boundary_precision": "coarse", "coverage_status": "partial",
                "gaps": ["bounded_frame_sampling", "asr_unavailable"],
                "asr": {"status": "unavailable", "error_code": "timeout", "required": False, "http_status": 503}}


def test_video_metadata_rejects_nested_payloads_and_reads_ingestion_asr(context, clip):
    with client_for(context) as client:
        login(client)
        item = upload(client, clip).json()["items"][0]
        context.repository.update_video(item["id"], metadata={
            "width": {"secret": "private"}, "fps": "private", "gaps": [{"secret": "private"}, "asr_unavailable"],
            "source": {"width": 128, "height": 64, "fps": 10, "has_audio": True, "path": "private"},
            "providers": {"asr": {"status": "unavailable", "required": False, "error_code": "timeout",
                                  "exception": "private"}, "vlm": {"api_key": "private"}},
        })
        value = client.get(f"/api/videos/{item['id']}").json()
        assert "private" not in str(value)
        assert value["metadata"]["height"] == 64
        assert value["metadata"]["asr"]["status"] == "unavailable"
        assert value["metadata"]["gaps"] == ["asr_unavailable"]


def test_status_reports_unavailable_when_background_manager_closed(context):
    with client_for(context) as client:
        login(client)
        context.jobs.close()
        response = client.get("/api/status")
        assert response.status_code == 200
        assert response.json()["status"] == "unavailable"
        assert response.json()["jobs"]["status"] == "stopped"


@pytest.mark.parametrize("storage", [None, {"status": "unavailable", "type": "s3", "error_code": "storage_unavailable",
                                          "endpoint": "https://private", "credentials": "private"}])
def test_status_storage_uses_only_measured_safe_health(context, storage):
    def status(*, live=False):
        return {"status": "unchecked", "providers": [], **({"storage": storage} if storage else {})}
    with client_for(context, status=status) as client:
        login(client)
        response = client.get("/api/status")
        assert response.status_code == 200
        assert "private" not in response.text
        if storage is None:
            assert response.json()["storage"]["status"] == "unchecked"
        else:
            assert response.json()["storage"] == {"status": "unavailable", "type": "s3", "error_code": "storage_unavailable"}
            assert response.json()["status"] in {"unavailable", "degraded"}


def test_status_preserves_provider_checks_and_storage_components(context):
    provider = {"service": "asr", "status": "unavailable", "check": "websocket_handshake",
                "catalog_status": "unchecked", "handshake_status": "available", "inference_status": "unavailable",
                "http_status": 503, "error_code": "http_error"}
    storage = {"status": "available", "type": "filesystem", "database": "available", "objects": "available"}
    def status(*, live=False):
        return {"status": "degraded", "providers": [{**provider, "url": "private", "credentials": "private"}],
                "storage": {**storage, "path": "private", "connection_string": "private"}}
    with client_for(context, status=status) as client:
        login(client)
        result = client.get("/api/status").json()
        assert result["providers"] == [provider]
        assert result["storage"] == storage
        assert "private" not in str(result)


def test_status_survives_database_outage_without_exposing_diagnostics(context, monkeypatch):
    def unavailable(*args, **kwargs):
        raise sqlite3.OperationalError("private-database-credential")

    with client_for(context) as client:
        login(client)
        with monkeypatch.context() as patch:
            patch.setattr(context.repository, "list_jobs", unavailable)
            response = client.get("/api/status")
        assert response.status_code == 200
        assert response.json()["status"] == "unavailable"
        assert response.json()["active_jobs"] is None
        assert response.json()["storage"]["database"] == "unavailable"
        assert "private" not in response.text


@pytest.fixture
def frozen_frame(context):
    from PIL import Image
    from tests.storage.test_artifact_gc import make_repository, make_scope
    from xihevideo_causal_qa.storage.artifact_contracts import ArtifactKind, ArtifactRef
    from xihevideo_causal_qa.storage.filesystem_store import FileSystemArtifactStore
    from xihevideo_causal_qa.storage.media_repository import MediaRepository

    _, seed = make_repository()
    with closing(seed), closing(context.repository.connection()) as connection:
        seed.backup(connection)
    context.repository.create_video(video_id="video-1", name="frame.mp4", storage_key="video.mp4",
                                    checksum="source", size_bytes=1)
    image = io.BytesIO()
    Image.new("RGB", (4, 4), "green").save(image, "PNG")
    payload = image.getvalue()
    references = []
    with closing(context.repository.connection()) as connection:
        artifacts = FileSystemArtifactStore(context.objects, MediaRepository(
            connection, storage_checksum_reader=lambda key: "sha256:" + hashlib.sha256(context.objects.read(key)).hexdigest()))
        for kind, media_type, key in ((ArtifactKind.FRAME, "image/png", "frames/original.png"),
                                     (ArtifactKind.EVIDENCE, "application/json", "private/observation.json")):
            reference = ArtifactRef.create(kind=kind, scope=make_scope(), storage_key=key,
                content_digest="sha256:" + hashlib.sha256(payload).hexdigest(), size_bytes=len(payload),
                media_type=media_type, source_refs=("revision-1",), provenance=("test:frame",),
                created_at=datetime.now(timezone.utc))
            artifacts.put(payload, reference)
            references.append(reference)
    return references[0], references[1], payload


def test_frozen_artifact_serves_verified_frame_even_after_evidence_replacement(context, frozen_frame):
    frame, private, payload = frozen_frame
    context.objects.put("replacement.png", b"wrong image")
    context.repository.save_evidence("video-1", [{"id": frame.artifact_id, "start_ms": 0, "end_ms": 1,
        "description": "replacement", "thumbnail_key": "replacement.png"}])
    with client_for(context) as client:
        path = f"/api/artifacts/{frame.artifact_id}"
        assert client.get(path).status_code == 401
        login(client)
        response = client.get(path)
        assert response.status_code == 200
        assert response.content == payload
        assert response.headers["content-type"] == "image/png"
        assert client.get(f"/api/artifacts/{private.artifact_id}").status_code == 404
        context.repository.save_evidence("video-1", [])
        assert client.get(path).content == payload


@pytest.mark.parametrize("damage", ["missing", "tampered", "missing_video"])
def test_frozen_artifact_rejects_unavailable_or_corrupt_frames(context, frozen_frame, damage):
    frame, _, _ = frozen_frame
    if damage == "missing":
        context.objects.delete(frame.storage_key)
    elif damage == "tampered":
        context.objects.path_for(frame.storage_key).write_bytes(b"corrupted")
    else:
        with closing(context.repository.connection()) as connection, connection:
            connection.execute("DELETE FROM app_videos WHERE id = ?", ("video-1",))
    with client_for(context) as client:
        login(client)
        response = client.get(f"/api/artifacts/{frame.artifact_id}")
        assert response.status_code == 404
        assert response.json()["code"] == "artifact_not_found"
        assert frame.storage_key not in response.text


def test_frozen_artifact_returns_the_bytes_it_verified(context, frozen_frame, monkeypatch):
    frame, _, payload = frozen_frame
    original = context.objects.read

    def read_then_replace(key):
        value = original(key)
        if key == frame.storage_key:
            context.objects.path_for(key).write_bytes(b"changed after verification")
        return value

    with client_for(context) as client:
        login(client)
        monkeypatch.setattr(context.objects, "read", read_then_replace)
        response = client.get(f"/api/artifacts/{frame.artifact_id}")
        assert response.status_code == 200
        assert response.content == payload
