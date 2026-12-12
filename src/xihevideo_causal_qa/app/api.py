"""Same-origin HTTP application, with bounded uploads and private media."""

from __future__ import annotations

import hashlib
import ipaddress
import math
import os
import re
import secrets
import tempfile
from contextlib import asynccontextmanager, closing
from dataclasses import asdict, is_dataclass
from pathlib import Path
from time import monotonic
from urllib.parse import quote, urlsplit
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers, UploadFile
from starlette.exceptions import HTTPException
from starlette.staticfiles import StaticFiles

from xihevideo_causal_qa import __version__


_COOKIE = "xihe_session"
_MIME = {".mp4": {"video/mp4"}, ".webm": {"video/webm"},
         ".mov": {"video/quicktime"}, ".mkv": {"video/x-matroska", "video/matroska"}}
_DEVICE = re.compile(r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]|CONIN\$|CONOUT\$)(\.|$)", re.I)


class ApiError(Exception):
    def __init__(self, status, code, detail):
        self.status, self.code, self.detail = status, code, detail


def _failure(status, code, detail):
    return JSONResponse({"detail": detail, "code": code}, status_code=status)


def _public_metadata(stored):
    if not isinstance(stored, dict):
        return {}
    source = stored.get("source")
    source = source if isinstance(source, dict) else {}
    result = {}
    for key in ("width", "height", "fps", "frame_count"):
        value = stored.get(key, source.get(key))
        if type(value) in {int, float} and math.isfinite(value) and value >= 0:
            result[key] = value
    audio = stored.get("has_audio", source.get("has_audio"))
    if isinstance(audio, bool):
        result["has_audio"] = audio
    for key in ("boundary_precision", "coverage_status"):
        value = stored.get(key)
        if isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", value):
            result[key] = value
    gaps = stored.get("gaps")
    if isinstance(gaps, list):
        result["gaps"] = [value for value in gaps[:100]
                          if isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,95}", value)]
    providers = stored.get("providers")
    asr = stored.get("asr", providers.get("asr") if isinstance(providers, dict) else None)
    if isinstance(asr, dict):
        public_asr = {}
        for key in ("status", "error_code"):
            value = asr.get(key)
            if isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,95}", value):
                public_asr[key] = value
        if type(asr.get("required")) is bool:
            public_asr["required"] = asr["required"]
        if type(asr.get("http_status")) is int and 100 <= asr["http_status"] <= 599:
            public_asr["http_status"] = asr["http_status"]
        result["asr"] = public_asr
    return result


class _MediaResponse(FileResponse):
    async def __call__(self, scope, receive, send):
        rejected = False

        async def range_send(message):
            nonlocal rejected
            if message["type"] == "http.response.start" and message["status"] in {400, 416}:
                rejected = True
                response = _failure(message["status"], "invalid_range", "The requested byte range is invalid.")
                for key, value in message.get("headers", []):
                    if key.lower() == b"content-range":
                        response.headers["Content-Range"] = value.decode("latin-1")
                await response(scope, receive, send)
            elif not rejected:
                await send(message)

        await super().__call__(scope, receive, range_send)


class _SanitizedErrors:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        started = False

        async def tracked_send(message):
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, receive, tracked_send)
        except Exception:
            # Starlette otherwise re-raises exceptions for the server to log,
            # including arbitrary provider messages containing credentials.
            if started:
                raise RuntimeError("Response delivery failed") from None
            response = _failure(500, "internal_error", "The operation could not be completed.")
            response.headers["Cache-Control"] = "no-store"
            await response(scope, receive, send)


def _loopback(host):
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _origin(value):
    try:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            return None
        if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
            return None
        return parsed.scheme, parsed.hostname.lower(), parsed.port or (443 if parsed.scheme == "https" else 80)
    except ValueError:
        return None


class _Boundary:
    """Authenticate before consuming bytes; enforce limits even without Content-Length."""

    def __init__(self, app, *, settings, sessions):
        self.app, self.settings, self.sessions = app, settings, sessions

    def authenticated(self, request):
        token = self.settings.api_token
        if not token:
            return True
        authorization = request.headers.get("authorization", "")
        if authorization.startswith("Bearer ") and secrets.compare_digest(
                authorization[7:].encode(), token.encode()):
            return True
        session = request.cookies.get(_COOKIE, "")
        expiry = self.sessions.get(session)
        if expiry is not None and expiry > monotonic():
            return True
        if expiry is not None:
            self.sessions.pop(session, None)
        return False

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request = Request(scope)
        headers = Headers(scope=scope)
        path, method = scope["path"], scope["method"]

        async def reject(status, code, detail):
            await _failure(status, code, detail)(scope, receive, send)

        host_origin = _origin(f"{scope.get('scheme', 'http')}://{headers.get('host', '')}")
        if host_origin is None or (not self.settings.api_token and not _loopback(host_origin[1])):
            return await reject(403, "invalid_host", "This host is not permitted.")
        mutating = method not in {"GET", "HEAD", "OPTIONS"}
        if mutating:
            origin = headers.get("origin")
            fetch_site = headers.get("sec-fetch-site")
            if ((origin is not None and _origin(origin) != host_origin)
                    or fetch_site in {"cross-site", "same-site"}
                    or (fetch_site == "same-origin" and origin is None and headers.get("referer")
                        and _origin(headers["referer"]) != host_origin)):
                return await reject(403, "origin_rejected", "The request origin is not permitted.")
        authenticated = self.authenticated(request)
        scope.setdefault("state", {})["authenticated"] = authenticated
        public = (path == "/api/status" and method == "GET") or (path == "/api/session" and method == "POST")
        if path.startswith("/api/") and not public and not authenticated:
            return await reject(401, "authentication_required", "Authentication is required.")

        async def private_send(message):
            if message["type"] == "http.response.start":
                response_headers = list(message.get("headers", []))
                response_headers.extend([(b"x-content-type-options", b"nosniff"),
                                         (b"referrer-policy", b"same-origin")])
                if path.startswith("/api/"):
                    response_headers.append((b"cache-control", b"no-store"))
                elif path == '/' or path.startswith('/static/'):
                    response_headers.append((b"cache-control", b"no-cache"))
                message = {**message, "headers": response_headers}
            await send(message)

        if not mutating:
            return await self.app(scope, receive, private_send)
        limit = self.settings.max_upload_bytes + 65536 if path == "/api/videos" else 65536
        try:
            declared = int(headers.get("content-length", "0"))
        except ValueError:
            return await reject(400, "invalid_request", "Invalid request length.")
        if declared < 0:
            return await reject(400, "invalid_request", "Invalid request length.")
        if declared > limit:
            return await reject(413, "upload_too_large", "The request exceeds the size limit.")
        # Pre-spooling bounds both multipart parser resources and chunked requests.
        with tempfile.TemporaryFile() as body:
            size = 0
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                chunk = message.get("body", b"")
                size += len(chunk)
                if size > limit:
                    return await reject(413, "upload_too_large", "The request exceeds the size limit.")
                await run_in_threadpool(body.write, chunk)
                if not message.get("more_body", False):
                    break
            body.seek(0)
            remaining = size

            async def replay():
                nonlocal remaining
                chunk = await run_in_threadpool(body.read, min(1024 * 1024, remaining))
                remaining -= len(chunk)
                return {"type": "http.request", "body": chunk, "more_body": remaining > 0}

            await self.app(scope, replay, private_send)


class SessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    token: str = Field(min_length=1, max_length=4096)


class QuestionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=8000)

    @field_validator("question")
    @classmethod
    def not_empty(cls, value):
        if not value.strip():
            raise ValueError("Question must not be blank")
        return value.strip()


def create_app(settings, repository=None, jobs=None, objects=None, *, media=None,
               models=None, status=None, services=None, query_service=None, model_tools=None):
    if not settings.api_token and not _loopback(settings.host):
        raise ValueError("An API token is required when binding to an external host")
    sessions = {}
    injected = any(value is not None for value in (repository, jobs, objects))
    if injected and any(value is None for value in (repository, jobs, objects)):
        raise ValueError("Inject repository, jobs and objects together")

    @asynccontextmanager
    async def lifespan(app):
        resolved = services
        if resolved is None and not injected:
            from xihevideo_causal_qa.app.bootstrap import build_services
            resolved = await run_in_threadpool(build_services, settings)
        if resolved is not None:
            app.state.repository = resolved.repository
            app.state.jobs = resolved.jobs
            app.state.objects = resolved.objects
            app.state.media = resolved.media
            app.state.models = getattr(resolved, "models", None)
            app.state.status = resolved.status
        else:
            app.state.repository, app.state.jobs, app.state.objects = repository, jobs, objects
            if media is None:
                from xihevideo_causal_qa.app.media import MediaProcessor
                app.state.media = MediaProcessor(settings)
            else:
                app.state.media = media
            app.state.models = models
            app.state.status = status
        app.state.services = resolved
        app.state.model_tools = model_tools or getattr(resolved, 'model_tools', None)
        owns_model_tools = app.state.model_tools is None
        if owns_model_tools:
            from xihevideo_causal_qa.model_tools.service import ModelToolService
            app.state.model_tools = ModelToolService(settings,app.state.repository,app.state.objects,app.state.models)
        app.state.queries = query_service or getattr(resolved, "queries", None)
        if app.state.queries is None:
            app.state.queries = getattr(getattr(app.state.jobs, "answer", None), "__self__", None)
        try:
            await run_in_threadpool(app.state.jobs.start)
            yield
        finally:
            sessions.clear()
            if owns_model_tools:
                await run_in_threadpool(app.state.model_tools.close)
            closer = getattr(resolved, "close", None) if resolved is not None else None
            await run_in_threadpool(closer or app.state.jobs.close)

    app = FastAPI(title="XiheVideo", version=__version__, lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(_Boundary, settings=settings, sessions=sessions)
    app.add_middleware(_SanitizedErrors)

    @app.exception_handler(ApiError)
    async def api_error(request, exc):
        return _failure(exc.status, exc.code, exc.detail)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return _failure(422, "validation_error", "The request contains invalid fields.")

    @app.exception_handler(HTTPException)
    async def http_error(request, exc):
        code = "not_found" if exc.status_code == 404 else "invalid_request"
        return _failure(exc.status_code, code, "Resource not found." if exc.status_code == 404 else "Invalid request.")

    @app.exception_handler(Exception)
    async def unexpected_error(request, exc):
        return _failure(500, "internal_error", "The operation could not be completed.")

    def require_video(video_id):
        video = app.state.repository.get_video(video_id)
        if video is None:
            raise ApiError(404, "video_not_found", "Video not found.")
        return video

    def video_response(video):
        public = {k: video[k] for k in ("id", "name", "duration_ms", "status", "created_at", "updated_at", "revision_id", "size_bytes") if k in video}
        public["media_url"] = f"/api/videos/{quote(video['id'], safe='')}/media"
        public["metadata"] = _public_metadata(video.get("metadata"))
        return public

    def query_response(query):
        from xihevideo_causal_qa.app.jobs import safe_error_code
        from xihevideo_causal_qa.app.query_outcomes import TECHNICAL_FAILURES

        present = getattr(app.state.queries, "present", None)
        value = present(query) if callable(present) else query

        def error_code(code):
            if not code:
                return None
            if isinstance(code, str) and code in TECHNICAL_FAILURES:
                return code
            return safe_error_code(code, "query_failed")

        def scalars(row, keys):
            return {key: row[key] for key in keys if key in row
                    and isinstance(row[key], (str, int, float, bool, type(None)))}

        def citations(rows):
            result = []
            for row in rows if isinstance(rows, list) else []:
                if not isinstance(row, dict):
                    continue
                item = scalars(row, ("evidence_id", "artifact_id", "video_id", "start_ms", "end_ms",
                                     "description", "thumbnail_artifact_id", "thumbnail_url",
                                     "relation", "causal_level", "precision", "claim"))
                if isinstance(row.get("claims"), list):
                    item["claims"] = [scalars(claim, ("claim", "relation", "causal_level"))
                                      for claim in row["claims"] if isinstance(claim, dict)]
                result.append(item)
            return result

        def gaps(rows):
            return [row if isinstance(row, str) else {"code": row["code"]}
                    for row in rows if isinstance(row, str)
                    or isinstance(row, dict) and isinstance(row.get("code"), str)] if isinstance(rows, list) else []

        public = scalars(value, ("id", "video_id", "question", "status", "created_at", "updated_at",
                                 "run_id", "answer_status"))
        public["error"] = error_code(value.get("error"))
        if "failure_code" in value:
            public["failure_code"] = error_code(value["failure_code"])
        answer = value.get("answer")
        if isinstance(answer, dict):
            public["answer"] = scalars(answer, ("answer_text", "text", "answer", "status", "answer_status"))
            public["answer"].update(citations=citations(answer.get("citations")), gaps=gaps(answer.get("gaps")))
        else:
            public["answer"] = answer if isinstance(answer, str) else None
        public.update(citations=citations(value.get("citations")), gaps=gaps(value.get("gaps")))
        diagnostics = value.get("diagnostics")
        if isinstance(diagnostics, dict):
            def timing(row, keys):
                return {key: row[key] for key in keys if type(row.get(key)) in {int, float}
                        and math.isfinite(row[key]) and row[key] >= 0}

            def stage(name):
                return name if isinstance(name, str) and re.fullmatch(r"[a-z][a-z0-9_.]{0,95}", name) else None

            summary = timing(diagnostics, ("elapsed_ms",))
            summary.update(stage=stage(diagnostics.get("stage")), complete=diagnostics.get("complete") is True)
            rows = diagnostics.get("stages")
            summary["stages"] = [{"name": row["name"], **timing(row, ("total_ms", "count"))}
                                 for row in rows if isinstance(row, dict) and stage(row.get("name"))] if isinstance(rows, list) else []
            public["diagnostics"] = summary
        return public

    def file_response(storage_key, *, media_type=None):
        try:
            path = Path(app.state.objects.path_for(storage_key))
            if not path.is_file():
                raise FileNotFoundError
        except (FileNotFoundError, ValueError, OSError):
            raise ApiError(404, "artifact_not_found", "Media artifact not found.") from None
        return _MediaResponse(path, media_type=media_type, headers={"Cache-Control": "private, no-store"})

    def status_response(*, live=False):
        data = app.state.status(live=live) if app.state.status else {"status": "unchecked", "providers": []}
        providers = []
        provider_keys = {"service", "status", "check", "catalog_status", "handshake_status",
                         "inference_status", "http_status", "error_code", "model"}
        for provider in data.get("providers", []):
            providers.append({k: v for k, v in provider.items()
                              if k in provider_keys and isinstance(v, (str, int, float, bool, type(None)))})
        jobs_health = getattr(app.state.jobs, "health", None)
        jobs_state = jobs_health() if callable(jobs_health) else {"status": "unchecked"}
        health = "unavailable" if jobs_state["status"] in {"lease_lost", "stopped"} else data.get("status", "unchecked")
        supplied_storage = data.get("storage")
        storage = {k: supplied_storage[k] for k in ("status", "type", "database", "objects", "error_code")
                   if isinstance(supplied_storage, dict) and k in supplied_storage
                   and isinstance(supplied_storage[k], (str, int, float, bool, type(None)))}
        if not storage:
            storage = {"status": "unchecked", "type": getattr(settings, "object_store", "filesystem")}
        if health != "unavailable" and (storage.get("status") == "unavailable" or jobs_state["status"] == "degraded"):
            health = "degraded"
        try:
            active_jobs = sum(job["status"] in {"pending", "running"}
                              for job in app.state.repository.list_jobs())
        except Exception:
            active_jobs = None
            health = "unavailable"
            storage.update(status="unavailable", database="unavailable", error_code="database_unavailable")
        return {"status": health, "version": __version__, "providers": providers, "jobs": jobs_state,
                "active_jobs": active_jobs,
                "storage": storage,
                "authentication_required": False, "live": data.get("live") is True,
                "checking": data.get("checking") is True,
                **({"check_error": "health_check_failed"} if data.get("check_error") == "health_check_failed" else {})}

    # 获取应用与依赖服务的当前健康状态；未认证请求只返回最小公开信息。
    @app.get("/api/status")
    def get_status(request: Request):
        if not request.state.authenticated:
            return {"status": "ok", "version": __version__, "authentication_required": True}
        return status_response()

    # 触发一次后台实时依赖检查，并返回检查任务当前状态。
    @app.post("/api/status/check")
    def check_status():
        return status_response(live=True)

    # 使用 API Token 创建浏览器会话，并写入 HttpOnly 会话 Cookie。
    @app.post("/api/session")
    def create_session(payload: SessionRequest, request: Request):
        if not settings.api_token or not secrets.compare_digest(payload.token.encode(), settings.api_token.encode()):
            raise ApiError(401, "invalid_credentials", "The token is invalid.")
        now = monotonic()
        for key, expiry in list(sessions.items()):
            if expiry <= now:
                sessions.pop(key, None)
        if len(sessions) >= 1024:
            sessions.pop(next(iter(sessions)))
        sessions.pop(request.cookies.get(_COOKIE, ""), None)
        session = secrets.token_urlsafe(32)
        sessions[session] = now + 12 * 3600
        response = JSONResponse({"authenticated": True})
        response.set_cookie(_COOKIE, session, httponly=True, samesite="strict",
                            secure=request.url.scheme == "https", max_age=12 * 3600, path="/")
        return response

    # 注销当前浏览器会话并清除会话 Cookie。
    @app.delete("/api/session")
    def delete_session(request: Request):
        sessions.pop(request.cookies.get(_COOKIE, ""), None)
        response = JSONResponse({"authenticated": False})
        response.delete_cookie(_COOKIE, path="/", httponly=True, samesite="strict")
        return response

    # 列出当前工作区中的视频及其公开元数据。
    @app.get("/api/videos")
    def list_videos():
        return {"items": [video_response(video) for video in app.state.repository.list_videos()]}

    async def stage_upload(upload):
        name = upload.filename or ""
        if (not name or len(name) > 240 or name.endswith((".", " ")) or _DEVICE.match(name)
                or any(c in name for c in '/\\:<>"|?*')
                or any(ord(c) < 32 or ord(c) == 127 for c in name)):
            raise ApiError(422, "invalid_filename", "The filename is invalid.")
        extension = Path(name).suffix.lower()
        if extension not in _MIME or upload.content_type not in _MIME[extension]:
            raise ApiError(415, "unsupported_media_type", "Upload an MP4, WebM, MOV or MKV video.")
        video_id = uuid4().hex
        key = f"videos/{video_id}{extension}"
        destination = Path(await run_in_threadpool(app.state.objects.path_for, key))
        destination.parent.mkdir(parents=True, exist_ok=True)
        fd, filename = tempfile.mkstemp(prefix=".upload-", suffix=extension, dir=destination.parent)
        temporary = Path(filename)
        size, digest = 0, hashlib.sha256()
        try:
            with os.fdopen(fd, "wb") as target:
                while chunk := await upload.read(1024 * 1024):
                    size += len(chunk)
                    if size > settings.max_upload_bytes:
                        raise ApiError(413, "upload_too_large", "The video exceeds the size limit.")
                    digest.update(chunk)
                    await run_in_threadpool(target.write, chunk)
                target.flush()
                await run_in_threadpool(os.fsync, target.fileno())
            if size == 0:
                raise ApiError(422, "empty_upload", "The uploaded file is empty.")
            try:
                info = await run_in_threadpool(app.state.media.probe, temporary)
                metadata = asdict(info) if is_dataclass(info) else dict(info)
                duration = metadata.get("duration_ms")
                if not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
                    raise ValueError
                if duration > settings.max_duration_seconds * 1000:
                    raise ApiError(422, "duration_limit", "The video exceeds the duration limit.")
            except ApiError:
                raise
            except Exception as exc:
                if getattr(exc, "code", None) == "binary_unavailable":
                    raise ApiError(503, "media_unavailable", "Media validation is unavailable.") from None
                raise ApiError(422, "invalid_media", "The uploaded file is not a valid video.") from None
            return {"video_id": video_id, "name": name, "storage_key": key, "size_bytes": size,
                    "checksum": "sha256:" + digest.hexdigest(), "metadata": metadata}, temporary, destination
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    # 接收一个或多个视频文件，校验媒体后写入对象存储并登记视频记录。
    @app.post("/api/videos", status_code=201)
    async def upload_videos(request: Request):
        if not request.headers.get("content-type", "").lower().startswith("multipart/form-data;"):
            raise ApiError(415, "unsupported_media_type", "Use a multipart video upload.")
        staged, published, registered = [], [], set()
        try:
            async with request.form(max_files=16, max_fields=0, max_part_size=65536) as form:
                uploads = form.getlist("files")
                if not uploads or len(form.multi_items()) != len(uploads) or not all(isinstance(f, UploadFile) for f in uploads):
                    raise ApiError(422, "invalid_upload", "At least one video file is required.")
                for upload in uploads:
                    staged.append(await stage_upload(upload))
                items = []
                for record, temporary, destination in staged:
                    await run_in_threadpool(app.state.objects.path_for, record["storage_key"])
                    publish = getattr(app.state.objects, "publish_file", None)
                    if callable(publish):
                        await run_in_threadpool(publish, temporary, record["storage_key"])
                    else:
                        from xihevideo_causal_qa.storage.filesystem_store import _publish
                        await run_in_threadpool(_publish, temporary, destination)
                    published.append((record["video_id"], record["storage_key"]))
                    video = await run_in_threadpool(app.state.repository.create_video, **record)
                    registered.add(record["video_id"])
                    video = await run_in_threadpool(app.state.repository.update_video, video["id"],
                                                    duration_ms=int(record["metadata"]["duration_ms"]))
                    items.append(video_response(video))
                return {"items": items}
        finally:
            for _, temporary, _ in staged:
                temporary.unlink(missing_ok=True)
            for record_id, storage_key in published:
                if record_id not in registered:
                    await run_in_threadpool(app.state.objects.delete, storage_key)

    # 获取指定视频的基本信息、处理状态和公开元数据。
    @app.get("/api/videos/{video_id}")
    def get_video(video_id: str):
        return video_response(require_video(video_id))

    @app.delete('/api/videos/{video_id}', status_code=204)
    def delete_video(video_id: str):
        try:
            removed = app.state.repository.delete_video(video_id)
        except ValueError as error:
            if str(error) != 'video_busy':
                raise
            raise ApiError(409, 'video_busy', '视频正在分析或回答问题，请等待任务结束或取消任务后再删除。') from None
        if not removed:
            raise ApiError(404, 'video_not_found', 'Video not found.')
        return Response(status_code=204)

    # 列出迁移后的模型工具、输入范围与配置状态；不会在读取目录时加载模型或执行推理。
    @app.get('/api/model-tools')
    def list_model_tools():
        return {'items':app.state.model_tools.catalog()}

    # 对指定视频的原始时间范围调用模型工具，保存带来源引用的独立观测结果。
    @app.post('/api/videos/{video_id}/model-tools/{tool_name}')
    def invoke_model_tool(video_id: str, tool_name: str, payload: dict):
        from xihevideo_causal_qa.model_tools.service import ModelToolError
        require_video(video_id)
        try:
            return app.state.model_tools.invoke(video_id,tool_name,payload)
        except ModelToolError as error:
            raise ApiError(error.status,error.code,'The model tool could not complete this request.') from None

    # 读取指定视频已保存的模型工具观测，校验内容摘要和视频版本，不重复执行模型。
    @app.get('/api/videos/{video_id}/model-tool-results/{artifact_id}')
    def get_model_tool_result(video_id: str, artifact_id: str):
        from xihevideo_causal_qa.model_tools.service import ModelToolError
        require_video(video_id)
        try:
            return app.state.model_tools.read_result(video_id,artifact_id)
        except ModelToolError as error:
            raise ApiError(error.status,error.code,'The model tool result is unavailable.') from None

    # 流式返回指定视频文件，支持合法的 HTTP Range 字节区间请求。
    @app.get("/api/videos/{video_id}/media")
    def get_media(video_id: str):
        video = require_video(video_id)
        extension = Path(video["storage_key"]).suffix.lower()
        return file_response(video["storage_key"], media_type=next(iter(_MIME.get(extension, {"application/octet-stream"}))))

    # 返回指定视频的时间证据列表及其缩略图访问地址。
    @app.get("/api/videos/{video_id}/evidence")
    def get_evidence(video_id: str):
        require_video(video_id)
        items = []
        for row in app.state.repository.list_evidence(video_id):
            item = {k: v for k, v in row.items() if k != "thumbnail_key"}
            item["thumbnail_url"] = f"/api/artifacts/{quote(row['id'], safe='')}" if row.get("thumbnail_key") else None
            items.append(item)
        return {"items": items}

    # 返回受保护的证据帧或历史证据缩略图二进制内容。
    @app.get("/api/artifacts/{artifact_id}")
    def get_artifact(artifact_id: str):
        # Prefer the immutable physical frame registry. Evidence IDs remain a
        # compatibility alias for older application rows below.
        from xihevideo_causal_qa.runtime.errors import ContractError
        from xihevideo_causal_qa.storage.filesystem_store import FileSystemArtifactStore
        from xihevideo_causal_qa.storage.media_repository import MediaRepository

        try:
            with closing(app.state.repository.connection()) as connection:
                artifacts = FileSystemArtifactStore(
                    app.state.objects,
                    MediaRepository(
                        connection,
                        storage_checksum_reader=lambda key: "sha256:" + hashlib.sha256(
                            app.state.objects.read(key)
                        ).hexdigest(),
                    ),
                )
                try:
                    reference = artifacts.get_reference(artifact_id)
                except KeyError:
                    reference = None
                if reference is not None:
                    if (reference.kind.value != "frame"
                            or reference.media_type not in {"image/png", "image/jpeg", "image/webp", "image/gif"}
                            or reference.size_bytes > 32 * 1024 * 1024):
                        raise ApiError(404, "artifact_not_found", "Media artifact not found.")
                    if app.state.repository.get_video(reference.scope.video_id) is None:
                        raise ApiError(404, "artifact_not_found", "Media artifact not found.")
                    payload = artifacts.read(reference)
                    return Response(payload, media_type=reference.media_type,
                                    headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})
        except (KeyError, ValueError, OSError, ContractError):
            raise ApiError(404, "artifact_not_found", "Media artifact not found.") from None
        except Exception:
            # The physical registry is optional for application-only stores
            # and is not available through the SQLite adapter on PG. Use the
            # legacy application evidence alias in that case.
            pass
        evidence = app.state.repository.get_evidence(artifact_id)
        if evidence is None or not evidence.get("thumbnail_key"):
            raise ApiError(404, "artifact_not_found", "Media artifact not found.")
        require_video(evidence["video_id"])
        return file_response(evidence["thumbnail_key"])

    # 提交视频分析任务；任务异步执行，返回 202 和任务信息。
    @app.post("/api/videos/{video_id}/analyze", status_code=202)
    def analyze(video_id: str):
        require_video(video_id)
        try:
            return app.state.jobs.submit_analysis(video_id)
        except KeyError:
            require_video(video_id)
            raise

    # 列出视频分析和问答等后台任务的状态。
    @app.get("/api/jobs")
    def list_jobs():
        from xihevideo_causal_qa.app.telemetry import read_telemetry
        items = app.state.repository.list_jobs()
        for item in items:
            if item['kind'] == 'analysis':
                summary = read_telemetry(app.state.repository.database_path.parent / 'analysis-metrics', item['id'])
                if summary is not None:
                    item['diagnostics'] = summary
        return {"items": items}

    # 请求取消指定的后台任务。
    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        if app.state.repository.get_job(job_id) is None:
            raise ApiError(404, "job_not_found", "Job not found.")
        return app.state.jobs.cancel(job_id)

    # 列出指定视频的历史问答及其回答、引用和诊断信息。
    @app.get("/api/videos/{video_id}/queries")
    def list_queries(video_id: str):
        require_video(video_id)
        return {"items": [query_response(query) for query in app.state.repository.list_queries(video_id)]}

    # 提交一个视频问题并异步启动因果问答任务。
    @app.post("/api/videos/{video_id}/queries", status_code=202)
    def create_query(video_id: str, payload: QuestionRequest):
        video = require_video(video_id)
        if video.get("status") != "ready":
            raise ApiError(409, "index_not_ready", "Video analysis must be ready before asking a question.")
        try:
            query = app.state.repository.create_query(video_id=video_id, question=payload.question)
        except KeyError:
            require_video(video_id)
            raise
        app.state.jobs.submit_query(query["id"])
        return query_response(query)

    # 获取单个问答请求的当前状态、回答、引用和失败信息。
    @app.get("/api/queries/{query_id}")
    def get_query(query_id: str):
        query = app.state.repository.get_query(query_id)
        if query is None:
            raise ApiError(404, "query_not_found", "Query not found.")
        return query_response(query)

    # 获取单个问答请求的执行轨迹和工具调用账本，用于诊断与审计。
    @app.get("/api/queries/{query_id}/trace")
    def get_query_trace(query_id: str):
        query = app.state.repository.get_query(query_id)
        if query is None:
            raise ApiError(404, "query_not_found", "Query not found.")
        history = getattr(app.state.queries, "history", None)
        if not callable(history):
            raise ApiError(503, "trace_unavailable", "Execution history is unavailable.")
        result = history(query_id)
        allowed = {"id", "entry_id", "transcript_entry_id", "sequence", "sequence_no", "phase", "tool_name", "canonical_tool_name",
                   "kind", "entry_kind", "subject_kind", "status", "outcome", "created_at",
                   "event_type", "started_at", "finished_at", "duration_ms", "attempt", "attempt_number", "retry_count"}

        def project(rows):
            return [{key: value for key, value in row.items()
                     if key in allowed and isinstance(value, (str, int, float, bool, type(None)))}
                    for row in rows if isinstance(row, dict)]

        return {"query_id": query_id, "run_id": query.get("run_id") or result.get("run_id"),
                "complete": bool(result.get("complete")), "status": result.get("status", query["status"]),
                "trace": project(result.get("trace", [])), "ledger": project(result.get("ledger", []))}

    static = Path(__file__).with_name("static")
    if static.is_dir():
        app.mount("/static", StaticFiles(directory=static), name="static")

    # 返回视频工作区前端页面。
    @app.get("/")
    def index():
        if not (static / "index.html").is_file():
            raise ApiError(503, "ui_unavailable", "The application interface is unavailable.")
        return FileResponse(static / "index.html", media_type="text/html")

    return app


__all__ = ["create_app"]
