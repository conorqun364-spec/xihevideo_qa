"""Application composition and truthful dependency reporting."""
from __future__ import annotations

import shutil
import threading
import time
import tempfile
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from xihevideo_causal_qa.app.repository import AppRepository
from xihevideo_causal_qa.app.settings import Settings
from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore


@dataclass(slots=True)
class ApplicationServices:
    settings: Settings
    repository: object
    objects: object
    models: object
    media: object
    jobs: object
    _health: object
    queries: object = None
    model_tools: object = None

    def status(self, *, live=False):
        return self._health.get(live=live)

    def close(self):
        drained = self.jobs.close(timeout=self.settings.timeout + 10)
        health_drained = self._health.close(timeout=self.settings.timeout + 10) if self._health is not None else True
        tools_drained = self.model_tools.close() if self.model_tools is not None else True
        if drained and health_drained and tools_drained:
            self.models.close()
        return drained and health_drained and tools_drained


def check_dependencies(settings: Settings, *, live: bool = False, models=None) -> dict:
    providers = []
    for service, executable in (("ffmpeg", settings.ffmpeg), ("ffprobe", settings.ffprobe)):
        found = shutil.which(executable) if not Path(executable).is_file() else executable
        providers.append({"service": service, "status": "available" if found else "unavailable"})
    for service, configured in (("vlm", settings.model_base_url and settings.vlm_model),
                                ("embedding", (settings.embedding_base_url or settings.model_base_url) and settings.embedding_model),
                                ("agent", (settings.agent_base_url or settings.model_base_url) and (settings.agent_model or settings.vlm_model)),
                                ("asr", (settings.asr_base_url or settings.model_base_url) and settings.asr_model)):
        state = "configured" if configured else "not_configured"
        providers.append({"service": service, "status": state})
    vector_service = "sqlite_vec" if settings.vector_backend == "sqlite" else "milvus"
    vector = {"service": vector_service, "status": "unchecked"}
    if settings.vector_backend == "milvus" and not settings.milvus_uri:
        vector["status"] = "not_configured"
    providers.append(vector)
    if live:
        from xihevideo_causal_qa.app.providers import ModelClient
        if models is None:
            with ModelClient(settings) as client:
                model_health = client.health()
        else:
            model_health = models.health()
        by_service = {item["service"]: item for item in model_health}
        for item in providers:
            if item["service"] in by_service:
                item.update(by_service[item["service"]])
        try:
            if settings.vector_backend == "sqlite":
                from xihevideo_causal_qa.app.indexing import create_vector_store
                with closing(create_vector_store(settings)) as store:
                    store.check_available()
            else:
                from pymilvus import MilvusClient
                with closing(MilvusClient(uri=settings.milvus_uri, timeout=5,
                                          token=getattr(settings, 'milvus_token', '') or '')) as client:
                    client.list_collections(timeout=5)
            vector["status"] = "available"
        except Exception:
            vector.update(status="unavailable", error_code=("local_vector_database_unavailable"
                          if settings.vector_backend == "sqlite" else "milvus_connection_failed"))
    required = {"ffmpeg", "ffprobe", "vlm", "embedding", "agent", vector_service}
    failed = any(p["service"] in required and p["status"] in {"unavailable", "not_configured"}
                 for p in providers)
    verified = live and all(p["status"] == "available" for p in providers if p["service"] in required)
    return {"status": "degraded" if failed else "ok" if verified else "unchecked",
            "providers": providers, "live": live}


def check_storage(settings, repository, objects, *, live=False):
    result = {"status": "unchecked", "type": settings.object_store,
              "database": "unchecked", "objects": "unchecked"}
    if not live:
        return result
    try:
        with closing(repository.connection()) as connection:
            connection.execute("SELECT 1").fetchone()
        result["database"] = "available"
    except Exception:
        result["database"] = "unavailable"
    try:
        with tempfile.TemporaryFile(dir=objects.root) as probe:
            probe.write(b"xihe-storage-probe")
            probe.flush()
            probe.seek(0)
            if probe.read() != b"xihe-storage-probe":
                raise OSError("Storage probe mismatch")
        if settings.object_store == "s3":
            objects.remote.check_available()
        result["objects"] = "available"
    except Exception:
        result["objects"] = "unavailable"
    result["status"] = "available" if result["database"] == result["objects"] == "available" else "unavailable"
    return result


class DependencyHealth:
    def __init__(self, settings, models=None, repository=None, objects=None):
        self.settings = settings
        self.models = models
        self.repository = repository
        self.objects = objects
        self._initial = check_dependencies(settings)
        self._initial["storage"] = check_storage(settings, repository, objects)
        self._value = self._initial
        self._checked_at = None
        self._lock = threading.Lock()
        self._checking = False
        self._closed = False
        self._worker = None

    def get(self, *, live=False):
        with self._lock:
            if (live and not self._closed and not self._checking
                    and (self._checked_at is None or time.monotonic() - self._checked_at >= 30)):
                self._checking = True
                self._worker = threading.Thread(target=self._check_live, name="xihe-health", daemon=True)
                self._worker.start()
            return {**self._value, "providers": [dict(p) for p in self._value["providers"]],
                    "storage": dict(self._value["storage"]), "checking": self._checking}

    def _check_live(self):
        try:
            kwargs = {"models": self.models} if self.models is not None else {}
            value = check_dependencies(self.settings, live=True, **kwargs)
            value["storage"] = check_storage(self.settings, self.repository, self.objects, live=True)
            if value["storage"]["status"] == "unavailable":
                value["status"] = "degraded"
        except Exception:
            value = {**self._initial, "providers": [dict(p) for p in self._initial["providers"]],
                     "storage": dict(self._initial["storage"]), "status": "degraded",
                     "check_error": "health_check_failed"}
        with self._lock:
            self._value = value
            self._checked_at = time.monotonic()
            self._checking = False

    def close(self, *, timeout=None):
        with self._lock:
            self._closed = True
            worker = self._worker
        if worker is not None:
            worker.join(timeout)
        return worker is None or not worker.is_alive()


def build_services(settings: Settings) -> ApplicationServices:
    data_dir = settings.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    database_path = settings.database_path or data_dir / "application.sqlite3"
    objects_dir = settings.objects_dir or data_dir / "objects"
    repository = AppRepository(database_path, database_url=settings.database_url)
    if getattr(settings, 'object_store', 'filesystem') == 's3':
        from xihevideo_causal_qa.storage.s3_store import S3ObjectStore
        from xihevideo_causal_qa.storage.cached_store import CachedObjectStore
        remote = S3ObjectStore(endpoint=settings.s3_endpoint or None, bucket=settings.s3_bucket or None,
            access_key_id=settings.s3_access_key_id or None,
            secret_access_key=settings.s3_secret_access_key or None,
            session_token=settings.s3_session_token or None, region_name=settings.s3_region)
        objects = CachedObjectStore(objects_dir, remote)
    else:
        objects = FileSystemObjectStore(objects_dir)
    from xihevideo_causal_qa.app.providers import ModelClient
    from xihevideo_causal_qa.app.media import MediaProcessor
    from xihevideo_causal_qa.app.ingestion import IngestionService
    from xihevideo_causal_qa.app.query_service import QueryService
    from xihevideo_causal_qa.app.jobs import JobManager
    models = ModelClient(settings)
    media = MediaProcessor(settings)
    ingestion = IngestionService(settings, repository, objects, models)
    queries = QueryService(settings, repository, objects, models)
    jobs = JobManager(repository, ingestion.analyze, queries.answer, settings.max_workers)
    from xihevideo_causal_qa.model_tools.service import ModelToolService
    model_tools = ModelToolService(settings,repository,objects,models)
    return ApplicationServices(settings, repository, objects, models, media, jobs,
                               DependencyHealth(settings, models, repository, objects), queries, model_tools)
