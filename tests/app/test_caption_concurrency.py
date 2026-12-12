"""Bounded requests with owner-thread cache and evidence publication."""
import json
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier, Event, Lock, get_ident, local
from types import SimpleNamespace

import pytest

from xihevideo_causal_qa.app import ingestion
from xihevideo_causal_qa.app.providers import ProviderError
from xihevideo_causal_qa.app.settings import Settings
from xihevideo_causal_qa.app.telemetry import CURRENT_TELEMETRY, QueryTelemetry
from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore
from tests.app.test_ingestion import real_ingestion


def stamps(messages):
    return [int(item["text"].split("=")[1]) for item in messages[0]["content"]
            if item["type"] == "text" and item["text"].startswith("timestamp_ms=")]


def response(timestamps):
    return json.dumps({"frames": [
        {"timestamp_ms": stamp, "caption": f"Frame {stamp}", "actions": [], "objects": []}
        for stamp in reversed(timestamps)]})


class LegacyModels:
    def __init__(self, action=None):
        self.action = action or response
        self.calls, self.threads, self.contexts = [], [], []
        self.active = self.peak = 0
        self.lock = Lock()

    def chat(self, messages, *, json_mode):
        assert json_mode is True
        timestamps = stamps(messages)
        with self.lock:
            self.calls.append(timestamps[0])
            self.threads.append(get_ident())
            self.contexts.append(CURRENT_TELEMETRY.get())
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            return self.action(timestamps)
        finally:
            with self.lock:
                self.active -= 1


@pytest.fixture
def captions(tmp_path, monkeypatch):
    owners, publications, audits, cache_writes = {}, [], [], []
    connections = local()

    class Objects(FileSystemObjectStore):
        def put(self, key, payload):
            cache_writes.append((key, get_ident()))
            return super().put(key, payload)

    class Repository:
        def connection(self):
            connections.current = sqlite3.connect(":memory:")
            return connections.current

        def update_job(self, job_id, **kwargs):
            assert get_ident() == owners[job_id]
            connections.current.execute("SELECT 1")

    objects = Objects(tmp_path / "objects")
    models = LegacyModels()
    service = ingestion.IngestionService(Settings(data_dir=tmp_path), Repository(), objects, models)
    monkeypatch.setattr(service, "_media_repository", lambda connection: connection)
    monkeypatch.setattr(ingestion, "FileSystemArtifactStore", lambda *args: None)
    monkeypatch.setattr(ingestion, "OccurrenceRepository", lambda connection: connection)

    def artifact(artifacts, state, payload, kind, media_type, identity, source_refs):
        assert get_ident() == owners[state["job_id"]]
        connections.current.execute("SELECT 1")
        audits.append((state["job_id"], identity[1]))
        return SimpleNamespace(artifact_id="audit")

    def evidence(artifacts, occurrences, state, text, start, end, *args, **kwargs):
        assert get_ident() == owners[state["job_id"]]
        occurrences.execute("SELECT 1")
        publications.append((state["job_id"], start))
        return None, {"id": str(start), "start_ms": start}

    def observations(occurrences, state, *args):
        assert get_ident() == owners[state["job_id"]]
        occurrences.execute("SELECT 1")

    monkeypatch.setattr(service, "_artifact", artifact)
    monkeypatch.setattr(service, "_evidence", evidence)
    monkeypatch.setattr(service, "_observations", observations)

    def state(name="a", count=20, start=0):
        frames = []
        for i in range(count):
            stamp = start + i * 100
            path = tmp_path / f"{name}-{stamp}.jpg"
            path.write_bytes(b"frame")
            frames.append(SimpleNamespace(timestamp_ms=stamp, pts=stamp, end_ms=stamp + 100, path=path))
        return {"job_id": name, "scope": name, "frames": frames, "rows": [], "cancel": Event(),
                "thumbnails": {frame.timestamp_ms: SimpleNamespace(content_digest=f"frame-{frame.pts}",
                    artifact_id=str(frame.pts), storage_key=str(frame.pts)) for frame in frames}}

    def run(state):
        owners[state["job_id"]] = get_ident()
        return service._captions(state)

    return SimpleNamespace(service=service, models=models, state=state, run=run, objects=objects,
                           publications=publications, audits=audits, cache_writes=cache_writes, owners=owners)


def test_parallel_overlap_is_ordered_bounded_and_backpressured(captions):
    entered, release, second_done = Event(), Event(), Event()
    state = captions.state()

    def action(timestamps):
        if timestamps[0] == 0:
            entered.set()
            assert release.wait(5)
        elif timestamps[0] == 400:
            assert entered.wait(5)
            second_done.set()
        return response(timestamps)

    captions.models.action = action
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(captions.run, state)
        try:
            assert entered.wait(5)
            assert second_done.wait(2), "caption requests did not overlap"
            time.sleep(.1)
            assert sorted(captions.models.calls) == [0, 400]
            assert captions.publications == []
        finally:
            release.set()
        result = future.result(5)
    assert captions.models.peak == 2
    assert result["evidence_ids"] == [str(i * 100) for i in range(20)]
    assert [stamp for _, stamp in captions.publications] == list(range(0, 2000, 100))
    assert all(thread != captions.owners["a"] for thread in captions.models.threads)
    assert all(thread == captions.owners["a"] for _, thread in captions.cache_writes)


def test_concurrent_analyses_share_one_service_budget(captions):
    entered, release, start = Event(), Event(), Barrier(3)

    def action(timestamps):
        if captions.models.active == 2:
            entered.set()
        assert release.wait(5)
        return response(timestamps)

    captions.models.action = action
    states = [captions.state("a", start=0), captions.state("b", start=10000)]

    def run(state):
        start.wait(5)
        return captions.run(state)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run, state) for state in states]
        try:
            start.wait(5)
            assert entered.wait(3)
            time.sleep(.1)
            assert captions.models.peak == 2
            assert len(captions.models.calls) == 2
        finally:
            release.set()
        for future in futures:
            future.result(5)
    assert captions.models.peak == 2
    assert len(captions.publications) == 40
    assert set(captions.models.threads).isdisjoint(captions.owners.values())


def test_failed_batch_drains_and_caches_valid_sibling_for_scheduler_retry(captions):
    overlap = Barrier(2)
    attempts = Counter()
    state = captions.state(count=8)

    def action(timestamps):
        stamp = timestamps[0]
        attempts[stamp] += 1
        if attempts[stamp] == 1:
            overlap.wait(3)
        if stamp == 0 and attempts[stamp] == 1:
            raise ProviderError("timeout", retryable=True)
        return response(timestamps)

    captions.models.action = action
    with pytest.raises(ProviderError):
        captions.run(state)
    assert captions.models.active == 0
    assert len(captions.cache_writes) == 1
    assert captions.publications == []
    assert captions.run(state)["evidence_ids"] == [str(i * 100) for i in range(8)]
    assert attempts == {0: 2, 400: 1}


def test_cancellation_stops_submission_and_drains_all_workers(captions):
    entered, release = Event(), Event()
    state = captions.state()

    def action(timestamps):
        if captions.models.active == 2:
            entered.set()
        assert release.wait(5)
        return response(timestamps)

    captions.models.action = action
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(captions.run, state)
        try:
            assert entered.wait(2), "two caption workers did not enter"
            state["cancel"].set()
            time.sleep(.1)
            assert not future.done()
            assert len(captions.models.calls) == 2
        finally:
            release.set()
        with pytest.raises(ingestion.IngestionCancelled):
            future.result(5)
    assert captions.models.active == 0
    assert captions.publications == captions.cache_writes == []
    state["cancel"].clear()
    captions.models.action = response
    captions.run(state)
    assert len(captions.publications) == 20


@pytest.mark.parametrize("invalid", ["not-json", '{"frames": []}', '{"frames": [{"timestamp_ms": true}]}'])
def test_invalid_outputs_never_publish_or_cache(captions, invalid):
    captions.models.action = lambda timestamps: invalid
    with pytest.raises(ValueError):
        captions.run(captions.state(count=4))
    assert captions.publications == captions.audits == captions.cache_writes == []
    assert len(captions.models.calls) == 1


def test_legacy_cache_identity_is_reused_and_validated(captions):
    state = captions.state(count=4)
    key = "ingestion-responses/" + sha256_digest((state["scope"], captions.service.settings.vlm_model,
        "caption-v1", [(frame.pts, state["thumbnails"][frame.timestamp_ms].content_digest)
                       for frame in state["frames"]])).split(":")[1] + ".json"
    captions.objects.put(key, response([0, 100, 200, 300]).encode())
    captions.run(state)
    assert captions.models.calls == []
    assert len(captions.publications) == 4
    other = captions.state("corrupt", count=4)
    key = "ingestion-responses/" + sha256_digest((other["scope"], captions.service.settings.vlm_model,
        "caption-v1", [(frame.pts, other["thumbnails"][frame.timestamp_ms].content_digest)
                       for frame in other["frames"]])).split(":")[1] + ".json"
    captions.objects.put(key, b"invalid")
    with pytest.raises(ValueError):
        captions.run(other)
    assert captions.models.calls == []
    assert len(captions.publications) == 4


def test_caption_workers_propagate_telemetry_without_secrets(captions, tmp_path):
    telemetry = QueryTelemetry("caption-context", tmp_path / "diagnostics")
    with telemetry.activate():
        captions.run(captions.state(count=8))
    assert captions.models.contexts == [telemetry, telemetry]
    assert all(thread != captions.owners["a"] for thread in captions.models.threads)
    records = {item["name"]: item for item in telemetry.snapshot()["stages"]}
    assert records["model.vlm"]["count"] == 2
    assert "data:image" not in json.dumps(telemetry.snapshot())


@pytest.mark.parametrize("configured,workers,effective", [(8, 2, 2), (1, 8, 1), (8, 4, 4)])
def test_effective_caption_limit_respects_http_pool(captions, configured, workers, effective):
    settings = Settings(caption_concurrency=configured, max_workers=workers)
    service = ingestion.IngestionService(settings, captions.service.repository, captions.objects, captions.models)
    assert service.caption_concurrency == effective


def test_scheduler_accounts_for_caption_width_and_records_stages(real_ingestion, monkeypatch, tmp_path):
    service, repo, _, models, video, job, _, _ = real_ingestion
    original_chat, original_update = models.chat, repo.update_job
    stages, leases = [], []

    def chat(*args, **kwargs):
        with closing(repo.connection()) as connection:
            leases.append(connection.execute("SELECT sum(capacity) FROM scheduler_leases "
                "WHERE resource='vlm' AND release_reason IS NULL").fetchone()[0])
        return original_chat(*args, **kwargs)

    def update(job_id, **kwargs):
        if "stage" in kwargs:
            stages.append((kwargs["stage"], kwargs.get("progress")))
        return original_update(job_id, **kwargs)

    monkeypatch.setattr(models, "chat", chat)
    monkeypatch.setattr(repo, "update_job", update)
    telemetry = QueryTelemetry("ingestion-stages", tmp_path / "diagnostics")
    with telemetry.activate():
        assert service.analyze(video["id"], job["id"], Event())["status"] == "ready"
    assert leases and set(leases) == {2}
    assert stages[0] == ("waiting_resources", .05)
    assert ("preprocessing", .05) not in stages
    names = {item["name"] for item in telemetry.snapshot()["stages"]}
    assert {"ingestion.preparation", "ingestion.waiting_resources", "ingestion.preprocessing",
            "ingestion.captions", "ingestion.transcription", "ingestion.indexing",
            "model.vlm", "model.asr"} <= names


@pytest.mark.parametrize("when", ["before", "after"])
def test_cancellable_encoder_many_checks_before_and_after_batch(when):
    cancel, calls = Event(), []

    class Encoders:
        def encode_many(self, values, contract, *, role):
            calls.append((values, contract, role))
            cancel.set()
            return ((1., 0.), (0., 1.))

    if when == "before":
        cancel.set()
    adapter = ingestion._CancellableEncoder(Encoders(), cancel)
    with pytest.raises(ingestion.IngestionCancelled):
        adapter.encode_many((b"one", b"two"), "contract", role="evidence")
    assert len(calls) == (1 if when == "after" else 0)
    if calls:
        assert calls == [((b"one", b"two"), "contract", "evidence")]


@pytest.mark.parametrize("retryable", [True, False])
def test_cancellable_encoder_many_preserves_provider_retry_semantics(retryable):
    failure = ProviderError("timeout", retryable=retryable)

    class Encoders:
        def encode_many(self, values, contract, *, role):
            raise failure

    adapter = ingestion._CancellableEncoder(Encoders(), Event())
    with pytest.raises(ConnectionError if retryable else ProviderError) as caught:
        adapter.encode_many((b"one",), "contract", role="evidence")
    if retryable:
        assert caught.value.__cause__ is failure
        assert str(caught.value) == "embedding_provider_retryable"
    else:
        assert caught.value is failure


def test_cancel_after_embedding_batch_prevents_vectors_and_further_requests(real_ingestion, monkeypatch):
    from dataclasses import replace

    service, repo, _, models, video, job, client, _ = real_ingestion
    service.settings = replace(service.settings, embedding_batch_size=4)
    cancel, requests = Event(), []
    original = models.embed

    def embed(texts):
        requests.append(len(texts))
        result = original(texts)
        if len(texts) > 1:
            cancel.set()
        return result

    monkeypatch.setattr(models, "embed", embed)
    with pytest.raises(ingestion.IngestionCancelled):
        service.analyze(video["id"], job["id"], cancel)
    assert requests == [1, 4]  # Contract probe, then the first evidence chunk.
    assert client.rows == []
    with closing(repo.connection()) as connection:
        assert connection.execute("SELECT count(*) FROM base_index_revisions").fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM scheduler_leases "
            "WHERE release_reason IS NULL").fetchone()[0] == 0


def test_owner_publication_failure_drains_workers_and_preserves_cache(captions, monkeypatch):
    entered, release = Event(), Event()
    state = captions.state(count=8)

    def action(timestamps):
        if timestamps[0] == 400:
            entered.set()
            assert release.wait(5)
        else:
            assert entered.wait(5)
        return response(timestamps)

    def failed_publication(*args, **kwargs):
        raise RuntimeError("publication-failed")

    captions.models.action = action
    original = captions.service._evidence
    monkeypatch.setattr(captions.service, "_evidence", failed_publication)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(captions.run, state)
        try:
            assert entered.wait(3)
            time.sleep(.1)
            assert not future.done()
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="publication-failed"):
            future.result(5)
    assert captions.models.active == 0
    assert len(captions.cache_writes) == 2
    monkeypatch.setattr(captions.service, "_evidence", original)
    captions.run(state)
    assert len(captions.models.calls) == 2


def test_cancel_while_waiting_for_shared_slots_starts_no_requests(captions):
    entered, release, waiting = Event(), Event(), Event()
    first, second = captions.state("a", count=8), captions.state("b", count=8, start=10000)

    def action(timestamps):
        if captions.models.active == 2:
            entered.set()
        assert release.wait(5)
        return response(timestamps)

    def wait_for_slots():
        waiting.set()
        return captions.run(second)

    captions.models.action = action
    with ThreadPoolExecutor(max_workers=2) as pool:
        active = pool.submit(captions.run, first)
        try:
            assert entered.wait(3)
            blocked = pool.submit(wait_for_slots)
            assert waiting.wait(2)
            second["cancel"].set()
            with pytest.raises(ingestion.IngestionCancelled):
                blocked.result(2)
            assert sorted(captions.models.calls) == [0, 400]
        finally:
            release.set()
        active.result(5)


def test_caption_setting_preserves_persisted_scheduler_limits(real_ingestion, monkeypatch):
    from dataclasses import replace
    from xihevideo_causal_qa.batch.contracts import SchedulerLimits
    from xihevideo_causal_qa.batch.repository import BatchRepository

    old, repo, objects, models, video, job, _, _ = real_ingestion
    settings = replace(old.settings, max_workers=4, caption_concurrency=1)
    service = ingestion.IngestionService(settings, repo, objects, models)
    limits = SchedulerLimits(max_running=4, max_per_tenant=4, max_per_video=1,
        capacities={name: 4 for name in ("cpu", "io", "ffmpeg", "asr", "vlm")})
    with closing(repo.connection()) as connection:
        BatchRepository(connection, limits)
        before = connection.execute("SELECT payload FROM scheduler_config").fetchone()[0]
    original, reservations = models.chat, []

    def chat(*args, **kwargs):
        with closing(repo.connection()) as connection:
            reservations.append(connection.execute("SELECT sum(capacity) FROM scheduler_leases "
                "WHERE resource='vlm' AND release_reason IS NULL").fetchone()[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(models, "chat", chat)
    assert service.analyze(video["id"], job["id"], Event())["status"] == "ready"
    assert reservations and set(reservations) == {1}
    with closing(repo.connection()) as connection:
        assert connection.execute("SELECT payload FROM scheduler_config").fetchone()[0] == before
