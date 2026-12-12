import importlib
import json
import subprocess
import hashlib
import time
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest


def ingestion_module():
    return importlib.import_module("xihevideo_causal_qa.app.ingestion")


def test_caption_validation_requires_exact_frame_bindings_and_structured_lists():
    validate = ingestion_module().validate_captions
    valid = {"frames": [{"timestamp_ms": 25, "caption": "A person walks.",
                         "actions": ["walking"], "objects": ["person"]}]}
    assert validate(json.dumps(valid), [25])[0]["caption"] == "A person walks."
    for invalid in (
        {"frames": []},
        {"frames": [{**valid["frames"][0], "timestamp_ms": 0}]},
        {"frames": [{**valid["frames"][0], "actions": "walking"}]},
        {"frames": [valid["frames"][0], valid["frames"][0]]},
        {"frames": [{**valid["frames"][0], "caption": ""}]},
    ):
        with pytest.raises(ValueError):
            validate(json.dumps(invalid), [25])


def test_pre_cancel_never_reads_video_or_calls_models():
    module = ingestion_module()
    event = Event()
    event.set()
    with pytest.raises(module.IngestionCancelled):
        module.IngestionService(None, None, None, None).analyze("video", "job", event)


def test_real_probe_preserves_packet_pts_and_media_revision(tmp_path):
    from xihevideo_causal_qa.app.settings import Settings
    from xihevideo_causal_qa.media.ffprobe_timestamps import iter_packet_timestamps, probe_media

    adapter = importlib.import_module("xihevideo_causal_qa.app.preprocessing_adapter")
    path = tmp_path / "real.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=64x48:rate=10:duration=1", "-c:v", "mpeg4",
                    "-y", str(path)], check=True, capture_output=True, timeout=30)
    runner = adapter.ProbeRunner(Settings(data_dir=tmp_path), Event())
    probe = probe_media(str(path), runner)
    packets = tuple(iter_packet_timestamps(str(path), "v:0", runner))
    assert probe.primary_video_stream.time_base != ""
    assert len(packets) == 10
    assert all(item.duration_pts and item.pts >= 0 for item in packets)


def test_asr_validation_does_not_invent_segment_timing():
    normalize = ingestion_module().transcript_segments
    assert normalize({"text": "hello"}, 2000) == [(0, 2000, "hello", "coarse")]
    assert normalize({"segments": [{"start": .2, "end": .5, "text": "hello"}]}, 2000) == [
        (200, 500, "hello", "model_timestamp")]
    for value in ({"segments": [{"start": -1, "end": 1, "text": "bad"}]},
                  {"segments": [{"start": 0, "end": 3, "text": "bad"}]},
                  {"segments": [{"start": 0, "end": 0, "text": "bad"}]}):
        with pytest.raises(ValueError):
            normalize(value, 2000)


@pytest.fixture
def real_ingestion(tmp_path, monkeypatch):
    import httpx
    from xihevideo_causal_qa.app import indexing
    from xihevideo_causal_qa.app.providers import ModelClient
    from xihevideo_causal_qa.app.repository import AppRepository
    from xihevideo_causal_qa.app.settings import Settings
    from xihevideo_causal_qa.retrieval.milvus_store import MilvusStore
    from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore
    from tests.indexing.vector_support import FakeMilvusClient

    source = tmp_path / "source.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    "testsrc2=size=96x64:rate=10:duration=4.2", "-f", "lavfi", "-i",
                    "sine=frequency=440:duration=4.2", "-c:v", "mpeg4", "-c:a", "aac",
                    "-shortest", "-y", str(source)], check=True, capture_output=True, timeout=30)
    settings = Settings(data_dir=tmp_path, model_base_url="http://model.invalid", timeout=10)
    repository = AppRepository(tmp_path / "application.sqlite")
    objects = FileSystemObjectStore(tmp_path / "objects")
    data = source.read_bytes()
    objects.put("videos/source.mp4", data)
    video = repository.create_video(name="source.mp4", storage_key="videos/source.mp4",
        checksum="sha256:" + hashlib.sha256(data).hexdigest(), size_bytes=len(data))
    job = repository.create_job(video_id=video["id"], kind="analysis")
    calls = []

    def endpoint(request):
        calls.append(request.url.path)
        if request.url.path == "/chat/completions":
            payload = json.loads(request.content)
            content = payload["messages"][0]["content"]
            timestamps = [int(item["text"].split("=")[1]) for item in content
                          if item["type"] == "text" and item["text"].startswith("timestamp_ms=")]
            assert len([item for item in content if item["type"] == "image_url"]) == len(timestamps)
            frames = [{"timestamp_ms": stamp, "caption": f"Visible moving pattern at {stamp}.",
                       "actions": ["moving pattern"], "objects": ["pattern"]} for stamp in timestamps]
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"frames": frames})}}]})
        if request.url.path == "/audio/transcriptions":
            return httpx.Response(200, json={"text": "A tone.", "segments": [{"start": .1, "end": .5, "text": "A tone."}]})
        if request.url.path == "/embeddings":
            payload = json.loads(request.content)
            assert all(isinstance(text, str) and not text.startswith("{") for text in payload["input"])
            return httpx.Response(200, json={"data": [{"index": index, "embedding": [1., .5, .25]}
                for index, _ in enumerate(payload["input"])]})
        raise AssertionError(request.url.path)

    def asr_endpoint(url, headers, pcm):
        assert pcm and len(pcm) <= 64 * 1024 * 1024
        calls.append("asr")
        return {"text": "A tone.", "segments": [{"start": .1, "end": .5, "text": "A tone."}]}

    models = ModelClient(settings, transport=httpx.MockTransport(endpoint), asr_transport=asr_endpoint)
    client = FakeMilvusClient()
    client.close_count = 0
    def close_client():
        client.close_count += 1
    client.close = close_client
    monkeypatch.setattr(indexing, "create_vector_store", lambda settings: MilvusStore(client=client))
    service = ingestion_module().IngestionService(settings, repository, objects, models)
    yield service, repository, objects, models, video, job, client, calls
    models.close()


def test_real_media_core_persistence_index_publication_and_replay(real_ingestion):
    service, repo, objects, models, video, job, client, calls = real_ingestion
    result = service.analyze(video["id"], job["id"], Event())
    assert result["status"] == "ready"
    assert result["metadata"]["coverage_status"] == "partial"
    assert result["metadata"]["frame_strategy"] == "fps_change"
    assert result["metadata"]["frame_count"] == 13
    assert len(result["evidence"]) == 14
    repo.finish_job(job["id"], status="completed", video_values={key: result[key] for key in
        ("status", "duration_ms", "revision_id", "metadata")}, evidence=result["evidence"])
    with closing(repo.connection()) as conn:
        assert conn.execute("SELECT count(*) FROM evidence_spans").fetchone()[0] == 14
        assert conn.execute("SELECT count(*) FROM action_observations WHERE status='unresolved'").fetchone()[0] == 13
        assert conn.execute("SELECT count(*) FROM event_occurrences").fetchone()[0] == 0
        work = conn.execute("SELECT status FROM scheduler_work").fetchall()
        assert len(work) == 4 and all(row[0] == "succeeded" for row in work)
        assert conn.execute("SELECT count(*) FROM scheduler_leases WHERE release_reason IS NULL").fetchone()[0] == 0
    assert len(client.rows) == 14
    assert client.close_count >= 2
    assert result["metadata"]["media_revision_publishable"] is True
    assert all(row["id"] == row["evidence_id"] for row in
               ({"id": item["id"], "evidence_id": indexed["evidence_id"]}
                for item in result["evidence"] for indexed in client.rows if indexed["evidence_id"] == item["id"]))
    before = calls.count("/chat/completions")
    next_job = repo.create_job(video_id=video["id"], kind="analysis")
    replay = service.analyze(video["id"], next_job["id"], Event())
    assert [row["id"] for row in replay["evidence"]] == [row["id"] for row in result["evidence"]]
    assert replay["metadata"]["base_index_revision"] != result["metadata"]["base_index_revision"]
    assert calls.count("/chat/completions") == before


def test_curvestream_can_be_selected_for_production_ingestion(real_ingestion):
    from dataclasses import replace

    service, _, _, _, video, job, _, _ = real_ingestion
    service.settings = replace(service.settings, frame_sampling_method="curvestream")

    result = service.analyze(video["id"], job["id"], Event())

    assert result["status"] == "ready"
    assert result["metadata"]["frame_strategy"] == "curvestream"
    assert result["metadata"]["frame_count"] > 0


def test_reanalysis_replaces_adaptive_index_with_full_span_base_samples(real_ingestion):
    from dataclasses import replace
    from xihevideo_causal_qa.services.revision_contracts import ScopeContext
    from xihevideo_causal_qa.storage.index_repository import IndexRepository

    service, repo, _, _, video, job, _, _ = real_ingestion
    service.settings = replace(service.settings, frame_sampling_method="curvestream")
    adaptive = service.analyze(video["id"], job["id"], Event())
    repo.finish_job(job["id"], status="completed", video_values={key: adaptive[key] for key in
        ("status", "duration_ms", "revision_id", "metadata")}, evidence=adaptive["evidence"])
    historical_query = repo.create_query(video_id=video["id"], question="An earlier question")
    repo.update_query(historical_query["id"], status="completed", answer="An earlier answer")

    service.settings = replace(service.settings, frame_sampling_method="fps_change")
    new_job = repo.create_job(video_id=video["id"], kind="analysis")
    result = service.analyze(video["id"], new_job["id"], Event())
    repo.finish_job(new_job["id"], status="completed", video_values={key: result[key] for key in
        ("status", "duration_ms", "revision_id", "metadata")}, evidence=result["evidence"])

    assert result["revision_id"] == adaptive["revision_id"]
    assert result["metadata"]["frame_strategy"] == "fps_change"
    assert result["metadata"]["frame_count"] == 13
    visual = sorted((row for row in repo.list_evidence(video["id"]) if row["modality"] == "vlm"),
                    key=lambda row: row["start_ms"])
    assert len(visual) == 13
    assert visual[0]["start_ms"] == 0
    assert result["duration_ms"] - visual[-1]["start_ms"] <= 334
    # The fixture is 10 FPS: actual source frames quantize 3 FPS buckets to
    # 300/400 ms spacing instead of inventing intermediate source timestamps.
    assert max(b["start_ms"] - a["start_ms"] for a, b in zip(visual, visual[1:])) <= 400
    assert repo.get_query(historical_query["id"])["answer"] == "An earlier answer"
    scope = ScopeContext(**result["metadata"]["scope"])
    with closing(repo.connection()) as connection:
        active = IndexRepository(connection).get_active(scope)
        assert active.base_index_revision == result["metadata"]["base_index_revision"]
        assert active.base_index_revision != adaptive["metadata"]["base_index_revision"]


def test_provider_retry_runs_under_scheduler_reservation(real_ingestion, monkeypatch):
    from xihevideo_causal_qa.app.providers import ProviderError
    service, repo, _, models, video, job, _, _ = real_ingestion
    original = models.chat
    attempts = []

    def chat(*args, **kwargs):
        with closing(repo.connection()) as conn:
            assert conn.execute("SELECT count(*) FROM scheduler_leases WHERE resource='vlm' AND release_reason IS NULL").fetchone()[0] == 1
        attempts.append(1)
        if len(attempts) == 1:
            raise ProviderError("timeout", retryable=True)
        return original(*args, **kwargs)

    monkeypatch.setattr(models, "chat", chat)
    result = service.analyze(video["id"], job["id"], Event())
    assert result["status"] == "ready" and len(attempts) == 5
    with closing(repo.connection()) as conn:
        assert conn.execute("SELECT max(attempt) FROM scheduler_work").fetchone()[0] == 2


def test_cancel_drains_provider_before_releasing_reservation(real_ingestion, monkeypatch):
    service, repo, _, models, video, job, _, _ = real_ingestion
    original = models.chat
    entered, release, cancel = Event(), Event(), Event()

    def chat(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)

    monkeypatch.setattr(models, "chat", chat)
    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(service.analyze, video["id"], job["id"], cancel)
        try:
            assert entered.wait(15)
            cancel.set()
            time.sleep(.2)
            assert not running.done()
            with closing(repo.connection()) as conn:
                assert conn.execute("SELECT count(*) FROM scheduler_leases WHERE resource='vlm' AND release_reason IS NULL").fetchone()[0] == 1
        finally:
            release.set()
        with pytest.raises(ingestion_module().IngestionCancelled):
            running.result(timeout=15)
    with closing(repo.connection()) as conn:
        assert conn.execute("SELECT count(*) FROM scheduler_leases WHERE release_reason IS NULL").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM base_index_revisions").fetchone()[0] == 0


def test_scheduler_failure_does_not_become_user_cancellation(real_ingestion, monkeypatch):
    import sqlite3
    from xihevideo_causal_qa.batch.repository import BatchRepository
    from xihevideo_causal_qa.batch.retry import WorkFailure

    service, _, _, models, video, job, _, _ = real_ingestion
    entered, fault, release, cancelled = Event(), Event(), Event(), Event()
    original_chat = models.chat
    original_check = BatchRepository.is_cancel_requested

    def chat(*args, **kwargs):
        entered.set()
        assert release.wait(15)
        return original_chat(*args, **kwargs)

    def check(repository, claim):
        if entered.is_set() and not fault.is_set():
            fault.set()
            raise sqlite3.OperationalError("scheduler connection unavailable")
        return original_check(repository, claim)

    monkeypatch.setattr(models, "chat", chat)
    monkeypatch.setattr(BatchRepository, "is_cancel_requested", check)
    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(service.analyze, video["id"], job["id"], cancelled)
        try:
            assert fault.wait(15)
        finally:
            release.set()
        with pytest.raises(WorkFailure):
            running.result(timeout=15)
    assert not cancelled.is_set()


def test_unavailable_optional_asr_keeps_visual_evidence_with_explicit_gap(real_ingestion, monkeypatch):
    from xihevideo_causal_qa.app.providers import ProviderError
    service, repo, _, models, video, job, client, _ = real_ingestion

    def unavailable(_):
        raise ProviderError("http_error", status_code=501, retryable=True)

    monkeypatch.setattr(models, "transcribe", unavailable)
    result = service.analyze(video["id"], job["id"], Event())
    assert result["status"] == "ready"
    assert result["metadata"]["readiness"] == "ready_with_gaps"
    assert "asr_unavailable" in result["metadata"]["gaps"]
    assert result["metadata"]["modalities"]["asr"]["status"] == "unavailable"
    assert all(row["modality"] == "vlm" for row in result["evidence"])
    assert len(client.rows) == 13


@pytest.mark.parametrize("failure_count", [1, 3])
def test_optional_asr_retries_then_degrades_only_when_exhausted(real_ingestion, monkeypatch, failure_count):
    from xihevideo_causal_qa.app.providers import ProviderError
    service, repo, _, models, video, job, client, _ = real_ingestion
    original = models.transcribe
    attempts = []

    def transcribe(path):
        with closing(repo.connection()) as conn:
            assert conn.execute("SELECT count(*) FROM scheduler_leases WHERE resource='asr' "
                                "AND release_reason IS NULL").fetchone()[0] == 1
        attempts.append(1)
        if len(attempts) <= failure_count:
            raise ProviderError("timeout", retryable=True)
        return original(path)

    monkeypatch.setattr(models, "transcribe", transcribe)
    result = service.analyze(video["id"], job["id"], Event())
    assert result["status"] == "ready"
    assert len(attempts) == min(failure_count + 1, 3)
    if failure_count == 3:
        assert "asr_unavailable" in result["metadata"]["gaps"]
        assert result["metadata"]["modalities"]["asr"]["error_code"] == "timeout"
        assert all(row["modality"] == "vlm" for row in result["evidence"])
        assert len(client.rows) == 13
    else:
        assert "asr_unavailable" not in result["metadata"]["gaps"]
        assert result["metadata"]["modalities"]["asr"]["status"] == "available"
        assert any(row["modality"] == "asr" for row in result["evidence"])
    with closing(repo.connection()) as conn:
        rows = conn.execute("SELECT payload,attempt,status FROM scheduler_work").fetchall()
        row = next(row for row in rows if json.loads(row[0])["stage"] == "transcription")
        assert tuple(row[1:]) == (len(attempts), "succeeded")
        assert conn.execute("SELECT count(*) FROM scheduler_leases WHERE release_reason IS NULL").fetchone()[0] == 0


@pytest.mark.parametrize("failure_point", ["before_media", "after_media", "cancelled", "stale", "paused"])
def test_publication_recovery_requires_both_active_pointers(real_ingestion, monkeypatch, failure_point):
    from xihevideo_causal_qa.batch.publication import reconcile_publications
    from xihevideo_causal_qa.batch.repository import BatchRepository
    from xihevideo_causal_qa.batch.contracts import SchedulerLimits
    from xihevideo_causal_qa.rollout.repository import RolloutRepository

    module = ingestion_module()
    service, repo, _, _, video, job, client, _ = real_ingestion
    original_init = module._PublicationBridge.__init__
    original_publish = module.RevisionService.publish_if_ready
    captured = []
    cancel = Event()

    def capture(bridge, *args):
        original_init(bridge, *args)
        captured.append(bridge)

    def interrupt(revisions, *args):
        if failure_point != "before_media":
            original_publish(revisions, *args)
        raise ConnectionError("media_activation_response_lost")

    monkeypatch.setattr(module._PublicationBridge, "__init__", capture)
    monkeypatch.setattr(module.RevisionService, "publish_if_ready", interrupt)
    with pytest.raises(Exception, match="ingestion_publication_failed"):
        service.analyze(video["id"], job["id"], cancel)
    bridge = captured[0]
    scope = bridge.state["scope"]
    with closing(repo.connection()) as conn:
        media = service._media_repository(conn)
        assert media.get_revision_metadata(scope.revision_id).status.value == (
            "staged" if failure_point == "before_media" else "active")
        if failure_point == "stale":
            media.mark_revision_stale(scope.revision_id, "source_changed", marked_at=module._now())
        if failure_point == "paused":
            RolloutRepository(conn).pause(scope, operation_id="recovery-pause", reason="operator_pause",
                                          generation=bridge.state["generation"])
    if failure_point == "cancelled":
        cancel.set()
    workers = max(1, service.settings.max_workers)
    limits = SchedulerLimits(max_running=workers, max_per_tenant=workers, max_per_video=1,
                             capacities={name: workers for name in ("cpu", "io", "ffmpeg", "asr", "vlm")})
    before_close = client.close_count
    with closing(repo.connection()) as conn:
        batch = BatchRepository(conn, limits)
        for _ in range(2):
            recovered = reconcile_publications(batch, "ingest-" + job["id"], bridge)
            assert recovered.publication_states == (("published",) if failure_point == "after_media"
                                                    else ("manual_reconcile",))
        assert conn.execute("SELECT count(*) FROM index_publication_history").fetchone()[0] == 1
        assert conn.execute("SELECT count(*) FROM media_revision_publications").fetchone()[0] == (
            0 if failure_point == "before_media" else 1)
    assert bridge.state["result"]["metadata"]["media_revision_publishable"] is (failure_point == "after_media")
    if failure_point != "cancelled":
        assert client.close_count > before_close


def test_rollout_pause_blocks_publication_after_all_work_commits(real_ingestion, monkeypatch):
    from xihevideo_causal_qa.rollout.repository import RolloutRepository
    service, repo, _, _, video, job, client, _ = real_ingestion
    original = service._index

    def pause_after_index(state):
        result = original(state)
        with closing(repo.connection()) as conn:
            RolloutRepository(conn).pause(state["scope"], operation_id="test-pause", reason="operator_pause",
                                          generation=state["generation"])
        return result

    monkeypatch.setattr(service, "_index", pause_after_index)
    with pytest.raises(Exception, match="ingestion_publication_failed"):
        service.analyze(video["id"], job["id"], Event())
    with closing(repo.connection()) as conn:
        assert conn.execute("SELECT count(*) FROM scheduler_work WHERE status='succeeded'").fetchone()[0] == 4
        assert conn.execute("SELECT count(*) FROM active_index_revisions").fetchone()[0] == 0
    assert client.close_count >= 2


def test_pause_after_publication_intent_is_checked_inside_cas(real_ingestion, monkeypatch):
    from xihevideo_causal_qa.rollout.repository import RolloutRepository
    service, repo, _, _, video, job, client, _ = real_ingestion
    original = RolloutRepository.checkpoint

    def checkpoint(rollout, scope, key, step, payload):
        result = original(rollout, scope, key, step, payload)
        if step == "batch_index_intent":
            original(rollout, scope, "race-pause", "paused", {"generation": payload["identity"]["generation"]})
        return result

    monkeypatch.setattr(RolloutRepository, "checkpoint", checkpoint)
    with pytest.raises(Exception, match="ingestion_publication_failed"):
        service.analyze(video["id"], job["id"], Event())
    with closing(repo.connection()) as conn:
        assert conn.execute("SELECT count(*) FROM active_index_revisions").fetchone()[0] == 0
    assert client.close_count >= 2


def test_stale_source_cannot_publish_visual_ready(real_ingestion, monkeypatch):
    service, repo, _, _, video, job, _, _ = real_ingestion
    original = service._index

    def make_stale(state):
        result = original(state)
        with closing(repo.connection()) as conn:
            service._media_repository(conn).mark_revision_stale(
                state["scope"].revision_id, "source_changed", marked_at=ingestion_module()._now())
        return result

    monkeypatch.setattr(service, "_index", make_stale)
    with pytest.raises(Exception, match="ingestion_publication_failed"):
        service.analyze(video["id"], job["id"], Event())
    with closing(repo.connection()) as conn:
        assert conn.execute("SELECT count(*) FROM active_index_revisions").fetchone()[0] == 0


def test_cancel_during_embedding_starts_no_more_provider_calls(real_ingestion, monkeypatch):
    service, repo, _, models, video, job, client, _ = real_ingestion
    original = models.embed
    cancel, calls = Event(), []

    def embed(texts):
        calls.append(texts)
        result = original(texts)
        if len(calls) == 2:
            cancel.set()
        return result

    monkeypatch.setattr(models, "embed", embed)
    with pytest.raises(ingestion_module().IngestionCancelled):
        service.analyze(video["id"], job["id"], cancel)
    assert len(calls) == 2
    assert client.close_count >= 1
    with closing(repo.connection()) as conn:
        assert conn.execute("SELECT count(*) FROM active_index_revisions").fetchone()[0] == 0


def test_transient_embedding_failure_is_retried_by_scheduler(real_ingestion, monkeypatch):
    from xihevideo_causal_qa.app.providers import ProviderError
    service, repo, _, models, video, job, client, _ = real_ingestion
    original = models.embed
    attempts = []

    def embed(texts):
        attempts.append(texts)
        if len(attempts) == 2:
            raise ProviderError("timeout", retryable=True)
        return original(texts)

    monkeypatch.setattr(models, "embed", embed)
    result = service.analyze(video["id"], job["id"], Event())
    assert result["status"] == "ready"
    with closing(repo.connection()) as conn:
        assert conn.execute("SELECT max(attempt) FROM scheduler_work").fetchone()[0] == 2
    assert client.close_count >= 3


def test_real_nonzero_start_pts_remain_observed_and_normalized(tmp_path):
    from xihevideo_causal_qa.app.settings import Settings
    from xihevideo_causal_qa.media.ffprobe_timestamps import iter_packet_timestamps, probe_media
    from xihevideo_causal_qa.media.pts_mapping import build_pts_mapping
    from xihevideo_causal_qa.services.revision_contracts import OriginalVideoRevision, ProcessingPolicySnapshot
    from fractions import Fraction

    adapter = importlib.import_module("xihevideo_causal_qa.app.preprocessing_adapter")
    source = tmp_path / "offset.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x48:rate=10:duration=1",
                    "-vf", "setpts=PTS+2/TB", "-c:v", "mpeg4", "-y", str(source)],
                    check=True, capture_output=True, timeout=30)
    settings = Settings(data_dir=tmp_path)
    assert probe_media(str(source), adapter.ProbeRunner(settings)).duration_seconds == 1
    revision = OriginalVideoRevision("revision", "video", "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest(),
                                     "fingerprint", "timeline", ("observed-source",))
    policy = ProcessingPolicySnapshot.freeze({"frame_sampling_method": "fps_change", "mapping_max_error_ms": 2})
    packets = tuple(iter_packet_timestamps(str(source), "v:0", adapter.ProbeRunner(settings)))
    origin = min(item.pts * Fraction(item.time_base) * 1000 for item in packets)
    assert origin == 2000
    mapping = build_pts_mapping(packets, revision, policy=policy, source_origin_ms=origin, timestamp_order="decode")
    decoder = adapter.PreprocessingAdapter(settings, source, tmp_path / "frames", 1000, mapping, packets, Event())
    frames = decoder.extract()
    assert frames[0].timestamp_ms == 0
    assert frames[0].pts == min(packet.pts for packet in packets) > 0


@pytest.mark.parametrize('rate,duration,origin', [(30, 2, 0), (10, 6, 0), (10, 2, 2),
                                                (10, 41, 0), (2, 2, 0)])
def test_preprocessing_default_extracts_three_frames_per_second(tmp_path, rate, duration, origin):
    import math
    from fractions import Fraction
    from xihevideo_causal_qa.app.settings import Settings
    from xihevideo_causal_qa.media.ffprobe_timestamps import iter_packet_timestamps
    from xihevideo_causal_qa.media.pts_mapping import build_pts_mapping
    from xihevideo_causal_qa.services.revision_contracts import OriginalVideoRevision, ProcessingPolicySnapshot

    adapter = importlib.import_module("xihevideo_causal_qa.app.preprocessing_adapter")
    source = tmp_path / "three-fps.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                    f"testsrc2=size=64x48:rate={rate}:duration={duration}",
                    "-vf", f"setpts=PTS+{origin}/TB", "-c:v", "mpeg4",
                    "-y", str(source)], check=True, capture_output=True, timeout=30)
    settings = Settings(data_dir=tmp_path)
    runner = adapter.ProbeRunner(settings, Event())
    packets = tuple(iter_packet_timestamps(str(source), "v:0", runner))
    revision = OriginalVideoRevision("revision", "video",
        "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest(), "fingerprint", "timeline", ("test",))
    policy = ProcessingPolicySnapshot.freeze(
        {"frame_sampling_method": "fps_change", "mapping_max_error_ms": 2})
    origin = min(item.pts * Fraction(item.time_base) * 1000 for item in packets)
    mapping = build_pts_mapping(packets, revision, policy=policy, source_origin_ms=origin,
                                timestamp_order="decode")
    decoder = adapter.PreprocessingAdapter(settings, source, tmp_path / "frames", duration * 1000,
                                           mapping, packets, Event())

    frames = decoder.extract()

    expected = ([math.ceil(Fraction(math.ceil(Fraction(index * rate, 3)) * 1000, rate))
                 for index in range(duration * 3)] if rate >= 3 else
                [index * 1000 // rate for index in range(duration * rate)])
    assert [frame.timestamp_ms for frame in frames] == expected
    assert len({frame.pts for frame in frames}) == len(frames)
