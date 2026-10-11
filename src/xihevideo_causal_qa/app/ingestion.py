"""Durable ingestion through the existing media, evidence and vector services."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import tempfile
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from threading import Event

from xihevideo_causal_qa.app.indexing import build_index_runtime
from xihevideo_causal_qa.app.media import MediaProcessor
from xihevideo_causal_qa.app.providers import ProviderError
from xihevideo_causal_qa.app.preprocessing_adapter import (
    IngestionCancelled, PreprocessingAdapter, ProbeRunner, check_cancel, source_mapping,
)
from xihevideo_causal_qa.batch.checkpoint import StageResult
from xihevideo_causal_qa.batch.contracts import BatchRequest, PublicationRequest, SchedulerLimits, WorkItem
from xihevideo_causal_qa.batch.repository import BatchRepository
from xihevideo_causal_qa.batch.retry import WorkFailure
from xihevideo_causal_qa.batch.scheduler import VideoBatchScheduler
from xihevideo_causal_qa.contracts import canonical_json, sha256_digest
from xihevideo_causal_qa.events.observation import (
    ActionObservation, EvidenceArtifact, EvidenceSpan, ObservationContext,
)
from xihevideo_causal_qa.media.ffprobe_timestamps import probe_media
from xihevideo_causal_qa.media.timeline import AnalysisWindowMapping, LocalTimeSpan, TimelineContext
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.rollout.repository import RolloutRepository, scope_key
from xihevideo_causal_qa.services.batch_service import IndexPublicationPort
from xihevideo_causal_qa.services.media_fingerprint import compute_source_checksum
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan, ProcessingPolicySnapshot, ScopeContext, TimeBasis
from xihevideo_causal_qa.services.revision_service import MediaRevisionKey, RevisionService
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactKind, ArtifactRef
from xihevideo_causal_qa.storage.filesystem_store import FileSystemArtifactStore
from xihevideo_causal_qa.storage.index_repository import IndexRepository
from xihevideo_causal_qa.storage.media_repository import MediaRepository
from xihevideo_causal_qa.storage.occurrence_repository import OccurrenceRepository
from xihevideo_causal_qa.workers.video_worker import StageHandler, VideoWorker


def _now():
    return datetime.now(timezone.utc)


def _digest(payload):
    return "sha256:" + hashlib.sha256(payload).hexdigest()


class _IngestionCancellation:
    """Stop an internal stage without changing the caller's cancellation intent."""

    def __init__(self, requested):
        self.requested = requested
        self.stopped = Event()

    @property
    def user_cancelled(self):
        return self.requested is not None and self.requested.is_set()

    def is_set(self):
        return self.user_cancelled or self.stopped.is_set()

    def set(self):
        self.stopped.set()

    def clear(self):
        self.stopped.clear()


def validate_captions(content, timestamps):
    if not isinstance(content, str) or len(content) > 128_000:
        raise ValueError("caption_response_invalid")
    try:
        payload = json.loads(content)
        frames = payload["frames"]
    except (ValueError, KeyError, TypeError):
        raise ValueError("caption_response_invalid") from None
    if not isinstance(frames, list) or len(frames) != len(timestamps):
        raise ValueError("caption_frame_count_mismatch")
    result = {}
    for item in frames:
        if not isinstance(item, dict):
            raise ValueError("caption_frame_invalid")
        timestamp = item.get("timestamp_ms")
        if type(timestamp) is not int or timestamp not in timestamps or timestamp in result:
            raise ValueError("caption_frame_timestamp_invalid")
        caption = item.get("caption")
        if not isinstance(caption, str) or not 1 <= len(caption.strip()) <= 4000:
            raise ValueError("caption_text_invalid")
        for field in ("actions", "objects"):
            values = item.get(field)
            if not isinstance(values, list) or len(values) > 32 or any(
                    not isinstance(value, str) or not 1 <= len(value.strip()) <= 200 for value in values):
                raise ValueError("caption_structure_invalid")
        result[timestamp] = {"timestamp_ms": timestamp, "caption": caption.strip(),
                             "actions": list(dict.fromkeys(item["actions"])),
                             "objects": list(dict.fromkeys(item["objects"]))}
    return [result[timestamp] for timestamp in timestamps]


def transcript_segments(payload, duration_ms):
    if not isinstance(payload, dict):
        raise ValueError("asr_response_invalid")
    items = payload.get("segments")
    if items is None or items == []:
        text = payload.get("text")
        if not isinstance(text, str) or len(text) > 200_000:
            raise ValueError("asr_text_invalid")
        return [(0, duration_ms, text.strip(), "coarse")] if text.strip() else []
    if not isinstance(items, list) or len(items) > 5000:
        raise ValueError("asr_segments_invalid")
    result = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("asr_segment_invalid")
        start, end, text = item.get("start"), item.get("end"), item.get("text")
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in (start, end)):
            raise ValueError("asr_timestamp_invalid")
        start, end = round(start * 1000), round(end * 1000)
        if not 0 <= start < end <= duration_ms or not isinstance(text, str) or len(text) > 20_000:
            raise ValueError("asr_segment_invalid")
        if text.strip():
            result.append((start, end, text.strip(), "model_timestamp"))
    return result


class _PublicationRepository(IndexRepository):
    """Check cancellation and the shared rollout fence under the index CAS lock."""
    def __init__(self, connection, event, intent_key):
        super().__init__(connection)
        self.event, self.intent_key = event, intent_key

    def _guard(self, scope):
        check_cancel(self.event)
        rollout = RolloutRepository(self.connection)
        if rollout.is_paused(scope, include_pending=False):
            raise ContractError(ErrorCode.CAS_CONFLICT, "ingestion_publication_paused")
        intents = self.connection.execute(
            "SELECT checkpoint_key,step FROM release_checkpoints WHERE scope_key=? "
            "AND step IN ('publish_intent','rollback_intent','batch_index_intent')", (scope_key(scope),))
        for key, step in intents:
            if key == self.intent_key:
                continue
            result = rollout.read_checkpoint(scope, key.removesuffix(":intent") + ":result")
            resolved = (result is not None and type(result.get("published")) is bool
                        if step == "batch_index_intent" else
                        result is not None and result.get("status") == (
                            "published" if step == "publish_intent" else "restored"))
            if not resolved:
                raise ContractError(ErrorCode.CAS_CONFLICT, "ingestion_publication_fenced")

    def publish(self, candidate, expected_active, validate):
        def guarded(current, target):
            self._guard(target.scope)
            result = validate(current, target)
            self._guard(target.scope)
            return result
        return super().publish(candidate, expected_active, guarded)


class _CancellableEncoder:
    def __init__(self, encoders, event):
        self.encoders, self.event = encoders, event

    def encode(self, *args, **kwargs):
        check_cancel(self.event)
        try:
            result = self.encoders.encode(*args, **kwargs)
        except ProviderError as exc:
            if exc.retryable:
                raise ConnectionError("embedding_provider_retryable") from exc
            raise
        check_cancel(self.event)
        return result


class _PublicationBridge:
    def __init__(self, service, state):
        self.service, self.state = service, state

    def publish_revision_cas(self, request, readiness, *, idempotency_key):
        try:
            return self._publish(request, readiness, idempotency_key=idempotency_key)
        except Exception as exc:
            self.state.setdefault("errors", {})["publication"] = exc
            raise

    def _publish(self, request, readiness, *, idempotency_key):
        service, state = self.service, self.state
        check_cancel(state["cancel"])
        with closing(service.repository.connection()) as connection:
            media = service._media_repository(connection)
            revisions = RevisionService(media, policy_snapshot=state["policy"],
                probe_runner=ProbeRunner(service.settings, state["cancel"]), clock=_now)
            revisions.get_revision(request.scope)
            if media.get_revision_metadata(request.scope.revision_id).status.value not in {"staged", "active"}:
                raise WorkFailure("source_revision_stale")
            media_readiness = revisions.validate_media_revision(request.scope.revision_id)
            if not media_readiness.publishable:
                raise ContractError(ErrorCode.REVISION_NOT_READY, "source_revision_not_ready",
                                    details={"reasons": media_readiness.failure_reasons})
            runtime, _ = build_index_runtime(connection, service.objects, service.models, service.settings,
                                             contract=state["contract"])
            try:
                own_key = "batch-index:" + sha256_digest(idempotency_key).split(":")[1] + ":intent"
                runtime.repository = _PublicationRepository(connection, state["cancel"], own_key)
                outcome = IndexPublicationPort(runtime).publish_revision_cas(
                    request, readiness, idempotency_key=idempotency_key)
                if outcome.published:
                    check_cancel(state["cancel"])
                    published = revisions.publish_if_ready(request.scope.revision_id,
                        media.active_revision_for(request.scope.revision_id))
                    if not published.published:
                        raise WorkFailure("media_publish_conflict", retryable=True)
                    if not self._confirm_activation(connection, request, own_key):
                        raise WorkFailure("ingestion_activation_incomplete", retryable=True)
                return outcome
            finally:
                runtime.store.client.close()

    def _confirm_activation(self, connection, request, intent_key):
        service, state = self.service, self.state
        media = service._media_repository(connection)
        revisions = RevisionService(media, policy_snapshot=state["policy"],
            probe_runner=ProbeRunner(service.settings, state["cancel"]), clock=_now)
        index = _PublicationRepository(connection, state["cancel"], intent_key)
        # A historical index receipt cannot certify the media pointer. Check
        # both current pointers under the shared metadata write lock.
        with RolloutRepository(connection).transaction():
            index._guard(request.scope)
            generation = index.get_generation(request.generation)
            active = index.get_active(request.scope)
            if (active is None or active.base_index_revision != generation.base_index_revision
                    or active.index_generations != (request.generation,)
                    or media.active_revision_for(request.scope.revision_id) != request.scope.revision_id
                    or media.get_revision_metadata(request.scope.revision_id).status.value != "active"):
                return False
            revisions.get_revision(request.scope)
            if not revisions.validate_media_revision(request.scope.revision_id).publishable:
                return False
            check_cancel(state["cancel"])
            if "result" in state:
                state["result"]["metadata"]["media_revision_publishable"] = True
            return True

    def resolve_publication(self, request, *, idempotency_key):
        service, state = self.service, self.state
        check_cancel(state["cancel"])
        with closing(service.repository.connection()) as connection:
            runtime, _ = build_index_runtime(connection, service.objects, service.models, service.settings,
                                             contract=state["contract"])
            try:
                outcome = IndexPublicationPort(runtime).resolve_publication(request, idempotency_key=idempotency_key)
                if outcome is not None and outcome.published:
                    own_key = "batch-index:" + sha256_digest(idempotency_key).split(":")[1] + ":intent"
                    if not self._confirm_activation(connection, request, own_key):
                        return None
                return outcome
            finally:
                runtime.store.client.close()


class IngestionService:
    def __init__(self, settings, repository, objects, models):
        self.settings, self.repository = settings, repository
        self.objects, self.models = objects, models

    def _media_repository(self, connection):
        # The media repository's immutable-content comparisons use tuple rows.
        connection.row_factory = None
        return MediaRepository(connection, storage_checksum_reader=lambda key:
                               compute_source_checksum(str(self.objects.path_for(key))))

    def analyze(self, video_id, job_id, cancel_event):
        cancel_event = _IngestionCancellation(cancel_event)
        check_cancel(cancel_event)
        video = self.repository.get_video(video_id)
        if video is None:
            raise KeyError(video_id)
        job = self.repository.get_job(job_id)
        if job is None or job["video_id"] != video_id or job["kind"] != "analysis":
            raise ValueError("ingestion_job_scope_mismatch")
        path = self.objects.path_for(video["storage_key"])
        info = MediaProcessor(self.settings).probe(path)
        if info.duration_ms > self.settings.max_duration_seconds * 1000:
            raise ValueError("video_duration_limit")
        if path.stat().st_size != video["size_bytes"] or compute_source_checksum(str(path)) != video["checksum"]:
            raise ValueError("uploaded_source_changed")
        check_cancel(cancel_event)
        policy = ProcessingPolicySnapshot.freeze({
            "frame_sampling_method": "fps_change", "mapping_max_error_ms": 2,
            "base_fps": .5, "max_frames": 120, "min_interval_ms": 500,
            "change_threshold": 18.0, "scene_threshold": .8,
            "scan_step_ms": 2000, "scan_resolution": "64x36",
            "scan_version": "application-bounded-scan-v1", "shard_duration_ms": 120_000,
            "asr_required": False,
        })
        runner = ProbeRunner(self.settings, cancel_event)
        with closing(self.repository.connection()) as connection:
            media = self._media_repository(connection)
            revisions = RevisionService(media, policy_snapshot=policy, probe_runner=runner, clock=_now)
            record = revisions.create_or_get_source_revision(
                MediaRevisionKey("local", "local", video_id, video["checksum"]), str(path), video["storage_key"])
        revision = record.revision
        scope = ScopeContext("local", "local", video_id, revision.source_checksum,
                             revision.revision_id, revision.timeline_version, ("application:ingestion:v1",))
        self.repository.update_job(job_id, status="running", stage="preprocessing", progress=.05)
        self.repository.update_video(video_id, status="processing", duration_ms=info.duration_ms,
                                     revision_id=revision.revision_id)
        state = {"video": video, "job_id": job_id, "path": path, "info": info, "record": record,
                 "scope": scope, "policy": policy, "cancel": cancel_event, "rows": []}
        identity = sha256_digest((scope, policy, job_id)).split(":")[1]
        state["generation"], state["base_revision"] = "ingestion-" + identity, "base-" + identity
        with closing(self.repository.connection()) as connection:
            active = IndexRepository(connection).get_active(scope)
            state["expected_active"] = active.base_index_revision if active else None
        workspace = Path(self.settings.data_dir) / "work"
        workspace.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="ingest-", dir=workspace) as temporary:
            state["directory"] = Path(temporary)
            return asyncio.run(self._run(state))

    async def _run(self, state):
        job_id, scope, policy = state["job_id"], state["scope"], state["policy"]
        stages = (("preprocessing", {"ffmpeg": 1}, self._preprocess),
                  ("captions", {"vlm": 1}, self._captions),
                  ("transcription", {"asr": 1, "ffmpeg": 1}, self._transcribe),
                  ("indexing", {"io": 1}, self._index))
        workers = max(1, self.settings.max_workers)
        limits = SchedulerLimits(max_running=workers, max_per_tenant=workers, max_per_video=1,
                                 capacities={name: workers for name in ("cpu", "io", "ffmpeg", "asr", "vlm")})
        deadline = _now() + timedelta(seconds=max(600, self.settings.timeout * 80))
        items, handlers = [], {}
        for stage, resources, action in stages:
            async def execute(context, action=action, stage=stage):
                context.guard()
                check_cancel(state["cancel"])
                kwargs = ({"attempt": context.claim.attempt, "max_attempts": context.item.max_attempts}
                          if stage == "transcription" else {})
                task = asyncio.create_task(asyncio.to_thread(action, state, **kwargs))
                try:
                    result = await asyncio.shield(task)
                except asyncio.CancelledError:
                    # A Python thread cannot be killed. Keep the reservation until
                    # its provider returns and its SQLite connection is closed.
                    state["cancel"].set()
                    while not task.done():
                        try:
                            await asyncio.shield(task)
                        except asyncio.CancelledError:
                            continue
                        except Exception:
                            break
                    if task.done() and not task.cancelled():
                        task.exception()
                    state["cancel"].clear()
                    raise
                except IngestionCancelled:
                    raise
                except Exception as exc:
                    state.setdefault("errors", {})[stage] = exc
                    raise WorkFailure(f"ingestion_{stage}_failed",
                                      retryable=isinstance(exc, (ConnectionError, TimeoutError))
                                      or bool(getattr(exc, "retryable", False))) from exc
                context.guard()
                check_cancel(state["cancel"])
                context.checkpoint_stage(result, coverage=1, next_state="complete")
                return StageResult(output_digest=sha256_digest(result), state=result,
                                   generation=state["generation"])
            item = WorkItem(batch_id="ingest-" + job_id, scope=scope, policy=policy,
                            shard_id=scope.revision_id, stage=stage, stage_version="application-v1",
                            input_digest=sha256_digest((scope, policy, job_id, stage)),
                            deadline=deadline, resources=resources,
                            dependencies=(items[-1].work_id,) if items else (), retry_safe=True,
                            generation=state["generation"])
            items.append(item)
            handlers[stage] = StageHandler(execute, retry_safe=True)
        with closing(self.repository.connection()) as connection:
            batch_repository = BatchRepository(connection, limits)
            scheduler = VideoBatchScheduler(batch_repository, VideoWorker(handlers), max_workers=workers,
                                             publication_port=_PublicationBridge(self, state))
            publication = PublicationRequest(scope, state["expected_active"],
                tuple(item.stage for item in items), tuple(item.work_id for item in items), state["generation"])
            scheduler.submit_batch(BatchRequest("ingest-" + job_id, tuple(items), (publication,)))
            running = asyncio.create_task(scheduler.run_batch("ingest-" + job_id))
            while not running.done():
                if state["cancel"].user_cancelled:
                    await scheduler.cancel_batch("ingest-" + job_id)
                await asyncio.wait({running}, timeout=.05)
            result = await running
            check_cancel(state["cancel"])
            if result.status is not ExecutionStatus.SUCCEEDED:
                failed = next((batch_repository.get_work(item.work_id) for item in items
                               if batch_repository.get_work(item.work_id).status is not ExecutionStatus.SUCCEEDED), None)
                cause = state.get("errors", {}).get(failed.item.stage if failed else "publication")
                error = WorkFailure(failed.reason if failed and failed.reason else "ingestion_publication_failed",
                                    retryable=isinstance(cause, (ConnectionError, TimeoutError))
                                    or bool(getattr(cause, "retryable", False)))
                error.code = error.reason
                raise error from cause
        return state["result"]

    def _artifact(self, artifacts, state, payload, kind, media_type, identity, source_refs):
        check_cancel(state["cancel"])
        key = "ingestion/" + sha256_digest((state["scope"], identity, _digest(payload))).split(":")[1]
        key += ".jpg" if media_type == "image/jpeg" else ".txt" if media_type.startswith("text/") else ".json"
        reference = ArtifactRef.create(kind=kind, scope=state["scope"], storage_key=key,
                                       content_digest=_digest(payload), size_bytes=len(payload), media_type=media_type,
                                       source_refs=(*source_refs, state["scope"].revision_id,
                                                    state["scope"].source_checksum),
                                       provenance=("application:ingestion:v1",),
                                       created_at=state["record"].created_at)
        return artifacts.put(payload, reference)

    def _preprocess(self, state):
        self.repository.update_job(state["job_id"], stage="preprocessing", progress=.1)
        with closing(self.repository.connection()) as connection:
            media = self._media_repository(connection)
            revisions = RevisionService(media, policy_snapshot=state["policy"],
                                        probe_runner=ProbeRunner(self.settings, state["cancel"]), clock=_now)
            mapping, packets = source_mapping(state["path"], state["record"].revision, state["policy"],
                                               ProbeRunner(self.settings, state["cancel"]), media, revisions)
            state["mapping"] = mapping
            adapter = PreprocessingAdapter(self.settings, state["path"], state["directory"] / "frames",
                                           state["info"].duration_ms, mapping, packets, state["cancel"])
            preprocessing, frames = adapter.run(connection, state["record"], state["policy"])
            state["preprocessing"], state["frames"] = preprocessing, frames
            artifacts = FileSystemArtifactStore(self.objects, media)
            state["thumbnails"] = {frame.timestamp_ms: self._artifact(
                artifacts, state, frame.path.read_bytes(), ArtifactKind.FRAME, "image/jpeg",
                ("frame", frame.pts), (state["video"]["storage_key"],)) for frame in frames}
        return {"frame_count": len(frames), "preprocessing_job_id": preprocessing.job_id,
                "mapping_version": mapping.timestamp_mapping_version, "semantic_coverage": "partial"}

    def _window_mapping(self, state, start, end):
        # These bounds are already normalized from observed original PTS.
        # No resampled FPS clock or requested seek offset enters evidence time.
        mapping, scope = state["mapping"], state["scope"]
        if not 0 <= start < end <= math.floor(mapping.rows[-1].global_ms):
            raise ValueError("evidence_outside_source_pts")
        return AnalysisWindowMapping("source-" + scope.revision_id,
            TimelineContext(scope.revision_id, scope.source_checksum, scope.timeline_version),
            LocalTimeSpan(start, end, TimeBasis.ANALYSIS_WINDOW_LOCAL), GlobalTimeSpan(start, end), mapping.timestamp_mapping_version,
            state["policy"].config_hash)

    def _evidence(self, artifacts, occurrences, state, text, start, end, modality, source_model,
                  source_refs, *, thumbnail=None, precision="coarse"):
        reference = self._artifact(artifacts, state, text.encode("utf-8"), ArtifactKind.EVIDENCE,
                                   "text/plain; charset=utf-8", (modality, source_model, start, end), source_refs)
        artifact = EvidenceArtifact(reference, modality, start, end, source_model, "configured",
                                    "application-evidence-v1", f"{source_refs[0]}:{start}:{end}",
                                    (f"timing:{precision}", "coverage:partial", "application:ingestion:v1"))
        evidence = EvidenceSpan.from_artifact(artifact, self._window_mapping(state, start, end))
        occurrences.append_evidence_spans((evidence,))
        row = {"id": evidence.evidence_id, "artifact_id": evidence.artifact_id, "start_ms": start,
               "end_ms": end, "description": text, "modality": modality,
               "thumbnail_key": thumbnail.storage_key if thumbnail else None}
        return evidence, row

    def _captions(self, state):
        rows = []
        with closing(self.repository.connection()) as connection:
            media = self._media_repository(connection)
            artifacts, occurrences = FileSystemArtifactStore(self.objects, media), OccurrenceRepository(connection)
            frames = state["frames"]
            for offset in range(0, len(frames), 4):
                check_cancel(state["cancel"])
                batch = frames[offset:offset + 4]
                timestamps = [frame.timestamp_ms for frame in batch]
                cache_key = "ingestion-responses/" + sha256_digest((state["scope"], self.settings.vlm_model,
                    "caption-v1", [(frame.pts, state["thumbnails"][frame.timestamp_ms].content_digest) for frame in batch])).split(":")[1] + ".json"
                try:
                    raw = self.objects.read(cache_key).decode("utf-8")
                except FileNotFoundError:
                    prompt = ("Describe only visible evidence in each supplied frame. Return JSON with frames: "
                              "[{timestamp_ms: integer, caption: string, actions: string[], objects: string[]}]. "
                              "One result for every supplied timestamp, no other timestamps. Do not infer causes, "
                              "motion duration, identities or unseen events. Use [] for uncertain actions. "
                              "Write captions in Chinese. Timestamps: " + json.dumps(timestamps))
                    content = [{"type": "text", "text": prompt}]
                    for frame in batch:
                        content.extend([{"type": "text", "text": f"timestamp_ms={frame.timestamp_ms}"},
                                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
                                            base64.b64encode(frame.path.read_bytes()).decode("ascii")}}])
                    raw = self.models.chat([{"role": "user", "content": content}], json_mode=True)
                    check_cancel(state["cancel"])
                    validate_captions(raw, timestamps)
                    self.objects.put(cache_key, raw.encode("utf-8"))
                captions = validate_captions(raw, timestamps)
                audit = self._artifact(artifacts, state, raw.encode("utf-8"), ArtifactKind.RUNTIME_OBSERVATION,
                                       "application/json", ("caption-response", tuple(timestamps), self.settings.vlm_model),
                                       tuple(state["thumbnails"][stamp].artifact_id for stamp in timestamps))
                for frame, caption in zip(batch, captions):
                    thumbnail = state["thumbnails"][frame.timestamp_ms]
                    evidence, row = self._evidence(artifacts, occurrences, state, caption["caption"],
                        frame.timestamp_ms, frame.end_ms, "vlm", self.settings.vlm_model,
                        (thumbnail.artifact_id, audit.artifact_id), thumbnail=thumbnail)
                    rows.append(row)
                    self._observations(occurrences, state, frame, caption, evidence)
                self.repository.update_job(state["job_id"], stage="captions", progress=.2 + .45 * len(rows) / len(frames))
        state["rows"] = rows
        return {"evidence_ids": [row["id"] for row in rows], "semantic_coverage": "partial"}

    def _observations(self, occurrences, state, frame, caption, evidence):
        window = next(window for window in state["preprocessing"].analysis_windows
                      if window.span.contains(frame.timestamp_ms))
        context = ObservationContext(state["record"].revision,
            self._window_mapping(state, frame.timestamp_ms, frame.end_ms), window.shard_id,
            window.analysis_window_id, None, frame.timestamp_ms, frame.end_ms,
            None, None, 0, state["record"].source_timebase, self.settings.vlm_model, "configured",
            (evidence.evidence_id,), (evidence.root_evidence_family_id,),
            ("sparse_frame_action", "coverage:partial", "requires_query_verification"),
            state["record"].created_at)
        observations = [ActionObservation.from_provider({
            "action_type": action, "normalized_action_type": action, "action_phase": "unknown",
            "local_start_ms": frame.timestamp_ms, "local_end_ms": frame.end_ms,
            "confidence": None, "status": "unresolved",
            "idempotency_key": sha256_digest((evidence.evidence_id, action)),
        }, context) for action in caption["actions"]]
        if observations:
            occurrences.append_observations(observations)

    def _transcribe(self, state, *, attempt=1, max_attempts=3):
        self.repository.update_job(state["job_id"], stage="transcription", progress=.7)
        if not state["info"].has_audio:
            state["asr"] = {"status": "absent", "required": False}
            return {"audio": "absent", "evidence_ids": []}
        check_cancel(state["cancel"])
        probe = probe_media(str(state["path"]), ProbeRunner(self.settings, state["cancel"]))
        audio_stream = next(stream for stream in probe.streams if stream.codec_type == "audio")
        if audio_stream.start_pts is None:
            raise ValueError("audio_origin_unavailable")
        origin = audio_stream.start_pts * Fraction(audio_stream.time_base) * 1000 - state["mapping"].source_origin_ms
        cache_key = "ingestion-responses/" + sha256_digest((state["scope"], self.settings.asr_model,
                                                           "transcription-v1")).split(":")[1] + ".json"
        try:
            raw = json.loads(self.objects.read(cache_key))
        except FileNotFoundError:
            audio = state["directory"] / "audio.wav"
            if not audio.exists():
                MediaProcessor(self.settings).audio(state["path"], audio)
            check_cancel(state["cancel"])
            try:
                raw = self.models.transcribe(audio)
            except ProviderError as exc:
                check_cancel(state["cancel"])
                retryable = exc.retryable and exc.status_code not in {404, 405, 501}
                if state["policy"].settings.get("asr_required", True) or (retryable and attempt < max_attempts):
                    raise
                return self._asr_gap(state, exc)
            check_cancel(state["cancel"])
            transcript_segments(raw, state["info"].duration_ms)
            self.objects.put(cache_key, canonical_json(raw).encode("utf-8"))
        segments = transcript_segments(raw, state["info"].duration_ms)
        rows = []
        with closing(self.repository.connection()) as connection:
            artifacts = FileSystemArtifactStore(self.objects, self._media_repository(connection))
            occurrences = OccurrenceRepository(connection)
            audit = self._artifact(artifacts, state, canonical_json(raw).encode("utf-8"),
                ArtifactKind.RUNTIME_OBSERVATION, "application/json", ("asr", self.settings.asr_model),
                (state["video"]["storage_key"],))
            for start, end, text, precision in segments:
                start, end = max(0, math.ceil(start + origin)), min(
                    math.floor(state["mapping"].rows[-1].global_ms), math.floor(end + origin))
                if start >= end:
                    raise ValueError("asr_outside_source_pts")
                _, row = self._evidence(artifacts, occurrences, state, text, start, end, "asr",
                                        self.settings.asr_model, (audit.artifact_id,), precision=precision)
                rows.append(row)
        state["rows"] = [row for row in state["rows"] if row["modality"] != "asr"] + rows
        state["asr"] = {"status": "available", "required": False, "segment_count": len(rows)}
        return {"evidence_ids": [row["id"] for row in rows], "audio": "transcribed"}

    def _asr_gap(self, state, error):
        gap = {"status": "unavailable", "required": False, "error_code": error.code,
               "start_ms": 0, "end_ms": state["info"].duration_ms}
        if error.status_code is not None:
            gap["http_status"] = error.status_code
        with closing(self.repository.connection()) as connection:
            artifacts = FileSystemArtifactStore(self.objects, self._media_repository(connection))
            audit = self._artifact(artifacts, state, canonical_json(gap).encode("utf-8"),
                ArtifactKind.RUNTIME_OBSERVATION, "application/json", ("asr-unavailable", self.settings.asr_model),
                (state["video"]["storage_key"],))
        state["asr"] = {**gap, "artifact_id": audit.artifact_id}
        return {"audio": "unavailable", "gap": "asr_unavailable", "evidence_ids": []}

    def _index(self, state):
        self.repository.update_job(state["job_id"], stage="indexing", progress=.85)
        check_cancel(state["cancel"])
        with closing(self.repository.connection()) as connection:
            runtime, contract = build_index_runtime(connection, self.objects, self.models, self.settings)
            try:
                runtime.indexer.encoders = _CancellableEncoder(runtime.encoders, state["cancel"])
                ids = tuple(sorted(row["id"] for row in state["rows"]))
                generation, base_revision = state["generation"], state["base_revision"]
                check_cancel(state["cancel"])
                build = runtime.index_evidence_revision(state["scope"], ids, contract,
                    generation=generation, base_index_revision=base_revision)
                check_cancel(state["cancel"])
                if build.status != "ready":
                    raise WorkFailure("index_build_failed", retryable=build.status == "failed_retryable")
                check_cancel(state["cancel"])
                state["contract"] = contract
            finally:
                runtime.store.client.close()
            metadata = {**state["video"]["metadata"], "scope": asdict(state["scope"]),
                "index_generation": generation, "base_index_revision": base_revision,
                "encoder_contract": asdict(contract), "source": asdict(state["info"]),
                "source_timebase": state["record"].source_timebase,
                "source_origin_ms": str(state["mapping"].source_origin_ms),
                "timestamp_mapping_version": state["mapping"].timestamp_mapping_version,
                "preprocessing_job_id": state["preprocessing"].job_id,
                "frame_strategy": "fps_change", "frame_count": len(state["frames"]),
                "frame_sampling_scope": "adaptive_selection_over_bounded_samples",
                "coverage_status": "partial", "boundary_precision": "coarse",
                "readiness": "ready_with_gaps",
                "modalities": {"visual": {"status": "available", "required": True},
                               "asr": state.get("asr", {"status": "unavailable", "required": False})},
                "gaps": ["bounded_frame_sampling", "occurrence_verification_pending"] +
                        (["asr_unavailable"] if state.get("asr", {}).get("status") == "unavailable" else []),
                "media_revision_publishable": False}
        state["result"] = {"status": "ready", "duration_ms": state["info"].duration_ms,
                            "revision_id": state["scope"].revision_id, "metadata": metadata,
                            "evidence": state["rows"]}
        return {"index_generation": generation, "base_index_revision": base_revision,
                "evidence_count": len(ids), "semantic_coverage": "partial"}
