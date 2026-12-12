"""Durable ingestion through the existing media, evidence and vector services."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import tempfile
from contextlib import ExitStack, closing, nullcontext
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from threading import Event

from xihevideo_causal_qa.app.caption_batches import CaptionBatches
from xihevideo_causal_qa.app.indexing import build_index_runtime
from xihevideo_causal_qa.app.media import DEFAULT_FRAME_FPS, MediaProcessor
from xihevideo_causal_qa.app.providers import ProviderError
from xihevideo_causal_qa.app.preprocessing_adapter import (
    IngestionCancelled, PreprocessingAdapter, ProbeRunner, check_cancel, source_mapping,
)
from xihevideo_causal_qa.app.telemetry import CURRENT_TELEMETRY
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
    """返回带 UTC 时区信息的当前时间，供修订记录和调度截止时间使用。"""
    return datetime.now(timezone.utc)


def _digest(payload):
    """计算字节内容的 SHA-256 摘要，并添加统一的 ``sha256:`` 前缀。"""
    return "sha256:" + hashlib.sha256(payload).hexdigest()


class _IngestionCancellation:
    """Stop an internal stage without changing the caller's cancellation intent."""

    def __init__(self, requested):
        """保存调用方的可选取消事件，并创建独立的内部阶段停止事件。"""
        self.requested = requested
        self.stopped = Event()

    @property
    def user_cancelled(self):
        """判断调用方是否请求取消，不包含内部阶段的临时停止状态。"""
        return self.requested is not None and self.requested.is_set()

    def is_set(self):
        """判断是否收到用户取消请求或内部停止信号，兼容事件检查接口。"""
        return self.user_cancelled or self.stopped.is_set()

    def set(self):
        """设置内部停止信号，让正在执行的阶段在取消检查点退出。"""
        self.stopped.set()

    def clear(self):
        """清除内部停止信号，保留调用方已经发出的取消请求。"""
        self.stopped.clear()


def validate_captions(content, timestamps):
    """校验视觉模型的逐帧描述响应，并按请求时间戳顺序返回结果。

    Args:
        content: 包含 ``frames`` 数组的 JSON 字符串。
        timestamps: 本次请求的帧时间戳序列，单位为毫秒。

    Returns:
        规范化后的帧描述列表；描述文本去除首尾空白，动作和对象分别去重。

    Raises:
        ValueError: 响应格式、帧数量、时间戳或描述字段不符合约束。
    """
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
    """校验语音识别响应，将秒级时间戳转换为毫秒级转录片段。

    Args:
        payload: 包含 ``segments`` 或全文 ``text`` 的语音识别结果字典。
        duration_ms: 用于校验片段边界的视频时长，单位为毫秒。

    Returns:
        ``(开始毫秒, 结束毫秒, 文本, 时间精度)`` 元组列表。无分段时以
        整段时长承载全文并标记为 ``coarse``；空白文本不生成片段。

    Raises:
        ValueError: 响应结构、文本长度或片段时间范围不符合约束。
    """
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
        """绑定数据库连接、取消事件和当前发布意图键，供发布保护检查使用。"""
        super().__init__(connection)
        self.event, self.intent_key = event, intent_key

    def _guard(self, scope):
        """检查指定范围的取消状态、发布暂停状态及尚未解决的其他发布意图。

        当前操作自己的意图键不构成阻塞；存在暂停或未完成的竞争意图时，
        抛出 CAS 冲突，阻止本次发布继续推进。
        """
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
        """执行索引的比较并交换发布，在校验回调前后增加发布保护检查。"""
        def guarded(current, target):
            """在父类发布锁内检查保护条件，并保留原校验回调的返回结果。"""
            self._guard(target.scope)
            result = validate(current, target)
            self._guard(target.scope)
            return result
        return super().publish(candidate, expected_active, guarded)


class _CancellableEncoder:
    def __init__(self, encoders, event):
        """包装原始编码器，并保存用于中断向量编码的取消事件。"""
        self.encoders, self.event = encoders, event

    def encode(self, *args, **kwargs):
        """透传单次编码调用，在调用前后检查取消并将可重试服务错误转为连接错误。"""
        check_cancel(self.event)
        try:
            result = self.encoders.encode(*args, **kwargs)
        except ProviderError as exc:
            if exc.retryable:
                raise ConnectionError("embedding_provider_retryable") from exc
            raise
        check_cancel(self.event)
        return result

    def encode_many(self, values, contract, *, role):
        """按编码契约和角色批量编码，检查取消并转换可重试的模型服务错误。"""
        check_cancel(self.event)
        try:
            result = self.encoders.encode_many(values, contract, role=role)
        except ProviderError as exc:
            if exc.retryable:
                raise ConnectionError("embedding_provider_retryable") from exc
            raise
        check_cancel(self.event)
        return result


class _PublicationBridge:
    def __init__(self, service, state):
        """绑定摄取服务及共享状态，为批次调度器提供修订发布接口。"""
        self.service, self.state = service, state

    def publish_revision_cas(self, request, readiness, *, idempotency_key):
        """按幂等键执行修订发布，将发布异常写入共享状态后继续向上传播。"""
        try:
            return self._publish(request, readiness, idempotency_key=idempotency_key)
        except Exception as exc:
            self.state.setdefault("errors", {})["publication"] = exc
            raise

    def _publish(self, request, readiness, *, idempotency_key):
        """校验媒体修订就绪状态，发布索引后激活媒体修订并核对最终状态。

        使用带取消与竞争保护的索引仓库执行 CAS 发布，返回索引发布结果。
        媒体激活冲突或最终指针不一致时抛出可重试错误；退出时关闭向量客户端。
        """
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
        """在共享元数据事务内确认索引和媒体均指向本次发布的目标修订。

        同时复查发布保护条件与媒体就绪状态；指针或就绪状态不匹配时返回
        ``False``，确认成功后更新已有结果中的媒体可发布标记并返回 ``True``。
        """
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
        """按幂等键查询发布结果，并重新确认已发布结果对应的当前激活状态。

        若历史发布回执无法通过当前指针校验，则返回 ``None``，让调用方
        继续处理未确认的发布；无论查询结果如何，都会关闭向量客户端。
        """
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
        """保存配置与存储、模型依赖，并按工作线程上限设置帧描述请求并发数。"""
        self.settings, self.repository = settings, repository
        self.objects, self.models = objects, models
        # ModelClient's HTTP pool is sized by max_workers. Account for the
        # effective request width in both the scheduler and service budget.
        self.caption_concurrency = min(getattr(settings, "caption_concurrency", 2),
                                       max(1, getattr(settings, "max_workers", 2)))
        self._caption_batches = CaptionBatches(self.caption_concurrency)

    def _media_repository(self, connection):
        """使用元组行格式创建媒体仓库，并通过对象文件计算源内容校验和。"""
        # The media repository's immutable-content comparisons use tuple rows.
        connection.row_factory = None
        return MediaRepository(connection, storage_checksum_reader=lambda key:
                               compute_source_checksum(str(self.objects.path_for(key))))

    def analyze(self, video_id, job_id, cancel_event):
        """同步执行指定视频的分析任务，返回证据、修订信息及索引元数据。

        ``video_id`` 与 ``job_id`` 必须对应同一分析任务；``cancel_event``
        用于接收外部取消请求。准备状态后在临时目录中运行异步摄取流程，
        并在流程结束或异常退出时自动清理临时文件。
        """
        telemetry = CURRENT_TELEMETRY.get()
        if telemetry is not None:
            telemetry.stage("ingestion.preparation")
        with telemetry.measure("ingestion.preparation") if telemetry is not None else nullcontext():
            state = self._prepare(video_id, job_id, cancel_event)
        workspace = Path(self.settings.data_dir) / "work"
        workspace.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="ingest-", dir=workspace) as temporary:
            state["directory"] = Path(temporary)
            return asyncio.run(self._run(state))

    def _prepare(self, video_id, job_id, cancel_event):
        """校验任务归属、视频时长和源文件完整性，构建各阶段共用的状态字典。

        冻结处理策略并创建或复用源修订，更新任务与视频状态，生成本次索引
        标识，并读取 CAS 发布所需的预期活动索引修订。
        """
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
            "frame_sampling_method": self.settings.frame_sampling_method, "mapping_max_error_ms": 2,
            "base_fps": DEFAULT_FRAME_FPS,
            "max_frames": max(1, math.ceil(Fraction(info.duration_ms * DEFAULT_FRAME_FPS, 1000))),
            # The decoder already emits the requested 3 FPS source samples.
            # Do not discard the 300 ms buckets produced by low-FPS sources.
            "min_interval_ms": 0,
            "change_threshold": 18.0, "scene_threshold": .8,
            "scan_step_ms": 1000 // DEFAULT_FRAME_FPS, "scan_resolution": "64x36",
            "scan_version": "application-3fps-scan-v2", "shard_duration_ms": 120_000,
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
        self.repository.update_job(job_id, status="running", stage="waiting_resources", progress=.05)
        self.repository.update_video(video_id, status="processing", duration_ms=info.duration_ms,
                                     revision_id=revision.revision_id)
        state = {"video": video, "job_id": job_id, "path": path, "info": info, "record": record,
                 "scope": scope, "policy": policy, "cancel": cancel_event, "rows": []}
        identity = sha256_digest((scope, policy, job_id)).split(":")[1]
        state["generation"], state["base_revision"] = "ingestion-" + identity, "base-" + identity
        with closing(self.repository.connection()) as connection:
            active = IndexRepository(connection).get_active(scope)
            state["expected_active"] = active.base_index_revision if active else None
        return state

    async def _run(self, state):
        """调度预处理、帧描述、转录和索引阶段，完成修订发布后返回分析结果。

        各阶段按依赖顺序申请资源，使用检查点和重试机制执行；轮询外部取消
        请求，并将阶段或发布失败还原为带原始原因的 ``WorkFailure``。
        """
        job_id, scope, policy = state["job_id"], state["scope"], state["policy"]
        stages = (("preprocessing", {"ffmpeg": 1}, self._preprocess),
                  ("captions", {"vlm": self.caption_concurrency}, self._captions),
                  ("transcription", {"asr": 1, "ffmpeg": 1}, self._transcribe),
                  ("indexing", {"io": 1}, self._index))
        workers = max(1, self.settings.max_workers)
        limits = SchedulerLimits(max_running=workers, max_per_tenant=workers, max_per_video=1,
                                 capacities={name: workers for name in ("cpu", "io", "ffmpeg", "asr", "vlm")})
        deadline = _now() + timedelta(seconds=max(600, self.settings.timeout * 80))
        items, handlers = [], {}
        for stage, resources, action in stages:
            async def execute_stage(context, action=action, stage=stage):
                """在线程中执行绑定的阶段，记录检查点并返回阶段结果。

                协程取消时通知底层工作停止，并等线程释放资源后再传播取消；
                其他阶段异常记录到共享状态，按错误类型决定是否允许重试。
                """
                context.guard()
                check_cancel(state["cancel"])
                kwargs = ({"attempt": context.claim.attempt, "max_attempts": context.item.max_attempts}
                          if stage == "transcription" else {})
                def measured_action():
                    """记录当前阶段及其耗时，调用绑定的同步处理函数并返回结果。"""
                    telemetry = CURRENT_TELEMETRY.get()
                    if telemetry is not None:
                        telemetry.stage("ingestion." + stage)
                    with telemetry.measure("ingestion." + stage) if telemetry is not None else nullcontext():
                        return action(state, **kwargs)

                task = asyncio.create_task(asyncio.to_thread(measured_action))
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

            async def execute(context, execute_stage=execute_stage):
                """结束资源等待计时并执行阶段，在未取消时恢复等待状态记录。"""
                waiting.close()
                try:
                    return await execute_stage(context)
                finally:
                    if not state["cancel"].is_set():
                        await_resources()

            item = WorkItem(batch_id="ingest-" + job_id, scope=scope, policy=policy,
                            shard_id=scope.revision_id, stage=stage, stage_version="application-v1",
                            input_digest=sha256_digest((scope, policy, job_id, stage)),
                            deadline=deadline, resources=resources,
                            dependencies=(items[-1].work_id,) if items else (), retry_safe=True,
                            generation=state["generation"])
            items.append(item)
            handlers[stage] = StageHandler(execute, retry_safe=True)
        with ExitStack() as waiting, closing(self.repository.connection()) as connection:
            def await_resources():
                """将任务标记为等待资源，并在启用遥测时开始记录等待耗时。"""
                self.repository.update_job(job_id, stage="waiting_resources")
                telemetry = CURRENT_TELEMETRY.get()
                if telemetry is not None:
                    telemetry.stage("ingestion.waiting_resources")
                    waiting.enter_context(telemetry.measure("ingestion.waiting_resources"))

            batch_repository = BatchRepository(connection, limits)
            scheduler = VideoBatchScheduler(batch_repository, VideoWorker(handlers), max_workers=workers,
                                             publication_port=_PublicationBridge(self, state))
            publication = PublicationRequest(scope, state["expected_active"],
                tuple(item.stage for item in items), tuple(item.work_id for item in items), state["generation"])
            scheduler.submit_batch(BatchRequest("ingest-" + job_id, tuple(items), (publication,)))
            await_resources()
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
        """持久化产物字节内容及其溯源信息，返回对应的产物引用。

        存储键由修订范围、业务标识和内容摘要共同生成；引用中补充源修订、
        源文件校验和及创建时间，使相同输入可定位到相同产物。
        """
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
        """建立源时间戳映射、执行抽帧并保存帧图像产物，返回预处理摘要。

        将映射、预处理记录、选中帧、实际抽帧策略及缩略图引用写入共享状态，
        供后续描述生成、证据构建和索引元数据使用。
        """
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
            effective_strategies = tuple(dict.fromkeys(
                batch.effective_strategy_name for batch in preprocessing.frame_batches))
            state["frame_strategy"] = (effective_strategies[0] if len(effective_strategies) == 1
                                        else ",".join(effective_strategies))
            artifacts = FileSystemArtifactStore(self.objects, media)
            state["thumbnails"] = {frame.timestamp_ms: self._artifact(
                artifacts, state, frame.path.read_bytes(), ArtifactKind.FRAME, "image/jpeg",
                ("frame", frame.pts), (state["video"]["storage_key"],)) for frame in frames}
        return {"frame_count": len(frames), "preprocessing_job_id": preprocessing.job_id,
                "mapping_version": mapping.timestamp_mapping_version, "semantic_coverage": "partial"}

    def _window_mapping(self, state, start, end):
        """为已归一化的源时间区间创建分析窗口映射，起止时间单位为毫秒。

        保持证据时间与原始 PTS 映射一致；区间为空或超出源时间边界时，
        抛出 ``ValueError``，避免引入抽帧频率或请求偏移造成的时间误差。
        """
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
        """保存文本产物及其证据时间跨度，返回证据对象和应用层展示记录。

        ``start``、``end`` 为毫秒边界，``modality`` 和 ``source_model``
        标识证据来源，``source_refs`` 关联上游产物；可选缩略图用于展示，
        ``precision`` 记录时间精度，默认为粗粒度。
        """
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
        """分批获取视觉模型的帧描述，按帧顺序写入证据和待验证的动作观测。

        优先复用响应缓存，通过受限并发请求补齐缺失结果，并保存原始响应
        供审计；更新任务进度和共享证据列表，返回证据标识及部分覆盖标记。
        """
        rows = []
        with closing(self.repository.connection()) as connection:
            media = self._media_repository(connection)
            artifacts, occurrences = FileSystemArtifactStore(self.objects, media), OccurrenceRepository(connection)
            frames = state["frames"]
            self.repository.update_job(state["job_id"], stage="captions", progress=.2)

            def batches():
                """每批生成至多四帧及其缓存键，键中包含修订、模型和帧内容标识。"""
                for offset in range(0, len(frames), 4):
                    batch = frames[offset:offset + 4]
                    cache_key = "ingestion-responses/" + sha256_digest((state["scope"], self.settings.vlm_model,
                        "caption-v1", [(frame.pts, state["thumbnails"][frame.timestamp_ms].content_digest)
                                       for frame in batch])).split(":")[1] + ".json"
                    yield batch, cache_key

            def load(item):
                """读取并校验批次缓存，返回原始响应和帧描述；缓存不存在时返回空值。"""
                batch, cache_key = item
                try:
                    raw = self.objects.read(cache_key).decode("utf-8")
                except FileNotFoundError:
                    return None
                return raw, validate_captions(raw, [frame.timestamp_ms for frame in batch])

            def save(item, result):
                """确认任务未取消后，将批次的原始模型响应以 UTF-8 写入缓存。"""
                check_cancel(state["cancel"])
                self.objects.put(item[1], result[0].encode("utf-8"))

            responses = self._caption_batches.ordered(batches(), load=load,
                request=lambda item: self._request_captions(item[0], state["cancel"]),
                save=save, cancel=state["cancel"])
            with closing(responses):
                for (batch, _), (raw, captions) in responses:
                    check_cancel(state["cancel"])
                    timestamps = [frame.timestamp_ms for frame in batch]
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

    def _request_captions(self, batch, cancel):
        """发送带时间戳和帧图像的视觉模型请求，返回原始响应及校验后的描述。

        提示模型仅描述可见证据并使用中文，不推断原因或未出现的事件；
        在请求前后检查取消状态，并在启用遥测时记录模型调用耗时。
        """
        check_cancel(cancel)
        timestamps = [frame.timestamp_ms for frame in batch]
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
        check_cancel(cancel)
        telemetry = CURRENT_TELEMETRY.get()
        with telemetry.measure("model.vlm") if telemetry is not None else nullcontext():
            raw = self.models.chat([{"role": "user", "content": content}], json_mode=True)
        check_cancel(cancel)
        return raw, validate_captions(raw, timestamps)

    def _observations(self, occurrences, state, frame, caption, evidence):
        """将帧描述中的动作保存为关联证据与分析窗口的未解决观测。

        动作仅来自稀疏帧，统一标记为部分覆盖、阶段未知且需查询时验证；
        以证据标识和动作生成幂等键，没有动作时不写入观测。
        """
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
        """获取音频转录，将片段对齐到源时间轴并保存为语音证据。

        优先读取缓存，否则提取音频并调用模型；``attempt`` 与
        ``max_attempts`` 用于判断可选语音识别失败后继续重试还是记录缺口。
        无音轨时直接返回缺失状态，成功时更新共享证据及语音可用性信息。
        """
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
                telemetry = CURRENT_TELEMETRY.get()
                with telemetry.measure("model.asr") if telemetry is not None else nullcontext():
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
        """为可选语音识别失败保存覆盖整段视频的缺口记录和审计产物。

        将服务错误码及可用的 HTTP 状态写入共享语音状态，返回无语音证据的
        阶段摘要，供后续索引元数据明确标识语音不可用。
        """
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
        """为当前证据构建向量索引，并组装等待发布确认的分析结果。

        使用可取消编码器生成索引，失败时根据构建状态决定是否允许重试；
        成功后保存编码契约、时间溯源、模态可用性及覆盖缺口信息。媒体可发布
        标记先置为假，由后续发布流程核验激活状态后更新。
        """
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
                "vector_backend": getattr(self.settings, 'vector_backend', 'sqlite'),
                "index_generation": generation, "base_index_revision": base_revision,
                "encoder_contract": asdict(contract), "source": asdict(state["info"]),
                "source_timebase": state["record"].source_timebase,
                "source_origin_ms": str(state["mapping"].source_origin_ms),
                "timestamp_mapping_version": state["mapping"].timestamp_mapping_version,
                "preprocessing_job_id": state["preprocessing"].job_id,
                "frame_strategy": state.get("frame_strategy", state["policy"].settings["frame_sampling_method"]),
                "frame_count": len(state["frames"]),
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
