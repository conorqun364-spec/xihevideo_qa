"""媒体 revision 的创建、校验、发布和失效管理服务。

本模块把原始视频、媒体探测结果、时间轴映射和处理策略绑定成一个不可变
revision，并且只有在所有就绪门禁通过后，才允许把 revision 发布为 active。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from enum import Enum
from fractions import Fraction
from types import MappingProxyType
from typing import Callable, Mapping

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.media.ffprobe_timestamps import FfprobeRunner, probe_media
from xihevideo_causal_qa.media.readiness import (
    MappingCoverage,
    MediaReadiness,
    RevisionTraceEvent,
)
from xihevideo_causal_qa.media.timeline import (
    TIMELINE_SCHEMA_VERSION,
    MediaRevisionRecord,
    OriginalPtsMapping,
)
from xihevideo_causal_qa.media.pts_mapping import validate_mapping
from xihevideo_causal_qa.runtime.errors import CausalQAError, ContractError, ErrorCode
from xihevideo_causal_qa.services.media_fingerprint import (
    compute_media_fingerprint,
    compute_source_checksum,
)
from xihevideo_causal_qa.services.revision_contracts import (
    OriginalVideoRevision,
    ProcessingPolicySnapshot,
    RevisionMismatchError,
    ScopeContext,
)
from xihevideo_causal_qa.storage.media_repository import MediaRepository, RevisionMetadata


# revision 的身份依赖规范化的 SHA-256 摘要，而不是任意字符串。
_SOURCE_CHECKSUM_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")
# 基础发布至少需要完成来源校验、媒体探测和时间轴身份校验。
_BASE_REQUIRED_STAGES = frozenset({"source_checksum", "media_probe", "timeline"})
# 完整媒体 revision 还需要有全量 PTS 映射和 artifact 完整性。
_MEDIA_REQUIRED_STAGES = frozenset(
    {
        "source_checksum",
        "media_probe",
        "timeline",
        "mapping_coverage",
        "artifact_integrity",
    }
)


def _require_text(name: str, value: str) -> None:
    """校验必须存在且不能只包含空白的文本字段。"""
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )


def _revision_mismatch(
    field: str,
    *,
    expected: str,
    actual: str,
) -> RevisionMismatchError:
    """构造统一的 revision 身份不匹配异常。"""
    return RevisionMismatchError(
        ErrorCode.REVISION_MISMATCH,
        "media source does not match the declared immutable revision identity",
        details={
            "mismatched_fields": (field,),
            "expected": expected,
            "actual": actual,
        },
    )


@dataclass(frozen=True, slots=True)
class MediaRevisionKey:
    """用于唯一确定一个视频来源 revision 的最小身份信息。"""

    tenant_id: str
    organization_id: str
    video_id: str
    source_checksum: str

    def __post_init__(self) -> None:
        # 租户、组织和视频共同组成数据隔离边界。
        for name in ("tenant_id", "organization_id", "video_id"):
            _require_text(name, getattr(self, name))
        # checksum 既用于校验文件，也参与 revision_id 的确定性生成。
        if (
            not isinstance(self.source_checksum, str)
            or _SOURCE_CHECKSUM_PATTERN.fullmatch(self.source_checksum) is None
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "source_checksum must be a canonical SHA-256 digest",
                details={"field": "source_checksum"},
            )

    def digest(self) -> str:
        """返回当前 revision 身份的稳定内容摘要。"""
        return sha256_digest(self)


class RevisionStageStatus(str, Enum):
    """单个 revision 处理阶段的持久化状态。"""

    READY = "ready"
    PENDING = "pending"
    FAILED = "failed"
    FAILED_RETRYABLE = "failed_retryable"
    INVALID = "invalid"
    STALE = "stale"


@dataclass(frozen=True, slots=True)
class RevisionReadiness:
    """描述 revision 是否满足发布所需阶段门禁。"""

    revision_id: str
    required_stage_status: Mapping[str, RevisionStageStatus]

    def __post_init__(self) -> None:
        _require_text("revision_id", self.revision_id)
        if not isinstance(self.required_stage_status, Mapping):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "required_stage_status must be a mapping",
                details={"field": "required_stage_status"},
            )
        # 将外部传入的字符串统一转换为受控枚举，避免出现未知状态。
        statuses: dict[str, RevisionStageStatus] = {}
        for stage_name, status in self.required_stage_status.items():
            _require_text("stage_name", stage_name)
            try:
                statuses[stage_name] = RevisionStageStatus(status)
            except (TypeError, ValueError) as exc:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "revision readiness contains an unknown stage status",
                    details={"stage_name": stage_name, "status": status},
                ) from exc
        object.__setattr__(
            self,
            "required_stage_status",
            MappingProxyType(statuses),
        )

    @property
    def publishable(self) -> bool:
        """只有基础阶段齐全且全部为 READY 时才允许发布。"""
        return _BASE_REQUIRED_STAGES <= self.required_stage_status.keys() and all(
            status is RevisionStageStatus.READY
            for status in self.required_stage_status.values()
        )

    @property
    def incomplete_stages(self) -> tuple[str, ...]:
        """返回缺失或尚未 READY 的阶段名称，便于记录失败原因。"""
        missing = _BASE_REQUIRED_STAGES.difference(self.required_stage_status)
        incomplete = {
            name
            for name, status in self.required_stage_status.items()
            if status is not RevisionStageStatus.READY
        }
        return tuple(sorted(missing | incomplete))


@dataclass(frozen=True, slots=True)
class PublishResult:
    """revision 发布结果及其诊断信息。"""

    published: bool
    active_revision_id: str | None
    previous_revision_id: str | None
    error_code: ErrorCode | None = None
    readiness: MediaReadiness | None = None
    trace_event: RevisionTraceEvent | None = None


class RevisionService:
    """管理媒体 revision 生命周期的领域服务。

    服务本身不直接实现文件存储或数据库细节，而是通过
    ``MediaRepository``、ffprobe runner 和固定时钟完成依赖注入。
    """

    def __init__(
        self,
        repository: MediaRepository,
        *,
        policy_snapshot: ProcessingPolicySnapshot,
        probe_runner: FfprobeRunner,
        clock: Callable[[], datetime],
    ) -> None:
        # repository 负责持久化；policy_snapshot 负责冻结本次处理配置。
        if not isinstance(repository, MediaRepository):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "revision service requires a MediaRepository",
                details={"field": "repository"},
            )
        if not isinstance(policy_snapshot, ProcessingPolicySnapshot):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "revision service requires a frozen processing policy snapshot",
                details={"field": "policy_snapshot"},
            )
        self._repository = repository
        self._policy_snapshot = policy_snapshot
        self._probe_runner = probe_runner
        self._clock = clock
        # 发布失败等重要状态变化会留在内存事件列表中，供上层审计读取。
        self._trace_events: list[RevisionTraceEvent] = []

    def create_or_get_source_revision(
        self,
        key: MediaRevisionKey,
        source_path: str,
        storage_key: str,
    ) -> MediaRevisionRecord:
        """按来源身份创建 revision；已存在时直接返回已有记录。"""
        if not isinstance(key, MediaRevisionKey):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "source revisions require a MediaRevisionKey",
                details={"field": "key"},
            )
        _require_text("source_path", source_path)
        _require_text("storage_key", storage_key)

        existing = self._repository.find_source_revision(
            tenant_id=key.tenant_id,
            organization_id=key.organization_id,
            video_id=key.video_id,
            source_checksum=key.source_checksum,
        )
        if existing is not None:
            # 同一租户、组织、视频和来源 checksum 的 revision 只创建一次。
            # A new analysis may use a different policy even though source
            # bytes and their timeline are unchanged. Persist it before jobs
            # reference the new snapshot, without rebinding the source record.
            self._repository.save_processing_policy_snapshot(self._policy_snapshot, created_at=self._now())
            return existing

        # 先验证调用方声明的 checksum，再验证存储对象的 checksum。
        actual_source_checksum = compute_source_checksum(source_path)
        if actual_source_checksum != key.source_checksum:
            raise _revision_mismatch(
                "source_checksum",
                expected=key.source_checksum,
                actual=actual_source_checksum,
            )
        storage_checksum = self._repository.read_storage_checksum(storage_key)
        if storage_checksum != key.source_checksum:
            raise _revision_mismatch(
                "storage_checksum",
                expected=key.source_checksum,
                actual=storage_checksum,
            )

        # ffprobe 提供时长、主视频流 time base 等后续时间轴所需元数据。
        probe = probe_media(source_path, self._probe_runner)
        media_fingerprint = compute_media_fingerprint(probe, key.source_checksum)
        # revision_id 和 timeline_version 都由稳定输入摘要生成，保证可复现。
        revision_id = self._revision_id(key)
        timeline_version = self._timeline_version(
            revision_id=revision_id,
            media_fingerprint=media_fingerprint,
            source_timebase=probe.primary_video_stream.time_base,
        )
        revision = OriginalVideoRevision(
            revision_id=revision_id,
            video_id=key.video_id,
            source_checksum=key.source_checksum,
            media_fingerprint=media_fingerprint,
            timeline_version=timeline_version,
            provenance=(
                f"storage:{storage_key}",
                f"ffprobe:{probe.ffprobe_version}",
                f"policy:{self._policy_snapshot.policy_snapshot_id}",
            ),
        )
        record = MediaRevisionRecord.bind(
            revision=revision,
            policy=self._policy_snapshot,
            storage_key=storage_key,
            duration_ms=self._duration_ms(probe.duration_seconds),
            source_timebase=probe.primary_video_stream.time_base,
            created_at=self._now(),
        )
        # 最后一次性写入 repository，避免留下没有完整身份信息的半成品记录。
        return self._repository.insert_source_revision(
            tenant_id=key.tenant_id,
            organization_id=key.organization_id,
            record=record,
            policy=self._policy_snapshot,
            storage_checksum=storage_checksum,
        ).record

    def get_revision(self, scope: ScopeContext) -> MediaRevisionRecord:
        """按完整 scope 读取 revision，避免跨租户或跨视频读取。"""
        if not isinstance(scope, ScopeContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "revision reads require a ScopeContext",
                details={"field": "scope"},
            )
        return self._repository.get_revision(scope)

    @property
    def trace_events(self) -> tuple[RevisionTraceEvent, ...]:
        """以只读元组形式返回发布失败等追踪事件。"""
        return tuple(self._trace_events)

    def validate_media_revision(self, revision_id: str) -> MediaReadiness:
        """汇总来源、媒体、时间轴、映射和 artifact 的就绪门禁。"""
        _require_text("revision_id", revision_id)
        metadata = self._repository.get_revision_metadata(revision_id)
        record = metadata.record
        reasons: list[str] = []

        # 校验当前存储对象仍然与 revision 记录中的 checksum 一致。
        checksum_status, checksum_reason = self._repository.check_revision_storage(
            revision_id
        )
        checksum_ok = checksum_status == "ready"
        if checksum_reason is not None:
            reasons.append(checksum_reason)

        # 检查 duration 和 source time base 是否具备合法的媒体基础信息。
        media_probe_ok = self._media_probe_is_valid(record)
        if not media_probe_ok:
            reasons.append("media_probe_invalid")

        # 重新根据身份字段计算 timeline version，识别元数据被篡改或错绑。
        timeline_ok = self._timeline_is_valid(metadata)
        if not timeline_ok:
            reasons.append("timeline_identity_mismatch")

        try:
            # 选择最新的 PTS mapping 版本，并判断它是否覆盖整个媒体时长。
            mappings = self._repository.list_pts_mappings(revision_id)
            coverage = self._mapping_coverage(record, mappings)
        except Exception as exc:
            coverage = MappingCoverage(
                complete=False,
                status="invalid",
                row_count=0,
                expected_duration_ms=record.duration_ms,
                reasons=(f"mapping_read_failed:{type(exc).__name__}",),
            )
        reasons.extend(coverage.reasons)

        try:
            # artifact 校验失败也会阻止 revision 发布，避免引用不存在的文件。
            artifact_result = self._repository.artifact_integrity_for_revision(
                revision_id
            )
            artifact_integrity = artifact_result.valid
            reasons.extend(artifact_result.reasons)
        except Exception as exc:
            artifact_integrity = False
            reasons.append(f"artifact_read_failed:{type(exc).__name__}")

        try:
            # 将各项布尔校验转换成统一的阶段状态，供 MediaReadiness 判断。
            from xihevideo_causal_qa.services.revision_service import (
                RevisionStageStatus,
            )

            checksum_stage = (
                RevisionStageStatus.READY
                if checksum_ok
                else (
                    RevisionStageStatus.FAILED_RETRYABLE
                    if checksum_status == "failed_retryable"
                    else RevisionStageStatus.INVALID
                )
            )
            media_probe_stage = (
                RevisionStageStatus.READY
                if media_probe_ok
                else RevisionStageStatus.INVALID
            )
            timeline_stage = (
                RevisionStageStatus.READY
                if timeline_ok
                else RevisionStageStatus.INVALID
            )
            mapping_stage = {
                "ready": RevisionStageStatus.READY,
                "pending": RevisionStageStatus.PENDING,
                "partial": RevisionStageStatus.INVALID,
                "invalid": RevisionStageStatus.INVALID,
            }.get(coverage.status, RevisionStageStatus.INVALID)
            artifact_stage = (
                RevisionStageStatus.READY
                if artifact_integrity
                else RevisionStageStatus.INVALID
            )
            statuses = {
                "source_checksum": checksum_stage,
                "media_probe": media_probe_stage,
                "timeline": timeline_stage,
                "mapping_coverage": mapping_stage,
                "artifact_integrity": artifact_stage,
            }
        except (ImportError, TypeError, ValueError) as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "revision readiness status enum is unavailable",
            ) from exc

        validation_status = (
            "failed_retryable"
            if checksum_status == "failed_retryable"
            else "ready"
            if not reasons
            else "invalid"
        )
        return MediaReadiness(
            revision_id=revision_id,
            checksum_ok=checksum_ok,
            timeline_ok=timeline_ok,
            mapping_coverage=coverage,
            artifact_integrity=artifact_integrity,
            required_stage_status=statuses,
            failure_reasons=tuple(dict.fromkeys(reasons)),
            validation_status=validation_status,
        )

    def commit_mapping(
        self,
        revision_id: str,
        mapping: OriginalPtsMapping,
    ) -> None:
        """校验并追加一个与 revision 身份绑定的不可变映射版本。"""
        _require_text("revision_id", revision_id)
        if not isinstance(mapping, OriginalPtsMapping):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "commit_mapping requires OriginalPtsMapping",
                details={"field": "mapping"},
            )
        metadata = self._repository.get_revision_metadata(revision_id)
        revision = metadata.record.revision
        # 映射必须指向同一个 revision、视频、来源 checksum 和 timeline version。
        mismatched = tuple(
            field
            for field, expected, actual in (
                ("revision_id", revision_id, mapping.revision.revision_id),
                ("video_id", revision.video_id, mapping.revision.video_id),
                ("source_checksum", revision.source_checksum, mapping.revision.source_checksum),
                ("timeline_version", revision.timeline_version, mapping.revision.timeline_version),
            )
            if expected != actual
        )
        if mismatched:
            raise RevisionMismatchError(
                ErrorCode.REVISION_MISMATCH,
                "mapping does not match the immutable revision identity",
                details={"mismatched_fields": mismatched},
            )
        if not isinstance(mapping.policy, ProcessingPolicySnapshot):
            raise ContractError(
                ErrorCode.MAPPING_INVALID,
                "mapping requires a frozen processing policy",
            )
        # 映射使用的处理策略也必须与 revision 创建时冻结的策略完全一致。
        policy_mismatches = tuple(
            field
            for field, expected, actual in (
                ("policy_snapshot_id", metadata.record.policy_snapshot_id, mapping.policy.policy_snapshot_id),
                ("policy_config_hash", metadata.record.policy_config_hash, mapping.policy.config_hash),
                ("sampling_profile_hash", metadata.record.sampling_profile_hash, mapping.policy.sampling_profile_hash),
            )
            if expected != actual
        )
        if policy_mismatches:
            raise RevisionMismatchError(
                ErrorCode.REVISION_MISMATCH,
                "mapping does not match the revision policy snapshot",
                details={"mismatched_fields": policy_mismatches},
            )
        threshold = mapping.policy.settings.get("mapping_max_error_ms")
        # 由公共校验器检查单调性、误差和覆盖范围等 PTS 约束。
        validation = validate_mapping(mapping, threshold)
        if not validation.valid:
            raise CausalQAError(
                ErrorCode.MAPPING_INVALID,
                "mapping validation failed",
                details={
                    "revision_id": revision_id,
                    "timestamp_mapping_version": mapping.timestamp_mapping_version,
                    "reasons": validation.reasons,
                },
            )
        # 通过 repository 追加保存，不覆盖已有映射版本，保留历史可追溯性。
        self._repository.commit_pts_mapping(
            mapping,
            committed_at=self._now(),
        )

    def publish_if_ready(
        self,
        revision_id: str,
        expected_active_revision_id: str | None,
    ) -> PublishResult:
        """只有最新就绪快照通过所有门禁后才发布 revision。"""
        _require_text("revision_id", revision_id)
        if expected_active_revision_id is not None:
            _require_text(
                "expected_active_revision_id",
                expected_active_revision_id,
            )
        # 发布前重新读取并计算 readiness，不能依赖调用方传入的旧结果。
        readiness = self.validate_media_revision(revision_id)
        current_active = self._repository.active_revision_for(revision_id)
        if not readiness.publishable:
            # 失败时保留当前 active revision，并记录候选 revision 的失败原因。
            event = self._emit_trace(
                revision_id,
                reason=";".join(readiness.failure_reasons)
                or ",".join(readiness.incomplete_stages),
                previous_revision_id=current_active,
            )
            return PublishResult(
                published=False,
                active_revision_id=current_active,
                previous_revision_id=current_active,
                error_code=ErrorCode.REVISION_NOT_READY,
                readiness=readiness,
                trace_event=event,
            )

        # repository 发布接口只需要基础阶段的门禁；完整 readiness 仍随结果返回。
        base_readiness = RevisionReadiness(
            revision_id=revision_id,
            required_stage_status={
                stage: readiness.required_stage_status[stage]
                for stage in _BASE_REQUIRED_STAGES
            },
        )
        result = self.publish_revision(
            revision_id,
            expected_active_revision_id,
            base_readiness,
        )
        if result.published:
            # 成功发布后返回本次校验快照，便于上层审计发布依据。
            return PublishResult(
                published=True,
                active_revision_id=result.active_revision_id,
                previous_revision_id=result.previous_revision_id,
                readiness=readiness,
            )
        # readiness 通过但 CAS 失败，通常表示 active revision 在并发期间发生变化。
        event = self._emit_trace(
            revision_id,
            reason="cas_conflict",
            previous_revision_id=result.active_revision_id,
        )
        return PublishResult(
            published=False,
            active_revision_id=result.active_revision_id,
            previous_revision_id=result.previous_revision_id,
            error_code=result.error_code,
            readiness=readiness,
            trace_event=event,
        )

    @staticmethod
    def _media_probe_is_valid(record: MediaRevisionRecord) -> bool:
        """判断 revision 是否包含可用的时长和正数 time base。"""
        if record.duration_ms <= 0:
            return False
        try:
            return Fraction(record.source_timebase) > 0
        except (TypeError, ValueError, ZeroDivisionError):
            return False

    def _timeline_is_valid(self, metadata: RevisionMetadata) -> bool:
        """重新计算并核对 revision 的 timeline 身份。"""
        record = metadata.record
        source_checksum = record.revision.source_checksum
        storage_checksum = metadata.storage_checksum
        if (
            # 来源 checksum 与实际存储 checksum 必须相同且格式合法。
            _SOURCE_CHECKSUM_PATTERN.fullmatch(source_checksum) is None
            or _SOURCE_CHECKSUM_PATTERN.fullmatch(storage_checksum) is None
            or source_checksum != storage_checksum
        ):
            return False
        try:
            # revision_id 和 timeline_version 都必须能由当前元数据确定性重建。
            expected_revision_id = self._revision_id(
                MediaRevisionKey(
                    tenant_id=metadata.tenant_id,
                    organization_id=metadata.organization_id,
                    video_id=record.revision.video_id,
                    source_checksum=source_checksum,
                )
            )
            expected = self._timeline_version(
                revision_id=record.revision.revision_id,
                media_fingerprint=record.revision.media_fingerprint,
                source_timebase=record.source_timebase,
            )
        except (ContractError, TypeError, ValueError):
            return False
        return (
            record.revision.revision_id == expected_revision_id
            and
            record.revision.timeline_version == expected
        )

    @staticmethod
    def _mapping_coverage(
        record: MediaRevisionRecord,
        mappings: tuple[object, ...],
    ) -> MappingCoverage:
        """评估最新映射版本是否覆盖从 0 到媒体末尾的完整范围。"""
        if not mappings:
            # 没有映射不是“空映射已完成”，而是仍处于待处理状态。
            return MappingCoverage(
                complete=False,
                status="pending",
                row_count=0,
                expected_duration_ms=record.duration_ms,
                reasons=("mapping_not_committed",),
            )
        # 同一 revision 可能有多个版本，只使用创建时间最新的版本。
        selected = max(mappings, key=lambda item: item.created_at)
        rows = tuple(selected.rows)
        reasons = list(selected.failure_reasons)
        if selected.mapping_status != "valid":
            reasons.append(f"mapping_status:{selected.mapping_status}")
        if not rows:
            reasons.append("mapping_has_no_rows")
            return MappingCoverage(
                complete=False,
                status="invalid",
                row_count=0,
                expected_duration_ms=record.duration_ms,
                timestamp_mapping_version=selected.timestamp_mapping_version,
                reasons=tuple(dict.fromkeys(reasons)),
            )

        # local/global 时间都必须严格递增，否则无法进行确定性映射。
        for previous, current in zip(rows, rows[1:]):
            if current.local_ms <= previous.local_ms:
                reasons.append("mapping_local_pts_not_monotonic")
            if current.global_ms <= previous.global_ms:
                reasons.append("mapping_global_pts_not_monotonic")
        if any(row.source_checksum != record.revision.source_checksum for row in rows):
            reasons.append("mapping_checksum_mismatch")
        try:
            record_timebase = Fraction(record.source_timebase)
            if any(Fraction(row.source_timebase) != record_timebase for row in rows):
                reasons.append("mapping_timebase_mismatch")
        except (TypeError, ValueError, ZeroDivisionError):
            reasons.append("mapping_timebase_invalid")
        if any(row.global_ms < 0 for row in rows):
            reasons.append("mapping_global_coverage_negative")

        first = rows[0]
        last = rows[-1]
        # Metadata duration uses ROUND_HALF_UP to integer milliseconds. Only
        # accept a shorter proved boundary in that same quantization bucket;
        # keep both PTS coordinates exact and require the source end to agree.
        quantized_endpoint_matches = (
            (last.local_ms + Fraction(1, 2)) // 1 == record.duration_ms
            and (last.global_ms + Fraction(1, 2)) // 1 == record.duration_ms
        )
        # 完整覆盖要求从 0 开始、覆盖到媒体时长，并且末点是边界点。
        complete = (
            not reasons
            and first.local_ms == 0
            and first.global_ms == 0
            and (last.local_ms >= record.duration_ms or quantized_endpoint_matches)
            and last.is_boundary
        )
        if not complete and not reasons:
            reasons.append("mapping_coverage_partial")
        status = "ready" if complete else "invalid" if reasons and selected.mapping_status != "valid" else "partial"
        return MappingCoverage(
            complete=complete,
            status=status,
            row_count=len(rows),
            covered_local_start_ms=first.local_ms,
            covered_local_end_ms=last.local_ms,
            expected_duration_ms=record.duration_ms,
            timestamp_mapping_version=selected.timestamp_mapping_version,
            reasons=tuple(dict.fromkeys(reasons)),
        )

    def _emit_trace(
        self,
        revision_id: str,
        *,
        reason: str,
        previous_revision_id: str | None,
    ) -> RevisionTraceEvent:
        """记录一次 revision 发布失败事件，并返回该事件。"""
        event = RevisionTraceEvent(
            event_type="media_revision_publish_failed",
            candidate_revision_id=revision_id,
            reason=reason or "unspecified",
            previous_revision_id=previous_revision_id,
        )
        self._trace_events.append(event)
        return event

    def publish_revision(
        self,
        revision_id: str,
        expected_active_revision_id: str | None,
        readiness: RevisionReadiness,
    ) -> PublishResult:
        """执行一次带 readiness 和 CAS 前置条件的 revision 发布。"""
        _require_text("revision_id", revision_id)
        if expected_active_revision_id is not None:
            _require_text(
                "expected_active_revision_id",
                expected_active_revision_id,
            )
        if not isinstance(readiness, RevisionReadiness):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "publish requires RevisionReadiness",
                details={"field": "readiness"},
            )
        if readiness.revision_id != revision_id or not readiness.publishable:
            # 调用方提供的 readiness 必须属于当前 revision 且已经可发布。
            active_revision_id = self._repository.active_revision_for(revision_id)
            return PublishResult(
                published=False,
                active_revision_id=active_revision_id,
                previous_revision_id=active_revision_id,
                error_code=ErrorCode.REVISION_NOT_READY,
            )

        # repository 在事务中执行 active revision 的 CAS 切换。
        outcome = self._repository.publish_revision(
            revision_id,
            expected_active_revision_id,
            published_at=self._now(),
        )
        return PublishResult(
            published=outcome.published,
            active_revision_id=outcome.active_revision_id,
            previous_revision_id=outcome.previous_revision_id,
            error_code=None if outcome.published else ErrorCode.CAS_CONFLICT,
        )

    def mark_revision_stale(self, revision_id: str, reason_code: str) -> None:
        """将 revision 标记为过期，并保存导致过期的原因。"""
        _require_text("revision_id", revision_id)
        _require_text("reason_code", reason_code)
        self._repository.mark_revision_stale(
            revision_id,
            reason_code,
            marked_at=self._now(),
        )

    @staticmethod
    def _revision_id(key: MediaRevisionKey) -> str:
        """根据 revision 身份摘要生成稳定且较短的 revision ID。"""
        digest = key.digest().split(":", 1)[1]
        return f"revision-{digest[:24]}"

    @staticmethod
    def _timeline_version(
        *,
        revision_id: str,
        media_fingerprint: str,
        source_timebase: str,
    ) -> str:
        """根据时间轴相关输入生成稳定的 timeline 版本号。"""
        digest = sha256_digest(
            {
                "schema_version": TIMELINE_SCHEMA_VERSION,
                "revision_id": revision_id,
                "media_fingerprint": media_fingerprint,
                "source_timebase": source_timebase,
            }
        ).split(":", 1)[1]
        return f"timeline-{digest[:24]}"

    @staticmethod
    def _duration_ms(duration_seconds: float) -> int:
        """把秒数转换为毫秒，并使用四舍五入避免浮点截断误差。"""
        return int(
            (Decimal(str(duration_seconds)) * Decimal(1000)).to_integral_value(
                rounding=ROUND_HALF_UP
            )
        )

    def _now(self) -> datetime:
        """读取并验证注入时钟返回的带时区时间。"""
        current = self._clock()
        if not isinstance(current, datetime) or current.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "revision clock must return a timezone-aware datetime",
                details={"field": "clock"},
            )
        try:
            offset = current.utcoffset()
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "revision clock must return a timezone-aware datetime",
                details={"field": "clock"},
            ) from exc
        if offset is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "revision clock must return a timezone-aware datetime",
                details={"field": "clock"},
            )
        return current


__all__ = [
    "MediaRevisionKey",
    "PublishResult",
    "RevisionReadiness",
    "RevisionService",
    "RevisionStageStatus",
]
