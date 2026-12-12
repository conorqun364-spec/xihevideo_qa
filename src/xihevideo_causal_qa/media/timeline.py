from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from fractions import Fraction

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.media.ffprobe_timestamps import RawTimestamp
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan,
    OriginalVideoRevision,
    ProcessingPolicySnapshot,
    RevisionMismatchError,
    TimeBasis,
)
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactRef


TIMELINE_SCHEMA_VERSION = "1.1.0"
_TIMEBASE_PATTERN = re.compile(r"[0-9]+/[0-9]+")


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )


def _normalize_timebase(value: str) -> str:
    if _TIMEBASE_PATTERN.fullmatch(value) is None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "source_timebase must be a positive numerator/denominator fraction",
            details={"field": "source_timebase"},
        )
    try:
        timebase = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "source_timebase must be a positive numerator/denominator fraction",
            details={"field": "source_timebase"},
        ) from exc
    if timebase <= 0:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "source_timebase must be a positive numerator/denominator fraction",
            details={"field": "source_timebase"},
        )
    return f"{timebase.numerator}/{timebase.denominator}"


class MediaRevisionStatus(str, Enum):
    STAGED = "staged"
    ACTIVE = "active"
    STALE = "stale"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class MediaRevisionRecord:
    revision: OriginalVideoRevision
    policy_snapshot_id: str
    policy_config_hash: str
    sampling_profile_hash: str
    storage_key: str
    duration_ms: int
    source_timebase: str
    created_at: datetime

    @classmethod
    def bind(
        cls,
        revision: OriginalVideoRevision,
        policy: ProcessingPolicySnapshot,
        storage_key: str,
        duration_ms: int,
        source_timebase: str,
        created_at: datetime,
    ) -> "MediaRevisionRecord":
        if not isinstance(policy, ProcessingPolicySnapshot):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "media revisions require a typed Phase 0 processing policy snapshot",
                details={"field": "policy"},
            )
        return cls(
            revision=revision,
            policy_snapshot_id=policy.policy_snapshot_id,
            policy_config_hash=policy.config_hash,
            sampling_profile_hash=policy.sampling_profile_hash,
            storage_key=storage_key,
            duration_ms=duration_ms,
            source_timebase=source_timebase,
            created_at=created_at,
        )

    def __post_init__(self) -> None:
        if not isinstance(self.revision, OriginalVideoRevision):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "media revisions require a typed Phase 0 original video revision",
                details={"field": "revision"},
            )
        for name in (
            "policy_snapshot_id",
            "policy_config_hash",
            "sampling_profile_hash",
            "storage_key",
            "source_timebase",
        ):
            _require_text(name, getattr(self, name))
        object.__setattr__(
            self,
            "source_timebase",
            _normalize_timebase(self.source_timebase),
        )
        if (
            isinstance(self.duration_ms, bool)
            or not isinstance(self.duration_ms, int)
            or self.duration_ms < 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "duration_ms must be a non-negative integer",
                details={"field": "duration_ms"},
            )
        if not isinstance(self.created_at, datetime) or self.created_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "created_at must be a timezone-aware datetime",
                details={"field": "created_at"},
            )
        try:
            utc_offset = self.created_at.utcoffset()
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "created_at must be a timezone-aware datetime",
                details={"field": "created_at"},
            ) from exc
        if utc_offset is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "created_at must be a timezone-aware datetime",
                details={"field": "created_at"},
            )

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class LocalTimeSpan:
    start_ms: int
    end_ms: int
    time_basis: TimeBasis

    def __post_init__(self) -> None:
        try:
            basis = TimeBasis(self.time_basis)
        except (TypeError, ValueError) as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "time_basis is not recognized",
                details={"time_basis": self.time_basis},
            ) from exc
        object.__setattr__(self, "time_basis", basis)
        if basis not in {
            TimeBasis.PHYSICAL_SEGMENT_LOCAL,
            TimeBasis.ANALYSIS_WINDOW_LOCAL,
        }:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "local time spans require a physical-segment or analysis-window basis",
                details={"time_basis": basis.value},
            )
        if (
            isinstance(self.start_ms, bool)
            or isinstance(self.end_ms, bool)
            or not isinstance(self.start_ms, int)
            or not isinstance(self.end_ms, int)
            or self.start_ms < 0
            or self.end_ms <= self.start_ms
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "local time spans must be non-empty half-open integer millisecond ranges",
                details={"start_ms": self.start_ms, "end_ms": self.end_ms},
            )

    def contains(self, timestamp_ms: int) -> bool:
        return self.start_ms <= timestamp_ms < self.end_ms

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class TimelineContext:
    revision_id: str
    source_checksum: str
    timeline_version: str

    def __post_init__(self) -> None:
        for name in ("revision_id", "source_checksum", "timeline_version"):
            _require_text(name, getattr(self, name))

    def require(
        self,
        revision_id: str,
        source_checksum: str,
        timeline_version: str,
    ) -> None:
        supplied = {
            "revision_id": revision_id,
            "source_checksum": source_checksum,
            "timeline_version": timeline_version,
        }
        for name, value in supplied.items():
            _require_text(name, value)

        mismatched = tuple(
            name for name, value in supplied.items() if getattr(self, name) != value
        )
        if not mismatched:
            return

        error_code = (
            ErrorCode.TIMELINE_MISMATCH
            if mismatched == ("timeline_version",)
            else ErrorCode.REVISION_MISMATCH
        )
        raise RevisionMismatchError(
            error_code,
            "media timeline context does not match the required revision identity",
            details={
                "mismatched_fields": mismatched,
                "expected_context_digest": self.digest(),
                "actual_context_digest": sha256_digest(supplied),
            },
        )

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class TimestampPair:
    """Corresponding observed local/source PTS, with a measured error bound."""

    local: RawTimestamp
    original: RawTimestamp
    source_checksum: str
    mapping_error_ms: Fraction = Fraction(0)


@dataclass(frozen=True, slots=True)
class PtsMappingRow:
    local_pts: int
    local_timebase: str
    original_pts: int
    source_timebase: str
    source_checksum: str
    local_ms: Fraction
    global_ms: Fraction
    requested_start_ms: int
    actual_first_decode_pts_ms: Fraction
    mapping_error_ms: Fraction
    timestamp_mapping_version: str
    mapping_status: str
    is_boundary: bool = False


@dataclass(frozen=True, slots=True)
class OriginalPtsMapping:
    # 这份时间映射所属的具体视频 revision。
    revision: OriginalVideoRevision
    # 生成映射时使用的、被冻结的媒体处理策略。
    policy: ProcessingPolicySnapshot | None
    # 原始观测到的局部 PTS 与原始视频 PTS 的配对数据。
    timestamps: tuple[TimestampPair, ...]
    # 经过规范化和计算后，准备持久化到数据库的映射行。
    rows: tuple[PtsMappingRow, ...]
    # 原始视频时间轴的起点，单位为毫秒。
    source_origin_ms: Fraction
    # 本次处理请求的起始时间，单位为毫秒。
    requested_start_ms: int
    # 时间戳数据采用的排序方式。
    timestamp_order: str
    # 这套时间映射的版本号，用于区分不同映射结果。
    timestamp_mapping_version: str
    # 当前映射的状态，例如 valid、invalid 或 pending。
    mapping_status: str
    # 映射失败或覆盖不完整时记录的原因。
    failure_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("timestamps", "rows", "failure_reasons"):
            object.__setattr__(self, name, tuple(getattr(self, name)))

    @property
    def timeline_origin_ms(self) -> Fraction:
        return self.rows[0].global_ms if self.rows else Fraction(0)

    @property
    def actual_first_decode_pts_ms(self) -> Fraction:
        return self.rows[0].actual_first_decode_pts_ms if self.rows else Fraction(0)


@dataclass(frozen=True, slots=True)
class MappingValidation:
    valid: bool
    mapping_status: str
    max_error_ms: Fraction
    reasons: tuple[str, ...]
    timestamp_mapping_version: str

    @property
    def publishable(self) -> bool:
        return self.valid

    @property
    def error_code(self) -> ErrorCode | None:
        return None if self.valid else ErrorCode.MAPPING_INVALID


@dataclass(frozen=True, slots=True)
class MappedRange:
    local_range: LocalTimeSpan
    global_range: GlobalTimeSpan
    exact_start_ms: Fraction
    exact_end_ms: Fraction
    mapping_error_ms: Fraction
    timestamp_mapping_version: str


@dataclass(frozen=True, slots=True)
class PhysicalSegment:
    """Shared media cache metadata; persistence/GC belongs to Task 3A.5."""

    physical_segment_id: str
    artifact: ArtifactRef
    requested_range: GlobalTimeSpan
    actual_range: GlobalTimeSpan
    timeline_origin_ms: Fraction
    source_timebase: str
    timestamp_mapping_version: str
    policy_config_hash: str
    content_hash: str
    provenance: tuple[str, ...]
    ref_count: int = 0
    expires_at: datetime | None = None
    cache_status: str = "ready"

    def __post_init__(self) -> None:
        object.__setattr__(self, "provenance", tuple(self.provenance))


@dataclass(frozen=True, slots=True)
class AnalysisWindowMapping:
    physical_segment_id: str
    context: TimelineContext
    local_range: LocalTimeSpan
    global_range: GlobalTimeSpan
    timestamp_mapping_version: str
    policy_config_hash: str

    def require_fresh(self, mapping: OriginalPtsMapping) -> None:
        # Import locally to keep timeline DTOs independent of mapper initialization.
        from xihevideo_causal_qa.media.pts_mapping import require_mapping_dependency

        require_mapping_dependency(self, mapping)


TIMELINE_SCHEMA_DIGEST = sha256_digest(
    {
        "version": TIMELINE_SCHEMA_VERSION,
        "objects": {
            "MediaRevisionRecord": (
                "revision",
                "policy_snapshot_id",
                "policy_config_hash",
                "sampling_profile_hash",
                "storage_key",
                "duration_ms",
                "source_timebase",
                "created_at",
            ),
            "MediaRevisionStatus": tuple(status.value for status in MediaRevisionStatus),
            "LocalTimeSpan": ("start_ms", "end_ms", "time_basis"),
            "TimelineContext": (
                "revision_id",
                "source_checksum",
                "timeline_version",
            ),
            **{
                cls.__name__: tuple(cls.__dataclass_fields__)
                for cls in (
                    TimestampPair, PtsMappingRow, OriginalPtsMapping,
                    MappingValidation, MappedRange, PhysicalSegment,
                    AnalysisWindowMapping,
                )
            },
        },
    }
)


__all__ = [
    "AnalysisWindowMapping",
    "LocalTimeSpan",
    "MediaRevisionRecord",
    "MediaRevisionStatus",
    "MappedRange",
    "MappingValidation",
    "OriginalPtsMapping",
    "PhysicalSegment",
    "PtsMappingRow",
    "TIMELINE_SCHEMA_DIGEST",
    "TIMELINE_SCHEMA_VERSION",
    "TimelineContext",
    "TimestampPair",
]
