from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan,
    OriginalVideoRevision,
    ProcessingPolicySnapshot,
)


PREPROCESSING_SCHEMA_VERSION = "1.0.0"

_SCAN_POLICY_KEYS = (
    "scan_version",
    "scan_resolution",
    "scan_step_ms",
    "motion_peak_method",
    "motion_peak_percentile",
    "motion_peak_z_threshold",
    "motion_peak_min_distance_seconds",
    "motion_peak_merge_window_seconds",
    "motion_peak_algorithm_version",
    "motion_normalization_version",
    "minimum_scan_samples",
)


def _require_text(name: str, value: object, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be an integer greater than or equal to {minimum}",
            details={"field": name},
        )
    return value


def _require_float(
    name: str,
    value: object,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a finite number",
            details={"field": name},
        )
    resolved = float(value)
    if not math.isfinite(resolved):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a finite number",
            details={"field": name},
        )
    if minimum is not None and resolved < minimum:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} is below its minimum",
            details={"field": name, "minimum": minimum},
        )
    if maximum is not None and resolved > maximum:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} is above its maximum",
            details={"field": name, "maximum": maximum},
        )
    return resolved


def _freeze_refs(
    name: str,
    values: tuple[str, ...],
    *,
    required: bool = False,
) -> tuple[str, ...]:
    frozen = tuple(values)
    if required and not frozen:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must contain at least one reference",
            details={"field": name},
        )
    if any(not isinstance(value, str) or not value.strip() for value in frozen):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must contain non-empty references",
            details={"field": name},
        )
    return frozen


def scan_config_payload(policy: ProcessingPolicySnapshot) -> dict[str, Any]:
    if not isinstance(policy, ProcessingPolicySnapshot):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "scan configuration requires a processing policy snapshot",
            details={"field": "policy"},
        )
    return {
        key: policy.settings[key]
        for key in _SCAN_POLICY_KEYS
        if key in policy.settings
    }


def scan_config_hash(policy: ProcessingPolicySnapshot) -> str:
    return sha256_digest(scan_config_payload(policy))


class ScanStatus(str, Enum):
    SUCCEEDED = "succeeded"
    PARTIAL = "partial"
    FAILED = "failed"


class MotionPeakMethod(str, Enum):
    OPTICAL_FLOW_MEAN = "optical_flow_mean"
    NORMALIZED_GRAY_DIFF = "normalized_gray_diff"


class BoundaryDecisionKind(str, Enum):
    ADOPTED = "adopted"
    MERGED = "merged"
    IGNORED = "ignored"


class ShardStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class MotionSample:
    timestamp_ms: int
    scan_motion_score: float

    def __post_init__(self) -> None:
        _require_int("timestamp_ms", self.timestamp_ms)
        object.__setattr__(
            self,
            "scan_motion_score",
            _require_float("scan_motion_score", self.scan_motion_score, minimum=0.0),
        )


@dataclass(frozen=True, slots=True)
class MotionPeakGroup:
    peak_group_id: str
    member_timestamps_ms: tuple[int, ...]
    span: GlobalTimeSpan
    representative_timestamp_ms: int
    scan_motion_score: float
    percentile: float
    robust_z_score: float | None
    merge_reason: str
    suppress_reason: str | None

    def __post_init__(self) -> None:
        _require_text("peak_group_id", self.peak_group_id)
        members = tuple(self.member_timestamps_ms)
        if not members or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in members
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "motion peak groups require non-negative member timestamps",
                details={"field": "member_timestamps_ms"},
            )
        if members != tuple(sorted(set(members))):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "motion peak member timestamps must be sorted and unique",
                details={"field": "member_timestamps_ms"},
            )
        object.__setattr__(self, "member_timestamps_ms", members)
        if not isinstance(self.span, GlobalTimeSpan):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "motion peak span must use original global PTS",
            )
        _require_int("representative_timestamp_ms", self.representative_timestamp_ms)
        if self.representative_timestamp_ms not in members:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "motion peak representative must be a group member",
                details={"field": "representative_timestamp_ms"},
            )
        object.__setattr__(
            self,
            "scan_motion_score",
            _require_float("scan_motion_score", self.scan_motion_score, minimum=0.0),
        )
        object.__setattr__(
            self,
            "percentile",
            _require_float("percentile", self.percentile, minimum=0.0, maximum=1.0),
        )
        if self.robust_z_score is not None:
            object.__setattr__(
                self,
                "robust_z_score",
                _require_float("robust_z_score", self.robust_z_score),
            )
        _require_text("merge_reason", self.merge_reason)
        _require_text("suppress_reason", self.suppress_reason, optional=True)

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class ScanManifest:
    scan_manifest_id: str
    original_video_revision_id: str
    source_checksum: str
    timeline_version: str
    scan_version: str
    scan_resolution: str
    scan_step_ms: int
    motion_peak_method: MotionPeakMethod
    algorithm_version: str
    normalization_version: str
    motion_peak_percentile: float
    motion_peak_z_threshold: float
    motion_peak_min_distance_seconds: float
    motion_peak_merge_window_seconds: float
    motion_score_median: float
    motion_score_mad: float
    motion_score_p95: float
    sample_count: int
    motion_peak_groups: tuple[MotionPeakGroup, ...]
    scene_ranges: tuple[GlobalTimeSpan, ...]
    silence_ranges: tuple[GlobalTimeSpan, ...]
    black_ranges: tuple[GlobalTimeSpan, ...]
    coverage_ranges: tuple[GlobalTimeSpan, ...]
    gap_ranges: tuple[GlobalTimeSpan, ...]
    status: ScanStatus
    fallback_reason: str | None
    degraded_reasons: tuple[str, ...]
    config_hash: str
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "scan_manifest_id",
            "original_video_revision_id",
            "source_checksum",
            "timeline_version",
            "scan_version",
            "scan_resolution",
            "algorithm_version",
            "normalization_version",
            "config_hash",
        ):
            _require_text(name, getattr(self, name))
        _require_int("scan_step_ms", self.scan_step_ms, minimum=1)
        _require_int("sample_count", self.sample_count)
        try:
            object.__setattr__(self, "motion_peak_method", MotionPeakMethod(self.motion_peak_method))
            object.__setattr__(self, "status", ScanStatus(self.status))
        except (TypeError, ValueError) as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "scan manifest contains an unknown enum value",
            ) from exc
        for name, minimum, maximum in (
            ("motion_peak_percentile", 0.0, 1.0),
            ("motion_peak_z_threshold", 0.0, None),
            ("motion_peak_min_distance_seconds", 0.0, None),
            ("motion_peak_merge_window_seconds", 0.0, None),
            ("motion_score_median", 0.0, None),
            ("motion_score_mad", 0.0, None),
            ("motion_score_p95", 0.0, None),
        ):
            object.__setattr__(
                self,
                name,
                _require_float(name, getattr(self, name), minimum=minimum, maximum=maximum),
            )
        object.__setattr__(self, "motion_peak_groups", tuple(self.motion_peak_groups))
        for name in (
            "scene_ranges",
            "silence_ranges",
            "black_ranges",
            "coverage_ranges",
            "gap_ranges",
        ):
            ranges = tuple(getattr(self, name))
            if any(not isinstance(span, GlobalTimeSpan) for span in ranges):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    f"{name} must use original global PTS ranges",
                    details={"field": name},
                )
            object.__setattr__(self, name, ranges)
        _require_text("fallback_reason", self.fallback_reason, optional=True)
        object.__setattr__(
            self,
            "degraded_reasons",
            _freeze_refs("degraded_reasons", self.degraded_reasons),
        )
        object.__setattr__(
            self,
            "provenance",
            _freeze_refs("provenance", self.provenance, required=True),
        )
        if self.status is ScanStatus.SUCCEEDED and self.gap_ranges:
            raise ContractError(
                ErrorCode.MANIFEST_INVALID,
                "a succeeded scan manifest cannot contain coverage gaps",
                details={"reason_code": "scan_gap_on_succeeded_manifest"},
            )
        if self.status is ScanStatus.FAILED and self.coverage_ranges:
            raise ContractError(
                ErrorCode.MANIFEST_INVALID,
                "a failed scan manifest cannot claim coverage",
                details={"reason_code": "failed_scan_claims_coverage"},
            )

    def validate_for(
        self,
        revision: OriginalVideoRevision,
        policy: ProcessingPolicySnapshot,
    ) -> None:
        if not isinstance(revision, OriginalVideoRevision) or not isinstance(
            policy, ProcessingPolicySnapshot
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "manifest validation requires typed revision and policy contracts",
            )
        expected = {
            "original_video_revision_id": revision.revision_id,
            "source_checksum": revision.source_checksum,
            "timeline_version": revision.timeline_version,
            "config_hash": scan_config_hash(policy),
        }
        mismatched = tuple(
            name for name, value in expected.items() if getattr(self, name) != value
        )
        if mismatched:
            raise ContractError(
                ErrorCode.MANIFEST_INVALID,
                "scan manifest does not match the requested revision and scan configuration",
                details={
                    "reason_code": "manifest_incompatible",
                    "mismatched_fields": mismatched,
                },
            )

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class Segment:
    segment_id: str
    ordinal: int
    span: GlobalTimeSpan

    def __post_init__(self) -> None:
        _require_text("segment_id", self.segment_id)
        _require_int("ordinal", self.ordinal)
        if not isinstance(self.span, GlobalTimeSpan):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "segment span must use original global PTS",
            )


@dataclass(frozen=True, slots=True)
class BoundaryDecision:
    manifest_peak_id: str
    decision: BoundaryDecisionKind
    reason: str

    def __post_init__(self) -> None:
        _require_text("manifest_peak_id", self.manifest_peak_id)
        _require_text("reason", self.reason)
        try:
            object.__setattr__(self, "decision", BoundaryDecisionKind(self.decision))
        except (TypeError, ValueError) as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "boundary decision kind is not recognized",
            ) from exc


@dataclass(frozen=True, slots=True)
class CoverageValidation:
    valid: bool
    reason_codes: tuple[str, ...]
    gap_ranges: tuple[GlobalTimeSpan, ...]
    covered_duration_ms: int


@dataclass(frozen=True, slots=True)
class SegmentPlan:
    segment_plan_id: str
    revision_id: str
    scan_manifest_id: str
    plan_version: str
    segments: tuple[Segment, ...]
    boundary_decisions: tuple[BoundaryDecision, ...]
    motion_peak_refs: tuple[str, ...]
    coverage_ranges: tuple[GlobalTimeSpan, ...]
    gap_ranges: tuple[GlobalTimeSpan, ...]
    status: str
    reason_codes: tuple[str, ...]
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "segment_plan_id",
            "revision_id",
            "scan_manifest_id",
            "plan_version",
            "status",
        ):
            _require_text(name, getattr(self, name))
        segments = tuple(self.segments)
        if any(not isinstance(segment, Segment) for segment in segments):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "segment plans require typed segments",
            )
        object.__setattr__(self, "segments", segments)
        object.__setattr__(self, "boundary_decisions", tuple(self.boundary_decisions))
        object.__setattr__(
            self,
            "motion_peak_refs",
            _freeze_refs("motion_peak_refs", self.motion_peak_refs),
        )
        object.__setattr__(self, "coverage_ranges", tuple(self.coverage_ranges))
        object.__setattr__(self, "gap_ranges", tuple(self.gap_ranges))
        object.__setattr__(self, "reason_codes", _freeze_refs("reason_codes", self.reason_codes))
        object.__setattr__(
            self,
            "provenance",
            _freeze_refs("provenance", self.provenance, required=True),
        )

    def validate_coverage(self, duration_ms: int) -> CoverageValidation:
        _require_int("duration_ms", duration_ms, minimum=1)
        ordered = sorted(self.segments, key=lambda segment: (segment.span.start_ms, segment.ordinal))
        reason_codes: list[str] = []
        gap_ranges: list[GlobalTimeSpan] = []
        cursor = 0
        covered = 0
        saw_overlap = False
        saw_gap = False
        for expected_ordinal, segment in enumerate(ordered):
            if segment.ordinal != expected_ordinal and "segment_ordinal_invalid" not in reason_codes:
                reason_codes.append("segment_ordinal_invalid")
            if segment.span.start_ms < cursor:
                saw_overlap = True
            elif segment.span.start_ms > cursor:
                saw_gap = True
                gap_ranges.append(GlobalTimeSpan(cursor, segment.span.start_ms))
            uncovered_start = max(cursor, segment.span.start_ms)
            covered += max(0, segment.span.end_ms - uncovered_start)
            cursor = max(cursor, segment.span.end_ms)
        if cursor < duration_ms:
            saw_gap = True
            gap_ranges.append(GlobalTimeSpan(cursor, duration_ms))
        if cursor > duration_ms:
            reason_codes.append("segment_out_of_bounds")
        if saw_overlap:
            reason_codes.insert(0, "segment_overlap")
        if saw_gap:
            insert_at = 1 if saw_overlap else 0
            reason_codes.insert(insert_at, "segment_gap")
        return CoverageValidation(
            valid=not reason_codes,
            reason_codes=tuple(dict.fromkeys(reason_codes)),
            gap_ranges=tuple(gap_ranges),
            covered_duration_ms=min(duration_ms, covered),
        )

    @property
    def exhaustive_ready(self) -> bool:
        return self.status == "ready" and not self.gap_ranges

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class ProcessingShard:
    processing_shard_id: str
    segment_id: str
    ordinal: int
    span: GlobalTimeSpan
    status: ShardStatus
    checkpoint_ref: str | None
    idempotency_key: str

    def __post_init__(self) -> None:
        for name in ("processing_shard_id", "segment_id", "idempotency_key"):
            _require_text(name, getattr(self, name))
        _require_int("ordinal", self.ordinal)
        if not isinstance(self.span, GlobalTimeSpan):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "processing shard span must use original global PTS",
            )
        try:
            object.__setattr__(self, "status", ShardStatus(self.status))
        except (TypeError, ValueError) as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "processing shard status is not recognized",
            ) from exc
        _require_text("checkpoint_ref", self.checkpoint_ref, optional=True)


@dataclass(frozen=True, slots=True)
class AnalysisWindow:
    analysis_window_id: str
    shard_id: str
    span: GlobalTimeSpan
    context_before_ms: int
    context_after_ms: int
    mapping_status: str

    @classmethod
    def from_shard(
        cls,
        shard: ProcessingShard,
        context_before_ms: int,
        context_after_ms: int,
        duration_ms: int,
    ) -> "AnalysisWindow":
        if not isinstance(shard, ProcessingShard):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "analysis windows require a typed processing shard",
            )
        _require_int("context_before_ms", context_before_ms)
        _require_int("context_after_ms", context_after_ms)
        _require_int("duration_ms", duration_ms, minimum=1)
        start_ms = max(0, shard.span.start_ms - context_before_ms)
        end_ms = min(duration_ms, shard.span.end_ms + context_after_ms)
        before = shard.span.start_ms - start_ms
        after = end_ms - shard.span.end_ms
        identity = {
            "shard_id": shard.processing_shard_id,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "context_before_ms": before,
            "context_after_ms": after,
        }
        digest = sha256_digest(identity).split(":", 1)[1][:24]
        return cls(
            analysis_window_id=f"analysis-window-{digest}",
            shard_id=shard.processing_shard_id,
            span=GlobalTimeSpan(start_ms, end_ms),
            context_before_ms=before,
            context_after_ms=after,
            mapping_status="pending",
        )

    def __post_init__(self) -> None:
        _require_text("analysis_window_id", self.analysis_window_id)
        _require_text("shard_id", self.shard_id)
        _require_text("mapping_status", self.mapping_status)
        _require_int("context_before_ms", self.context_before_ms)
        _require_int("context_after_ms", self.context_after_ms)
        if not isinstance(self.span, GlobalTimeSpan):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "analysis window span must use original global PTS",
            )


PREPROCESSING_SCHEMA_DIGEST = sha256_digest(
    {
        "version": PREPROCESSING_SCHEMA_VERSION,
        "scan_policy_keys": _SCAN_POLICY_KEYS,
        "objects": {
            cls.__name__: tuple(cls.__dataclass_fields__)
            for cls in (
                MotionSample,
                MotionPeakGroup,
                ScanManifest,
                Segment,
                BoundaryDecision,
                CoverageValidation,
                SegmentPlan,
                ProcessingShard,
                AnalysisWindow,
            )
        },
    }
)


__all__ = [
    "AnalysisWindow",
    "BoundaryDecision",
    "BoundaryDecisionKind",
    "CoverageValidation",
    "MotionPeakGroup",
    "MotionPeakMethod",
    "MotionSample",
    "PREPROCESSING_SCHEMA_DIGEST",
    "PREPROCESSING_SCHEMA_VERSION",
    "ProcessingShard",
    "ScanManifest",
    "ScanStatus",
    "Segment",
    "SegmentPlan",
    "ShardStatus",
    "scan_config_hash",
    "scan_config_payload",
]
