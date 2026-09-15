from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from fractions import Fraction
from typing import Any, Callable, Mapping

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.media.timeline import AnalysisWindowMapping
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan,
    OriginalVideoRevision,
)
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactRef


EVENT_OBSERVATION_SCHEMA_VERSION = "1.0.0"


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be an integer greater than or equal to {minimum}",
            details={"field": name},
        )
    return value


def _require_optional_int(name: str, value: object) -> int | None:
    if value is None:
        return None
    return _require_int(name, value)


def _require_probability(name: str, value: object) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a probability or None",
            details={"field": name},
        )
    resolved = float(value)
    if not 0.0 <= resolved <= 1.0:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be between zero and one",
            details={"field": name},
        )
    return resolved


def _freeze_refs(
    name: str,
    values: object,
    *,
    required: bool = False,
) -> tuple[str, ...]:
    if isinstance(values, str) or not isinstance(values, (tuple, list)):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a sequence of references",
            details={"field": name},
        )
    resolved = tuple(values)
    if required and not resolved:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must contain at least one reference",
            details={"field": name},
        )
    if any(not isinstance(item, str) or not item.strip() for item in resolved):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must contain only non-empty references",
            details={"field": name},
        )
    return tuple(dict.fromkeys(resolved))


def _require_aware(name: str, value: object) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be timezone-aware",
            details={"field": name},
        )
    try:
        offset = value.utcoffset()
    except (TypeError, ValueError, RuntimeError) as exc:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be timezone-aware",
            details={"field": name},
        ) from exc
    if offset is None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be timezone-aware",
            details={"field": name},
        )
    return value


def _require_half_open(
    field: str,
    start_ms: object,
    end_ms: object,
) -> tuple[int, int]:
    start = _require_int(f"{field}.start_ms", start_ms)
    end = _require_int(f"{field}.end_ms", end_ms)
    if end <= start:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{field} must be a non-empty half-open range",
            details={"field": field, "start_ms": start, "end_ms": end},
        )
    return start, end


def _require_timebase(value: object) -> str:
    resolved = _require_text("source_timebase", value)
    try:
        fraction = Fraction(resolved)
    except (ValueError, ZeroDivisionError) as exc:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "source_timebase must be a positive fraction",
            details={"field": "source_timebase"},
        ) from exc
    if fraction <= 0 or "/" not in resolved:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "source_timebase must be a positive fraction",
            details={"field": "source_timebase"},
        )
    return f"{fraction.numerator}/{fraction.denominator}"


class EvidenceModality(str, Enum):
    FRAME = "frame"
    AUDIO = "audio"
    ASR = "asr"
    OCR = "ocr"
    ACTION = "action"
    OBJECT = "object"
    TRACK = "track"
    SOUND = "sound"
    VLM = "vlm"


class ActionPhase(str, Enum):
    ONSET = "onset"
    ONGOING = "ongoing"
    OFFSET = "offset"
    TERMINAL = "terminal"
    OPPOSITE = "opposite"
    UNKNOWN = "unknown"


class ObservationStatus(str, Enum):
    OBSERVED = "observed"
    UNRESOLVED = "unresolved"
    STALE = "stale"
    INVALID = "invalid"


class VisibilityScope(str, Enum):
    BASE_REVISION = "base_revision"
    QUERY_OVERLAY = "query_overlay"


class VerificationStatus(str, Enum):
    CONFIRMED = "confirmed"
    EXCLUDED = "excluded"
    UNRESOLVED = "unresolved"


class BoundaryPrecision(str, Enum):
    COARSE = "coarse"
    REFINED = "refined"
    EXACT = "exact"


class BoundaryRefinementStatus(str, Enum):
    SUCCEEDED = "succeeded"
    UNRESOLVED = "unresolved"
    INVALID = "invalid"


class CoverageStatus(str, Enum):
    SEARCHED_COMPLETE = "searched_complete"
    PARTIAL = "partial"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    NOT_INDEXED = "not_indexed"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True, slots=True)
class Coverage:
    ranges: tuple[GlobalTimeSpan, ...]
    gap_ranges: tuple[GlobalTimeSpan, ...]
    status: CoverageStatus
    provenance: tuple[str, ...]

    @classmethod
    def complete(cls, ranges: tuple[GlobalTimeSpan, ...]) -> "Coverage":
        return cls(
            ranges=tuple(ranges),
            gap_ranges=(),
            status=CoverageStatus.SEARCHED_COMPLETE,
            provenance=("coverage:searched_complete",),
        )

    def __post_init__(self) -> None:
        ranges = tuple(self.ranges)
        gaps = tuple(self.gap_ranges)
        if not ranges or any(not isinstance(span, GlobalTimeSpan) for span in ranges):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "coverage requires typed global ranges",
                details={"field": "ranges"},
            )
        if any(not isinstance(span, GlobalTimeSpan) for span in gaps):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "coverage gaps require typed global ranges",
                details={"field": "gap_ranges"},
            )
        object.__setattr__(self, "ranges", ranges)
        object.__setattr__(self, "gap_ranges", gaps)
        object.__setattr__(self, "status", CoverageStatus(self.status))
        object.__setattr__(
            self,
            "provenance",
            _freeze_refs("provenance", self.provenance, required=True),
        )
        if self.status is CoverageStatus.SEARCHED_COMPLETE and gaps:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "searched_complete coverage cannot contain gaps",
                details={"field": "gap_ranges"},
            )

    @property
    def complete_search(self) -> bool:
        return self.status is CoverageStatus.SEARCHED_COMPLETE and not self.gap_ranges

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class EvidenceArtifact:
    artifact: ArtifactRef
    modality: EvidenceModality
    local_start_ms: int
    local_end_ms: int
    source_model: str
    model_version: str
    source_schema_version: str
    root_family_seed: str
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.artifact, ArtifactRef):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "evidence artifacts require a typed artifact reference",
                details={"field": "artifact"},
            )
        object.__setattr__(self, "modality", EvidenceModality(self.modality))
        start, end = _require_half_open(
            "local_range",
            self.local_start_ms,
            self.local_end_ms,
        )
        object.__setattr__(self, "local_start_ms", start)
        object.__setattr__(self, "local_end_ms", end)
        for name in (
            "source_model",
            "model_version",
            "source_schema_version",
            "root_family_seed",
        ):
            _require_text(name, getattr(self, name))
        object.__setattr__(
            self,
            "provenance",
            _freeze_refs("provenance", self.provenance, required=True),
        )


def _project_window_range(
    mapping: AnalysisWindowMapping,
    local_start_ms: int,
    local_end_ms: int,
) -> GlobalTimeSpan:
    local = mapping.local_range
    global_span = mapping.global_range
    if not (
        local.start_ms <= local_start_ms < local_end_ms <= local.end_ms
    ):
        raise ContractError(
            ErrorCode.MAPPING_INVALID,
            "local evidence range exceeds the mapped analysis window",
            details={"field": "local_range"},
        )
    local_duration = local.end_ms - local.start_ms
    global_duration = global_span.end_ms - global_span.start_ms
    if local_duration != global_duration:
        raise ContractError(
            ErrorCode.MAPPING_INVALID,
            "analysis window requires an exact range mapper for non-linear PTS",
            details={"reason_code": "exact_pts_mapper_required"},
        )
    offset = global_span.start_ms - local.start_ms
    return GlobalTimeSpan(local_start_ms + offset, local_end_ms + offset)


@dataclass(frozen=True, slots=True)
class EvidenceSpan:
    evidence_id: str
    artifact_id: str
    storage_key: str
    source_digest: str
    modality: EvidenceModality
    video_id: str
    original_video_revision_id: str
    global_start_ms: int
    global_end_ms: int
    source_model: str
    model_version: str
    source_schema_version: str
    root_family_seed: str
    root_evidence_family_id: str
    timestamp_mapping_version: str
    timeline_version: str
    source_checksum: str
    provenance: tuple[str, ...]

    @classmethod
    def from_artifact(
        cls,
        artifact: EvidenceArtifact,
        mapping: AnalysisWindowMapping,
    ) -> "EvidenceSpan":
        if not isinstance(artifact, EvidenceArtifact) or not isinstance(
            mapping, AnalysisWindowMapping
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "evidence projection requires typed artifact and mapping contracts",
            )
        scope = artifact.artifact.scope
        mismatched = tuple(
            name
            for name, expected, actual in (
                ("revision_id", mapping.context.revision_id, scope.revision_id),
                ("source_checksum", mapping.context.source_checksum, scope.source_checksum),
                ("timeline_version", mapping.context.timeline_version, scope.timeline_version),
            )
            if expected != actual
        )
        if mismatched:
            raise ContractError(
                ErrorCode.REVISION_MISMATCH,
                "evidence artifact and mapping do not share one source revision",
                details={"mismatched_fields": mismatched},
            )
        global_span = _project_window_range(
            mapping,
            artifact.local_start_ms,
            artifact.local_end_ms,
        )
        root_id = "evidence-family-" + sha256_digest(
            {
                "scope": scope,
                "seed": artifact.root_family_seed,
            }
        ).split(":", 1)[1][:24]
        identity = {
            "artifact_id": artifact.artifact.artifact_id,
            "modality": artifact.modality,
            "global_span": global_span,
            "model_version": artifact.model_version,
            "source_schema_version": artifact.source_schema_version,
            "timestamp_mapping_version": mapping.timestamp_mapping_version,
        }
        return cls(
            evidence_id=(
                "evidence-" + sha256_digest(identity).split(":", 1)[1][:24]
            ),
            artifact_id=artifact.artifact.artifact_id,
            storage_key=artifact.artifact.storage_key,
            source_digest=artifact.artifact.content_digest,
            modality=artifact.modality,
            video_id=scope.video_id,
            original_video_revision_id=scope.revision_id,
            global_start_ms=global_span.start_ms,
            global_end_ms=global_span.end_ms,
            source_model=artifact.source_model,
            model_version=artifact.model_version,
            source_schema_version=artifact.source_schema_version,
            root_family_seed=artifact.root_family_seed,
            root_evidence_family_id=root_id,
            timestamp_mapping_version=mapping.timestamp_mapping_version,
            timeline_version=scope.timeline_version,
            source_checksum=scope.source_checksum,
            provenance=tuple(
                dict.fromkeys(
                    (*artifact.provenance, f"artifact:{artifact.artifact.artifact_id}")
                )
            ),
        )

    def __post_init__(self) -> None:
        for name in (
            "evidence_id",
            "artifact_id",
            "storage_key",
            "source_digest",
            "video_id",
            "original_video_revision_id",
            "source_model",
            "model_version",
            "source_schema_version",
            "root_family_seed",
            "root_evidence_family_id",
            "timestamp_mapping_version",
            "timeline_version",
            "source_checksum",
        ):
            _require_text(name, getattr(self, name))
        object.__setattr__(self, "modality", EvidenceModality(self.modality))
        start, end = _require_half_open(
            "global_range",
            self.global_start_ms,
            self.global_end_ms,
        )
        object.__setattr__(self, "global_start_ms", start)
        object.__setattr__(self, "global_end_ms", end)
        object.__setattr__(
            self,
            "provenance",
            _freeze_refs("provenance", self.provenance, required=True),
        )

    @property
    def global_span(self) -> GlobalTimeSpan:
        return GlobalTimeSpan(self.global_start_ms, self.global_end_ms)

    @property
    def evidence_span_id(self) -> str:
        """Compatibility name used by the occurrence schema."""
        return self.evidence_id

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class ObservationContext:
    revision: OriginalVideoRevision
    mapping: AnalysisWindowMapping
    processing_shard_id: str
    analysis_window_id: str
    physical_segment_id: str | None
    requested_start_ms: int
    requested_end_ms: int
    actual_first_pts_ms: int | None
    actual_last_pts_ms: int | None
    timeline_origin_ms: int
    source_timebase: str
    source_model: str
    model_version: str
    evidence_refs: tuple[str, ...]
    root_evidence_family_ids: tuple[str, ...]
    provenance: tuple[str, ...]
    created_at: datetime
    source_schema_version: str = "action-observation-v1"
    visibility_scope: VisibilityScope = VisibilityScope.BASE_REVISION
    run_id: str | None = None
    range_mapper: Callable[[int, int], GlobalTimeSpan] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.revision, OriginalVideoRevision) or not isinstance(
            self.mapping, AnalysisWindowMapping
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "observation context requires typed revision and mapping contracts",
            )
        for name in (
            "processing_shard_id",
            "analysis_window_id",
            "source_model",
            "model_version",
            "source_schema_version",
        ):
            _require_text(name, getattr(self, name))
        if self.physical_segment_id is not None:
            _require_text("physical_segment_id", self.physical_segment_id)
        requested_start, requested_end = _require_half_open(
            "requested_range",
            self.requested_start_ms,
            self.requested_end_ms,
        )
        object.__setattr__(self, "requested_start_ms", requested_start)
        object.__setattr__(self, "requested_end_ms", requested_end)
        first = _require_optional_int("actual_first_pts_ms", self.actual_first_pts_ms)
        last = _require_optional_int("actual_last_pts_ms", self.actual_last_pts_ms)
        if (first is None) != (last is None) or (
            first is not None and last is not None and last < first
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "actual PTS bounds must be absent together or monotonically ordered",
                details={"field": "actual_pts_range"},
            )
        object.__setattr__(self, "actual_first_pts_ms", first)
        object.__setattr__(self, "actual_last_pts_ms", last)
        object.__setattr__(
            self,
            "timeline_origin_ms",
            _require_int("timeline_origin_ms", self.timeline_origin_ms),
        )
        object.__setattr__(self, "source_timebase", _require_timebase(self.source_timebase))
        object.__setattr__(
            self,
            "evidence_refs",
            _freeze_refs("evidence_refs", self.evidence_refs, required=True),
        )
        object.__setattr__(
            self,
            "root_evidence_family_ids",
            _freeze_refs(
                "root_evidence_family_ids",
                self.root_evidence_family_ids,
                required=True,
            ),
        )
        object.__setattr__(
            self,
            "provenance",
            _freeze_refs("provenance", self.provenance, required=True),
        )
        object.__setattr__(self, "created_at", _require_aware("created_at", self.created_at))
        object.__setattr__(
            self,
            "visibility_scope",
            VisibilityScope(self.visibility_scope),
        )
        if self.visibility_scope is VisibilityScope.QUERY_OVERLAY:
            _require_text("run_id", self.run_id)
        elif self.run_id is not None:
            _require_text("run_id", self.run_id)
        revision_mismatches = tuple(
            name
            for name, expected, actual in (
                ("revision_id", self.revision.revision_id, self.mapping.context.revision_id),
                (
                    "source_checksum",
                    self.revision.source_checksum,
                    self.mapping.context.source_checksum,
                ),
                (
                    "timeline_version",
                    self.revision.timeline_version,
                    self.mapping.context.timeline_version,
                ),
            )
            if expected != actual
        )
        if revision_mismatches:
            raise ContractError(
                ErrorCode.REVISION_MISMATCH,
                "observation mapping is bound to another source revision",
                details={"mismatched_fields": revision_mismatches},
            )
        if (
            self.physical_segment_id is not None
            and self.physical_segment_id != self.mapping.physical_segment_id
        ):
            raise ContractError(
                ErrorCode.MAPPING_INVALID,
                "observation physical segment differs from its mapping",
                details={"mismatched_fields": ("physical_segment_id",)},
            )
        if self.range_mapper is not None and not callable(self.range_mapper):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "range_mapper must be callable",
                details={"field": "range_mapper"},
            )

    def project_local_range(self, start_ms: int, end_ms: int) -> GlobalTimeSpan:
        start, end = _require_half_open("local_range", start_ms, end_ms)
        if self.range_mapper is None:
            return _project_window_range(self.mapping, start, end)
        projected = self.range_mapper(start, end)
        if not isinstance(projected, GlobalTimeSpan):
            raise ContractError(
                ErrorCode.MAPPING_INVALID,
                "range mapper must return a global PTS span",
                details={"reason_code": "invalid_range_mapper_result"},
            )
        return projected


@dataclass(frozen=True, slots=True)
class ActionObservation:
    observation_id: str
    video_id: str
    original_video_revision_id: str
    processing_shard_id: str
    analysis_window_id: str
    physical_segment_id: str | None
    action_type: str
    normalized_action_type: str
    action_phase: ActionPhase
    subject_refs: tuple[str, ...]
    object_refs: tuple[str, ...]
    track_refs: tuple[str, ...]
    local_start_ms: int
    local_end_ms: int
    global_start_ms: int
    global_end_ms: int
    requested_start_ms: int
    requested_end_ms: int
    actual_first_pts_ms: int | None
    actual_last_pts_ms: int | None
    timeline_origin_ms: int
    source_timebase: str
    timestamp_mapping_version: str
    confidence: float | None
    boundary_precision: BoundaryPrecision
    source_model: str
    model_version: str
    source_schema_version: str
    evidence_refs: tuple[str, ...]
    root_evidence_family_ids: tuple[str, ...]
    timeline_version: str
    source_checksum: str
    status: ObservationStatus
    visibility_scope: VisibilityScope
    run_id: str | None
    idempotency_key: str
    provenance: tuple[str, ...]
    created_at: datetime
    input_fingerprint: str | None = None
    mapping_error_ms: float = 0.0

    @classmethod
    def from_provider(
        cls,
        payload: Mapping[str, Any],
        context: ObservationContext,
    ) -> "ActionObservation":
        if not isinstance(payload, Mapping) or not isinstance(context, ObservationContext):
            raise ContractError(
                ErrorCode.OBSERVATION_INVALID,
                "provider observation requires typed payload and context",
            )
        provider_status = str(payload.get("status", "observed"))
        if provider_status not in {
            ObservationStatus.OBSERVED.value,
            ObservationStatus.UNRESOLVED.value,
        }:
            raise ContractError(
                ErrorCode.OBSERVATION_INVALID,
                "provider status does not authorize an action observation",
                details={
                    "reason_code": "provider_status_does_not_create_observation",
                    "provider_status": provider_status,
                },
            )
        from xihevideo_causal_qa.services.schema import validate_observation_payload

        validate_observation_payload(payload)
        local_start, local_end = _require_half_open(
            "local_range",
            payload.get("local_start_ms"),
            payload.get("local_end_ms"),
        )
        global_span = context.project_local_range(local_start, local_end)
        idempotency_key = _require_text(
            "idempotency_key",
            payload.get("idempotency_key"),
        )
        identity = {
            "video_id": context.revision.video_id,
            "revision_id": context.revision.revision_id,
            "idempotency_key": idempotency_key,
        }
        observation = cls(
            observation_id=(
                "observation-" + sha256_digest(identity).split(":", 1)[1][:24]
            ),
            video_id=context.revision.video_id,
            original_video_revision_id=context.revision.revision_id,
            processing_shard_id=context.processing_shard_id,
            analysis_window_id=context.analysis_window_id,
            physical_segment_id=context.physical_segment_id,
            action_type=_require_text("action_type", payload.get("action_type")),
            normalized_action_type=_require_text(
                "normalized_action_type",
                payload.get("normalized_action_type"),
            ),
            action_phase=ActionPhase(payload.get("action_phase", ActionPhase.UNKNOWN.value)),
            subject_refs=_freeze_refs("subject_refs", payload.get("subject_refs", ())),
            object_refs=_freeze_refs("object_refs", payload.get("object_refs", ())),
            track_refs=_freeze_refs("track_refs", payload.get("track_refs", ())),
            local_start_ms=local_start,
            local_end_ms=local_end,
            global_start_ms=global_span.start_ms,
            global_end_ms=global_span.end_ms,
            requested_start_ms=context.requested_start_ms,
            requested_end_ms=context.requested_end_ms,
            actual_first_pts_ms=context.actual_first_pts_ms,
            actual_last_pts_ms=context.actual_last_pts_ms,
            timeline_origin_ms=context.timeline_origin_ms,
            source_timebase=context.source_timebase,
            timestamp_mapping_version=context.mapping.timestamp_mapping_version,
            confidence=_require_probability("confidence", payload.get("confidence")),
            boundary_precision=BoundaryPrecision.COARSE,
            source_model=context.source_model,
            model_version=context.model_version,
            source_schema_version=context.source_schema_version,
            evidence_refs=context.evidence_refs,
            root_evidence_family_ids=context.root_evidence_family_ids,
            timeline_version=context.revision.timeline_version,
            source_checksum=context.revision.source_checksum,
            status=ObservationStatus(provider_status),
            visibility_scope=context.visibility_scope,
            run_id=context.run_id,
            idempotency_key=idempotency_key,
            provenance=tuple(
                dict.fromkeys(
                    (
                        *context.provenance,
                        f"mapping:{context.mapping.timestamp_mapping_version}",
                    )
                )
            ),
            created_at=context.created_at,
            input_fingerprint=(
                None
                if payload.get("input_fingerprint") is None
                else str(payload.get("input_fingerprint"))
            ),
            mapping_error_ms=float(payload.get("mapping_error_ms", 0.0)),
        )
        observation.validate_fresh(context.revision, context.mapping)
        return observation

    def __post_init__(self) -> None:
        for name in (
            "observation_id",
            "video_id",
            "original_video_revision_id",
            "processing_shard_id",
            "analysis_window_id",
            "action_type",
            "normalized_action_type",
            "source_model",
            "model_version",
            "source_schema_version",
            "timestamp_mapping_version",
            "timeline_version",
            "source_checksum",
            "idempotency_key",
        ):
            _require_text(name, getattr(self, name))
        if self.physical_segment_id is not None:
            _require_text("physical_segment_id", self.physical_segment_id)
        object.__setattr__(self, "action_phase", ActionPhase(self.action_phase))
        object.__setattr__(self, "status", ObservationStatus(self.status))
        object.__setattr__(
            self,
            "visibility_scope",
            VisibilityScope(self.visibility_scope),
        )
        object.__setattr__(
            self,
            "boundary_precision",
            BoundaryPrecision(self.boundary_precision),
        )
        if self.boundary_precision is not BoundaryPrecision.COARSE:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "raw action observations must retain coarse boundaries",
                details={"field": "boundary_precision"},
            )
        local_start, local_end = _require_half_open(
            "local_range",
            self.local_start_ms,
            self.local_end_ms,
        )
        global_start, global_end = _require_half_open(
            "global_range",
            self.global_start_ms,
            self.global_end_ms,
        )
        requested_start, requested_end = _require_half_open(
            "requested_range",
            self.requested_start_ms,
            self.requested_end_ms,
        )
        object.__setattr__(self, "local_start_ms", local_start)
        object.__setattr__(self, "local_end_ms", local_end)
        object.__setattr__(self, "global_start_ms", global_start)
        object.__setattr__(self, "global_end_ms", global_end)
        object.__setattr__(self, "requested_start_ms", requested_start)
        object.__setattr__(self, "requested_end_ms", requested_end)
        first = _require_optional_int("actual_first_pts_ms", self.actual_first_pts_ms)
        last = _require_optional_int("actual_last_pts_ms", self.actual_last_pts_ms)
        if (first is None) != (last is None) or (
            first is not None and last is not None and last < first
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "actual PTS bounds must be absent together or monotonically ordered",
                details={"field": "actual_pts_range"},
            )
        object.__setattr__(self, "actual_first_pts_ms", first)
        object.__setattr__(self, "actual_last_pts_ms", last)
        object.__setattr__(
            self,
            "timeline_origin_ms",
            _require_int("timeline_origin_ms", self.timeline_origin_ms),
        )
        object.__setattr__(self, "source_timebase", _require_timebase(self.source_timebase))
        object.__setattr__(
            self,
            "confidence",
            _require_probability("confidence", self.confidence),
        )
        for name, required in (
            ("subject_refs", False),
            ("object_refs", False),
            ("track_refs", False),
            ("evidence_refs", True),
            ("root_evidence_family_ids", True),
            ("provenance", True),
        ):
            object.__setattr__(
                self,
                name,
                _freeze_refs(name, getattr(self, name), required=required),
            )
        if self.visibility_scope is VisibilityScope.QUERY_OVERLAY:
            _require_text("run_id", self.run_id)
        elif self.run_id is not None:
            _require_text("run_id", self.run_id)
        if self.input_fingerprint is not None:
            _require_text("input_fingerprint", self.input_fingerprint)
        if (
            isinstance(self.mapping_error_ms, bool)
            or not isinstance(self.mapping_error_ms, (int, float))
            or float(self.mapping_error_ms) < 0.0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "mapping_error_ms must be a non-negative number",
                details={"field": "mapping_error_ms"},
            )
        object.__setattr__(self, "mapping_error_ms", float(self.mapping_error_ms))
        object.__setattr__(self, "created_at", _require_aware("created_at", self.created_at))

    @property
    def local_span(self) -> tuple[int, int]:
        return self.local_start_ms, self.local_end_ms

    @property
    def global_span(self) -> GlobalTimeSpan:
        return GlobalTimeSpan(self.global_start_ms, self.global_end_ms)

    def validate_fresh(
        self,
        revision: OriginalVideoRevision,
        mapping: AnalysisWindowMapping,
    ) -> None:
        if not isinstance(revision, OriginalVideoRevision) or not isinstance(
            mapping, AnalysisWindowMapping
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "freshness validation requires typed revision and mapping contracts",
            )
        revision_mismatches = tuple(
            name
            for name, expected, actual in (
                ("video_id", revision.video_id, self.video_id),
                (
                    "original_video_revision_id",
                    revision.revision_id,
                    self.original_video_revision_id,
                ),
                ("source_checksum", revision.source_checksum, self.source_checksum),
                ("timeline_version", revision.timeline_version, self.timeline_version),
                ("mapping.revision_id", revision.revision_id, mapping.context.revision_id),
                (
                    "mapping.source_checksum",
                    revision.source_checksum,
                    mapping.context.source_checksum,
                ),
                (
                    "mapping.timeline_version",
                    revision.timeline_version,
                    mapping.context.timeline_version,
                ),
            )
            if expected != actual
        )
        if revision_mismatches:
            raise ContractError(
                ErrorCode.REVISION_MISMATCH,
                "action observation is stale for the requested source revision",
                details={"mismatched_fields": revision_mismatches},
            )
        mapping_mismatches: list[str] = []
        if self.timestamp_mapping_version != mapping.timestamp_mapping_version:
            mapping_mismatches.append("timestamp_mapping_version")
        if (
            self.physical_segment_id is not None
            and self.physical_segment_id != mapping.physical_segment_id
        ):
            mapping_mismatches.append("physical_segment_id")
        if not (
            mapping.local_range.start_ms
            <= self.local_start_ms
            < self.local_end_ms
            <= mapping.local_range.end_ms
        ):
            mapping_mismatches.append("local_range")
        if not (
            mapping.global_range.start_ms
            <= self.global_start_ms
            < self.global_end_ms
            <= mapping.global_range.end_ms
        ):
            mapping_mismatches.append("global_range")
        try:
            projected = _project_window_range(
                mapping,
                self.local_start_ms,
                self.local_end_ms,
            )
        except ContractError:
            projected = None
        if projected is None or projected != self.global_span:
            mapping_mismatches.append("mapped_global_range")
        if mapping_mismatches:
            raise ContractError(
                ErrorCode.MAPPING_INVALID,
                "action observation mapping dependency is stale or invalid",
                details={
                    "mismatched_fields": tuple(dict.fromkeys(mapping_mismatches)),
                    "dependency_status": "stale",
                },
            )

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class VerificationAggregate:
    verification_aggregate_id: str
    verification_status: VerificationStatus
    observation_ids: tuple[str, ...]
    action_type: str
    subject_refs: tuple[str, ...]
    object_refs: tuple[str, ...]
    supporting_evidence_ids: tuple[str, ...]
    contradicting_evidence_ids: tuple[str, ...]
    coverage: Coverage
    required_fields_coverage: tuple[str, ...]
    conflict_summary: str | None
    verifier_model_version: str
    provenance: tuple[str, ...]
    created_at: datetime

    @classmethod
    def confirm(
        cls,
        observation_ids: tuple[str, ...],
        evidence_ids: tuple[str, ...],
        coverage: Coverage,
        *,
        action_type: str,
        subject_refs: tuple[str, ...] = (),
        object_refs: tuple[str, ...] = (),
        contradicting_evidence_ids: tuple[str, ...] = (),
        required_fields_coverage: tuple[str, ...] = ("action_type",),
        verifier_model_version: str,
        provenance: tuple[str, ...] = ("verifier:confirmed",),
        created_at: datetime | None = None,
    ) -> "VerificationAggregate":
        if not isinstance(coverage, Coverage) or not coverage.complete_search:
            raise ContractError(
                ErrorCode.OBSERVATION_INVALID,
                "confirmed verification requires complete declared coverage",
                details={"reason_code": "verification_coverage_incomplete"},
            )
        identity = {
            "verification_status": VerificationStatus.CONFIRMED,
            "observation_ids": tuple(observation_ids),
            "action_type": action_type,
            "subject_refs": tuple(subject_refs),
            "object_refs": tuple(object_refs),
            "supporting_evidence_ids": tuple(evidence_ids),
            "contradicting_evidence_ids": tuple(contradicting_evidence_ids),
            "coverage_digest": coverage.digest(),
            "required_fields_coverage": tuple(required_fields_coverage),
            "verifier_model_version": verifier_model_version,
        }
        return cls(
            verification_aggregate_id=(
                "verification-" + sha256_digest(identity).split(":", 1)[1][:24]
            ),
            verification_status=VerificationStatus.CONFIRMED,
            observation_ids=tuple(observation_ids),
            action_type=action_type,
            subject_refs=tuple(subject_refs),
            object_refs=tuple(object_refs),
            supporting_evidence_ids=tuple(evidence_ids),
            contradicting_evidence_ids=tuple(contradicting_evidence_ids),
            coverage=coverage,
            required_fields_coverage=tuple(required_fields_coverage),
            conflict_summary=None,
            verifier_model_version=verifier_model_version,
            provenance=tuple(provenance),
            created_at=created_at or datetime.now(timezone.utc),
        )

    def __post_init__(self) -> None:
        for name in (
            "verification_aggregate_id",
            "action_type",
            "verifier_model_version",
        ):
            _require_text(name, getattr(self, name))
        object.__setattr__(
            self,
            "verification_status",
            VerificationStatus(self.verification_status),
        )
        if not isinstance(self.coverage, Coverage):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "verification aggregate requires typed coverage",
                details={"field": "coverage"},
            )
        for name, required in (
            ("observation_ids", True),
            ("subject_refs", False),
            ("object_refs", False),
            ("supporting_evidence_ids", True),
            ("contradicting_evidence_ids", False),
            ("required_fields_coverage", True),
            ("provenance", True),
        ):
            object.__setattr__(
                self,
                name,
                _freeze_refs(name, getattr(self, name), required=required),
            )
        if self.conflict_summary is not None:
            _require_text("conflict_summary", self.conflict_summary)
        if (
            self.verification_status is VerificationStatus.CONFIRMED
            and not self.coverage.complete_search
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "confirmed verification cannot claim incomplete coverage",
                details={"field": "coverage"},
            )
        object.__setattr__(self, "created_at", _require_aware("created_at", self.created_at))

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class BoundaryRefinementResult:
    boundary_refinement_result_id: str
    original_start_ms: int
    original_end_ms: int
    refined_start_ms: int
    refined_end_ms: int
    boundary_precision: BoundaryPrecision
    temporal_evidence_refs: tuple[str, ...]
    refiner_model_version: str
    status: BoundaryRefinementStatus
    reason_code: str
    provenance: tuple[str, ...]
    created_at: datetime

    @classmethod
    def coarse(
        cls,
        original: GlobalTimeSpan,
        reason_code: str,
        *,
        refiner_model_version: str = "unavailable",
        provenance: tuple[str, ...] = ("boundary:coarse",),
        created_at: datetime | None = None,
    ) -> "BoundaryRefinementResult":
        if not isinstance(original, GlobalTimeSpan):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "coarse boundary fallback requires a global PTS span",
                details={"field": "original"},
            )
        identity = {
            "original": original,
            "precision": BoundaryPrecision.COARSE,
            "status": BoundaryRefinementStatus.UNRESOLVED,
            "reason_code": reason_code,
            "refiner_model_version": refiner_model_version,
        }
        return cls(
            boundary_refinement_result_id=(
                "boundary-" + sha256_digest(identity).split(":", 1)[1][:24]
            ),
            original_start_ms=original.start_ms,
            original_end_ms=original.end_ms,
            refined_start_ms=original.start_ms,
            refined_end_ms=original.end_ms,
            boundary_precision=BoundaryPrecision.COARSE,
            temporal_evidence_refs=(),
            refiner_model_version=refiner_model_version,
            status=BoundaryRefinementStatus.UNRESOLVED,
            reason_code=reason_code,
            provenance=tuple(provenance),
            created_at=created_at or datetime.now(timezone.utc),
        )

    def __post_init__(self) -> None:
        for name in (
            "boundary_refinement_result_id",
            "refiner_model_version",
            "reason_code",
        ):
            _require_text(name, getattr(self, name))
        original_start, original_end = _require_half_open(
            "original_range",
            self.original_start_ms,
            self.original_end_ms,
        )
        refined_start, refined_end = _require_half_open(
            "refined_range",
            self.refined_start_ms,
            self.refined_end_ms,
        )
        object.__setattr__(self, "original_start_ms", original_start)
        object.__setattr__(self, "original_end_ms", original_end)
        object.__setattr__(self, "refined_start_ms", refined_start)
        object.__setattr__(self, "refined_end_ms", refined_end)
        object.__setattr__(
            self,
            "boundary_precision",
            BoundaryPrecision(self.boundary_precision),
        )
        object.__setattr__(self, "status", BoundaryRefinementStatus(self.status))
        if refined_start < original_start or refined_end > original_end:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "refined boundary must remain inside the original coarse range",
                details={"reason_code": "boundary_outside_original_range"},
            )
        object.__setattr__(
            self,
            "temporal_evidence_refs",
            _freeze_refs("temporal_evidence_refs", self.temporal_evidence_refs),
        )
        object.__setattr__(
            self,
            "provenance",
            _freeze_refs("provenance", self.provenance, required=True),
        )
        if self.status is not BoundaryRefinementStatus.SUCCEEDED and (
            self.refined_start_ms != self.original_start_ms
            or self.refined_end_ms != self.original_end_ms
            or self.boundary_precision is not BoundaryPrecision.COARSE
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "failed boundary refinement must preserve the original coarse range",
                details={"field": "refined_range"},
            )
        object.__setattr__(self, "created_at", _require_aware("created_at", self.created_at))

    @property
    def original_span(self) -> GlobalTimeSpan:
        return GlobalTimeSpan(self.original_start_ms, self.original_end_ms)

    @property
    def refined_span(self) -> GlobalTimeSpan:
        return GlobalTimeSpan(self.refined_start_ms, self.refined_end_ms)

    def digest(self) -> str:
        return sha256_digest(self)


EVENT_OBSERVATION_SCHEMA_DIGEST = sha256_digest(
    {
        "version": EVENT_OBSERVATION_SCHEMA_VERSION,
        "objects": {
            cls.__name__: tuple(cls.__dataclass_fields__)
            for cls in (
                Coverage,
                EvidenceArtifact,
                EvidenceSpan,
                ObservationContext,
                ActionObservation,
                VerificationAggregate,
                BoundaryRefinementResult,
            )
        },
    }
)


__all__ = [
    "ActionObservation",
    "ActionPhase",
    "BoundaryPrecision",
    "BoundaryRefinementResult",
    "BoundaryRefinementStatus",
    "Coverage",
    "CoverageStatus",
    "EVENT_OBSERVATION_SCHEMA_DIGEST",
    "EVENT_OBSERVATION_SCHEMA_VERSION",
    "EvidenceArtifact",
    "EvidenceModality",
    "EvidenceSpan",
    "ObservationContext",
    "ObservationStatus",
    "VerificationAggregate",
    "VerificationStatus",
    "VisibilityScope",
]
