from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Mapping, Sequence

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.events.observation import (
    ActionObservation,
    Coverage,
    CoverageStatus,
    EvidenceSpan,
    ObservationContext,
    ObservationStatus,
    VisibilityScope,
)
from xihevideo_causal_qa.media.timeline import AnalysisWindowMapping
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import OriginalVideoRevision
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactRef


PROJECTION_SCHEMA_VERSION = "1.0.0"


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value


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
            f"{name} must contain non-empty references",
            details={"field": name},
        )
    return tuple(dict.fromkeys(resolved))


def _require_aware(name: str, value: object) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be timezone-aware",
            details={"field": name},
        )
    return value


class ProviderStatus(str, Enum):
    SUCCEEDED = "succeeded"
    PARTIAL = "partial"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    FAILED_RETRYABLE = "failed_retryable"
    FAILED_TERMINAL = "failed_terminal"


class ProjectionStatus(str, Enum):
    PROJECTED = "projected"
    PROJECTION_INVALID = "projection_invalid"
    PROVIDER_UNAVAILABLE = "provider_unavailable"


@dataclass(frozen=True, slots=True)
class ProjectionContext:
    provider_name: str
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
    source_schema_version: str
    raw_artifact_ref: ArtifactRef
    provenance: tuple[str, ...]
    created_at: datetime
    visibility_scope: VisibilityScope = VisibilityScope.BASE_REVISION
    run_id: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "provider_name",
            "processing_shard_id",
            "analysis_window_id",
            "source_timebase",
            "source_model",
            "model_version",
            "source_schema_version",
        ):
            _require_text(name, getattr(self, name))
        if not isinstance(self.revision, OriginalVideoRevision) or not isinstance(
            self.mapping, AnalysisWindowMapping
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "projection context requires typed revision and mapping contracts",
            )
        if not isinstance(self.raw_artifact_ref, ArtifactRef):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "projection context requires a typed raw artifact reference",
                details={"field": "raw_artifact_ref"},
            )
        scope = self.raw_artifact_ref.scope
        mismatched = tuple(
            name
            for name, expected, actual in (
                ("video_id", self.revision.video_id, scope.video_id),
                ("revision_id", self.revision.revision_id, scope.revision_id),
                ("source_checksum", self.revision.source_checksum, scope.source_checksum),
                ("timeline_version", self.revision.timeline_version, scope.timeline_version),
                ("mapping_revision", self.revision.revision_id, self.mapping.context.revision_id),
                (
                    "mapping_checksum",
                    self.revision.source_checksum,
                    self.mapping.context.source_checksum,
                ),
                (
                    "mapping_timeline",
                    self.revision.timeline_version,
                    self.mapping.context.timeline_version,
                ),
            )
            if expected != actual
        )
        if mismatched:
            raise ContractError(
                ErrorCode.REVISION_MISMATCH,
                "projection context mixes source revision identities",
                details={"mismatched_fields": mismatched},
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

    def observation_context(
        self,
        evidence_refs: tuple[str, ...],
        root_evidence_family_ids: tuple[str, ...],
        *,
        source_schema_version: str | None = None,
    ) -> ObservationContext:
        return ObservationContext(
            revision=self.revision,
            mapping=self.mapping,
            processing_shard_id=self.processing_shard_id,
            analysis_window_id=self.analysis_window_id,
            physical_segment_id=self.physical_segment_id,
            requested_start_ms=self.requested_start_ms,
            requested_end_ms=self.requested_end_ms,
            actual_first_pts_ms=self.actual_first_pts_ms,
            actual_last_pts_ms=self.actual_last_pts_ms,
            timeline_origin_ms=self.timeline_origin_ms,
            source_timebase=self.source_timebase,
            source_model=self.source_model,
            model_version=self.model_version,
            source_schema_version=(
                source_schema_version or self.source_schema_version
            ),
            evidence_refs=evidence_refs,
            root_evidence_family_ids=root_evidence_family_ids,
            provenance=self.provenance,
            created_at=self.created_at,
            visibility_scope=self.visibility_scope,
            run_id=self.run_id,
        )


@dataclass(frozen=True, slots=True)
class RawProviderArtifact:
    reference: ArtifactRef
    provider_name: str
    source_schema_version: str
    payload: bytes
    idempotency_key: str

    def __post_init__(self) -> None:
        if not isinstance(self.reference, ArtifactRef):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "raw provider artifact requires a typed artifact reference",
            )
        for name in ("provider_name", "source_schema_version", "idempotency_key"):
            _require_text(name, getattr(self, name))
        if not isinstance(self.payload, bytes) or not self.payload:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "raw provider artifact payload must contain bytes",
                details={"field": "payload"},
            )

    def decode(self) -> Mapping[str, Any]:
        try:
            payload = json.loads(self.payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ContractError(
                ErrorCode.OBSERVATION_INVALID,
                "raw provider artifact is not valid UTF-8 JSON",
                details={"reason_code": "projection_invalid"},
            ) from exc
        if not isinstance(payload, Mapping):
            raise ContractError(
                ErrorCode.OBSERVATION_INVALID,
                "raw provider JSON must contain an object",
                details={"reason_code": "projection_invalid"},
            )
        return payload


@dataclass(frozen=True, slots=True)
class ProjectionResult:
    projection_id: str
    artifact_id: str
    provider_name: str
    provider_status: ProviderStatus
    status: ProjectionStatus
    source_schema_version: str
    evidence_spans: tuple[EvidenceSpan, ...]
    action_observations: tuple[ActionObservation, ...]
    coverage: Coverage
    reason_codes: tuple[str, ...]
    provenance: tuple[str, ...]

    @classmethod
    def create(
        cls,
        *,
        context: ProjectionContext,
        provider_status: ProviderStatus,
        status: ProjectionStatus,
        evidence_spans: Sequence[EvidenceSpan] = (),
        action_observations: Sequence[ActionObservation] = (),
        coverage: Coverage,
        reason_codes: Sequence[str] = (),
    ) -> "ProjectionResult":
        resolved_spans = tuple(evidence_spans)
        resolved_observations = tuple(action_observations)
        resolved_reasons = tuple(dict.fromkeys(reason_codes))
        identity = {
            "artifact_id": context.raw_artifact_ref.artifact_id,
            "provider_name": context.provider_name,
            "provider_status": ProviderStatus(provider_status),
            "status": ProjectionStatus(status),
            "source_schema_version": context.source_schema_version,
            "evidence_digests": tuple(item.digest() for item in resolved_spans),
            "observation_digests": tuple(
                item.digest() for item in resolved_observations
            ),
            "coverage_digest": coverage.digest(),
            "reason_codes": resolved_reasons,
        }
        return cls(
            projection_id=(
                "projection-" + sha256_digest(identity).split(":", 1)[1][:24]
            ),
            artifact_id=context.raw_artifact_ref.artifact_id,
            provider_name=context.provider_name,
            provider_status=ProviderStatus(provider_status),
            status=ProjectionStatus(status),
            source_schema_version=context.source_schema_version,
            evidence_spans=resolved_spans,
            action_observations=resolved_observations,
            coverage=coverage,
            reason_codes=resolved_reasons,
            provenance=tuple(
                dict.fromkeys(
                    (*context.provenance, f"artifact:{context.raw_artifact_ref.artifact_id}")
                )
            ),
        )

    def __post_init__(self) -> None:
        for name in (
            "projection_id",
            "artifact_id",
            "provider_name",
            "source_schema_version",
        ):
            _require_text(name, getattr(self, name))
        object.__setattr__(self, "provider_status", ProviderStatus(self.provider_status))
        object.__setattr__(self, "status", ProjectionStatus(self.status))
        spans = tuple(self.evidence_spans)
        observations = tuple(self.action_observations)
        if any(not isinstance(item, EvidenceSpan) for item in spans):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "projection result requires typed evidence spans",
            )
        if any(not isinstance(item, ActionObservation) for item in observations):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "projection result requires typed action observations",
            )
        if not isinstance(self.coverage, Coverage):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "projection result requires typed coverage",
            )
        object.__setattr__(self, "evidence_spans", spans)
        object.__setattr__(self, "action_observations", observations)
        object.__setattr__(
            self,
            "reason_codes",
            _freeze_refs("reason_codes", self.reason_codes),
        )
        object.__setattr__(
            self,
            "provenance",
            _freeze_refs("provenance", self.provenance, required=True),
        )
        if self.status is not ProjectionStatus.PROJECTED and (spans or observations):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "failed projections cannot publish structured observations",
            )

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class ProjectionCommit:
    projection_commit_id: str
    artifact_id: str
    projection: ProjectionResult
    idempotency_key: str
    idempotent_replay: bool
    committed_at: datetime

    @classmethod
    def create(
        cls,
        projection: ProjectionResult,
        idempotency_key: str,
        *,
        idempotent_replay: bool,
        committed_at: datetime,
    ) -> "ProjectionCommit":
        identity = {
            "projection_id": projection.projection_id,
            "artifact_id": projection.artifact_id,
            "idempotency_key": idempotency_key,
        }
        return cls(
            projection_commit_id=(
                "projection-commit-"
                + sha256_digest(identity).split(":", 1)[1][:24]
            ),
            artifact_id=projection.artifact_id,
            projection=projection,
            idempotency_key=idempotency_key,
            idempotent_replay=idempotent_replay,
            committed_at=committed_at,
        )

    def __post_init__(self) -> None:
        for name in ("projection_commit_id", "artifact_id", "idempotency_key"):
            _require_text(name, getattr(self, name))
        if not isinstance(self.projection, ProjectionResult):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "projection commit requires a typed projection result",
            )
        if self.artifact_id != self.projection.artifact_id:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "projection commit artifact identity mismatch",
            )
        if not isinstance(self.idempotent_replay, bool):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "idempotent_replay must be a boolean",
            )
        object.__setattr__(
            self,
            "committed_at",
            _require_aware("committed_at", self.committed_at),
        )


def _as_items(payload: Mapping[str, Any], key: str) -> tuple[Mapping[str, Any], ...]:
    raw = payload.get(key, ())
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ContractError(
            ErrorCode.OBSERVATION_INVALID,
            f"{key} must be an array",
            details={"reason_code": "projection_invalid", "field": key},
        )
    items = tuple(raw)
    if any(not isinstance(item, Mapping) for item in items):
        raise ContractError(
            ErrorCode.OBSERVATION_INVALID,
            f"{key} must contain objects",
            details={"reason_code": "projection_invalid", "field": key},
        )
    return items


def project_action_observations(
    payload: Mapping[str, Any],
    context: ProjectionContext,
) -> tuple[ActionObservation, ...]:
    if not isinstance(payload, Mapping) or not isinstance(context, ProjectionContext):
        raise ContractError(
            ErrorCode.OBSERVATION_INVALID,
            "action projection requires typed payload and context",
        )
    legacy = "candidate_segments" in payload
    items = _as_items(payload, "candidate_segments" if legacy else "actions")
    if not items:
        return ()

    from xihevideo_causal_qa.events.evidence_projector import project_evidence

    evidence_spans = project_evidence(context.provider_name, payload, context)
    evidence_refs = tuple(item.evidence_id for item in evidence_spans)
    root_refs = tuple(
        dict.fromkeys(item.root_evidence_family_id for item in evidence_spans)
    )
    observations: list[ActionObservation] = []
    for index, item in enumerate(items):
        local_start = item.get("start_ms") if legacy else item.get("local_start_ms")
        local_end = item.get("end_ms") if legacy else item.get("local_end_ms")
        action_type = item.get("action_type", item.get("label"))
        normalized = item.get("normalized_action_type", action_type)
        raw_status = str(item.get("status", ObservationStatus.OBSERVED.value))
        if legacy or raw_status in {"candidate", "confirmed", "excluded"}:
            raw_status = ObservationStatus.UNRESOLVED.value
        if raw_status not in {
            ObservationStatus.OBSERVED.value,
            ObservationStatus.UNRESOLVED.value,
        }:
            raise ContractError(
                ErrorCode.OBSERVATION_INVALID,
                "nested provider failure cannot create an action observation",
                details={
                    "reason_code": "provider_status_does_not_create_observation",
                    "provider_status": raw_status,
                },
            )
        idempotency_key = item.get("idempotency_key") or (
            "provider-observation-"
            + sha256_digest(
                {
                    "artifact_id": context.raw_artifact_ref.artifact_id,
                    "index": index,
                    "source_schema_version": context.source_schema_version,
                    "local_start_ms": local_start,
                    "local_end_ms": local_end,
                    "action_type": action_type,
                }
            ).split(":", 1)[1][:24]
        )
        observation_payload = {
            "action_type": action_type,
            "normalized_action_type": normalized,
            "action_phase": item.get("action_phase", "unknown"),
            "subject_refs": tuple(item.get("subject_refs", ())),
            "object_refs": tuple(item.get("object_refs", ())),
            "track_refs": tuple(item.get("track_refs", ())),
            "local_start_ms": local_start,
            "local_end_ms": local_end,
            "confidence": item.get("confidence"),
            "status": raw_status,
            "idempotency_key": idempotency_key,
        }
        observation_context = context.observation_context(
            evidence_refs,
            root_refs,
            source_schema_version=(
                "legacy-candidate-segments-v1" if legacy else context.source_schema_version
            ),
        )
        observations.append(
            ActionObservation.from_provider(observation_payload, observation_context)
        )
    return tuple(observations)


def _coverage_for(
    context: ProjectionContext,
    status: CoverageStatus,
) -> Coverage:
    requested = (context.mapping.global_range,)
    gaps = () if status is CoverageStatus.SEARCHED_COMPLETE else requested
    return Coverage(
        ranges=requested,
        gap_ranges=gaps,
        status=status,
        provenance=(
            f"provider:{context.provider_name}",
            f"coverage:{status.value}",
        ),
    )


def project_provider_payload(
    provider_name: str,
    payload: Mapping[str, Any],
    context: ProjectionContext,
) -> ProjectionResult:
    if not isinstance(payload, Mapping) or not isinstance(context, ProjectionContext):
        raise ContractError(
            ErrorCode.OBSERVATION_INVALID,
            "provider projection requires typed payload and context",
        )
    if provider_name != context.provider_name:
        return ProjectionResult.create(
            context=context,
            provider_status=ProviderStatus.FAILED_TERMINAL,
            status=ProjectionStatus.PROJECTION_INVALID,
            coverage=_coverage_for(context, CoverageStatus.UNRESOLVED),
            reason_codes=("provider_context_mismatch",),
        )

    raw_status = str(payload.get("status", ProviderStatus.SUCCEEDED.value))
    if raw_status == "searched_complete":
        raw_status = ProviderStatus.SUCCEEDED.value
    try:
        provider_status = ProviderStatus(raw_status)
    except ValueError:
        return ProjectionResult.create(
            context=context,
            provider_status=ProviderStatus.FAILED_TERMINAL,
            status=ProjectionStatus.PROJECTION_INVALID,
            coverage=_coverage_for(context, CoverageStatus.UNRESOLVED),
            reason_codes=("provider_status_invalid",),
        )

    if provider_status is ProviderStatus.PROVIDER_UNAVAILABLE:
        reason = str(payload.get("error_code", "provider_unavailable"))
        return ProjectionResult.create(
            context=context,
            provider_status=provider_status,
            status=ProjectionStatus.PROVIDER_UNAVAILABLE,
            coverage=_coverage_for(context, CoverageStatus.PROVIDER_UNAVAILABLE),
            reason_codes=(reason,),
        )
    if provider_status in {
        ProviderStatus.FAILED_RETRYABLE,
        ProviderStatus.FAILED_TERMINAL,
    }:
        return ProjectionResult.create(
            context=context,
            provider_status=provider_status,
            status=ProjectionStatus.PROJECTION_INVALID,
            coverage=_coverage_for(context, CoverageStatus.UNRESOLVED),
            reason_codes=(provider_status.value,),
        )

    try:
        from xihevideo_causal_qa.events.evidence_projector import project_evidence

        evidence_spans = project_evidence(provider_name, payload, context)
        action_observations = (
            project_action_observations(payload, context)
            if "actions" in payload or "candidate_segments" in payload
            else ()
        )
    except (ContractError, KeyError, TypeError, ValueError):
        return ProjectionResult.create(
            context=context,
            provider_status=provider_status,
            status=ProjectionStatus.PROJECTION_INVALID,
            coverage=_coverage_for(context, CoverageStatus.UNRESOLVED),
            reason_codes=("projection_invalid",),
        )

    coverage_status = (
        CoverageStatus.PARTIAL
        if provider_status is ProviderStatus.PARTIAL
        else CoverageStatus.SEARCHED_COMPLETE
    )
    return ProjectionResult.create(
        context=context,
        provider_status=provider_status,
        status=ProjectionStatus.PROJECTED,
        evidence_spans=evidence_spans,
        action_observations=action_observations,
        coverage=_coverage_for(context, coverage_status),
        reason_codes=("provider_partial",)
        if provider_status is ProviderStatus.PARTIAL
        else (),
    )


PROJECTION_SCHEMA_DIGEST = sha256_digest(
    {
        "version": PROJECTION_SCHEMA_VERSION,
        "objects": {
            cls.__name__: tuple(cls.__dataclass_fields__)
            for cls in (
                ProjectionContext,
                RawProviderArtifact,
                ProjectionResult,
                ProjectionCommit,
            )
        },
        "provider_statuses": tuple(item.value for item in ProviderStatus),
        "projection_statuses": tuple(item.value for item in ProjectionStatus),
    }
)


__all__ = [
    "PROJECTION_SCHEMA_DIGEST",
    "PROJECTION_SCHEMA_VERSION",
    "ProjectionCommit",
    "ProjectionContext",
    "ProjectionResult",
    "ProjectionStatus",
    "ProviderStatus",
    "RawProviderArtifact",
    "project_action_observations",
    "project_provider_payload",
]
