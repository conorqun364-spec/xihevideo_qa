from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping, Sequence

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.events.coverage import covers_span
from xihevideo_causal_qa.events.observation import (
    BoundaryPrecision,
    BoundaryRefinementResult,
    VerificationAggregate,
    VerificationStatus,
    ObservationStatus,
)
from xihevideo_causal_qa.events.occurrence_aggregator import ProvisionalCluster
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


CANONICAL_EVENT_SCHEMA_VERSION = "1.0.0"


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
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be timezone-aware",
            details={"field": name},
        )
    if value.utcoffset() is None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be timezone-aware",
            details={"field": name},
        )
    return value


def _half_open(name: str, start: object, end: object) -> tuple[int, int]:
    if (
        isinstance(start, bool)
        or isinstance(end, bool)
        or not isinstance(start, int)
        or not isinstance(end, int)
        or start < 0
        or end <= start
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty global half-open range",
            details={"field": name, "start_ms": start, "end_ms": end},
        )
    return start, end


def _optional_int(name: str, value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be an integer or None",
            details={"field": name},
        )
    return value


class EventTimePrecision(str, Enum):
    EXACT = "exact"
    INTERVAL = "interval"
    PARTIAL_ORDER = "partial_order"
    UNKNOWN = "unknown"


class CanonicalReviewStatus(str, Enum):
    UNREVIEWED = "unreviewed"
    REVIEWED = "reviewed"
    CONFIRMED = "confirmed"
    UNRESOLVED = "unresolved"


class OccurrenceStaleStatus(str, Enum):
    FRESH = "fresh"
    STALE = "stale"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class CanonicalEvent:
    canonical_event_id: str
    normalized_event_type: str
    event_time_start: int | None
    event_time_end: int | None
    event_time_precision: EventTimePrecision
    order_constraints: tuple[str, ...]
    time_source: str
    review_status: CanonicalReviewStatus
    provenance: tuple[str, ...]
    created_at: datetime

    @classmethod
    def create(
        cls,
        normalized_event_type: str,
        *,
        event_time_precision: EventTimePrecision | str = EventTimePrecision.UNKNOWN,
        event_time_start: int | None = None,
        event_time_end: int | None = None,
        order_constraints: tuple[str, ...] = (),
        time_source: str = "unknown",
        review_status: CanonicalReviewStatus | str = CanonicalReviewStatus.UNRESOLVED,
        provenance: tuple[str, ...] = ("canonical:create",),
        canonical_event_id: str | None = None,
        created_at: datetime | None = None,
    ) -> "CanonicalEvent":
        values = {
            "normalized_event_type": normalized_event_type,
            "event_time_start": event_time_start,
            "event_time_end": event_time_end,
            "event_time_precision": EventTimePrecision(event_time_precision),
            "order_constraints": tuple(order_constraints),
            "time_source": time_source,
            "review_status": CanonicalReviewStatus(review_status),
            "provenance": tuple(provenance),
        }
        resolved_id = canonical_event_id
        if resolved_id is None:
            resolved_id = "canonical-event-" + sha256_digest(values).split(":", 1)[1][:24]
        return cls(
            canonical_event_id=resolved_id,
            created_at=created_at or datetime.now(timezone.utc),
            **values,
        )

    def __post_init__(self) -> None:
        for name in ("canonical_event_id", "normalized_event_type", "time_source"):
            _require_text(name, getattr(self, name))
        object.__setattr__(
            self,
            "event_time_precision",
            EventTimePrecision(self.event_time_precision),
        )
        object.__setattr__(
            self,
            "review_status",
            CanonicalReviewStatus(self.review_status),
        )
        start = _optional_int("event_time_start", self.event_time_start)
        end = _optional_int("event_time_end", self.event_time_end)
        if (start is None) != (end is None):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "canonical event time bounds must be present together",
                details={"field": "event_time_range"},
            )
        if start is not None and end is not None and end <= start:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "canonical event time must be a non-empty half-open range",
                details={"field": "event_time_range"},
            )
        if self.event_time_precision is EventTimePrecision.UNKNOWN and (
            start is not None or end is not None
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "unknown canonical event time cannot carry a time range",
                details={"field": "event_time_precision"},
            )
        object.__setattr__(self, "event_time_start", start)
        object.__setattr__(self, "event_time_end", end)
        object.__setattr__(
            self,
            "order_constraints",
            _freeze_refs("order_constraints", self.order_constraints),
        )
        object.__setattr__(
            self,
            "provenance",
            _freeze_refs("provenance", self.provenance, required=True),
        )
        object.__setattr__(self, "created_at", _require_aware("created_at", self.created_at))

    def to_payload(self) -> dict[str, Any]:
        return {
            "canonical_event_id": self.canonical_event_id,
            "normalized_event_type": self.normalized_event_type,
            "event_time_start": self.event_time_start,
            "event_time_end": self.event_time_end,
            "event_time_precision": self.event_time_precision.value,
            "order_constraints": list(self.order_constraints),
            "time_source": self.time_source,
            "review_status": self.review_status.value,
            "provenance": list(self.provenance),
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "CanonicalEvent":
        return cls(
            canonical_event_id=str(payload["canonical_event_id"]),
            normalized_event_type=str(payload["normalized_event_type"]),
            event_time_start=(
                None if payload.get("event_time_start") is None else int(payload["event_time_start"])
            ),
            event_time_end=(
                None if payload.get("event_time_end") is None else int(payload["event_time_end"])
            ),
            event_time_precision=EventTimePrecision(str(payload["event_time_precision"])),
            order_constraints=tuple(str(item) for item in payload.get("order_constraints", ())),
            time_source=str(payload["time_source"]),
            review_status=CanonicalReviewStatus(str(payload["review_status"])),
            provenance=tuple(str(item) for item in payload["provenance"]),
            created_at=datetime.fromisoformat(str(payload["created_at"])),
        )

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class EventOccurrence:
    occurrence_id: str
    occurrence_revision_id: str
    occurrence_revision: int
    canonical_event_id: str | None
    video_id: str
    original_video_revision_id: str
    action_type: str
    normalized_action_type: str
    subject_refs: tuple[str, ...]
    object_refs: tuple[str, ...]
    start_ms: int
    end_ms: int
    member_observation_ids: tuple[str, ...]
    supporting_evidence_ids: tuple[str, ...]
    contradicting_evidence_ids: tuple[str, ...]
    verification_aggregate_id: str
    boundary_refinement_result_id: str | None
    boundary_source: str
    boundary_precision: BoundaryPrecision
    verification_status: VerificationStatus
    confidence: float | None
    is_replay: bool
    event_time_start: int | None
    event_time_end: int | None
    event_time_precision: EventTimePrecision
    order_constraints: tuple[str, ...]
    time_source: str
    merge_profile_id: str
    merge_profile_version: str
    clustering_version: str
    cluster_decision_id: str
    timeline_version: str
    source_checksum: str
    stale_status: OccurrenceStaleStatus
    idempotency_key: str
    provenance: tuple[str, ...]
    created_at: datetime

    @classmethod
    def from_cluster(
        cls,
        cluster: ProvisionalCluster,
        verification: VerificationAggregate,
        boundary: BoundaryRefinementResult | None = None,
        *,
        cluster_decision_id: str | None = None,
        created_at: datetime | None = None,
    ) -> "EventOccurrence":
        if not isinstance(cluster, ProvisionalCluster):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "occurrence publication requires a typed provisional cluster",
            )
        if not isinstance(verification, VerificationAggregate):
            raise ContractError(
                ErrorCode.CANDIDATE_UNVERIFIED,
                "occurrence publication requires a verification aggregate",
            )
        if verification.verification_status is not VerificationStatus.CONFIRMED:
            raise ContractError(
                ErrorCode.CANDIDATE_UNVERIFIED,
                "only confirmed verification aggregates may publish occurrences",
            )
        if cluster.status == "unresolved":
            raise ContractError(
                ErrorCode.CANDIDATE_UNVERIFIED,
                "unresolved clusters cannot publish confirmed occurrences",
            )
        members = cluster.observations
        invalid_members = tuple(
            item.observation_id
            for item in members
            if item.status is not ObservationStatus.OBSERVED
        )
        if invalid_members:
            status_reason = (
                "stale_or_invalid_observation"
                if any(
                    item.status in {ObservationStatus.STALE, ObservationStatus.INVALID}
                    for item in members
                )
                else "unresolved_observation"
            )
            raise ContractError(
                ErrorCode.CANDIDATE_UNVERIFIED,
                "only observed members may publish a confirmed occurrence",
                details={
                    "reason_code": status_reason,
                    "observation_ids": invalid_members,
                },
            )
        source_identity = {
            (
                item.video_id,
                item.original_video_revision_id,
                item.source_checksum,
                item.timeline_version,
            )
            for item in members
        }
        if len(source_identity) != 1:
            raise ContractError(
                ErrorCode.REVISION_MISMATCH,
                "occurrence cluster cannot cross source revisions",
                details={"reason_code": "occurrence_revision_mismatch"},
            )
        mapping_versions = {item.timestamp_mapping_version for item in members}
        if len(mapping_versions) != 1:
            raise ContractError(
                ErrorCode.MAPPING_INVALID,
                "occurrence cluster cannot cross timestamp mapping revisions",
                details={"reason_code": "occurrence_mapping_revision_mismatch"},
            )
        first = members[0]
        member_ids = tuple(item.observation_id for item in members)
        if not set(member_ids).issubset(set(verification.observation_ids)):
            raise ContractError(
                ErrorCode.CANDIDATE_UNVERIFIED,
                "verification aggregate does not cover every occurrence member",
                details={"reason_code": "verification_member_coverage_incomplete"},
            )
        if verification.action_type != first.normalized_action_type:
            raise ContractError(
                ErrorCode.CANDIDATE_UNVERIFIED,
                "verification aggregate action does not match occurrence cluster",
                details={"reason_code": "verification_action_mismatch"},
            )
        if not covers_span(verification.coverage, cluster.span):
            raise ContractError(
                ErrorCode.CANDIDATE_UNVERIFIED,
                "verification aggregate does not cover the occurrence time range",
                details={"reason_code": "verification_temporal_coverage_incomplete"},
            )
        if verification.conflict_summary is not None:
            raise ContractError(
                ErrorCode.CANDIDATE_UNVERIFIED,
                "unresolved verification conflicts cannot publish a confirmed occurrence",
                details={"reason_code": "verification_conflict_unresolved"},
            )
        expected_subjects = {
            reference for item in members for reference in item.subject_refs
        }
        if set(verification.subject_refs) != expected_subjects:
            raise ContractError(
                ErrorCode.CANDIDATE_UNVERIFIED,
                "verification aggregate subjects do not match occurrence cluster",
                details={"reason_code": "verification_subject_mismatch"},
            )
        expected_objects = {
            reference for item in members for reference in item.object_refs
        }
        if set(verification.object_refs) != expected_objects:
            raise ContractError(
                ErrorCode.CANDIDATE_UNVERIFIED,
                "verification aggregate objects do not match occurrence cluster",
                details={"reason_code": "verification_object_mismatch"},
            )
        resolved_boundary = boundary or BoundaryRefinementResult.coarse(
            cluster.span,
            reason_code="boundary_not_requested",
        )
        if not isinstance(resolved_boundary, BoundaryRefinementResult):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "occurrence boundary must use the typed refinement result",
            )
        if resolved_boundary.original_span != cluster.span:
            raise ContractError(
                ErrorCode.MAPPING_INVALID,
                "occurrence boundary must preserve the cluster coarse range",
                details={"reason_code": "boundary_original_range_mismatch"},
            )
        if resolved_boundary.status.value == "succeeded":
            span = resolved_boundary.refined_span
            precision = resolved_boundary.boundary_precision
            boundary_source = "refiner"
        else:
            span = resolved_boundary.original_span
            precision = BoundaryPrecision.COARSE
            boundary_source = "window_merge"
        replay = any("replay:true" in item.provenance for item in members)
        cluster_id = cluster_decision_id or (
            "cluster-decision-" + cluster.digest().split(":", 1)[1][:24]
        )
        provenance = tuple(
            dict.fromkeys(
                (
                    *tuple(ref for item in members for ref in item.provenance),
                    *verification.provenance,
                    *resolved_boundary.provenance,
                    f"merge_profile:{cluster.profile_id}:{cluster.profile_version}",
                    f"clustering:{cluster.clustering_version}",
                )
            )
        )
        identity = {
            "video_id": first.video_id,
            "original_video_revision_id": first.original_video_revision_id,
            "action_type": first.action_type,
            "normalized_action_type": first.normalized_action_type,
            "subject_refs": first.subject_refs,
            "object_refs": first.object_refs,
            "member_observation_ids": member_ids,
        }
        occurrence_id = "occurrence-" + sha256_digest(identity).split(":", 1)[1][:24]
        values = {
            "occurrence_id": occurrence_id,
            "occurrence_revision": 1,
            "canonical_event_id": None,
            "video_id": first.video_id,
            "original_video_revision_id": first.original_video_revision_id,
            "action_type": first.action_type,
            "normalized_action_type": first.normalized_action_type,
            "subject_refs": first.subject_refs,
            "object_refs": first.object_refs,
            "start_ms": span.start_ms,
            "end_ms": span.end_ms,
            "member_observation_ids": member_ids,
            "supporting_evidence_ids": verification.supporting_evidence_ids,
            "contradicting_evidence_ids": verification.contradicting_evidence_ids,
            "verification_aggregate_id": verification.verification_aggregate_id,
            "boundary_refinement_result_id": resolved_boundary.boundary_refinement_result_id,
            "boundary_source": boundary_source,
            "boundary_precision": precision,
            "verification_status": VerificationStatus.CONFIRMED,
            "confidence": None,
            "is_replay": replay,
            "event_time_start": None,
            "event_time_end": None,
            "event_time_precision": EventTimePrecision.UNKNOWN,
            "order_constraints": (),
            "time_source": "unknown",
            "merge_profile_id": cluster.profile_id,
            "merge_profile_version": cluster.profile_version,
            "clustering_version": cluster.clustering_version,
            "cluster_decision_id": cluster_id,
            "timeline_version": first.timeline_version,
            "source_checksum": first.source_checksum,
            "stale_status": OccurrenceStaleStatus.FRESH,
            "provenance": provenance,
            "created_at": created_at or datetime.now(timezone.utc),
        }
        values["occurrence_revision_id"] = "pending"
        values["idempotency_key"] = "pending"
        candidate = cls(**values)
        revision_payload = candidate.to_payload()
        revision_payload.pop("created_at", None)
        revision_id = "occurrence-revision-" + sha256_digest(revision_payload).split(":", 1)[1][:24]
        idempotency_key = "occurrence-publish-" + sha256_digest(
            {
                "occurrence_id": occurrence_id,
                "verification_aggregate_id": verification.verification_aggregate_id,
                "boundary_refinement_result_id": resolved_boundary.boundary_refinement_result_id,
                "cluster_decision_id": cluster_id,
            }
        ).split(":", 1)[1][:24]
        return replace(
            candidate,
            occurrence_revision_id=revision_id,
            idempotency_key=idempotency_key,
        )

    def __post_init__(self) -> None:
        for name in (
            "occurrence_id",
            "occurrence_revision_id",
            "video_id",
            "original_video_revision_id",
            "action_type",
            "normalized_action_type",
            "boundary_source",
            "verification_aggregate_id",
            "merge_profile_id",
            "merge_profile_version",
            "clustering_version",
            "cluster_decision_id",
            "timeline_version",
            "source_checksum",
            "idempotency_key",
        ):
            _require_text(name, getattr(self, name))
        if self.canonical_event_id is not None:
            _require_text("canonical_event_id", self.canonical_event_id)
        if self.boundary_refinement_result_id is not None:
            _require_text("boundary_refinement_result_id", self.boundary_refinement_result_id)
        if (
            isinstance(self.occurrence_revision, bool)
            or not isinstance(self.occurrence_revision, int)
            or self.occurrence_revision <= 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "occurrence_revision must be a positive integer",
            )
        start, end = _half_open("occurrence_range", self.start_ms, self.end_ms)
        object.__setattr__(self, "start_ms", start)
        object.__setattr__(self, "end_ms", end)
        object.__setattr__(self, "boundary_precision", BoundaryPrecision(self.boundary_precision))
        object.__setattr__(self, "verification_status", VerificationStatus(self.verification_status))
        object.__setattr__(self, "stale_status", OccurrenceStaleStatus(self.stale_status))
        object.__setattr__(self, "event_time_precision", EventTimePrecision(self.event_time_precision))
        for name, required in (
            ("subject_refs", False),
            ("object_refs", False),
            ("member_observation_ids", True),
            ("supporting_evidence_ids", True),
            ("contradicting_evidence_ids", False),
            ("order_constraints", False),
            ("provenance", True),
        ):
            object.__setattr__(
                self,
                name,
                _freeze_refs(name, getattr(self, name), required=required),
            )
        if (self.event_time_start is None) != (self.event_time_end is None):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "occurrence event time bounds must be present together",
                details={"field": "event_time_range"},
            )
        if self.event_time_start is not None and self.event_time_end is not None:
            _half_open("event_time_range", self.event_time_start, self.event_time_end)
        if self.event_time_precision is EventTimePrecision.UNKNOWN and (
            self.event_time_start is not None or self.event_time_end is not None
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "unknown occurrence event time cannot carry a range",
                details={"field": "event_time_precision"},
            )
        if self.confidence is not None and not 0.0 <= float(self.confidence) <= 1.0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "occurrence confidence must be between zero and one",
                details={"field": "confidence"},
            )
        if not isinstance(self.is_replay, bool):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "is_replay must be a boolean",
                details={"field": "is_replay"},
            )
        object.__setattr__(self, "created_at", _require_aware("created_at", self.created_at))

    def to_payload(self) -> dict[str, Any]:
        return {
            "occurrence_id": self.occurrence_id,
            "occurrence_revision_id": self.occurrence_revision_id,
            "occurrence_revision": self.occurrence_revision,
            "canonical_event_id": self.canonical_event_id,
            "video_id": self.video_id,
            "original_video_revision_id": self.original_video_revision_id,
            "action_type": self.action_type,
            "normalized_action_type": self.normalized_action_type,
            "subject_refs": list(self.subject_refs),
            "object_refs": list(self.object_refs),
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "member_observation_ids": list(self.member_observation_ids),
            "supporting_evidence_ids": list(self.supporting_evidence_ids),
            "contradicting_evidence_ids": list(self.contradicting_evidence_ids),
            "verification_aggregate_id": self.verification_aggregate_id,
            "boundary_refinement_result_id": self.boundary_refinement_result_id,
            "boundary_source": self.boundary_source,
            "boundary_precision": self.boundary_precision.value,
            "verification_status": self.verification_status.value,
            "confidence": self.confidence,
            "is_replay": self.is_replay,
            "event_time_start": self.event_time_start,
            "event_time_end": self.event_time_end,
            "event_time_precision": self.event_time_precision.value,
            "order_constraints": list(self.order_constraints),
            "time_source": self.time_source,
            "merge_profile_id": self.merge_profile_id,
            "merge_profile_version": self.merge_profile_version,
            "clustering_version": self.clustering_version,
            "cluster_decision_id": self.cluster_decision_id,
            "timeline_version": self.timeline_version,
            "source_checksum": self.source_checksum,
            "stale_status": self.stale_status.value,
            "idempotency_key": self.idempotency_key,
            "provenance": list(self.provenance),
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "EventOccurrence":
        return cls(
            occurrence_id=str(payload["occurrence_id"]),
            occurrence_revision_id=str(payload["occurrence_revision_id"]),
            occurrence_revision=int(payload["occurrence_revision"]),
            canonical_event_id=(
                None if payload.get("canonical_event_id") is None else str(payload["canonical_event_id"])
            ),
            video_id=str(payload["video_id"]),
            original_video_revision_id=str(payload["original_video_revision_id"]),
            action_type=str(payload["action_type"]),
            normalized_action_type=str(payload["normalized_action_type"]),
            subject_refs=tuple(str(item) for item in payload["subject_refs"]),
            object_refs=tuple(str(item) for item in payload["object_refs"]),
            start_ms=int(payload["start_ms"]),
            end_ms=int(payload["end_ms"]),
            member_observation_ids=tuple(str(item) for item in payload["member_observation_ids"]),
            supporting_evidence_ids=tuple(str(item) for item in payload["supporting_evidence_ids"]),
            contradicting_evidence_ids=tuple(str(item) for item in payload["contradicting_evidence_ids"]),
            verification_aggregate_id=str(payload["verification_aggregate_id"]),
            boundary_refinement_result_id=(
                None
                if payload.get("boundary_refinement_result_id") is None
                else str(payload["boundary_refinement_result_id"])
            ),
            boundary_source=str(payload["boundary_source"]),
            boundary_precision=BoundaryPrecision(str(payload["boundary_precision"])),
            verification_status=VerificationStatus(str(payload["verification_status"])),
            confidence=(None if payload.get("confidence") is None else float(payload["confidence"])),
            is_replay=bool(payload["is_replay"]),
            event_time_start=(
                None if payload.get("event_time_start") is None else int(payload["event_time_start"])
            ),
            event_time_end=(
                None if payload.get("event_time_end") is None else int(payload["event_time_end"])
            ),
            event_time_precision=EventTimePrecision(str(payload["event_time_precision"])),
            order_constraints=tuple(str(item) for item in payload["order_constraints"]),
            time_source=str(payload["time_source"]),
            merge_profile_id=str(payload["merge_profile_id"]),
            merge_profile_version=str(payload["merge_profile_version"]),
            clustering_version=str(payload["clustering_version"]),
            cluster_decision_id=str(payload["cluster_decision_id"]),
            timeline_version=str(payload["timeline_version"]),
            source_checksum=str(payload["source_checksum"]),
            stale_status=OccurrenceStaleStatus(str(payload["stale_status"])),
            idempotency_key=str(payload["idempotency_key"]),
            provenance=tuple(str(item) for item in payload["provenance"]),
            created_at=datetime.fromisoformat(str(payload["created_at"])),
        )

    def next_revision(
        self,
        *,
        canonical_event_id: str | None = None,
        stale_status: OccurrenceStaleStatus | str | None = None,
        provenance: tuple[str, ...] = (),
        created_at: datetime | None = None,
    ) -> "EventOccurrence":
        merged_provenance = tuple(dict.fromkeys((*self.provenance, *provenance)))
        candidate = replace(
            self,
            occurrence_revision_id="pending",
            occurrence_revision=self.occurrence_revision + 1,
            canonical_event_id=(
                self.canonical_event_id
                if canonical_event_id is None
                else canonical_event_id
            ),
            stale_status=self.stale_status if stale_status is None else stale_status,
            provenance=merged_provenance,
            created_at=created_at or datetime.now(timezone.utc),
            idempotency_key="pending",
        )
        stable_payload = candidate.to_payload()
        stable_payload.pop("created_at", None)
        revision_id = "occurrence-revision-" + sha256_digest(stable_payload).split(":", 1)[1][:24]
        idempotency_key = "occurrence-revision-" + sha256_digest(
            {
                "occurrence_id": self.occurrence_id,
                "occurrence_revision": candidate.occurrence_revision,
                "payload": stable_payload,
            }
        ).split(":", 1)[1][:24]
        return replace(
            candidate,
            occurrence_revision_id=revision_id,
            idempotency_key=idempotency_key,
        )

    @classmethod
    def replacement_revision(
        cls,
        previous: "EventOccurrence",
        replacement: "EventOccurrence",
        *,
        stale_status: OccurrenceStaleStatus | str | None = None,
        provenance: tuple[str, ...] = (),
        created_at: datetime | None = None,
    ) -> "EventOccurrence":
        """Append a revision while replacing the occurrence payload."""
        if not isinstance(previous, cls) or not isinstance(replacement, cls):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "occurrence replacement requires typed occurrence revisions",
            )
        if previous.occurrence_id != replacement.occurrence_id:
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "occurrence replacement must preserve the stable occurrence identity",
                details={"reason_code": "occurrence_identity_changed"},
            )
        merged_provenance = tuple(
            dict.fromkeys((*previous.provenance, *replacement.provenance, *provenance))
        )
        candidate = replace(
            replacement,
            occurrence_id=previous.occurrence_id,
            occurrence_revision=previous.occurrence_revision + 1,
            occurrence_revision_id="pending",
            canonical_event_id=(
                previous.canonical_event_id
                if replacement.canonical_event_id is None
                else replacement.canonical_event_id
            ),
            stale_status=(
                replacement.stale_status
                if stale_status is None
                else stale_status
            ),
            provenance=merged_provenance,
            created_at=created_at or datetime.now(timezone.utc),
            idempotency_key="pending",
        )
        stable_payload = candidate.to_payload()
        stable_payload.pop("created_at", None)
        revision_id = "occurrence-revision-" + sha256_digest(stable_payload).split(":", 1)[1][:24]
        idempotency_key = "occurrence-replacement-" + sha256_digest(
            {
                "occurrence_id": previous.occurrence_id,
                "occurrence_revision": candidate.occurrence_revision,
                "payload": stable_payload,
            }
        ).split(":", 1)[1][:24]
        return replace(
            candidate,
            occurrence_revision_id=revision_id,
            idempotency_key=idempotency_key,
        )

    @property
    def global_span(self):
        from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan

        return GlobalTimeSpan(self.start_ms, self.end_ms)

    def digest(self) -> str:
        return sha256_digest(self)


EventOccurrenceRevision = EventOccurrence


CANONICAL_EVENT_SCHEMA_DIGEST = sha256_digest(
    {
        "version": CANONICAL_EVENT_SCHEMA_VERSION,
        "objects": {
            "CanonicalEvent": tuple(CanonicalEvent.__dataclass_fields__),
            "EventOccurrence": tuple(EventOccurrence.__dataclass_fields__),
        },
        "enums": {
            "EventTimePrecision": tuple(item.value for item in EventTimePrecision),
            "CanonicalReviewStatus": tuple(item.value for item in CanonicalReviewStatus),
            "OccurrenceStaleStatus": tuple(item.value for item in OccurrenceStaleStatus),
        },
    }
)


__all__ = [
    "CANONICAL_EVENT_SCHEMA_DIGEST",
    "CANONICAL_EVENT_SCHEMA_VERSION",
    "CanonicalEvent",
    "CanonicalReviewStatus",
    "EventOccurrence",
    "EventOccurrenceRevision",
    "EventTimePrecision",
    "OccurrenceStaleStatus",
]
