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


_SOURCE_CHECKSUM_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")
_BASE_REQUIRED_STAGES = frozenset({"source_checksum", "media_probe", "timeline"})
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
    tenant_id: str
    organization_id: str
    video_id: str
    source_checksum: str

    def __post_init__(self) -> None:
        for name in ("tenant_id", "organization_id", "video_id"):
            _require_text(name, getattr(self, name))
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
        return sha256_digest(self)


class RevisionStageStatus(str, Enum):
    READY = "ready"
    PENDING = "pending"
    FAILED = "failed"
    FAILED_RETRYABLE = "failed_retryable"
    INVALID = "invalid"
    STALE = "stale"


@dataclass(frozen=True, slots=True)
class RevisionReadiness:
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
        return _BASE_REQUIRED_STAGES <= self.required_stage_status.keys() and all(
            status is RevisionStageStatus.READY
            for status in self.required_stage_status.values()
        )

    @property
    def incomplete_stages(self) -> tuple[str, ...]:
        missing = _BASE_REQUIRED_STAGES.difference(self.required_stage_status)
        incomplete = {
            name
            for name, status in self.required_stage_status.items()
            if status is not RevisionStageStatus.READY
        }
        return tuple(sorted(missing | incomplete))


@dataclass(frozen=True, slots=True)
class PublishResult:
    published: bool
    active_revision_id: str | None
    previous_revision_id: str | None
    error_code: ErrorCode | None = None
    readiness: MediaReadiness | None = None
    trace_event: RevisionTraceEvent | None = None


class RevisionService:
    def __init__(
        self,
        repository: MediaRepository,
        *,
        policy_snapshot: ProcessingPolicySnapshot,
        probe_runner: FfprobeRunner,
        clock: Callable[[], datetime],
    ) -> None:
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
        self._trace_events: list[RevisionTraceEvent] = []

    def create_or_get_source_revision(
        self,
        key: MediaRevisionKey,
        source_path: str,
        storage_key: str,
    ) -> MediaRevisionRecord:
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
            return existing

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

        probe = probe_media(source_path, self._probe_runner)
        media_fingerprint = compute_media_fingerprint(probe, key.source_checksum)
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
        return self._repository.insert_source_revision(
            tenant_id=key.tenant_id,
            organization_id=key.organization_id,
            record=record,
            policy=self._policy_snapshot,
            storage_checksum=storage_checksum,
        ).record

    def get_revision(self, scope: ScopeContext) -> MediaRevisionRecord:
        if not isinstance(scope, ScopeContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "revision reads require a ScopeContext",
                details={"field": "scope"},
            )
        return self._repository.get_revision(scope)

    @property
    def trace_events(self) -> tuple[RevisionTraceEvent, ...]:
        return tuple(self._trace_events)

    def validate_media_revision(self, revision_id: str) -> MediaReadiness:
        """Aggregate source, timeline, mapping, and artifact readiness gates."""
        _require_text("revision_id", revision_id)
        metadata = self._repository.get_revision_metadata(revision_id)
        record = metadata.record
        reasons: list[str] = []

        checksum_status, checksum_reason = self._repository.check_revision_storage(
            revision_id
        )
        checksum_ok = checksum_status == "ready"
        if checksum_reason is not None:
            reasons.append(checksum_reason)

        media_probe_ok = self._media_probe_is_valid(record)
        if not media_probe_ok:
            reasons.append("media_probe_invalid")

        timeline_ok = self._timeline_is_valid(metadata)
        if not timeline_ok:
            reasons.append("timeline_identity_mismatch")

        try:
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
            artifact_result = self._repository.artifact_integrity_for_revision(
                revision_id
            )
            artifact_integrity = artifact_result.valid
            reasons.extend(artifact_result.reasons)
        except Exception as exc:
            artifact_integrity = False
            reasons.append(f"artifact_read_failed:{type(exc).__name__}")

        try:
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
        """Validate and append an immutable mapping version for a revision."""
        _require_text("revision_id", revision_id)
        if not isinstance(mapping, OriginalPtsMapping):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "commit_mapping requires OriginalPtsMapping",
                details={"field": "mapping"},
            )
        metadata = self._repository.get_revision_metadata(revision_id)
        revision = metadata.record.revision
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
        self._repository.commit_pts_mapping(
            mapping,
            committed_at=self._now(),
        )

    def publish_if_ready(
        self,
        revision_id: str,
        expected_active_revision_id: str | None,
    ) -> PublishResult:
        """Publish only after a fresh readiness snapshot passes every gate."""
        _require_text("revision_id", revision_id)
        if expected_active_revision_id is not None:
            _require_text(
                "expected_active_revision_id",
                expected_active_revision_id,
            )
        readiness = self.validate_media_revision(revision_id)
        current_active = self._repository.active_revision_for(revision_id)
        if not readiness.publishable:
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
            return PublishResult(
                published=True,
                active_revision_id=result.active_revision_id,
                previous_revision_id=result.previous_revision_id,
                readiness=readiness,
            )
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
        if record.duration_ms <= 0:
            return False
        try:
            return Fraction(record.source_timebase) > 0
        except (TypeError, ValueError, ZeroDivisionError):
            return False

    def _timeline_is_valid(self, metadata: RevisionMetadata) -> bool:
        record = metadata.record
        source_checksum = record.revision.source_checksum
        storage_checksum = metadata.storage_checksum
        if (
            _SOURCE_CHECKSUM_PATTERN.fullmatch(source_checksum) is None
            or _SOURCE_CHECKSUM_PATTERN.fullmatch(storage_checksum) is None
            or source_checksum != storage_checksum
        ):
            return False
        try:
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
        if not mappings:
            return MappingCoverage(
                complete=False,
                status="pending",
                row_count=0,
                expected_duration_ms=record.duration_ms,
                reasons=("mapping_not_committed",),
            )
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
        complete = (
            not reasons
            and first.local_ms == 0
            and first.global_ms == 0
            and last.local_ms >= record.duration_ms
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
            active_revision_id = self._repository.active_revision_for(revision_id)
            return PublishResult(
                published=False,
                active_revision_id=active_revision_id,
                previous_revision_id=active_revision_id,
                error_code=ErrorCode.REVISION_NOT_READY,
            )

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
        _require_text("revision_id", revision_id)
        _require_text("reason_code", reason_code)
        self._repository.mark_revision_stale(
            revision_id,
            reason_code,
            marked_at=self._now(),
        )

    @staticmethod
    def _revision_id(key: MediaRevisionKey) -> str:
        digest = key.digest().split(":", 1)[1]
        return f"revision-{digest[:24]}"

    @staticmethod
    def _timeline_version(
        *,
        revision_id: str,
        media_fingerprint: str,
        source_timebase: str,
    ) -> str:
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
        return int(
            (Decimal(str(duration_seconds)) * Decimal(1000)).to_integral_value(
                rounding=ROUND_HALF_UP
            )
        )

    def _now(self) -> datetime:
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
