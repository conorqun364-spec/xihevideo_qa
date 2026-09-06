from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from enum import Enum
from types import MappingProxyType
from typing import Callable, Mapping

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.media.ffprobe_timestamps import FfprobeRunner, probe_media
from xihevideo_causal_qa.media.timeline import (
    TIMELINE_SCHEMA_VERSION,
    MediaRevisionRecord,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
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
from xihevideo_causal_qa.storage.media_repository import MediaRepository


_SOURCE_CHECKSUM_PATTERN = re.compile(r"sha256:[0-9a-f]{64}")
_BASE_REQUIRED_STAGES = frozenset({"source_checksum", "media_probe", "timeline"})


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
