"""Physical media segment registration, leases, and retryable cleanup."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from typing import Callable

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.media.timeline import GlobalTimeSpan, PhysicalSegment
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import ScopeContext
from xihevideo_causal_qa.storage.artifact_contracts import (
    ArtifactKind,
    ArtifactLease,
    ArtifactRef,
    CleanupReport,
)
from xihevideo_causal_qa.storage.media_repository import MediaRepository
from xihevideo_causal_qa.storage.object_store import ObjectStorePort


_TIMEBASE_PATTERN = re.compile(r"[0-9]+/[0-9]+")


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value.strip()


def _raw_digest(payload: bytes) -> str:
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


@dataclass(frozen=True, slots=True)
class PhysicalSegmentKey:
    scope: ScopeContext
    policy_config_hash: str
    plan_version: str
    requested_range: GlobalTimeSpan
    timestamp_mapping_version: str
    physical_segment_id: str | None = None
    source_timebase: str = "1/1000"

    def __post_init__(self) -> None:
        if not isinstance(self.scope, ScopeContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "physical segment keys require a typed revision scope",
            )
        for name in (
            "policy_config_hash",
            "plan_version",
            "timestamp_mapping_version",
            "source_timebase",
        ):
            _require_text(name, getattr(self, name))
        if not isinstance(self.requested_range, GlobalTimeSpan):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "physical segment keys require a global requested range",
            )
        if _TIMEBASE_PATTERN.fullmatch(self.source_timebase) is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "source_timebase must be a fraction",
            )
        try:
            if Fraction(self.source_timebase) <= 0:
                raise ValueError
        except (ValueError, ZeroDivisionError) as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "source_timebase must be positive",
            ) from exc
        segment_id = self.physical_segment_id
        if segment_id is None:
            digest = sha256_digest(
                {
                    "scope": self.scope,
                    "policy_config_hash": self.policy_config_hash,
                    "plan_version": self.plan_version,
                    "requested_range": self.requested_range,
                    "timestamp_mapping_version": self.timestamp_mapping_version,
                }
            ).split(":", 1)[1][:24]
            segment_id = f"physical-segment-{digest}"
        object.__setattr__(self, "physical_segment_id", _require_text("physical_segment_id", segment_id))

    @property
    def storage_key(self) -> str:
        return (
            "derived/"
            f"{self.scope.tenant_id}/{self.scope.organization_id}/"
            f"{self.scope.video_id}/{self.scope.source_checksum}/"
            f"{self.plan_version}/{self.physical_segment_id}"
        )


@dataclass(frozen=True, slots=True)
class ProducedArtifact:
    payload: bytes
    actual_range: GlobalTimeSpan
    timeline_origin_ms: int | Fraction
    source_timebase: str
    content_hash: str | None = None
    media_type: str = "video/mp4"
    provenance: tuple[str, ...] = ("producer:unknown",)
    expires_at: datetime | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.payload, bytes) or not self.payload:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "produced artifact payload must be non-empty bytes",
            )
        if not isinstance(self.actual_range, GlobalTimeSpan):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "produced artifacts require a global actual range",
            )
        _require_text("source_timebase", self.source_timebase)
        if _TIMEBASE_PATTERN.fullmatch(self.source_timebase) is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "source_timebase must be a fraction",
            )
        _require_text("media_type", self.media_type)
        provenance = tuple(self.provenance)
        if not provenance or any(not isinstance(item, str) or not item.strip() for item in provenance):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "produced artifact provenance must be non-empty",
            )
        object.__setattr__(self, "provenance", provenance)
        if self.expires_at is not None and self.expires_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "artifact expiry must be timezone-aware",
            )
        expected_hash = _raw_digest(self.payload)
        if self.content_hash is not None and self.content_hash != expected_hash:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "produced artifact content hash does not match payload",
            )
        object.__setattr__(self, "content_hash", expected_hash)


Clock = Callable[[], datetime]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ArtifactGC:
    """Owns metadata registration and cleanup decisions for derived segments."""

    def __init__(
        self,
        repository: MediaRepository,
        object_store: ObjectStorePort,
        *,
        clock: Clock = _utc_now,
    ) -> None:
        if not isinstance(repository, MediaRepository):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "artifact GC requires a MediaRepository",
            )
        if not isinstance(object_store, ObjectStorePort):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "artifact GC requires an object store port",
            )
        self._repository = repository
        self._object_store = object_store
        self._clock = clock

    def get_or_create_physical_segment(
        self,
        key: PhysicalSegmentKey,
        producer: Callable[[], ProducedArtifact],
    ) -> PhysicalSegment:
        if not isinstance(key, PhysicalSegmentKey) or not callable(producer):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "physical segment registration requires a typed key and producer",
            )
        cached = self._repository.get_physical_segment(key)
        if cached is not None and cached.cache_status == "ready":
            self._validate_cache_hit(cached, key)
            return cached

        try:
            produced = producer()
            if not isinstance(produced, ProducedArtifact):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "physical segment producer must return ProducedArtifact",
                )
            segment = self._build_segment(key, produced)
            self._object_store.put(segment.artifact.storage_key, produced.payload)
            self._repository.save_physical_segment(key, segment)
            self._validate_cache_hit(segment, key)
            return segment
        except BaseException as exc:
            try:
                self._repository.record_failed_physical_segment(
                    key,
                    reason_code="producer_failed_retryable",
                    marked_at=self._now(),
                )
            except BaseException:
                # Preserve the producer failure; the metadata write is best effort
                # and the next reconciliation pass can retry registration.
                pass
            raise exc

    def acquire_artifact_lease(
        self,
        artifact_id: str,
        owner_id: str,
        ttl_seconds: int,
    ) -> ArtifactLease:
        _require_text("artifact_id", artifact_id)
        _require_text("owner_id", owner_id)
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, int) or ttl_seconds <= 0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "lease ttl_seconds must be a positive integer",
            )
        acquired_at = self._now()
        lease = ArtifactLease.create(
            artifact_id=artifact_id,
            owner_id=owner_id,
            acquired_at=acquired_at,
            expires_at=acquired_at + timedelta(seconds=ttl_seconds),
        )
        return self._repository.acquire_artifact_lease(lease)

    def release_artifact_lease(self, lease: ArtifactLease) -> ArtifactLease:
        if not isinstance(lease, ArtifactLease):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "release_artifact_lease requires an ArtifactLease",
            )
        return self._repository.release_artifact_lease(lease, released_at=self._now())

    def add_active_reference(
        self,
        artifact_id: str,
        *,
        reference_type: str,
        owner_id: str,
    ) -> str:
        return self._repository.add_active_artifact_reference(
            artifact_id,
            reference_type=reference_type,
            owner_id=owner_id,
            created_at=self._now(),
        )

    def release_active_reference(self, reference_id: str) -> None:
        self._repository.release_active_artifact_reference(
            reference_id,
            released_at=self._now(),
        )

    def collect_expired_artifacts(self, now: datetime | None = None) -> CleanupReport:
        observed_at = self._now() if now is None else now
        if observed_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "cleanup time must be timezone-aware",
            )
        attempted: list[str] = []
        deleted: list[str] = []
        skipped: list[str] = []
        failed: dict[str, str] = {}
        for artifact, retention in self._repository.list_expired_artifact_retention(observed_at):
            artifact_id = artifact.artifact_id
            attempted.append(artifact_id)
            if retention.protected:
                skipped.append(artifact_id)
                continue
            try:
                self._object_store.delete(artifact.storage_key)
            except BaseException:
                failed[artifact_id] = "cleanup_failed"
                self._repository.mark_artifact_cleanup_failed(
                    artifact_id,
                    marked_at=observed_at,
                )
            else:
                deleted.append(artifact_id)
                self._repository.mark_artifact_deleted(
                    artifact_id,
                    marked_at=observed_at,
                )
        return CleanupReport(
            attempted_artifact_ids=tuple(attempted),
            deleted_artifact_ids=tuple(deleted),
            skipped_artifact_ids=tuple(skipped),
            failed_artifacts=failed,
            completed_at=observed_at,
        )

    def _build_segment(
        self,
        key: PhysicalSegmentKey,
        produced: ProducedArtifact,
    ) -> PhysicalSegment:
        created_at = self._now()
        artifact = ArtifactRef.create(
            kind=ArtifactKind.MEDIA_SEGMENT,
            scope=key.scope,
            storage_key=key.storage_key,
            content_digest=produced.content_hash or _raw_digest(produced.payload),
            size_bytes=len(produced.payload),
            media_type=produced.media_type,
            source_refs=(key.scope.revision_id, key.scope.source_checksum),
            provenance=produced.provenance,
            created_at=created_at,
        )
        return PhysicalSegment(
            physical_segment_id=key.physical_segment_id or "",
            artifact=artifact,
            requested_range=key.requested_range,
            actual_range=produced.actual_range,
            timeline_origin_ms=Fraction(produced.timeline_origin_ms),
            source_timebase=produced.source_timebase,
            timestamp_mapping_version=key.timestamp_mapping_version,
            policy_config_hash=key.policy_config_hash,
            content_hash=produced.content_hash or _raw_digest(produced.payload),
            provenance=produced.provenance,
            expires_at=produced.expires_at,
            cache_status="ready",
        )

    def _validate_cache_hit(
        self,
        segment: PhysicalSegment,
        key: PhysicalSegmentKey,
    ) -> None:
        if segment.artifact.scope != key.scope:
            raise ContractError(
                ErrorCode.REVISION_MISMATCH,
                "physical segment artifact scope does not match cache key",
            )
        if segment.policy_config_hash != key.policy_config_hash:
            raise ContractError(
                ErrorCode.REVISION_MISMATCH,
                "physical segment policy identity does not match cache key",
            )
        if segment.timestamp_mapping_version != key.timestamp_mapping_version:
            raise ContractError(
                ErrorCode.MAPPING_INVALID,
                "physical segment mapping identity does not match cache key",
            )
        if segment.requested_range != key.requested_range:
            raise ContractError(
                ErrorCode.REVISION_MISMATCH,
                "physical segment requested range does not match cache key",
            )
        try:
            payload = self._object_store.read(segment.artifact.storage_key)
        except BaseException as exc:
            raise ContractError(
                ErrorCode.CLEANUP_FAILED,
                "physical segment object is unavailable",
                details={"artifact_id": segment.artifact.artifact_id},
            ) from exc
        actual_hash = _raw_digest(payload)
        if actual_hash != segment.content_hash or actual_hash != segment.artifact.content_digest:
            raise ContractError(
                ErrorCode.REVISION_MISMATCH,
                "physical segment content hash does not match object bytes",
                details={"artifact_id": segment.artifact.artifact_id},
            )

    def _now(self) -> datetime:
        value = self._clock()
        if not isinstance(value, datetime) or value.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "artifact GC clock must return a timezone-aware datetime",
            )
        return value


# The class name is intentionally explicit, while the shorter alias keeps the
# boundary convenient for callers that treat this as a lifecycle service.
ArtifactLifecycleService = ArtifactGC


__all__ = [
    "ArtifactGC",
    "ArtifactLifecycleService",
    "PhysicalSegmentKey",
    "ProducedArtifact",
]
