from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from inspect import signature
from typing import Mapping, Protocol, runtime_checkable

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import ScopeContext


ARTIFACT_SCHEMA_VERSION = "2.0.0"


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )


def _freeze_refs(name: str, values: tuple[str, ...]) -> tuple[str, ...]:
    refs = tuple(values)
    if not refs or any(not isinstance(item, str) or not item.strip() for item in refs):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must contain at least one non-empty reference",
        )
    return refs


class ArtifactKind(str, Enum):
    MEDIA_SOURCE = "media_source"
    MEDIA_SEGMENT = "media_segment"
    FRAME = "frame"
    AUDIO = "audio"
    EVIDENCE = "evidence"
    RUNTIME_OBSERVATION = "runtime_observation"


def _artifact_id(payload: Mapping[str, object]) -> str:
    digest = sha256_digest(payload)
    return f"artifact-{digest.split(':', 1)[1][:24]}"


@dataclass(frozen=True, slots=True)
class ArtifactRef:
    artifact_id: str
    kind: ArtifactKind
    scope: ScopeContext
    storage_key: str
    content_digest: str
    size_bytes: int
    media_type: str
    source_refs: tuple[str, ...]
    provenance: tuple[str, ...]
    created_at: datetime

    @classmethod
    def create(
        cls,
        *,
        kind: ArtifactKind,
        scope: ScopeContext,
        storage_key: str,
        content_digest: str,
        size_bytes: int,
        media_type: str,
        source_refs: tuple[str, ...],
        provenance: tuple[str, ...],
        created_at: datetime,
    ) -> "ArtifactRef":
        identity = {
            "kind": ArtifactKind(kind),
            "scope": scope,
            "storage_key": storage_key,
            "content_digest": content_digest,
            "size_bytes": size_bytes,
            "media_type": media_type,
            "source_refs": tuple(source_refs),
            "provenance": tuple(provenance),
        }
        return cls(artifact_id=_artifact_id(identity), created_at=created_at, **identity)

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", ArtifactKind(self.kind))
        if not isinstance(self.scope, ScopeContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "artifact references require a typed revision scope",
            )
        for name in ("artifact_id", "storage_key", "content_digest", "media_type"):
            _require_text(name, getattr(self, name))
        if (
            isinstance(self.size_bytes, bool)
            or not isinstance(self.size_bytes, int)
            or self.size_bytes < 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "artifact size_bytes must be a non-negative integer",
            )
        object.__setattr__(self, "source_refs", _freeze_refs("source_refs", self.source_refs))
        object.__setattr__(self, "provenance", _freeze_refs("provenance", self.provenance))
        if self.created_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "artifact created_at must be timezone-aware",
            )
        identity = {
            "kind": self.kind,
            "scope": self.scope,
            "storage_key": self.storage_key,
            "content_digest": self.content_digest,
            "size_bytes": self.size_bytes,
            "media_type": self.media_type,
            "source_refs": self.source_refs,
            "provenance": self.provenance,
        }
        if self.artifact_id != _artifact_id(identity):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "artifact identity does not match its immutable contents",
            )


def _lease_id(payload: Mapping[str, object]) -> str:
    digest = sha256_digest(payload)
    return f"artifact-lease-{digest.split(':', 1)[1][:24]}"


@dataclass(frozen=True, slots=True)
class ArtifactLease:
    lease_id: str
    artifact_id: str
    owner_id: str
    acquired_at: datetime
    expires_at: datetime
    released_at: datetime | None = None

    @classmethod
    def create(
        cls,
        *,
        artifact_id: str,
        owner_id: str,
        acquired_at: datetime,
        expires_at: datetime,
    ) -> "ArtifactLease":
        identity = {
            "artifact_id": artifact_id,
            "owner_id": owner_id,
            "acquired_at": acquired_at,
            "expires_at": expires_at,
        }
        return cls(lease_id=_lease_id(identity), **identity)

    def __post_init__(self) -> None:
        for name in ("lease_id", "artifact_id", "owner_id"):
            _require_text(name, getattr(self, name))
        if self.acquired_at.tzinfo is None or self.expires_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "artifact lease timestamps must be timezone-aware",
            )
        if self.expires_at <= self.acquired_at:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "artifact lease expiry must be after acquisition",
            )
        if self.released_at is not None:
            if self.released_at.tzinfo is None or self.released_at < self.acquired_at:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "artifact release time must be timezone-aware and ordered",
                )
        identity = {
            "artifact_id": self.artifact_id,
            "owner_id": self.owner_id,
            "acquired_at": self.acquired_at,
            "expires_at": self.expires_at,
        }
        if self.lease_id != _lease_id(identity):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "artifact lease identity does not match its immutable contents",
            )

    def release(self, released_at: datetime) -> "ArtifactLease":
        if self.released_at is not None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "artifact lease was already released",
            )
        return replace(self, released_at=released_at)


@dataclass(frozen=True, slots=True)
class CleanupReport:
    attempted_artifact_ids: tuple[str, ...]
    deleted_artifact_ids: tuple[str, ...]
    skipped_artifact_ids: tuple[str, ...]
    failed_artifacts: Mapping[str, str]
    completed_at: datetime

    def __post_init__(self) -> None:
        attempted = tuple(self.attempted_artifact_ids)
        deleted = tuple(self.deleted_artifact_ids)
        skipped = tuple(self.skipped_artifact_ids)
        failed = dict(self.failed_artifacts)
        for name, refs in (
            ("attempted_artifact_ids", attempted),
            ("deleted_artifact_ids", deleted),
            ("skipped_artifact_ids", skipped),
        ):
            if len(refs) != len(set(refs)) or any(
                not isinstance(item, str) or not item.strip() for item in refs
            ):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    f"{name} must contain unique non-empty references",
                )
        if any(
            not isinstance(key, str)
            or not key.strip()
            or not isinstance(value, str)
            or not value.strip()
            for key, value in failed.items()
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "cleanup failures require artifact ids and reason codes",
            )
        outcomes = set(deleted) | set(skipped) | set(failed)
        if outcomes != set(attempted):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "every attempted artifact requires exactly one cleanup outcome",
            )
        if (set(deleted) & set(skipped)) or (set(deleted) & set(failed)) or (
            set(skipped) & set(failed)
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "cleanup outcomes must be mutually exclusive",
            )
        if self.completed_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "cleanup completed_at must be timezone-aware",
            )
        object.__setattr__(self, "attempted_artifact_ids", attempted)
        object.__setattr__(self, "deleted_artifact_ids", deleted)
        object.__setattr__(self, "skipped_artifact_ids", skipped)
        object.__setattr__(self, "failed_artifacts", freeze_value(failed))

    @property
    def retryable_artifact_ids(self) -> tuple[str, ...]:
        return tuple(
            artifact_id
            for artifact_id in self.attempted_artifact_ids
            if artifact_id in self.failed_artifacts
        )


@dataclass(frozen=True, slots=True)
class ArtifactRetentionSnapshot:
    artifact_id: str
    scope: ScopeContext
    ref_count: int
    active_lease_ids: tuple[str, ...]
    answer_reference_ids: tuple[str, ...]
    audit_freeze_ids: tuple[str, ...]
    retention_until: datetime | None
    observed_at: datetime
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text("artifact_id", self.artifact_id)
        if not isinstance(self.scope, ScopeContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "artifact retention snapshots require a typed revision scope",
            )
        if isinstance(self.ref_count, bool) or not isinstance(self.ref_count, int) or self.ref_count < 0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "artifact retention ref_count must be a non-negative integer",
            )
        for name in (
            "active_lease_ids",
            "answer_reference_ids",
            "audit_freeze_ids",
        ):
            refs = tuple(getattr(self, name))
            if len(refs) != len(set(refs)) or any(
                not isinstance(item, str) or not item.strip() for item in refs
            ):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    f"{name} must contain unique non-empty references",
                )
            object.__setattr__(self, name, refs)
        if self.retention_until is not None and self.retention_until.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "retention_until must be timezone-aware",
            )
        if self.observed_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "observed_at must be timezone-aware",
            )
        object.__setattr__(self, "provenance", _freeze_refs("provenance", self.provenance))

    @property
    def protected(self) -> bool:
        return bool(
            self.ref_count
            or self.active_lease_ids
            or self.answer_reference_ids
            or self.audit_freeze_ids
            or (
                self.retention_until is not None
                and self.retention_until > self.observed_at
            )
        )


@runtime_checkable
class ArtifactRetentionReader(Protocol):
    def read_retention(
        self,
        artifact_id: str,
        *,
        observed_at: datetime,
    ) -> ArtifactRetentionSnapshot: ...


@runtime_checkable
class ArtifactStorePort(Protocol):
    def put(self, payload: bytes, reference: ArtifactRef) -> ArtifactRef: ...

    def read(self, reference: ArtifactRef) -> bytes: ...

    def delete(self, reference: ArtifactRef) -> None: ...

    def acquire_lease(self, lease: ArtifactLease) -> ArtifactLease: ...

    def release_lease(self, lease: ArtifactLease) -> ArtifactLease: ...


ARTIFACT_RETENTION_READER_SIGNATURE = str(
    signature(ArtifactRetentionReader.read_retention)
)


ARTIFACT_SCHEMA_DIGEST = sha256_digest(
    {
        "version": ARTIFACT_SCHEMA_VERSION,
        "artifact_kinds": tuple(kind.value for kind in ArtifactKind),
        "artifact_ref_fields": tuple(ArtifactRef.__dataclass_fields__),
        "artifact_lease_fields": tuple(ArtifactLease.__dataclass_fields__),
        "cleanup_report_fields": tuple(CleanupReport.__dataclass_fields__),
        "artifact_retention_fields": tuple(
            ArtifactRetentionSnapshot.__dataclass_fields__
        ),
        "artifact_retention_reader_signature": ARTIFACT_RETENTION_READER_SIGNATURE,
        "store_port_methods": (
            "put",
            "read",
            "delete",
            "acquire_lease",
            "release_lease",
        ),
    }
)


__all__ = [
    "ARTIFACT_SCHEMA_DIGEST",
    "ARTIFACT_SCHEMA_VERSION",
    "ARTIFACT_RETENTION_READER_SIGNATURE",
    "ArtifactKind",
    "ArtifactLease",
    "ArtifactRef",
    "ArtifactRetentionReader",
    "ArtifactRetentionSnapshot",
    "ArtifactStorePort",
    "CleanupReport",
]
