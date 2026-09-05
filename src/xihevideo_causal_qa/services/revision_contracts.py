from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


REVISION_SCHEMA_VERSION = "1.0.0"


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )


def _freeze_provenance(provenance: tuple[str, ...]) -> tuple[str, ...]:
    frozen = tuple(provenance)
    if not frozen or any(not isinstance(item, str) or not item.strip() for item in frozen):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "provenance must contain at least one non-empty reference",
            details={"field": "provenance"},
        )
    return frozen


class TimeBasis(str, Enum):
    ORIGINAL_GLOBAL_PTS = "original_global_pts"
    PHYSICAL_SEGMENT_LOCAL = "physical_segment_local"
    ANALYSIS_WINDOW_LOCAL = "analysis_window_local"


@dataclass(frozen=True, slots=True)
class GlobalTimeSpan:
    start_ms: int
    end_ms: int
    time_basis: TimeBasis = TimeBasis.ORIGINAL_GLOBAL_PTS

    def __post_init__(self) -> None:
        try:
            basis = TimeBasis(self.time_basis)
        except ValueError as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "time_basis is not recognized",
                details={"time_basis": self.time_basis},
            ) from exc
        object.__setattr__(self, "time_basis", basis)
        if basis is not TimeBasis.ORIGINAL_GLOBAL_PTS:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "answer-visible ranges must use original global PTS",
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
                "global time spans must be non-empty half-open integer millisecond ranges",
                details={"start_ms": self.start_ms, "end_ms": self.end_ms},
            )

    def contains(self, timestamp_ms: int) -> bool:
        return self.start_ms <= timestamp_ms < self.end_ms


@dataclass(frozen=True, slots=True)
class ScopeContext:
    tenant_id: str
    organization_id: str
    video_id: str
    source_checksum: str
    revision_id: str
    timeline_version: str
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "tenant_id",
            "organization_id",
            "video_id",
            "source_checksum",
            "revision_id",
            "timeline_version",
        ):
            _require_text(name, getattr(self, name))
        object.__setattr__(self, "provenance", _freeze_provenance(self.provenance))

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class OriginalVideoRevision:
    revision_id: str
    video_id: str
    source_checksum: str
    media_fingerprint: str
    timeline_version: str
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "revision_id",
            "video_id",
            "source_checksum",
            "media_fingerprint",
            "timeline_version",
        ):
            _require_text(name, getattr(self, name))
        object.__setattr__(self, "provenance", _freeze_provenance(self.provenance))

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class ProcessingPolicySnapshot:
    policy_snapshot_id: str
    policy_version: str
    settings: Mapping[str, Any]
    config_hash: str
    sampling_profile_hash: str

    @classmethod
    def freeze(
        cls,
        raw_policy: Mapping[str, Any],
        *,
        policy_snapshot_id: str | None = None,
        policy_version: str = REVISION_SCHEMA_VERSION,
    ) -> "ProcessingPolicySnapshot":
        if not isinstance(raw_policy, Mapping):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "processing policy must be a mapping",
            )
        method = raw_policy.get("frame_sampling_method")
        if method not in {"fps_change", "curvestream"}:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "frame_sampling_method must be fps_change or curvestream",
                details={"frame_sampling_method": method},
            )
        _require_text("policy_version", policy_version)
        frozen = freeze_value(dict(raw_policy))
        config_hash = sha256_digest(frozen)
        sampling_profile_hash = sha256_digest(
            {key: value for key, value in frozen.items() if key != "runtime_overrides"}
        )
        resolved_id = policy_snapshot_id or f"policy-{config_hash.split(':', 1)[1][:24]}"
        _require_text("policy_snapshot_id", resolved_id)
        return cls(
            policy_snapshot_id=resolved_id,
            policy_version=policy_version,
            settings=frozen,
            config_hash=config_hash,
            sampling_profile_hash=sampling_profile_hash,
        )

    def __post_init__(self) -> None:
        _require_text("policy_snapshot_id", self.policy_snapshot_id)
        _require_text("policy_version", self.policy_version)
        _require_text("config_hash", self.config_hash)
        _require_text("sampling_profile_hash", self.sampling_profile_hash)
        if not isinstance(self.settings, MappingProxyType):
            object.__setattr__(self, "settings", freeze_value(dict(self.settings)))

    def digest(self) -> str:
        return self.config_hash


class RevisionMismatchError(ContractError):
    pass


def validate_revision_scope(context: ScopeContext, object_scope: ScopeContext) -> None:
    identity_fields = (
        "tenant_id",
        "organization_id",
        "video_id",
        "source_checksum",
        "revision_id",
        "timeline_version",
    )
    mismatched = tuple(
        field
        for field in identity_fields
        if getattr(context, field) != getattr(object_scope, field)
    )
    if mismatched:
        raise RevisionMismatchError(
            ErrorCode.REVISION_MISMATCH,
            "object scope does not match the frozen query scope",
            details={
                "mismatched_fields": mismatched,
                "expected_scope_digest": context.digest(),
                "actual_scope_digest": object_scope.digest(),
            },
        )


def validate_revision_identity(
    existing: OriginalVideoRevision,
    candidate: OriginalVideoRevision,
) -> None:
    if existing.revision_id != candidate.revision_id:
        return
    immutable_fields = (
        "video_id",
        "source_checksum",
        "media_fingerprint",
        "timeline_version",
        "provenance",
    )
    mismatched = tuple(
        field
        for field in immutable_fields
        if getattr(existing, field) != getattr(candidate, field)
    )
    if mismatched:
        raise RevisionMismatchError(
            ErrorCode.REVISION_MISMATCH,
            "revision_id cannot be reused for different immutable media content",
            details={"revision_id": existing.revision_id, "mismatched_fields": mismatched},
        )


REVISION_SCHEMA_DIGEST = sha256_digest(
    {
        "version": REVISION_SCHEMA_VERSION,
        "objects": {
            "GlobalTimeSpan": ("start_ms", "end_ms", "time_basis"),
            "ScopeContext": (
                "tenant_id",
                "organization_id",
                "video_id",
                "source_checksum",
                "revision_id",
                "timeline_version",
                "provenance",
            ),
            "OriginalVideoRevision": (
                "revision_id",
                "video_id",
                "source_checksum",
                "media_fingerprint",
                "timeline_version",
                "provenance",
            ),
            "ProcessingPolicySnapshot": (
                "policy_snapshot_id",
                "policy_version",
                "settings",
                "config_hash",
                "sampling_profile_hash",
            ),
        },
    }
)


__all__ = [
    "GlobalTimeSpan",
    "OriginalVideoRevision",
    "ProcessingPolicySnapshot",
    "REVISION_SCHEMA_DIGEST",
    "REVISION_SCHEMA_VERSION",
    "RevisionMismatchError",
    "ScopeContext",
    "TimeBasis",
    "validate_revision_identity",
    "validate_revision_scope",
]
