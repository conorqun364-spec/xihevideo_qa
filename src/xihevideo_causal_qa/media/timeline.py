from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from fractions import Fraction

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    OriginalVideoRevision,
    ProcessingPolicySnapshot,
    RevisionMismatchError,
    TimeBasis,
)


TIMELINE_SCHEMA_VERSION = "1.0.0"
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
        },
    }
)


__all__ = [
    "LocalTimeSpan",
    "MediaRevisionRecord",
    "MediaRevisionStatus",
    "TIMELINE_SCHEMA_DIGEST",
    "TIMELINE_SCHEMA_VERSION",
    "TimelineContext",
]
