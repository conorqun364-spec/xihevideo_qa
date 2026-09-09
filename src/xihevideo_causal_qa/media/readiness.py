"""Media revision readiness values used by the publication gate."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import Mapping

from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


_REQUIRED_MEDIA_STAGES = frozenset(
    {
        "source_checksum",
        "media_probe",
        "timeline",
        "mapping_coverage",
        "artifact_integrity",
    }
)


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value.strip()


@dataclass(frozen=True, slots=True)
class MappingCoverage:
    """Evidence about the amount of source time covered by a mapping."""

    complete: bool
    status: str
    row_count: int
    covered_local_start_ms: Fraction | None = None
    covered_local_end_ms: Fraction | None = None
    expected_duration_ms: int | None = None
    timestamp_mapping_version: str | None = None
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.complete, bool):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "mapping coverage complete must be boolean",
            )
        _require_text("mapping coverage status", self.status)
        if (
            isinstance(self.row_count, bool)
            or not isinstance(self.row_count, int)
            or self.row_count < 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "mapping coverage row_count must be a non-negative integer",
            )
        for name in ("covered_local_start_ms", "covered_local_end_ms"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Fraction):
                try:
                    object.__setattr__(self, name, Fraction(value))
                except (TypeError, ValueError, ZeroDivisionError) as exc:
                    raise ContractError(
                        ErrorCode.CONTRACT_INVALID,
                        f"{name} must be an exact fraction",
                    ) from exc
        if self.expected_duration_ms is not None and (
            isinstance(self.expected_duration_ms, bool)
            or not isinstance(self.expected_duration_ms, int)
            or self.expected_duration_ms < 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "expected_duration_ms must be a non-negative integer",
            )
        if self.timestamp_mapping_version is not None:
            _require_text(
                "timestamp_mapping_version",
                self.timestamp_mapping_version,
            )
        object.__setattr__(self, "reasons", tuple(self.reasons))

    @property
    def partial(self) -> bool:
        return self.row_count > 0 and not self.complete

    @property
    def exhaustive(self) -> bool:
        return self.complete

    def __bool__(self) -> bool:
        return self.complete


@dataclass(frozen=True, slots=True)
class MediaReadiness:
    """All immutable media checks required before revision publication."""

    revision_id: str
    checksum_ok: bool
    timeline_ok: bool
    mapping_coverage: MappingCoverage
    artifact_integrity: bool
    required_stage_status: Mapping[str, object]
    failure_reasons: tuple[str, ...] = ()
    validation_status: str = "ready"

    def __post_init__(self) -> None:
        _require_text("revision_id", self.revision_id)
        for name in ("checksum_ok", "timeline_ok", "artifact_integrity"):
            if not isinstance(getattr(self, name), bool):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    f"{name} must be boolean",
                    details={"field": name},
                )
        if not isinstance(self.mapping_coverage, MappingCoverage):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "mapping_coverage must be MappingCoverage",
                details={"field": "mapping_coverage"},
            )
        if not isinstance(self.required_stage_status, Mapping):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "required_stage_status must be a mapping",
                details={"field": "required_stage_status"},
            )
        statuses: dict[str, object] = {}
        for stage_name, status in self.required_stage_status.items():
            _require_text("stage_name", stage_name)
            try:
                # Import lazily: RevisionService owns the compatibility enum and
                # imports this module to expose the new readiness gate.
                from xihevideo_causal_qa.services.revision_service import (
                    RevisionStageStatus,
                )

                statuses[stage_name] = RevisionStageStatus(status)
            except (TypeError, ValueError) as exc:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "media readiness contains an unknown stage status",
                    details={"stage_name": stage_name, "status": status},
                ) from exc
        object.__setattr__(
            self,
            "required_stage_status",
            MappingProxyType(statuses),
        )
        object.__setattr__(self, "failure_reasons", tuple(self.failure_reasons))
        _require_text("validation_status", self.validation_status)

    @property
    def publishable(self) -> bool:
        if not (
            self.checksum_ok
            and self.timeline_ok
            and self.mapping_coverage.complete
            and self.artifact_integrity
        ):
            return False
        if not _REQUIRED_MEDIA_STAGES.issubset(self.required_stage_status):
            return False
        try:
            from xihevideo_causal_qa.services.revision_service import (
                RevisionStageStatus,
            )

            return bool(self.required_stage_status) and all(
                status is RevisionStageStatus.READY
                for status in self.required_stage_status.values()
            )
        except (ImportError, TypeError):
            return False

    @property
    def incomplete_stages(self) -> tuple[str, ...]:
        try:
            from xihevideo_causal_qa.services.revision_service import (
                RevisionStageStatus,
            )

            return tuple(
                sorted(
                    name
                    for name in _REQUIRED_MEDIA_STAGES
                    if name not in self.required_stage_status
                    or self.required_stage_status[name]
                    is not RevisionStageStatus.READY
                )
            )
        except ImportError:
            return tuple(
                sorted(
                    name
                    for name in _REQUIRED_MEDIA_STAGES
                    if name not in self.required_stage_status
                )
            )


@dataclass(frozen=True, slots=True)
class RevisionTraceEvent:
    """Small service-boundary trace record for failed publication attempts."""

    event_type: str
    candidate_revision_id: str
    reason: str
    previous_revision_id: str | None = None

    def __post_init__(self) -> None:
        _require_text("event_type", self.event_type)
        _require_text("candidate_revision_id", self.candidate_revision_id)
        _require_text("reason", self.reason)
        if self.previous_revision_id is not None:
            _require_text("previous_revision_id", self.previous_revision_id)


__all__ = ["MappingCoverage", "MediaReadiness", "RevisionTraceEvent"]
