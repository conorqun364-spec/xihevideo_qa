from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping

from xihevideo_causal_qa.contracts import freeze_value
from xihevideo_causal_qa.contracts.authority_root import Phase0AuthorityRoot
from xihevideo_causal_qa.query.causal.contracts import (
    BoundaryPrecision,
    OccurrenceVerificationStatus,
    QuerySnapshot,
    resolve_canonical_tool_name,
)
from xihevideo_causal_qa.retrieval.contracts import (
    LocalizationObservationAuthority,
    LocalizationSeedAuthority,
    RetrievalSeedSpan,
)
from xihevideo_causal_qa.runtime.errors import (
    ContractError,
    ErrorCode,
    ExecutionStatus,
)
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan, ScopeContext
from xihevideo_causal_qa.tools.base import CanonicalToolSpec


FACADE_HANDLER_STATUSES = frozenset({
    ExecutionStatus.SUCCEEDED, ExecutionStatus.PARTIAL,
    ExecutionStatus.NOT_INDEXED, ExecutionStatus.PROVIDER_UNAVAILABLE,
    ExecutionStatus.FAILED_RETRYABLE, ExecutionStatus.FAILED_TERMINAL,
})


def require_facade_status(value) -> ExecutionStatus:
    try:
        status = ExecutionStatus(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(ErrorCode.OBSERVATION_INVALID, "unknown facade status") from exc
    if status not in FACADE_HANDLER_STATUSES:
        raise ContractError(ErrorCode.OBSERVATION_INVALID, "handler cannot claim runtime lifecycle state")
    return status


@dataclass(frozen=True, slots=True)
class CanonicalToolRef:
    requested_name: str
    canonical_name: str
    spec: CanonicalToolSpec

    def __post_init__(self) -> None:
        if not isinstance(self.requested_name, str) or not self.requested_name.strip():
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "requested tool name must be non-empty",
            )
        if self.canonical_name != self.spec.canonical_name:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "canonical tool reference must retain the indexed spec identity",
            )


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )


def _require_bool(name: str, value: object) -> None:
    if type(value) is not bool:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be boolean",
            details={"field": name},
        )


def _freeze_refs(name: str, values: tuple[str, ...], *, required: bool = True) -> tuple[str, ...]:
    refs = tuple(values)
    if required and not refs:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must contain at least one reference",
        )
    if any(not isinstance(value, str) or not value.strip() for value in refs):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must contain non-empty references",
        )
    return refs


def _canonicalize_provider_versions(
    values: Mapping[str, str],
) -> Mapping[str, str]:
    canonical: dict[str, str] = {}
    for name, version in values.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(version, str)
            or not version.strip()
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "provider versions must be explicit",
            )
        try:
            canonical_name = resolve_canonical_tool_name(name)
        except ContractError as exc:
            if exc.code is not ErrorCode.UNKNOWN_TOOL_ALIAS:
                raise
            canonical_name = name
        existing = canonical.get(canonical_name)
        if existing is not None and existing != version:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "canonical tool and alias provider versions conflict",
                details={"canonical_name": canonical_name},
            )
        canonical[canonical_name] = version
    return freeze_value(canonical)


def _technical_error(
    status: ExecutionStatus,
    reason_code: str,
) -> Mapping[str, Any] | None:
    if status is ExecutionStatus.NOT_INDEXED:
        error_code = ErrorCode.INDEX_NOT_READY
        retryable = True
    elif status in {
        ExecutionStatus.PROVIDER_UNAVAILABLE,
        ExecutionStatus.FAILED_RETRYABLE,
    }:
        error_code = ErrorCode.PROVIDER_UNAVAILABLE
        retryable = True
    elif status is ExecutionStatus.FAILED_TERMINAL:
        error_code = ErrorCode.OBSERVATION_INVALID
        retryable = False
    else:
        return None
    return {
        "error_code": error_code.value,
        "reason_code": reason_code,
        "retryable": retryable,
    }


@dataclass(frozen=True, slots=True)
class TrustedQueryContext:
    snapshot: QuerySnapshot
    authority_root: Phase0AuthorityRoot
    localization_observation_authority: LocalizationObservationAuthority
    localization_seed_authority: LocalizationSeedAuthority
    allowed_tool_names: frozenset[str]
    allowed_locator_roles: frozenset[str]
    provider_versions: Mapping[str, str]
    created_at: datetime

    def __post_init__(self) -> None:
        if not isinstance(self.snapshot, QuerySnapshot):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "trusted query context requires a frozen QuerySnapshot",
            )
        if type(self.authority_root) is not Phase0AuthorityRoot:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "trusted query context requires the exact Phase 0 authority root",
            )
        if (
            type(self.localization_observation_authority)
            is not LocalizationObservationAuthority
            or not self.authority_root.owns_authority(
                "localization_observation",
                self.localization_observation_authority,
            )
            or self.localization_observation_authority._snapshot is not self.snapshot
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "trusted context requires a root-issued localization authority",
            )
        if (
            type(self.localization_seed_authority) is not LocalizationSeedAuthority
            or not self.authority_root.owns_authority(
                "localization_seed",
                self.localization_seed_authority,
            )
            or self.localization_seed_authority._snapshot is not self.snapshot
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "trusted context requires a root-issued seed authority",
            )
        tool_names = frozenset(
            resolve_canonical_tool_name(name)
            for name in self.allowed_tool_names
        )
        locator_roles = frozenset(self.allowed_locator_roles)
        if any(not isinstance(value, str) or not value.strip() for value in tool_names):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "allowed tool names must be non-empty")
        if any(not isinstance(value, str) or not value.strip() for value in locator_roles):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "allowed locator roles must be non-empty")
        versions = _canonicalize_provider_versions(self.provider_versions)
        if self.created_at.tzinfo is None:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "trusted context time must be aware")
        object.__setattr__(self, "allowed_tool_names", tool_names)
        object.__setattr__(self, "allowed_locator_roles", locator_roles)
        object.__setattr__(self, "provider_versions", versions)

    @property
    def scope(self) -> ScopeContext:
        return self.snapshot.scope


@dataclass(frozen=True, slots=True)
class LocalizationRequest:
    request_id: str
    locator_roles: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_text("request_id", self.request_id)
        roles = tuple(self.locator_roles)
        if len(roles) != len(set(roles)) or any(
            not isinstance(role, str) or not role.strip() for role in roles
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "locator roles must be unique non-empty names",
            )
        object.__setattr__(self, "locator_roles", roles)


@dataclass(frozen=True, slots=True)
class EmbeddingSearchRequest:
    request_id: str

    def __post_init__(self) -> None:
        _require_text("request_id", self.request_id)


@dataclass(frozen=True, slots=True)
class ExpansionRequest:
    request_id: str
    retrieval_seed_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text("request_id", self.request_id)
        seed_ids = _freeze_refs("retrieval_seed_ids", self.retrieval_seed_ids, required=False)
        if len(seed_ids) != len(set(seed_ids)):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "retrieval seed ids must be unique",
            )
        object.__setattr__(self, "retrieval_seed_ids", seed_ids)


@dataclass(frozen=True, slots=True)
class EmbeddingInvocationAudit:
    request_id: str
    canonical_tool_name: str
    query_snapshot_id: str
    original_query_digest: str
    index_generations: tuple[str, ...]
    retrieval_seed_ids: tuple[str, ...]
    gap_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "request_id",
            "canonical_tool_name",
            "query_snapshot_id",
            "original_query_digest",
        ):
            _require_text(name, getattr(self, name))
        object.__setattr__(
            self,
            "index_generations",
            _freeze_refs("index_generations", self.index_generations),
        )
        object.__setattr__(
            self,
            "retrieval_seed_ids",
            _freeze_refs("retrieval_seed_ids", self.retrieval_seed_ids, required=False),
        )
        object.__setattr__(
            self,
            "gap_reasons",
            _freeze_refs("gap_reasons", self.gap_reasons, required=False),
        )


@dataclass(frozen=True, slots=True)
class CandidateVerificationRequest:
    request_id: str
    candidate_id: str

    def __post_init__(self) -> None:
        _require_text("request_id", self.request_id)
        _require_text("candidate_id", self.candidate_id)


@dataclass(frozen=True, slots=True)
class CandidateVerificationBatchRequest:
    request_id: str
    candidate_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text("request_id", self.request_id)
        if not isinstance(self.candidate_ids, (tuple, list)):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "candidate ids must be an ordered sequence")
        ids = _freeze_refs("candidate_ids", self.candidate_ids)
        if len(ids) > 8 or len(set(ids)) != len(ids):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "batch requires at most eight unique candidate ids")
        object.__setattr__(self, "candidate_ids", ids)


@dataclass(frozen=True, slots=True)
class BoundaryRequest:
    request_id: str
    candidate_id: str

    def __post_init__(self) -> None:
        _require_text("request_id", self.request_id)
        _require_text("candidate_id", self.candidate_id)


@dataclass(frozen=True, slots=True)
class CausalEvidenceRequest:
    request_id: str
    target_occurrence_id: str

    def __post_init__(self) -> None:
        _require_text("request_id", self.request_id)
        _require_text("target_occurrence_id", self.target_occurrence_id)


@dataclass(frozen=True, slots=True)
class TemporalEvidenceRequest:
    request_id: str
    anchor_occurrence_id: str

    def __post_init__(self) -> None:
        _require_text("request_id", self.request_id)
        _require_text("anchor_occurrence_id", self.anchor_occurrence_id)


@dataclass(frozen=True, slots=True)
class VerificationAggregate:
    candidate_id: str
    query_snapshot_id: str
    scope: ScopeContext
    status: ExecutionStatus
    event_status: str
    event_fields: Mapping[str, Any]
    conflicts: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    coverage_complete: bool
    gaps: tuple[str, ...]
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in ("candidate_id", "query_snapshot_id", "event_status"):
            _require_text(name, getattr(self, name))
        if not isinstance(self.scope, ScopeContext):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "verification requires typed scope")
        _require_bool("coverage_complete", self.coverage_complete)
        object.__setattr__(self, "status", ExecutionStatus(self.status))
        try:
            event_status = OccurrenceVerificationStatus(self.event_status)
        except (TypeError, ValueError) as exc:
            raise ContractError(ErrorCode.OBSERVATION_INVALID, "unknown occurrence verification status") from exc
        object.__setattr__(self, "event_status", event_status.value)
        object.__setattr__(self, "event_fields", freeze_value(dict(self.event_fields)))
        object.__setattr__(self, "conflicts", _freeze_refs("conflicts", self.conflicts, required=False))
        object.__setattr__(self, "evidence_refs", _freeze_refs("evidence_refs", self.evidence_refs))
        object.__setattr__(self, "gaps", _freeze_refs("gaps", self.gaps, required=False))
        object.__setattr__(self, "provenance", _freeze_refs("provenance", self.provenance))

    def to_observation(self) -> Mapping[str, Any]:
        gaps = self.gaps or (
            ()
            if self.status is ExecutionStatus.SUCCEEDED
            else (f"verification_status:{self.status.value}",)
        )
        return {
            "status": self.status.value,
            "query_snapshot_id": self.query_snapshot_id,
            "scope": self.scope,
            "verification_aggregate": {
                "candidate_id": self.candidate_id,
                "event_status": self.event_status,
                "event_fields": self.event_fields,
                "conflicts": self.conflicts,
            },
            "coverage": {
                "complete": (
                    self.status is ExecutionStatus.SUCCEEDED
                    and self.coverage_complete
                    and not gaps
                ),
                "gaps": gaps,
            },
            "provenance": self.provenance,
            "source_refs": self.evidence_refs,
        }


@dataclass(frozen=True, slots=True)
class BoundaryRefinementResult:
    candidate_id: str
    query_snapshot_id: str
    scope: ScopeContext
    status: ExecutionStatus
    span: GlobalTimeSpan
    precision: BoundaryPrecision
    evidence_refs: tuple[str, ...]
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text("candidate_id", self.candidate_id)
        _require_text("query_snapshot_id", self.query_snapshot_id)
        if not isinstance(self.scope, ScopeContext) or not isinstance(self.span, GlobalTimeSpan):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "boundary result requires typed scope and span")
        object.__setattr__(self, "status", ExecutionStatus(self.status))
        object.__setattr__(self, "precision", BoundaryPrecision(self.precision))
        if self.status is not ExecutionStatus.SUCCEEDED and self.precision is not BoundaryPrecision.COARSE:
            raise ContractError(ErrorCode.OBSERVATION_INVALID, "non-success boundary must remain coarse")
        object.__setattr__(self, "evidence_refs", _freeze_refs("evidence_refs", self.evidence_refs))
        object.__setattr__(self, "provenance", _freeze_refs("provenance", self.provenance))

    def to_observation(self) -> Mapping[str, Any]:
        observation: dict[str, Any] = {
            "status": self.status.value,
            "query_snapshot_id": self.query_snapshot_id,
            "scope": self.scope,
            "boundary_refinement": {
                "candidate_id": self.candidate_id,
                "start_ms": self.span.start_ms,
                "end_ms": self.span.end_ms,
                "precision": self.precision.value,
            },
            "provenance": self.provenance,
            "source_refs": self.evidence_refs,
        }
        if self.status is not ExecutionStatus.SUCCEEDED:
            reason_code = f"boundary_status:{self.status.value}"
            observation["coverage"] = {
                "complete": False,
                "gaps": (reason_code,),
            }
            technical_error = _technical_error(self.status, reason_code)
            if technical_error is not None:
                observation["technical_error"] = technical_error
        return observation


def _freeze_evidence_rows(name: str, rows: tuple[Mapping[str, Any], ...]) -> tuple[Mapping[str, Any], ...]:
    frozen = tuple(freeze_value(dict(row)) for row in rows)
    if any(not isinstance(row, Mapping) for row in rows):
        raise ContractError(ErrorCode.CONTRACT_INVALID, f"{name} must contain mappings")
    return frozen


@dataclass(frozen=True, slots=True)
class CausalEvidencePacket:
    target_occurrence_id: str
    query_snapshot_id: str
    scope: ScopeContext
    status: ExecutionStatus
    before: tuple[Mapping[str, Any], ...]
    target: tuple[Mapping[str, Any], ...]
    after: tuple[Mapping[str, Any], ...]
    coverage_complete: bool
    gaps: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text("target_occurrence_id", self.target_occurrence_id)
        _require_text("query_snapshot_id", self.query_snapshot_id)
        if not isinstance(self.scope, ScopeContext):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "causal packet requires typed scope")
        _require_bool("coverage_complete", self.coverage_complete)
        object.__setattr__(self, "status", ExecutionStatus(self.status))
        for name in ("before", "target", "after"):
            object.__setattr__(self, name, _freeze_evidence_rows(name, tuple(getattr(self, name))))
        object.__setattr__(self, "gaps", _freeze_refs("gaps", self.gaps, required=False))
        object.__setattr__(self, "evidence_refs", _freeze_refs("evidence_refs", self.evidence_refs))
        object.__setattr__(self, "provenance", _freeze_refs("provenance", self.provenance))

    def to_observation(self) -> Mapping[str, Any]:
        gaps = self.gaps or (
            ()
            if self.status is ExecutionStatus.SUCCEEDED
            else (f"evidence_status:{self.status.value}",)
        )
        observation: dict[str, Any] = {
            "status": self.status.value,
            "query_snapshot_id": self.query_snapshot_id,
            "scope": self.scope,
            "before": self.before,
            "target": self.target,
            "after": self.after,
            "coverage": {
                "complete": (
                    self.status is ExecutionStatus.SUCCEEDED
                    and self.coverage_complete
                    and not gaps
                ),
                "gaps": gaps,
            },
            "provenance": self.provenance,
            "source_refs": self.evidence_refs,
        }
        technical_error = _technical_error(self.status, gaps[0] if gaps else self.status.value)
        if technical_error is not None:
            observation["technical_error"] = technical_error
        return observation


@dataclass(frozen=True, slots=True)
class TemporalEvidenceResult:
    anchor_occurrence_id: str
    query_snapshot_id: str
    scope: ScopeContext
    status: ExecutionStatus
    before: tuple[Mapping[str, Any], ...]
    after: tuple[Mapping[str, Any], ...]
    coverage_complete: bool
    gaps: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text("anchor_occurrence_id", self.anchor_occurrence_id)
        _require_text("query_snapshot_id", self.query_snapshot_id)
        if not isinstance(self.scope, ScopeContext):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "temporal evidence requires typed scope")
        _require_bool("coverage_complete", self.coverage_complete)
        object.__setattr__(self, "status", ExecutionStatus(self.status))
        object.__setattr__(self, "before", _freeze_evidence_rows("before", tuple(self.before)))
        object.__setattr__(self, "after", _freeze_evidence_rows("after", tuple(self.after)))
        object.__setattr__(self, "gaps", _freeze_refs("gaps", self.gaps, required=False))
        object.__setattr__(self, "evidence_refs", _freeze_refs("evidence_refs", self.evidence_refs))
        object.__setattr__(self, "provenance", _freeze_refs("provenance", self.provenance))

    def to_observation(self) -> Mapping[str, Any]:
        gaps = self.gaps or (
            ()
            if self.status is ExecutionStatus.SUCCEEDED
            else (f"temporal_status:{self.status.value}",)
        )
        observation: dict[str, Any] = {
            "status": self.status.value,
            "query_snapshot_id": self.query_snapshot_id,
            "scope": self.scope,
            "before": self.before,
            "target": ({"anchor_occurrence_id": self.anchor_occurrence_id},),
            "after": self.after,
            "coverage": {
                "complete": (
                    self.status is ExecutionStatus.SUCCEEDED
                    and self.coverage_complete
                    and not gaps
                ),
                "gaps": gaps,
            },
            "provenance": self.provenance,
            "source_refs": self.evidence_refs,
        }
        technical_error = _technical_error(self.status, gaps[0] if gaps else self.status.value)
        if technical_error is not None:
            observation["technical_error"] = technical_error
        return observation


@dataclass(frozen=True, slots=True)
class SufficiencyDecision:
    query_snapshot_id: str
    scope: ScopeContext
    sufficient: bool
    reason_code: str
    evidence_refs: tuple[str, ...]
    missing_requirements: tuple[str, ...]
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text("query_snapshot_id", self.query_snapshot_id)
        _require_text("reason_code", self.reason_code)
        if not isinstance(self.scope, ScopeContext) or not isinstance(self.sufficient, bool):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "sufficiency decision is invalid")
        object.__setattr__(self, "evidence_refs", _freeze_refs("evidence_refs", self.evidence_refs))
        object.__setattr__(
            self,
            "missing_requirements",
            _freeze_refs("missing_requirements", self.missing_requirements, required=False),
        )
        object.__setattr__(self, "provenance", _freeze_refs("provenance", self.provenance))

    def to_observation(self) -> Mapping[str, Any]:
        return {
            "status": ExecutionStatus.SUCCEEDED.value,
            "query_snapshot_id": self.query_snapshot_id,
            "scope": self.scope,
            "sufficient": self.sufficient,
            "reason_code": self.reason_code,
            "evidence_refs": self.evidence_refs,
            "provenance": self.provenance,
        }


@dataclass(frozen=True, slots=True)
class ProviderGap:
    provider_id: str
    locator_role: str
    reason_code: str
    retryable: bool

    def __post_init__(self) -> None:
        for name in ("provider_id", "locator_role", "reason_code"):
            _require_text(name, getattr(self, name))
        if not isinstance(self.retryable, bool):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "retryable must be boolean")


@dataclass(frozen=True, slots=True)
class ProviderLocalizationObservation:
    provider_id: str
    locator_role: str
    source_observation_id: str
    span: GlobalTimeSpan
    subject: str
    object_ref: str | None
    raw_score: float
    channel: str
    model_id: str
    model_version: str
    dimension: int
    normalization: str
    metric: str
    similarity_contract_id: str
    index_generation: str
    coverage_complete: bool
    source_checksum: str
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "provider_id",
            "locator_role",
            "source_observation_id",
            "subject",
            "channel",
            "model_id",
            "model_version",
            "normalization",
            "metric",
            "similarity_contract_id",
            "index_generation",
            "source_checksum",
        ):
            _require_text(name, getattr(self, name))
        if self.object_ref is not None:
            _require_text("object_ref", self.object_ref)
        if not isinstance(self.span, GlobalTimeSpan):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "localization span must be global PTS")
        if not math.isfinite(self.raw_score):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "raw_score must be finite")
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, int) or self.dimension <= 0:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "dimension must be positive")
        _require_bool("coverage_complete", self.coverage_complete)
        object.__setattr__(self, "provenance", _freeze_refs("provenance", self.provenance))


@dataclass(frozen=True, slots=True)
class LocalizationObservation:
    source_observation_id: str
    locator_role: str
    scope: ScopeContext
    span: GlobalTimeSpan
    subject: str
    object_ref: str | None
    raw_score: float
    normalized_score: float
    coverage_complete: bool
    source_checksum: str
    receipt_id: str
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "source_observation_id",
            "locator_role",
            "subject",
            "source_checksum",
            "receipt_id",
        ):
            _require_text(name, getattr(self, name))
        if not isinstance(self.scope, ScopeContext) or not isinstance(self.span, GlobalTimeSpan):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "localization observations require typed scope and span")
        if not math.isfinite(self.raw_score) or not 0.0 <= self.normalized_score <= 1.0:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "localization scores are invalid")
        _require_bool("coverage_complete", self.coverage_complete)
        object.__setattr__(self, "provenance", _freeze_refs("provenance", self.provenance))


@dataclass(frozen=True, slots=True)
class LocalizationResult:
    status: ExecutionStatus
    query_snapshot_id: str
    scope: ScopeContext
    localization_observations: tuple[LocalizationObservation, ...]
    retrieval_seeds: tuple[RetrievalSeedSpan, ...]
    gaps: tuple[ProviderGap, ...]
    error_code: ErrorCode | None
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", ExecutionStatus(self.status))
        _require_text("query_snapshot_id", self.query_snapshot_id)
        if not isinstance(self.scope, ScopeContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "localization result requires typed scope",
            )
        object.__setattr__(self, "localization_observations", tuple(self.localization_observations))
        object.__setattr__(self, "retrieval_seeds", tuple(self.retrieval_seeds))
        object.__setattr__(self, "gaps", tuple(self.gaps))
        object.__setattr__(self, "provenance", _freeze_refs("provenance", self.provenance))
        if self.status is ExecutionStatus.PROVIDER_UNAVAILABLE:
            if self.error_code is not ErrorCode.LOCALIZATION_UNAVAILABLE:
                raise ContractError(ErrorCode.CONTRACT_INVALID, "unavailable localization requires a stable error")
        elif self.error_code is not None:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "usable localization cannot carry a terminal error")

    def to_observation(self) -> Mapping[str, Any]:
        source_refs = tuple(
            item.receipt_id for item in self.localization_observations
        ) or tuple(f"provider_gap:{gap.provider_id}" for gap in self.gaps)
        observation: dict[str, Any] = {
            "status": self.status.value,
            "query_snapshot_id": self.query_snapshot_id,
            "scope": self.scope,
            "localization_observations": tuple(
                {
                    "source_observation_id": item.source_observation_id,
                    "locator_role": item.locator_role,
                    "start_ms": item.span.start_ms,
                    "end_ms": item.span.end_ms,
                    "subject": item.subject,
                    "object_ref": item.object_ref,
                    "raw_score": item.raw_score,
                    "normalized_score": item.normalized_score,
                    "coverage_complete": item.coverage_complete,
                    "receipt_id": item.receipt_id,
                }
                for item in self.localization_observations
            ),
            "retrieval_seeds": tuple(seed.retrieval_seed_id for seed in self.retrieval_seeds),
            "coverage": {
                "complete": self.status is ExecutionStatus.SUCCEEDED and not self.gaps,
                "gaps": tuple(gap.reason_code for gap in self.gaps),
            },
            "provenance": self.provenance,
            "source_refs": source_refs or ("localization:no-provider",),
        }
        if self.status is ExecutionStatus.PROVIDER_UNAVAILABLE:
            observation["technical_error"] = {
                "error_code": ErrorCode.LOCALIZATION_UNAVAILABLE.value,
                "reason_code": (
                    self.gaps[0].reason_code
                    if self.gaps
                    else ErrorCode.LOCALIZATION_UNAVAILABLE.value
                ),
                "retryable": any(gap.retryable for gap in self.gaps),
            }
        return observation


__all__ = [
    "BoundaryRefinementResult",
    "BoundaryRequest",
    "CanonicalToolRef",
    "CandidateVerificationRequest",
    "CandidateVerificationBatchRequest",
    "CausalEvidencePacket",
    "CausalEvidenceRequest",
    "EmbeddingInvocationAudit",
    "EmbeddingSearchRequest",
    "ExpansionRequest",
    "LocalizationObservation",
    "LocalizationRequest",
    "LocalizationResult",
    "ProviderGap",
    "ProviderLocalizationObservation",
    "SufficiencyDecision",
    "TemporalEvidenceRequest",
    "TemporalEvidenceResult",
    "TrustedQueryContext",
    "VerificationAggregate",
]
