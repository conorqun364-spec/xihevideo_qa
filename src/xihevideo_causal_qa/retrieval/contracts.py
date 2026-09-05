from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan,
    RevisionMismatchError,
    ScopeContext,
    validate_revision_scope,
)


RETRIEVAL_SCHEMA_VERSION = "1.0.0"
_FORBIDDEN_VECTOR_FIELDS = frozenset(
    {"vector", "embedding", "vector_json", "vector_bytes", "embedding_payload"}
)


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
            "provenance must contain at least one reference",
        )
    return frozen


class EmbeddingRecordStatus(str, Enum):
    PENDING = "pending"
    READY = "ready"
    STALE = "stale"
    INVALID = "invalid"
    PROJECTION_PENDING = "projection_pending"
    FAILED_RETRYABLE = "failed_retryable"
    UNAVAILABLE = "unavailable"


class RequestedEmbeddingPolicy(str, Enum):
    USE_EMBEDDING = "use_embedding"
    SKIP_EMBEDDING = "skip_embedding"


class EffectiveEmbeddingPolicy(str, Enum):
    USE_EMBEDDING = "use_embedding"
    SKIP_EMBEDDING = "skip_embedding"
    EMBEDDING_REQUIRED = "embedding_required"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class EmbeddingRecord:
    embedding_record_id: str
    evidence_id: str
    source_ref: str
    source_digest: str
    channel: str
    input_modality: str
    encoder_role: str
    model_id: str
    model_version: str
    dimension: int
    normalization: str
    similarity_contract_id: str
    metric: str
    scope: ScopeContext
    index_generation: str
    base_index_revision: str
    vector_primary_key: str
    status: EmbeddingRecordStatus
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "embedding_record_id",
            "evidence_id",
            "source_ref",
            "source_digest",
            "channel",
            "input_modality",
            "encoder_role",
            "model_id",
            "model_version",
            "normalization",
            "similarity_contract_id",
            "metric",
            "index_generation",
            "base_index_revision",
            "vector_primary_key",
        ):
            _require_text(name, getattr(self, name))
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, int) or self.dimension <= 0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "embedding dimension must be a positive integer",
            )
        object.__setattr__(self, "status", EmbeddingRecordStatus(self.status))
        object.__setattr__(self, "provenance", _freeze_provenance(self.provenance))

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "EmbeddingRecord":
        forbidden = sorted(_FORBIDDEN_VECTOR_FIELDS.intersection(value))
        if forbidden:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "metadata records cannot contain actual embedding payloads",
                details={"forbidden_fields": forbidden},
            )
        return cls(**dict(value))

    def to_dict(self) -> dict[str, Any]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
        }


@dataclass(frozen=True, slots=True)
class RetrievalSeedSpan:
    retrieval_seed_id: str
    query_snapshot_id: str
    source_observation_id: str
    scope: ScopeContext
    span: GlobalTimeSpan
    channel: str
    model_id: str
    model_version: str
    dimension: int
    normalization: str
    metric: str
    similarity_contract_id: str
    index_generation: str
    quality_score: float
    coverage_complete: bool
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "retrieval_seed_id",
            "query_snapshot_id",
            "source_observation_id",
            "channel",
            "model_id",
            "model_version",
            "normalization",
            "metric",
            "similarity_contract_id",
            "index_generation",
        ):
            _require_text(name, getattr(self, name))
        if isinstance(self.dimension, bool) or not isinstance(self.dimension, int) or self.dimension <= 0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "seed dimension must be a positive integer",
            )
        if not math.isfinite(self.quality_score) or not 0.0 <= self.quality_score <= 1.0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "seed quality_score must be finite and within [0, 1]",
            )
        object.__setattr__(self, "provenance", _freeze_provenance(self.provenance))

    @property
    def qualified(self) -> bool:
        return self.coverage_complete and self.quality_score > 0.0


@dataclass(frozen=True, slots=True)
class AdaptiveCandidatePolicy:
    policy_id: str
    absolute_score_floor: float
    relative_score_ratio: float
    probe_initial: int
    probe_max: int
    probe_growth_factor: int
    branch_candidate_cap: int
    verification_candidate_cap: int
    seed_total_weight_cap: float

    def __post_init__(self) -> None:
        _require_text("policy_id", self.policy_id)
        if not 0.0 <= self.absolute_score_floor <= 1.0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "absolute_score_floor must be within [0, 1]",
            )
        if not 0.0 < self.relative_score_ratio <= 1.0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "relative_score_ratio must be within (0, 1]",
            )
        if self.probe_initial <= 0 or self.probe_max < self.probe_initial:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "probe limits are invalid",
            )
        if self.probe_growth_factor <= 1:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "probe_growth_factor must be greater than one",
            )
        if self.branch_candidate_cap <= 0 or self.verification_candidate_cap <= 0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "candidate caps must be positive",
            )
        if not 0.0 <= self.seed_total_weight_cap <= 1.0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "seed_total_weight_cap must be within [0, 1]",
            )


@dataclass(frozen=True, slots=True)
class RetrievalHit:
    candidate_id: str
    branch_id: str
    raw_score: float
    calibrated_score: float
    rank: int

    def __post_init__(self) -> None:
        _require_text("candidate_id", self.candidate_id)
        _require_text("branch_id", self.branch_id)
        if not math.isfinite(self.raw_score):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "raw_score must be finite")
        if not math.isfinite(self.calibrated_score) or not 0.0 <= self.calibrated_score <= 1.0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "calibrated_score must be finite and within [0, 1]",
            )
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank <= 0:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "rank must be a positive integer")


@dataclass(frozen=True, slots=True)
class EligibilitySelection:
    best_score: float | None
    dynamic_threshold: float | None
    eligible: tuple[RetrievalHit, ...]
    qualified_but_not_scheduled: tuple[RetrievalHit, ...]
    probe_truncated: bool


def select_eligible_hits(
    hits: Sequence[RetrievalHit],
    policy: AdaptiveCandidatePolicy,
) -> EligibilitySelection:
    ordered = tuple(
        sorted(hits, key=lambda hit: (-hit.calibrated_score, hit.rank, hit.candidate_id))
    )
    if not ordered:
        return EligibilitySelection(None, None, (), (), False)
    best_score = ordered[0].calibrated_score
    if best_score < policy.absolute_score_floor:
        return EligibilitySelection(best_score, None, (), (), False)
    threshold = max(
        policy.absolute_score_floor,
        best_score * policy.relative_score_ratio,
    )
    qualified = tuple(hit for hit in ordered if hit.calibrated_score >= threshold)
    scheduled = qualified[: policy.branch_candidate_cap]
    not_scheduled = qualified[policy.branch_candidate_cap :]
    probe_truncated = (
        len(ordered) >= policy.probe_max
        and ordered[-1].calibrated_score >= threshold
    )
    return EligibilitySelection(
        best_score=best_score,
        dynamic_threshold=threshold,
        eligible=scheduled,
        qualified_but_not_scheduled=not_scheduled,
        probe_truncated=probe_truncated,
    )


class RetrievalContractMismatch(ContractError):
    pass


def ensure_retrieval_compatibility(
    record: EmbeddingRecord,
    seed: RetrievalSeedSpan,
) -> None:
    mismatches: list[str] = []
    try:
        validate_revision_scope(record.scope, seed.scope)
    except RevisionMismatchError as exc:
        mismatches.extend(exc.details.get("mismatched_fields", ("scope",)))
    for field in (
        "channel",
        "model_id",
        "model_version",
        "dimension",
        "normalization",
        "metric",
        "similarity_contract_id",
        "index_generation",
    ):
        if getattr(record, field) != getattr(seed, field):
            mismatches.append(field)
    if mismatches:
        raise RetrievalContractMismatch(
            ErrorCode.RETRIEVAL_CONTRACT_MISMATCH,
            "query, seed, and candidate encoding contracts are incompatible",
            details={"mismatched_fields": tuple(sorted(set(mismatches)))},
        )


@dataclass(frozen=True, slots=True)
class CandidateSpan:
    candidate_id: str
    query_raw_scores: Mapping[str, float]
    query_calibrated_scores: Mapping[str, float]
    query_ranks: Mapping[str, int]
    seed_raw_scores: Mapping[str, float]
    seed_calibrated_scores: Mapping[str, float]
    seed_ranks: Mapping[str, int]
    branch_best_scores: Mapping[str, float]
    branch_dynamic_thresholds: Mapping[str, float]
    eligibility_refs: tuple[str, ...]
    query_fusion_score: float
    seed_rank_vote: float
    retrieval_score: float
    adaptive_candidate_policy_id: str
    qualified_count: int
    truncation_status: str
    coverage_complete: bool
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text("candidate_id", self.candidate_id)
        for field_name in (
            "query_raw_scores",
            "query_calibrated_scores",
            "query_ranks",
            "seed_raw_scores",
            "seed_calibrated_scores",
            "seed_ranks",
            "branch_best_scores",
            "branch_dynamic_thresholds",
        ):
            object.__setattr__(self, field_name, freeze_value(dict(getattr(self, field_name))))
        object.__setattr__(self, "eligibility_refs", tuple(self.eligibility_refs))
        object.__setattr__(self, "provenance", _freeze_provenance(self.provenance))


@dataclass(frozen=True, slots=True)
class EmbeddingDecision:
    requested_policy: RequestedEmbeddingPolicy
    effective_policy: EffectiveEmbeddingPolicy
    reason_code: str
    query_snapshot_id: str
    original_query_digest: str
    retrieval_seed_ids: tuple[str, ...]
    adaptive_candidate_policy_id: str


@dataclass(frozen=True, slots=True)
class CandidateSearchResult:
    decision: EmbeddingDecision
    candidates: tuple[CandidateSpan, ...]
    query_branch_status: str
    seed_branch_status: str
    gap_reasons: tuple[str, ...] = ()


RETRIEVAL_SCHEMA_DIGEST = sha256_digest(
    {
        "version": RETRIEVAL_SCHEMA_VERSION,
        "embedding_record_fields": tuple(EmbeddingRecord.__dataclass_fields__),
        "seed_fields": tuple(RetrievalSeedSpan.__dataclass_fields__),
        "candidate_fields": tuple(CandidateSpan.__dataclass_fields__),
        "effective_policies": tuple(item.value for item in EffectiveEmbeddingPolicy),
    }
)


__all__ = [
    "AdaptiveCandidatePolicy",
    "CandidateSearchResult",
    "CandidateSpan",
    "EffectiveEmbeddingPolicy",
    "EmbeddingDecision",
    "EmbeddingRecord",
    "EmbeddingRecordStatus",
    "EligibilitySelection",
    "RETRIEVAL_SCHEMA_DIGEST",
    "RETRIEVAL_SCHEMA_VERSION",
    "RequestedEmbeddingPolicy",
    "RetrievalContractMismatch",
    "RetrievalHit",
    "RetrievalSeedSpan",
    "ensure_retrieval_compatibility",
    "select_eligible_hits",
]
