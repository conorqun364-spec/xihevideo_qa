from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.contracts.authority_root import (
    Phase0AuthorityRoot,
    _is_phase0_root_capability,
)
from xihevideo_causal_qa.query.causal.contracts import QuerySnapshot
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan,
    RevisionMismatchError,
    ScopeContext,
    validate_revision_scope,
)


RETRIEVAL_SCHEMA_VERSION = "2.0.0"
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


def _query_embedding_contract_id(payload: Mapping[str, Any]) -> str:
    digest = sha256_digest(payload)
    return f"query-embedding-contract-{digest.split(':', 1)[1][:24]}"


@dataclass(frozen=True, slots=True)
class QueryEmbeddingContract:
    query_embedding_contract_id: str
    manifest_id: str
    manifest_digest: str
    scope: ScopeContext
    channel: str
    model_id: str
    model_version: str
    dimension: int
    normalization: str
    metric: str
    similarity_contract_id: str
    index_generation: str
    base_index_revision: str
    provenance: tuple[str, ...]
    authority_id: str = "unbound"

    @classmethod
    def create(cls, **values: Any) -> "QueryEmbeddingContract":
        payload = dict(values)
        payload.setdefault("authority_id", "unbound")
        return cls(
            query_embedding_contract_id=_query_embedding_contract_id(payload),
            **payload,
        )

    def __post_init__(self) -> None:
        for name in (
            "query_embedding_contract_id",
            "manifest_id",
            "manifest_digest",
            "channel",
            "model_id",
            "model_version",
            "normalization",
            "metric",
            "similarity_contract_id",
            "index_generation",
            "base_index_revision",
            "authority_id",
        ):
            _require_text(name, getattr(self, name))
        if not isinstance(self.scope, ScopeContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "query embedding contracts require a typed revision scope",
            )
        if (
            isinstance(self.dimension, bool)
            or not isinstance(self.dimension, int)
            or self.dimension <= 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "query embedding contract dimension must be positive",
            )
        object.__setattr__(self, "provenance", _freeze_provenance(self.provenance))
        payload = {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name != "query_embedding_contract_id"
        }
        expected_id = _query_embedding_contract_id(payload)
        if self.query_embedding_contract_id != expected_id:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "query embedding contract identity does not match its contents",
                details={
                    "expected_contract_id": expected_id,
                    "actual_contract_id": self.query_embedding_contract_id,
                },
            )

    def digest(self) -> str:
        return sha256_digest(self)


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
    base_index_revision: str
    quality_score: float
    coverage_complete: bool
    provenance: tuple[str, ...]
    authority_id: str = "unbound"
    localization_receipt_id: str = "unbound"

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
            "base_index_revision",
            "authority_id",
            "localization_receipt_id",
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


def _localization_receipt_id(payload: Mapping[str, Any]) -> str:
    digest = sha256_digest(payload)
    return f"localization-receipt-{digest.split(':', 1)[1][:24]}"


@dataclass(frozen=True, slots=True)
class LocalizationObservationReceipt:
    receipt_id: str
    authority_id: str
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
    base_index_revision: str
    quality_score: float
    coverage_complete: bool
    provenance: tuple[str, ...]

    @classmethod
    def _issue(cls, **values: Any) -> "LocalizationObservationReceipt":
        payload = dict(values)
        return cls(receipt_id=_localization_receipt_id(payload), **payload)

    def __post_init__(self) -> None:
        for name in (
            "receipt_id",
            "authority_id",
            "query_snapshot_id",
            "source_observation_id",
            "channel",
            "model_id",
            "model_version",
            "normalization",
            "metric",
            "similarity_contract_id",
            "index_generation",
            "base_index_revision",
        ):
            _require_text(name, getattr(self, name))
        if not isinstance(self.scope, ScopeContext) or not isinstance(
            self.span, GlobalTimeSpan
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "localization receipts require typed scope and global PTS span",
            )
        if (
            isinstance(self.dimension, bool)
            or not isinstance(self.dimension, int)
            or self.dimension <= 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "localization receipt dimension must be positive",
            )
        if not math.isfinite(self.quality_score) or not 0.0 <= self.quality_score <= 1.0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "localization receipt quality_score must be within [0, 1]",
            )
        if not isinstance(self.coverage_complete, bool):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "localization receipt coverage_complete must be a boolean",
            )
        object.__setattr__(self, "provenance", _freeze_provenance(self.provenance))
        payload = {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name != "receipt_id"
        }
        if self.receipt_id != _localization_receipt_id(payload):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "localization receipt identity does not match its contents",
            )


class LocalizationObservationAuthority:
    def __init__(
        self,
        *_args: object,
        **_kwargs: object,
    ) -> None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "localization observation authorities can only be created by Phase0AuthorityRoot",
        )

    @classmethod
    def _create(
        cls,
        authority_root: Phase0AuthorityRoot,
        snapshot: QuerySnapshot,
        *,
        authority_id: str,
        provenance: tuple[str, ...],
        _capability: object | None = None,
    ) -> "LocalizationObservationAuthority":
        if not _is_phase0_root_capability(authority_root, _capability):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "localization observation authority requires an internal root capability",
            )
        if type(authority_root) is not Phase0AuthorityRoot:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "localization observation authority requires the exact Phase 0 root",
            )
        if not isinstance(snapshot, QuerySnapshot):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "localization observation authority requires a frozen QuerySnapshot",
            )
        _require_text("authority_id", authority_id)
        instance = object.__new__(cls)
        instance._authority_root = authority_root
        instance._snapshot = snapshot
        instance._authority_id = authority_id
        instance._provenance = _freeze_provenance(provenance)
        instance._receipts = {}
        authority_root._register_authority(
            "localization_observation", instance, _capability=_capability
        )
        return instance

    def is_root_issued_authority(self) -> bool:
        return self._authority_root.owns_authority(
            "localization_observation", self
        )

    def issue_receipt(
        self,
        *,
        source_observation_id: str,
        span: GlobalTimeSpan,
        channel: str,
        model_id: str,
        model_version: str,
        dimension: int,
        normalization: str,
        metric: str,
        similarity_contract_id: str,
        index_generation: str,
        quality_score: float,
        coverage_complete: bool,
        provenance: tuple[str, ...],
    ) -> LocalizationObservationReceipt:
        if not isinstance(span, GlobalTimeSpan) or not (
            self._snapshot.search_span.start_ms <= span.start_ms
            and span.end_ms <= self._snapshot.search_span.end_ms
        ):
            raise ContractError(
                ErrorCode.RETRIEVAL_CONTRACT_MISMATCH,
                "localization observation is outside the frozen query span",
            )
        if index_generation not in self._snapshot.index_generations:
            raise ContractError(
                ErrorCode.RETRIEVAL_CONTRACT_MISMATCH,
                "localization observation uses an inactive query generation",
            )
        receipt = LocalizationObservationReceipt._issue(
            authority_id=self._authority_id,
            query_snapshot_id=self._snapshot.query_snapshot_id,
            source_observation_id=source_observation_id,
            scope=self._snapshot.scope,
            span=span,
            channel=channel,
            model_id=model_id,
            model_version=model_version,
            dimension=dimension,
            normalization=normalization,
            metric=metric,
            similarity_contract_id=similarity_contract_id,
            index_generation=index_generation,
            base_index_revision=self._snapshot.base_index_revision,
            quality_score=quality_score,
            coverage_complete=coverage_complete,
            provenance=tuple(dict.fromkeys((*self._provenance, *provenance))),
        )
        self._receipts[receipt.receipt_id] = receipt
        return receipt

    def is_issued_receipt(self, receipt: object) -> bool:
        return (
            isinstance(receipt, LocalizationObservationReceipt)
            and receipt.authority_id == self._authority_id
            and self._receipts.get(receipt.receipt_id) is receipt
        )


class LocalizationSeedAuthority:
    def __init__(
        self,
        *_args: object,
        **_kwargs: object,
    ) -> None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "localization seed authorities can only be created by Phase0AuthorityRoot",
        )

    @classmethod
    def _create(
        cls,
        authority_root: Phase0AuthorityRoot,
        snapshot: QuerySnapshot,
        *,
        observation_authority: LocalizationObservationAuthority,
        authority_id: str,
        provenance: tuple[str, ...],
        _capability: object | None = None,
    ) -> "LocalizationSeedAuthority":
        if not _is_phase0_root_capability(authority_root, _capability):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "localization seed authority requires an internal root capability",
            )
        if type(authority_root) is not Phase0AuthorityRoot:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "localization seed authority requires the exact Phase 0 root",
            )
        if not isinstance(snapshot, QuerySnapshot):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "localization seed authority requires a frozen QuerySnapshot",
            )
        if type(observation_authority) is not LocalizationObservationAuthority:
            raise ContractError(
                ErrorCode.RETRIEVAL_CONTRACT_MISMATCH,
                "seed authority requires the exact Phase 0 localization observation authority",
            )
        if (
            not observation_authority.is_root_issued_authority()
            or observation_authority._authority_root is not authority_root
            or observation_authority._snapshot is not snapshot
        ):
            raise ContractError(
                ErrorCode.RETRIEVAL_CONTRACT_MISMATCH,
                "seed authority requires a root-issued observation authority for the same snapshot",
            )
        _require_text("authority_id", authority_id)
        instance = object.__new__(cls)
        instance._authority_root = authority_root
        instance._snapshot = snapshot
        instance._observation_authority = observation_authority
        instance._authority_id = authority_id
        instance._provenance = _freeze_provenance(provenance)
        instance._seeds = {}
        authority_root._register_authority(
            "localization_seed", instance, _capability=_capability
        )
        return instance

    def is_root_issued_authority(self) -> bool:
        return self._authority_root.owns_authority("localization_seed", self)

    def issue_seed(
        self,
        receipt: LocalizationObservationReceipt,
    ) -> RetrievalSeedSpan:
        if (
            not isinstance(receipt, LocalizationObservationReceipt)
            or not self._observation_authority.is_issued_receipt(receipt)
        ):
            raise ContractError(
                ErrorCode.RETRIEVAL_CONTRACT_MISMATCH,
                "retrieval seeds require the exact authority-issued localization receipt",
            )
        mismatches: list[str] = []
        if receipt.query_snapshot_id != self._snapshot.query_snapshot_id:
            mismatches.append("query_snapshot_id")
        if receipt.base_index_revision != self._snapshot.base_index_revision:
            mismatches.append("base_index_revision")
        if receipt.index_generation not in self._snapshot.index_generations:
            mismatches.append("index_generation")
        if not (
            self._snapshot.search_span.start_ms <= receipt.span.start_ms
            and receipt.span.end_ms <= self._snapshot.search_span.end_ms
        ):
            mismatches.append("span")
        try:
            validate_revision_scope(self._snapshot.scope, receipt.scope)
        except RevisionMismatchError as exc:
            mismatches.extend(exc.details.get("mismatched_fields", ("scope",)))
        if mismatches:
            raise ContractError(
                ErrorCode.RETRIEVAL_CONTRACT_MISMATCH,
                "localization receipt is bound to another query snapshot",
                details={"mismatched_fields": tuple(sorted(set(mismatches)))},
            )
        seed_id = f"seed-{receipt.receipt_id.split('-', 2)[-1]}"
        seed = RetrievalSeedSpan(
            retrieval_seed_id=seed_id,
            query_snapshot_id=receipt.query_snapshot_id,
            source_observation_id=receipt.source_observation_id,
            scope=receipt.scope,
            span=receipt.span,
            channel=receipt.channel,
            model_id=receipt.model_id,
            model_version=receipt.model_version,
            dimension=receipt.dimension,
            normalization=receipt.normalization,
            metric=receipt.metric,
            similarity_contract_id=receipt.similarity_contract_id,
            index_generation=receipt.index_generation,
            base_index_revision=receipt.base_index_revision,
            quality_score=receipt.quality_score,
            coverage_complete=receipt.coverage_complete,
            provenance=tuple(
                dict.fromkeys((*receipt.provenance, f"localization_receipt:{receipt.receipt_id}"))
            ),
            authority_id=self._authority_id,
            localization_receipt_id=receipt.receipt_id,
        )
        self._seeds[seed.retrieval_seed_id] = seed
        return seed

    def is_issued_seed(self, seed: object) -> bool:
        return (
            isinstance(seed, RetrievalSeedSpan)
            and seed.authority_id == self._authority_id
            and self._seeds.get(seed.retrieval_seed_id) is seed
        )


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


def _validate_hit_contract(hit: object) -> None:
    for name in (
        "candidate_id",
        "channel",
        "model_id",
        "model_version",
        "normalization",
        "metric",
        "similarity_contract_id",
        "index_generation",
        "base_index_revision",
    ):
        _require_text(name, getattr(hit, name))
    if not isinstance(getattr(hit, "scope"), ScopeContext) or not isinstance(
        getattr(hit, "span"), GlobalTimeSpan
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "retrieval hits require typed scope and global PTS span",
        )
    dimension = getattr(hit, "dimension")
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "retrieval hit dimension must be a positive integer",
        )
    raw_score = getattr(hit, "raw_score")
    calibrated_score = getattr(hit, "calibrated_score")
    rank = getattr(hit, "rank")
    if not math.isfinite(raw_score):
        raise ContractError(ErrorCode.CONTRACT_INVALID, "raw_score must be finite")
    if not math.isfinite(calibrated_score) or not 0.0 <= calibrated_score <= 1.0:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "calibrated_score must be finite and within [0, 1]",
        )
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise ContractError(ErrorCode.CONTRACT_INVALID, "rank must be a positive integer")
    object.__setattr__(
        hit,
        "provenance",
        _freeze_provenance(getattr(hit, "provenance")),
    )


@dataclass(frozen=True, slots=True)
class ProviderRetrievalHit:
    candidate_id: str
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
    base_index_revision: str
    raw_score: float
    calibrated_score: float
    rank: int
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        _validate_hit_contract(self)

    def assign_branch(self, branch_id: str) -> "RetrievalHit":
        _require_text("branch_id", branch_id)
        return RetrievalHit(
            candidate_id=self.candidate_id,
            branch_id=branch_id,
            scope=self.scope,
            span=self.span,
            channel=self.channel,
            model_id=self.model_id,
            model_version=self.model_version,
            dimension=self.dimension,
            normalization=self.normalization,
            metric=self.metric,
            similarity_contract_id=self.similarity_contract_id,
            index_generation=self.index_generation,
            base_index_revision=self.base_index_revision,
            raw_score=self.raw_score,
            calibrated_score=self.calibrated_score,
            rank=self.rank,
            provenance=self.provenance,
        )


@dataclass(frozen=True, slots=True)
class RetrievalHit:
    candidate_id: str
    branch_id: str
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
    base_index_revision: str
    raw_score: float
    calibrated_score: float
    rank: int
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_text("branch_id", self.branch_id)
        _validate_hit_contract(self)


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
        "base_index_revision",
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
    scope: ScopeContext
    span: GlobalTimeSpan
    base_index_revision: str
    index_generations: tuple[str, ...]
    branch_contract_digests: Mapping[str, str]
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
        _require_text("base_index_revision", self.base_index_revision)
        if not isinstance(self.scope, ScopeContext) or not isinstance(
            self.span, GlobalTimeSpan
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "candidate spans require typed scope and global PTS span",
            )
        index_generations = tuple(self.index_generations)
        if not index_generations or any(
            not isinstance(item, str) or not item.strip()
            for item in index_generations
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "candidate index_generations must contain immutable generations",
            )
        branch_contract_digests = dict(self.branch_contract_digests)
        if not branch_contract_digests or any(
            not isinstance(branch_id, str)
            or not branch_id.strip()
            or not isinstance(digest, str)
            or not digest.strip()
            for branch_id, digest in branch_contract_digests.items()
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "candidate branch contract digests must be non-empty",
            )
        object.__setattr__(self, "index_generations", index_generations)
        object.__setattr__(
            self,
            "branch_contract_digests",
            freeze_value(branch_contract_digests),
        )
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
    scope: ScopeContext
    span: GlobalTimeSpan
    base_index_revision: str
    index_generations: tuple[str, ...]
    query_embedding_contract_ids: tuple[str, ...]
    retrieval_seed_ids: tuple[str, ...]
    adaptive_candidate_policy_id: str
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        try:
            object.__setattr__(
                self,
                "requested_policy",
                RequestedEmbeddingPolicy(self.requested_policy),
            )
            object.__setattr__(
                self,
                "effective_policy",
                EffectiveEmbeddingPolicy(self.effective_policy),
            )
        except ValueError as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "embedding decision contains an unknown policy",
            ) from exc
        for name in (
            "reason_code",
            "query_snapshot_id",
            "original_query_digest",
            "base_index_revision",
            "adaptive_candidate_policy_id",
        ):
            _require_text(name, getattr(self, name))
        if not isinstance(self.scope, ScopeContext) or not isinstance(
            self.span, GlobalTimeSpan
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "embedding decisions require typed scope and global search span",
            )
        index_generations = tuple(self.index_generations)
        if not index_generations or any(
            not isinstance(item, str) or not item.strip()
            for item in index_generations
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "embedding decision index_generations must be non-empty",
            )
        retrieval_seed_ids = tuple(self.retrieval_seed_ids)
        if any(
            not isinstance(item, str) or not item.strip()
            for item in retrieval_seed_ids
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "retrieval_seed_ids must contain only non-empty identifiers",
            )
        query_embedding_contract_ids = tuple(self.query_embedding_contract_ids)
        if any(
            not isinstance(item, str) or not item.strip()
            for item in query_embedding_contract_ids
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "query_embedding_contract_ids must contain only non-empty identifiers",
            )
        object.__setattr__(self, "index_generations", index_generations)
        object.__setattr__(
            self,
            "query_embedding_contract_ids",
            query_embedding_contract_ids,
        )
        object.__setattr__(self, "retrieval_seed_ids", retrieval_seed_ids)
        object.__setattr__(self, "provenance", _freeze_provenance(self.provenance))


@dataclass(frozen=True, slots=True)
class CandidateSearchResult:
    decision: EmbeddingDecision
    candidates: tuple[CandidateSpan, ...]
    query_branch_status: str
    seed_branch_status: str
    gap_reasons: tuple[str, ...] = ()
    branch_traces: tuple[object, ...] = ()
    qualified_but_not_scheduled: tuple[str, ...] = ()
    coverage_complete: bool = False


RETRIEVAL_SCHEMA_DIGEST = sha256_digest(
    {
        "version": RETRIEVAL_SCHEMA_VERSION,
        "embedding_record_fields": tuple(EmbeddingRecord.__dataclass_fields__),
        "query_embedding_contract_fields": tuple(
            QueryEmbeddingContract.__dataclass_fields__
        ),
        "seed_fields": tuple(RetrievalSeedSpan.__dataclass_fields__),
        "localization_receipt_fields": tuple(
            LocalizationObservationReceipt.__dataclass_fields__
        ),
        "localization_authority_boundary": (
            "Phase0AuthorityRoot",
            "LocalizationObservationAuthority.issue_receipt",
            "LocalizationSeedAuthority.issue_seed",
            "registered_receipt_identity_required",
        ),
        "provider_hit_fields": tuple(ProviderRetrievalHit.__dataclass_fields__),
        "retrieval_hit_fields": tuple(RetrievalHit.__dataclass_fields__),
        "candidate_fields": tuple(CandidateSpan.__dataclass_fields__),
        "embedding_decision_fields": tuple(EmbeddingDecision.__dataclass_fields__),
        "effective_policies": tuple(item.value for item in EffectiveEmbeddingPolicy),
        "dynamic_threshold_formula": "max(absolute_score_floor,best_score*relative_score_ratio)",
        "provider_branch_identity": "assigned_by_embedding_retrieval_service",
        "query_channel_contract_rule": (
            "controller_manifest_contract_precedes_provider_hits"
        ),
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
    "LocalizationObservationAuthority",
    "LocalizationObservationReceipt",
    "LocalizationSeedAuthority",
    "ProviderRetrievalHit",
    "QueryEmbeddingContract",
    "RETRIEVAL_SCHEMA_DIGEST",
    "RETRIEVAL_SCHEMA_VERSION",
    "RequestedEmbeddingPolicy",
    "RetrievalContractMismatch",
    "RetrievalHit",
    "RetrievalSeedSpan",
    "ensure_retrieval_compatibility",
    "select_eligible_hits",
]
