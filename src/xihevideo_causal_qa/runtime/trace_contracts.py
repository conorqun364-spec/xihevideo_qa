from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Mapping

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.contracts.authority_root import (
    Phase0AuthorityRoot,
    _is_phase0_root_capability,
)
from xihevideo_causal_qa.query.causal.contracts import CausalPhase, QuerySnapshot
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan,
    ScopeContext,
    validate_revision_scope,
)


TRACE_SCHEMA_VERSION = "2.0.0"
_PRIVATE_REASONING_KEYS = frozenset(
    {
        "chain_of_thought",
        "private_reasoning",
        "hidden_thoughts",
        "hidden_reasoning",
        "model_scratchpad",
    }
)
_TECHNICAL_FAILURE_STATUSES = frozenset(
    {
        ExecutionStatus.PROVIDER_UNAVAILABLE,
        ExecutionStatus.FAILED_RETRYABLE,
        ExecutionStatus.FAILED_TERMINAL,
        ExecutionStatus.PROJECTION_PENDING,
        ExecutionStatus.NOT_INDEXED,
        ExecutionStatus.PARTIAL,
        ExecutionStatus.DEGRADED_RETRIEVAL,
        ExecutionStatus.AGENT_MODEL_UNAVAILABLE,
        ExecutionStatus.BUDGET_EXHAUSTED,
        ExecutionStatus.DEADLINE_EXCEEDED,
        ExecutionStatus.CANCELLED,
        ExecutionStatus.ORPHANED,
    }
)


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )


def _freeze_refs(
    name: str,
    values: tuple[str, ...],
    *,
    required: bool = False,
) -> tuple[str, ...]:
    frozen = tuple(values)
    if required and not frozen:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must contain at least one reference",
        )
    if any(not isinstance(value, str) or not value.strip() for value in frozen):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must contain only non-empty references",
        )
    return frozen


def _walk_mapping_keys(value: Any) -> tuple[str, ...]:
    keys: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            keys.append(str(key))
            keys.extend(_walk_mapping_keys(item))
    elif isinstance(value, (tuple, list)):
        for item in value:
            keys.extend(_walk_mapping_keys(item))
    return tuple(keys)


def _walk_values(value: Any) -> tuple[Any, ...]:
    values: list[Any] = []
    if isinstance(value, Mapping):
        for item in value.values():
            values.append(item)
            values.extend(_walk_values(item))
    elif isinstance(value, (tuple, list)):
        for item in value:
            values.append(item)
            values.extend(_walk_values(item))
    return tuple(values)


class TraceEventKind(str, Enum):
    DECISION = "decision"
    ACTION = "action"
    OBSERVATION = "observation"
    REJECTION = "rejection"
    LIFECYCLE = "lifecycle"


class SemanticOutcome(str, Enum):
    NOT_APPLICABLE = "not_applicable"
    EVENT_PRESENT = "event_present"
    EVENT_ABSENT = "event_absent"
    UNRESOLVED = "unresolved"


class AbsenceQuestionType(str, Enum):
    EXISTENCE = "existence"
    EXHAUSTIVE = "exhaustive"


def _event_absence_proof_id(payload: Mapping[str, Any]) -> str:
    digest = sha256_digest(payload)
    return f"event-absence-proof-{digest.split(':', 1)[1][:24]}"


def _search_coverage_receipt_id(payload: Mapping[str, Any]) -> str:
    digest = sha256_digest(payload)
    return f"search-coverage-receipt-{digest.split(':', 1)[1][:24]}"


def _verifier_exclusion_receipt_id(payload: Mapping[str, Any]) -> str:
    digest = sha256_digest(payload)
    return f"verifier-exclusion-receipt-{digest.split(':', 1)[1][:24]}"


@dataclass(frozen=True, slots=True)
class SearchCoverageReceipt:
    receipt_id: str
    authority_id: str
    query_snapshot_id: str
    trace_id: str
    run_id: str
    scope: ScopeContext
    span: GlobalTimeSpan
    base_index_revision: str
    index_generations: tuple[str, ...]
    searched_complete: bool
    gap_ranges: tuple[GlobalTimeSpan, ...]
    evidence_ids: tuple[str, ...]
    provenance: tuple[str, ...]
    created_at: datetime

    @classmethod
    def create(cls, **values: Any) -> "SearchCoverageReceipt":
        payload = dict(values)
        return cls(receipt_id=_search_coverage_receipt_id(payload), **payload)

    def __post_init__(self) -> None:
        for name in (
            "receipt_id",
            "authority_id",
            "query_snapshot_id",
            "trace_id",
            "run_id",
            "base_index_revision",
        ):
            _require_text(name, getattr(self, name))
        if not isinstance(self.scope, ScopeContext) or not isinstance(
            self.span, GlobalTimeSpan
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "coverage receipts require typed scope and global PTS span",
            )
        if not isinstance(self.searched_complete, bool):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "searched_complete must be a boolean",
            )
        if not isinstance(self.gap_ranges, tuple) or any(
            not isinstance(gap, GlobalTimeSpan) for gap in self.gap_ranges
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "gap_ranges must contain typed GlobalTimeSpan values",
            )
        if any(
            gap.start_ms < self.span.start_ms or gap.end_ms > self.span.end_ms
            for gap in self.gap_ranges
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "coverage gap ranges must remain within the searched span",
            )
        object.__setattr__(
            self,
            "index_generations",
            _freeze_refs("index_generations", self.index_generations, required=True),
        )
        object.__setattr__(
            self,
            "evidence_ids",
            _freeze_refs("evidence_ids", self.evidence_ids, required=True),
        )
        object.__setattr__(
            self,
            "provenance",
            _freeze_refs("provenance", self.provenance, required=True),
        )
        if self.created_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "coverage receipt created_at must be timezone-aware",
            )
        payload = {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name != "receipt_id"
        }
        if self.receipt_id != _search_coverage_receipt_id(payload):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "coverage receipt identity does not match its contents",
            )


@dataclass(frozen=True, slots=True)
class VerifierExclusionReceipt:
    receipt_id: str
    authority_id: str
    verifier_id: str
    query_snapshot_id: str
    trace_id: str
    run_id: str
    scope: ScopeContext
    span: GlobalTimeSpan
    base_index_revision: str
    index_generations: tuple[str, ...]
    verification_aggregate_id: str
    evidence_ids: tuple[str, ...]
    verification_status: ExecutionStatus
    explicitly_excluded: bool
    provenance: tuple[str, ...]
    created_at: datetime

    @classmethod
    def create(cls, **values: Any) -> "VerifierExclusionReceipt":
        payload = dict(values)
        return cls(receipt_id=_verifier_exclusion_receipt_id(payload), **payload)

    def __post_init__(self) -> None:
        for name in (
            "receipt_id",
            "authority_id",
            "verifier_id",
            "query_snapshot_id",
            "trace_id",
            "run_id",
            "base_index_revision",
            "verification_aggregate_id",
        ):
            _require_text(name, getattr(self, name))
        if not isinstance(self.scope, ScopeContext) or not isinstance(
            self.span, GlobalTimeSpan
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "verifier receipts require typed scope and global PTS span",
            )
        try:
            object.__setattr__(
                self,
                "verification_status",
                ExecutionStatus(self.verification_status),
            )
        except ValueError as exc:
            raise ContractError(
                ErrorCode.INVALID_SEMANTIC_CONVERSION,
                "verifier receipt has an unsupported execution status",
            ) from exc
        if not isinstance(self.explicitly_excluded, bool):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "explicitly_excluded must be a boolean",
            )
        object.__setattr__(
            self,
            "index_generations",
            _freeze_refs("index_generations", self.index_generations, required=True),
        )
        object.__setattr__(
            self,
            "evidence_ids",
            _freeze_refs("evidence_ids", self.evidence_ids, required=True),
        )
        object.__setattr__(
            self,
            "provenance",
            _freeze_refs("provenance", self.provenance, required=True),
        )
        if self.created_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "verifier receipt created_at must be timezone-aware",
            )
        payload = {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name != "receipt_id"
        }
        if self.receipt_id != _verifier_exclusion_receipt_id(payload):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "verifier receipt identity does not match its contents",
            )


class SearchCoverageAuthority:
    def __init__(
        self,
        *_args: object,
        **_kwargs: object,
    ) -> None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "coverage authorities can only be created by Phase0AuthorityRoot",
        )

    @classmethod
    def _create(
        cls,
        authority_root: Phase0AuthorityRoot,
        snapshot: QuerySnapshot,
        *,
        trace_id: str,
        authority_id: str,
        provenance: tuple[str, ...],
        _capability: object | None = None,
    ) -> "SearchCoverageAuthority":
        if not _is_phase0_root_capability(authority_root, _capability):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "coverage authority requires an internal root capability",
            )
        if type(authority_root) is not Phase0AuthorityRoot:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "coverage authority requires the exact Phase 0 root",
            )
        if not isinstance(snapshot, QuerySnapshot):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "coverage authority requires a frozen QuerySnapshot",
            )
        _require_text("trace_id", trace_id)
        _require_text("authority_id", authority_id)
        instance = object.__new__(cls)
        instance._authority_root = authority_root
        instance._snapshot = snapshot
        instance._trace_id = trace_id
        instance._authority_id = authority_id
        instance._provenance = _freeze_refs("provenance", provenance, required=True)
        instance._receipts = {}
        authority_root._register_authority(
            "search_coverage", instance, _capability=_capability
        )
        return instance

    def is_root_issued_authority(self) -> bool:
        return self._authority_root.owns_authority("search_coverage", self)

    def issue(
        self,
        *,
        searched_complete: bool,
        gap_ranges: tuple[GlobalTimeSpan, ...],
        evidence_ids: tuple[str, ...],
        created_at: datetime,
    ) -> SearchCoverageReceipt:
        receipt = SearchCoverageReceipt.create(
            authority_id=self._authority_id,
            query_snapshot_id=self._snapshot.query_snapshot_id,
            trace_id=self._trace_id,
            run_id=self._snapshot.run_id,
            scope=self._snapshot.scope,
            span=self._snapshot.search_span,
            base_index_revision=self._snapshot.base_index_revision,
            index_generations=self._snapshot.index_generations,
            searched_complete=searched_complete,
            gap_ranges=gap_ranges,
            evidence_ids=evidence_ids,
            provenance=tuple(
                dict.fromkeys(
                    (*self._provenance, f"query_snapshot:{self._snapshot.query_snapshot_id}")
                )
            ),
            created_at=created_at,
        )
        self._receipts[receipt.receipt_id] = receipt
        return receipt

    def is_issued_receipt(self, receipt: object) -> bool:
        return (
            type(receipt) is SearchCoverageReceipt
            and self._receipts.get(receipt.receipt_id) is receipt
        )


class VerifierExclusionAuthority:
    def __init__(
        self,
        *_args: object,
        **_kwargs: object,
    ) -> None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "verifier authorities can only be created by Phase0AuthorityRoot",
        )

    @classmethod
    def _create(
        cls,
        authority_root: Phase0AuthorityRoot,
        snapshot: QuerySnapshot,
        *,
        trace_id: str,
        authority_id: str,
        verifier_id: str,
        provenance: tuple[str, ...],
        _capability: object | None = None,
    ) -> "VerifierExclusionAuthority":
        if not _is_phase0_root_capability(authority_root, _capability):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "verifier authority requires an internal root capability",
            )
        if type(authority_root) is not Phase0AuthorityRoot:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "verifier authority requires the exact Phase 0 root",
            )
        if not isinstance(snapshot, QuerySnapshot):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "verifier authority requires a frozen QuerySnapshot",
            )
        for name, value in (
            ("trace_id", trace_id),
            ("authority_id", authority_id),
            ("verifier_id", verifier_id),
        ):
            _require_text(name, value)
        instance = object.__new__(cls)
        instance._authority_root = authority_root
        instance._snapshot = snapshot
        instance._trace_id = trace_id
        instance._authority_id = authority_id
        instance._verifier_id = verifier_id
        instance._provenance = _freeze_refs("provenance", provenance, required=True)
        instance._receipts = {}
        authority_root._register_authority(
            "verifier_exclusion", instance, _capability=_capability
        )
        return instance

    def is_root_issued_authority(self) -> bool:
        return self._authority_root.owns_authority("verifier_exclusion", self)

    def issue(
        self,
        *,
        verification_aggregate_id: str,
        evidence_ids: tuple[str, ...],
        verification_status: ExecutionStatus,
        explicitly_excluded: bool,
        created_at: datetime,
    ) -> VerifierExclusionReceipt:
        receipt = VerifierExclusionReceipt.create(
            authority_id=self._authority_id,
            verifier_id=self._verifier_id,
            query_snapshot_id=self._snapshot.query_snapshot_id,
            trace_id=self._trace_id,
            run_id=self._snapshot.run_id,
            scope=self._snapshot.scope,
            span=self._snapshot.search_span,
            base_index_revision=self._snapshot.base_index_revision,
            index_generations=self._snapshot.index_generations,
            verification_aggregate_id=verification_aggregate_id,
            evidence_ids=evidence_ids,
            verification_status=verification_status,
            explicitly_excluded=explicitly_excluded,
            provenance=tuple(
                dict.fromkeys(
                    (*self._provenance, f"query_snapshot:{self._snapshot.query_snapshot_id}")
                )
            ),
            created_at=created_at,
        )
        self._receipts[receipt.receipt_id] = receipt
        return receipt

    def is_issued_receipt(self, receipt: object) -> bool:
        return (
            type(receipt) is VerifierExclusionReceipt
            and self._receipts.get(receipt.receipt_id) is receipt
        )


@dataclass(frozen=True, slots=True, init=False)
class EventAbsenceProof:
    proof_id: str
    authority_id: str
    query_snapshot_id: str
    trace_id: str
    run_id: str
    question_type: AbsenceQuestionType
    scope: ScopeContext
    span: GlobalTimeSpan
    base_index_revision: str
    index_generations: tuple[str, ...]
    coverage_receipt_id: str
    verifier_receipt_id: str
    verifier_id: str
    verification_aggregate_id: str
    coverage_evidence_ids: tuple[str, ...]
    verifier_evidence_ids: tuple[str, ...]
    searched_complete: bool
    gap_ranges: tuple[GlobalTimeSpan, ...]
    verification_status: ExecutionStatus
    explicitly_excluded: bool
    provenance: tuple[str, ...]
    created_at: datetime

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        raise ContractError(
            ErrorCode.INVALID_SEMANTIC_CONVERSION,
            "event absence proofs can only be issued by EventAbsenceProofAuthority",
        )

    @classmethod
    def _issue(cls, **values: Any) -> "EventAbsenceProof":
        payload = dict(values)
        instance = object.__new__(cls)
        object.__setattr__(instance, "proof_id", _event_absence_proof_id(payload))
        for name, value in payload.items():
            object.__setattr__(instance, name, value)
        instance.__post_init__()
        return instance

    def __post_init__(self) -> None:
        for name in (
            "proof_id",
            "authority_id",
            "query_snapshot_id",
            "trace_id",
            "run_id",
            "base_index_revision",
            "coverage_receipt_id",
            "verifier_receipt_id",
            "verifier_id",
            "verification_aggregate_id",
        ):
            _require_text(name, getattr(self, name))
        try:
            object.__setattr__(
                self,
                "question_type",
                AbsenceQuestionType(self.question_type),
            )
            object.__setattr__(
                self,
                "verification_status",
                ExecutionStatus(self.verification_status),
            )
        except ValueError as exc:
            raise ContractError(
                ErrorCode.INVALID_SEMANTIC_CONVERSION,
                "absence proof has an unsupported question or verifier status",
            ) from exc
        if not isinstance(self.scope, ScopeContext) or not isinstance(
            self.span, GlobalTimeSpan
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "absence proofs require typed scope and global PTS span",
            )
        object.__setattr__(
            self,
            "index_generations",
            _freeze_refs("index_generations", self.index_generations, required=True),
        )
        object.__setattr__(
            self,
            "coverage_evidence_ids",
            _freeze_refs(
                "coverage_evidence_ids",
                self.coverage_evidence_ids,
                required=True,
            ),
        )
        object.__setattr__(
            self,
            "verifier_evidence_ids",
            _freeze_refs(
                "verifier_evidence_ids",
                self.verifier_evidence_ids,
                required=True,
            ),
        )
        object.__setattr__(
            self,
            "provenance",
            _freeze_refs("provenance", self.provenance, required=True),
        )
        if not isinstance(self.gap_ranges, tuple):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "gap_ranges must be a typed tuple of GlobalTimeSpan values",
            )
        if any(not isinstance(gap, GlobalTimeSpan) for gap in self.gap_ranges):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "gap_ranges must contain only GlobalTimeSpan values",
            )
        absence_issues: list[str] = []
        if self.searched_complete is not True:
            absence_issues.append("coverage_not_searched_complete")
        if self.gap_ranges:
            absence_issues.append("coverage_has_gaps")
        if self.verification_status is not ExecutionStatus.SUCCEEDED:
            absence_issues.append("verification_not_completed")
        if self.explicitly_excluded is not True:
            absence_issues.append("verification_not_explicitly_excluded")
        if absence_issues:
            raise ContractError(
                ErrorCode.INVALID_SEMANTIC_CONVERSION,
                "event absence requires exhaustive, gap-free search and verifier exclusion",
                details={"issues": tuple(absence_issues)},
            )
        if self.created_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "absence proof created_at must be timezone-aware",
            )
        payload = {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name != "proof_id"
        }
        expected_proof_id = _event_absence_proof_id(payload)
        if self.proof_id != expected_proof_id:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "event absence proof identity does not match its contents",
                details={
                    "expected_proof_id": expected_proof_id,
                    "actual_proof_id": self.proof_id,
                },
            )

    def digest(self) -> str:
        return sha256_digest(self)


class EventAbsenceProofAuthority:
    def __init__(
        self,
        *_args: object,
        **_kwargs: object,
    ) -> None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "absence proof authorities can only be created by Phase0AuthorityRoot",
        )

    @classmethod
    def _create(
        cls,
        authority_root: Phase0AuthorityRoot,
        snapshot: QuerySnapshot,
        *,
        trace_id: str,
        authority_id: str,
        verifier_id: str,
        coverage_authority: SearchCoverageAuthority,
        verifier_authority: VerifierExclusionAuthority,
        provenance: tuple[str, ...],
        _capability: object | None = None,
    ) -> "EventAbsenceProofAuthority":
        if not _is_phase0_root_capability(authority_root, _capability):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "absence proof authority requires an internal root capability",
            )
        if type(authority_root) is not Phase0AuthorityRoot:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "absence proof authority requires the exact Phase 0 root",
            )
        if not isinstance(snapshot, QuerySnapshot):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "absence proof authority requires a frozen QuerySnapshot",
            )
        for name, value in (
            ("trace_id", trace_id),
            ("authority_id", authority_id),
            ("verifier_id", verifier_id),
        ):
            _require_text(name, value)
        if type(coverage_authority) is not SearchCoverageAuthority:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "absence proof authority requires the exact Phase 0 coverage authority",
            )
        if type(verifier_authority) is not VerifierExclusionAuthority:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "absence proof authority requires the exact Phase 0 verifier authority",
            )
        if (
            not coverage_authority.is_root_issued_authority()
            or not verifier_authority.is_root_issued_authority()
            or coverage_authority._authority_root is not authority_root
            or verifier_authority._authority_root is not authority_root
            or coverage_authority._snapshot is not snapshot
            or verifier_authority._snapshot is not snapshot
            or coverage_authority._trace_id != trace_id
            or verifier_authority._trace_id != trace_id
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "absence proof evidence authorities must share one root and query trace",
            )
        if verifier_authority._verifier_id != verifier_id:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "absence proof verifier_id must match the configured verifier authority",
            )
        instance = object.__new__(cls)
        instance._authority_root = authority_root
        instance._snapshot = snapshot
        instance._trace_id = trace_id
        instance._authority_id = authority_id
        instance._verifier_id = verifier_id
        instance._coverage_authority = coverage_authority
        instance._verifier_authority = verifier_authority
        instance._provenance = _freeze_refs("provenance", provenance, required=True)
        instance._proofs = {}
        authority_root._register_authority(
            "event_absence_proof", instance, _capability=_capability
        )
        return instance

    def is_root_issued_authority(self) -> bool:
        return self._authority_root.owns_authority("event_absence_proof", self)

    def issue(
        self,
        *,
        question_type: AbsenceQuestionType,
        coverage_receipt: SearchCoverageReceipt,
        verifier_receipt: VerifierExclusionReceipt,
        created_at: datetime,
    ) -> EventAbsenceProof:
        if not self._coverage_authority.is_issued_receipt(coverage_receipt):
            raise ContractError(
                ErrorCode.INVALID_SEMANTIC_CONVERSION,
                "absence proof requires the exact registered coverage receipt",
            )
        if not self._verifier_authority.is_issued_receipt(verifier_receipt):
            raise ContractError(
                ErrorCode.INVALID_SEMANTIC_CONVERSION,
                "absence proof requires the exact registered verifier receipt",
            )
        receipt_issues: list[str] = []
        expected_values = {
            "query_snapshot_id": self._snapshot.query_snapshot_id,
            "trace_id": self._trace_id,
            "run_id": self._snapshot.run_id,
            "scope": self._snapshot.scope,
            "span": self._snapshot.search_span,
            "base_index_revision": self._snapshot.base_index_revision,
            "index_generations": self._snapshot.index_generations,
        }
        for name, expected in expected_values.items():
            if getattr(coverage_receipt, name) != expected:
                receipt_issues.append(f"coverage_{name}_mismatch")
            if getattr(verifier_receipt, name) != expected:
                receipt_issues.append(f"verifier_{name}_mismatch")
        if verifier_receipt.verifier_id != self._verifier_id:
            receipt_issues.append("verifier_id_mismatch")
        if receipt_issues:
            raise ContractError(
                ErrorCode.INVALID_SEMANTIC_CONVERSION,
                "absence evidence receipts are bound to another query or trace",
                details={"issues": tuple(receipt_issues)},
            )
        proof = EventAbsenceProof._issue(
            authority_id=self._authority_id,
            query_snapshot_id=self._snapshot.query_snapshot_id,
            trace_id=self._trace_id,
            run_id=self._snapshot.run_id,
            question_type=question_type,
            scope=self._snapshot.scope,
            span=self._snapshot.search_span,
            base_index_revision=self._snapshot.base_index_revision,
            index_generations=self._snapshot.index_generations,
            coverage_receipt_id=coverage_receipt.receipt_id,
            verifier_receipt_id=verifier_receipt.receipt_id,
            verifier_id=self._verifier_id,
            verification_aggregate_id=verifier_receipt.verification_aggregate_id,
            coverage_evidence_ids=coverage_receipt.evidence_ids,
            verifier_evidence_ids=verifier_receipt.evidence_ids,
            searched_complete=coverage_receipt.searched_complete,
            gap_ranges=coverage_receipt.gap_ranges,
            verification_status=verifier_receipt.verification_status,
            explicitly_excluded=verifier_receipt.explicitly_excluded,
            provenance=tuple(
                dict.fromkeys(
                    (*self._provenance, f"query_snapshot:{self._snapshot.query_snapshot_id}")
                )
            ),
            created_at=created_at,
        )
        self._proofs[proof.proof_id] = proof
        return proof

    def is_issued_absence_proof(self, proof: object) -> bool:
        return (
            isinstance(proof, EventAbsenceProof)
            and proof.authority_id == self._authority_id
            and self._proofs.get(proof.proof_id) is proof
        )


@dataclass(frozen=True, slots=True)
class QueryTraceEvent:
    event_id: str
    query_snapshot_id: str
    trace_id: str
    run_id: str
    sequence_no: int
    kind: TraceEventKind
    phase: CausalPhase
    scope: ScopeContext
    span: GlobalTimeSpan
    base_index_revision: str
    index_generations: tuple[str, ...]
    execution_status: ExecutionStatus
    semantic_outcome: SemanticOutcome
    reason_code: str
    decision_category: str | None
    action_name: str | None
    observation_refs: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    provenance: tuple[str, ...]
    payload: Mapping[str, Any]
    created_at: datetime
    event_absence_proof: EventAbsenceProof | None = None
    contract_version: str = TRACE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in (
            "event_id",
            "query_snapshot_id",
            "trace_id",
            "run_id",
            "base_index_revision",
            "reason_code",
            "contract_version",
        ):
            _require_text(name, getattr(self, name))
        if not isinstance(self.scope, ScopeContext) or not isinstance(
            self.span, GlobalTimeSpan
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "trace events require typed scope and global PTS span",
            )
        if isinstance(self.sequence_no, bool) or not isinstance(self.sequence_no, int) or self.sequence_no <= 0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "trace sequence_no must be a positive integer",
            )
        object.__setattr__(self, "kind", TraceEventKind(self.kind))
        object.__setattr__(self, "phase", CausalPhase(self.phase))
        object.__setattr__(self, "execution_status", ExecutionStatus(self.execution_status))
        object.__setattr__(self, "semantic_outcome", SemanticOutcome(self.semantic_outcome))
        for name in ("decision_category", "action_name"):
            value = getattr(self, name)
            if value is not None:
                _require_text(name, value)
        for name in ("index_generations", "observation_refs", "evidence_refs", "provenance"):
            refs = tuple(getattr(self, name))
            if (
                name in {"index_generations", "provenance"}
                and not refs
            ) or any(not isinstance(ref, str) or not ref.strip() for ref in refs):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    f"{name} must contain non-empty references",
                )
            object.__setattr__(self, name, refs)
        forbidden = sorted(_PRIVATE_REASONING_KEYS.intersection(_walk_mapping_keys(self.payload)))
        if forbidden:
            raise ContractError(
                ErrorCode.PRIVATE_REASONING_FORBIDDEN,
                "trace payload cannot persist model private reasoning",
                details={"forbidden_fields": forbidden},
            )
        frozen_payload = freeze_value(dict(self.payload))
        if (
            self.execution_status in _TECHNICAL_FAILURE_STATUSES
            and SemanticOutcome.EVENT_ABSENT.value in _walk_values(frozen_payload)
        ):
            raise ContractError(
                ErrorCode.INVALID_SEMANTIC_CONVERSION,
                "technical or coverage failure cannot imply that an event was absent",
                details={"execution_status": self.execution_status.value},
            )
        if self.semantic_outcome is SemanticOutcome.EVENT_ABSENT:
            absence_issues: list[str] = []
            if self.execution_status is not ExecutionStatus.SEARCHED_COMPLETE:
                absence_issues.append("execution_not_searched_complete")
            proof = self.event_absence_proof
            if not isinstance(proof, EventAbsenceProof):
                absence_issues.append("typed_absence_proof_missing")
            else:
                if proof.query_snapshot_id != self.query_snapshot_id:
                    absence_issues.append("query_snapshot_id_mismatch")
                if proof.trace_id != self.trace_id:
                    absence_issues.append("trace_id_mismatch")
                if proof.run_id != self.run_id:
                    absence_issues.append("run_id_mismatch")
                try:
                    validate_revision_scope(self.scope, proof.scope)
                except ContractError:
                    absence_issues.append("scope_mismatch")
                if proof.span != self.span:
                    absence_issues.append("span_mismatch")
                if proof.base_index_revision != self.base_index_revision:
                    absence_issues.append("base_index_revision_mismatch")
                if proof.index_generations != self.index_generations:
                    absence_issues.append("index_generations_mismatch")
                proof_evidence = set(
                    (*proof.coverage_evidence_ids, *proof.verifier_evidence_ids)
                )
                if not proof_evidence.issubset(self.evidence_refs):
                    absence_issues.append("evidence_refs_mismatch")
            if absence_issues:
                raise ContractError(
                    ErrorCode.INVALID_SEMANTIC_CONVERSION,
                    "event_absent requires a matching typed absence proof",
                    details={"issues": tuple(absence_issues)},
                )
        elif self.event_absence_proof is not None:
            raise ContractError(
                ErrorCode.INVALID_SEMANTIC_CONVERSION,
                "only event_absent trace events may carry an absence proof",
            )
        object.__setattr__(self, "payload", frozen_payload)
        if self.created_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "trace created_at must be timezone-aware",
            )

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class QueryTrace:
    events: tuple[QueryTraceEvent, ...]

    def __post_init__(self) -> None:
        events = tuple(self.events)
        object.__setattr__(self, "events", events)
        if not events:
            return
        trace_id = events[0].trace_id
        run_id = events[0].run_id
        query_snapshot_id = events[0].query_snapshot_id
        previous_sequence = 0
        scope = events[0].scope
        base_index_revision = events[0].base_index_revision
        index_generations = events[0].index_generations
        seen_event_ids: set[str] = set()
        for event in events:
            if (
                event.query_snapshot_id != query_snapshot_id
                or event.trace_id != trace_id
                or event.run_id != run_id
            ):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "all trace events must share query_snapshot_id, trace_id and run_id",
                )
            if event.event_id in seen_event_ids:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "trace event_id must be unique",
                )
            if event.sequence_no <= previous_sequence:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "trace sequence numbers must be strictly increasing",
                )
            validate_revision_scope(scope, event.scope)
            if (
                event.base_index_revision != base_index_revision
                or event.index_generations != index_generations
            ):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "all trace events must share one frozen index snapshot",
                )
            seen_event_ids.add(event.event_id)
            previous_sequence = event.sequence_no

    def append(self, event: QueryTraceEvent) -> "QueryTrace":
        return QueryTrace(self.events + (event,))

    def digest(self) -> str:
        return sha256_digest(tuple(event.digest() for event in self.events))


TRACE_SCHEMA_DIGEST = sha256_digest(
    {
        "version": TRACE_SCHEMA_VERSION,
        "event_fields": tuple(QueryTraceEvent.__dataclass_fields__),
        "coverage_receipt_fields": tuple(SearchCoverageReceipt.__dataclass_fields__),
        "verifier_receipt_fields": tuple(VerifierExclusionReceipt.__dataclass_fields__),
        "absence_proof_fields": tuple(EventAbsenceProof.__dataclass_fields__),
        "absence_question_types": tuple(item.value for item in AbsenceQuestionType),
        "event_kinds": tuple(item.value for item in TraceEventKind),
        "semantic_outcomes": tuple(item.value for item in SemanticOutcome),
        "private_reasoning_fields": tuple(sorted(_PRIVATE_REASONING_KEYS)),
        "technical_failure_semantic_rule": "nested event_absent values are forbidden",
        "event_absent_proof_rule": (
            "Phase0AuthorityRoot",
            "existence_or_exhaustive",
            "searched_complete",
            "gap_free",
            "verifier_succeeded",
            "explicitly_excluded",
            "registered_coverage_receipt_identity",
            "registered_verifier_receipt_identity",
        ),
    }
)


__all__ = [
    "QueryTrace",
    "QueryTraceEvent",
    "AbsenceQuestionType",
    "EventAbsenceProof",
    "EventAbsenceProofAuthority",
    "SearchCoverageAuthority",
    "SearchCoverageReceipt",
    "SemanticOutcome",
    "TRACE_SCHEMA_DIGEST",
    "TRACE_SCHEMA_VERSION",
    "TraceEventKind",
    "VerifierExclusionAuthority",
    "VerifierExclusionReceipt",
]
