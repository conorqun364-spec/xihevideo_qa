from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Mapping

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.query.causal.contracts import CausalPhase
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan,
    ScopeContext,
    validate_revision_scope,
)


TRACE_SCHEMA_VERSION = "1.1.0"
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


@dataclass(frozen=True, slots=True)
class EventAbsenceProof:
    proof_id: str
    trace_id: str
    run_id: str
    question_type: AbsenceQuestionType
    scope: ScopeContext
    span: GlobalTimeSpan
    base_index_revision: str
    index_generations: tuple[str, ...]
    coverage_receipt_id: str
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

    @classmethod
    def create(cls, **values: Any) -> "EventAbsenceProof":
        payload = dict(values)
        return cls(proof_id=_event_absence_proof_id(payload), **payload)

    def __post_init__(self) -> None:
        for name in (
            "proof_id",
            "trace_id",
            "run_id",
            "base_index_revision",
            "coverage_receipt_id",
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


@dataclass(frozen=True, slots=True)
class QueryTraceEvent:
    event_id: str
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
        previous_sequence = 0
        scope = events[0].scope
        base_index_revision = events[0].base_index_revision
        index_generations = events[0].index_generations
        seen_event_ids: set[str] = set()
        for event in events:
            if event.trace_id != trace_id or event.run_id != run_id:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "all trace events must share trace_id and run_id",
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
        "absence_proof_fields": tuple(EventAbsenceProof.__dataclass_fields__),
        "absence_question_types": tuple(item.value for item in AbsenceQuestionType),
        "event_kinds": tuple(item.value for item in TraceEventKind),
        "semantic_outcomes": tuple(item.value for item in SemanticOutcome),
        "private_reasoning_fields": tuple(sorted(_PRIVATE_REASONING_KEYS)),
        "technical_failure_semantic_rule": "nested event_absent values are forbidden",
        "event_absent_proof_rule": (
            "existence_or_exhaustive",
            "searched_complete",
            "gap_free",
            "verifier_succeeded",
            "explicitly_excluded",
        ),
    }
)


__all__ = [
    "QueryTrace",
    "QueryTraceEvent",
    "AbsenceQuestionType",
    "EventAbsenceProof",
    "SemanticOutcome",
    "TRACE_SCHEMA_DIGEST",
    "TRACE_SCHEMA_VERSION",
    "TraceEventKind",
]
