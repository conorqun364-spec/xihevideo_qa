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


TRACE_SCHEMA_VERSION = "1.0.0"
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
            coverage = frozen_payload.get("coverage")
            verification = frozen_payload.get("verification")
            if self.execution_status is not ExecutionStatus.SEARCHED_COMPLETE:
                absence_issues.append("execution_not_searched_complete")
            if frozen_payload.get("question_type") not in {"existence", "exhaustive"}:
                absence_issues.append("question_not_existence_or_exhaustive")
            if not isinstance(coverage, Mapping) or coverage.get("searched_complete") is not True:
                absence_issues.append("coverage_not_searched_complete")
            elif tuple(coverage.get("gap_ranges", ())) != ():
                absence_issues.append("coverage_has_gaps")
            if not isinstance(verification, Mapping):
                absence_issues.append("verification_missing")
            else:
                verification_status = verification.get("status")
                if verification_status not in {
                    ExecutionStatus.SUCCEEDED,
                    ExecutionStatus.SUCCEEDED.value,
                }:
                    absence_issues.append("verification_not_completed")
                if verification.get("explicitly_excluded") is not True:
                    absence_issues.append("verification_not_explicitly_excluded")
            if absence_issues:
                raise ContractError(
                    ErrorCode.INVALID_SEMANTIC_CONVERSION,
                    "event_absent requires exhaustive, gap-free search and explicit verifier exclusion",
                    details={"issues": tuple(absence_issues)},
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
    "SemanticOutcome",
    "TRACE_SCHEMA_DIGEST",
    "TRACE_SCHEMA_VERSION",
    "TraceEventKind",
]
