from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Mapping

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.query.causal.contracts import CausalPhase
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_contracts import ScopeContext, validate_revision_scope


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


class TraceEventKind(str, Enum):
    DECISION = "decision"
    ACTION = "action"
    OBSERVATION = "observation"
    REJECTION = "rejection"
    LIFECYCLE = "lifecycle"


@dataclass(frozen=True, slots=True)
class QueryTraceEvent:
    event_id: str
    trace_id: str
    run_id: str
    sequence_no: int
    kind: TraceEventKind
    phase: CausalPhase
    scope: ScopeContext
    execution_status: ExecutionStatus
    reason_code: str
    decision_category: str | None
    action_name: str | None
    observation_refs: tuple[str, ...]
    evidence_refs: tuple[str, ...]
    payload: Mapping[str, Any]
    created_at: datetime
    contract_version: str = TRACE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in ("event_id", "trace_id", "run_id", "reason_code", "contract_version"):
            _require_text(name, getattr(self, name))
        if isinstance(self.sequence_no, bool) or not isinstance(self.sequence_no, int) or self.sequence_no <= 0:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "trace sequence_no must be a positive integer",
            )
        object.__setattr__(self, "kind", TraceEventKind(self.kind))
        object.__setattr__(self, "phase", CausalPhase(self.phase))
        object.__setattr__(self, "execution_status", ExecutionStatus(self.execution_status))
        for name in ("decision_category", "action_name"):
            value = getattr(self, name)
            if value is not None:
                _require_text(name, value)
        for name in ("observation_refs", "evidence_refs"):
            refs = tuple(getattr(self, name))
            if any(not isinstance(ref, str) or not ref.strip() for ref in refs):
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
            and frozen_payload.get("answer_status") == "event_absent"
        ):
            raise ContractError(
                ErrorCode.INVALID_SEMANTIC_CONVERSION,
                "technical or coverage failure cannot imply that an event was absent",
                details={"execution_status": self.execution_status.value},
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
        "private_reasoning_fields": tuple(sorted(_PRIVATE_REASONING_KEYS)),
    }
)


__all__ = [
    "QueryTrace",
    "QueryTraceEvent",
    "TRACE_SCHEMA_DIGEST",
    "TRACE_SCHEMA_VERSION",
    "TraceEventKind",
]
