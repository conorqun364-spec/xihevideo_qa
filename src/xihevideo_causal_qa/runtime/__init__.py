"""Durable agent runtime primitives."""
from xihevideo_causal_qa.runtime.errors import (
    CausalQAError,
    ContractError,
    ErrorCode,
    ExecutionStatus,
)

_TRACE_EXPORTS = frozenset(
    {
        "AbsenceQuestionType",
        "EventAbsenceProof",
        "QueryTrace",
        "QueryTraceEvent",
        "SemanticOutcome",
        "TraceEventKind",
    }
)


def __getattr__(name: str) -> object:
    if name in _TRACE_EXPORTS:
        from xihevideo_causal_qa.runtime import trace_contracts

        return getattr(trace_contracts, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "AbsenceQuestionType",
    "CausalQAError",
    "ContractError",
    "ErrorCode",
    "EventAbsenceProof",
    "ExecutionStatus",
    "QueryTrace",
    "QueryTraceEvent",
    "SemanticOutcome",
    "TraceEventKind",
]
