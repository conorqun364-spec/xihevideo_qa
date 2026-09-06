from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from inspect import signature
from typing import Any, Mapping, Protocol, runtime_checkable

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.query.causal.contracts import CausalPhase
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_contracts import ScopeContext


FACADE_INVOCATION_SCHEMA_VERSION = "1.0.0"


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
        )


def _freeze_refs(values: tuple[str, ...]) -> tuple[str, ...]:
    refs = tuple(values)
    if not refs or any(not isinstance(item, str) or not item.strip() for item in refs):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "facade invocation provenance must contain non-empty references",
        )
    return refs


def _invocation_id(payload: Mapping[str, Any]) -> str:
    digest = sha256_digest(payload)
    return f"facade-invocation-{digest.split(':', 1)[1][:24]}"


def _outcome_id(payload: Mapping[str, Any]) -> str:
    digest = sha256_digest(payload)
    return f"facade-outcome-{digest.split(':', 1)[1][:24]}"


@dataclass(frozen=True, slots=True)
class FacadeInvocationRequest:
    invocation_id: str
    run_id: str
    trace_id: str
    attempt_id: str
    canonical_tool_name: str
    phase: CausalPhase
    query_snapshot_id: str
    scope: ScopeContext
    input_payload: Mapping[str, Any]
    input_schema_version: str
    output_schema_version: str
    provenance: tuple[str, ...]

    @classmethod
    def create(cls, **values: Any) -> "FacadeInvocationRequest":
        payload = dict(values)
        return cls(invocation_id=_invocation_id(payload), **payload)

    def __post_init__(self) -> None:
        for name in (
            "invocation_id",
            "run_id",
            "trace_id",
            "attempt_id",
            "canonical_tool_name",
            "query_snapshot_id",
            "input_schema_version",
            "output_schema_version",
        ):
            _require_text(name, getattr(self, name))
        object.__setattr__(self, "phase", CausalPhase(self.phase))
        if not isinstance(self.scope, ScopeContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "facade invocation requests require a typed revision scope",
            )
        object.__setattr__(self, "input_payload", freeze_value(dict(self.input_payload)))
        object.__setattr__(self, "provenance", _freeze_refs(self.provenance))
        payload = {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name != "invocation_id"
        }
        if self.invocation_id != _invocation_id(payload):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "facade invocation identity does not match its contents",
            )


@dataclass(frozen=True, slots=True)
class FacadeInvocationOutcome:
    outcome_id: str
    invocation_id: str
    attempt_id: str
    status: ExecutionStatus
    observation: Mapping[str, Any]
    error_code: ErrorCode | None
    started_at: datetime
    completed_at: datetime
    provenance: tuple[str, ...]

    @classmethod
    def create(cls, **values: Any) -> "FacadeInvocationOutcome":
        payload = dict(values)
        return cls(outcome_id=_outcome_id(payload), **payload)

    def __post_init__(self) -> None:
        for name in ("outcome_id", "invocation_id", "attempt_id"):
            _require_text(name, getattr(self, name))
        object.__setattr__(self, "status", ExecutionStatus(self.status))
        if self.status in {ExecutionStatus.PENDING, ExecutionStatus.RUNNING}:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "facade invocation outcomes must be terminal",
            )
        if self.error_code is not None:
            object.__setattr__(self, "error_code", ErrorCode(self.error_code))
        if self.status is ExecutionStatus.SUCCEEDED and self.error_code is not None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "successful facade outcomes cannot carry an error code",
            )
        if self.status is not ExecutionStatus.SUCCEEDED and self.error_code is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "failed facade outcomes require a structured error code",
            )
        if self.started_at.tzinfo is None or self.completed_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "facade outcome timestamps must be timezone-aware",
            )
        if self.completed_at < self.started_at:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "facade outcome completion cannot precede its start",
            )
        object.__setattr__(self, "observation", freeze_value(dict(self.observation)))
        object.__setattr__(self, "provenance", _freeze_refs(self.provenance))
        payload = {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name != "outcome_id"
        }
        if self.outcome_id != _outcome_id(payload):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "facade outcome identity does not match its contents",
            )


@runtime_checkable
class FacadeInvoker(Protocol):
    def invoke(self, request: FacadeInvocationRequest) -> FacadeInvocationOutcome: ...


FACADE_INVOKER_SIGNATURE = str(signature(FacadeInvoker.invoke))


FACADE_INVOCATION_SCHEMA_DIGEST = sha256_digest(
    {
        "version": FACADE_INVOCATION_SCHEMA_VERSION,
        "request_fields": tuple(FacadeInvocationRequest.__dataclass_fields__),
        "outcome_fields": tuple(FacadeInvocationOutcome.__dataclass_fields__),
        "invoker_signature": FACADE_INVOKER_SIGNATURE,
        "handler_calls_per_invocation": 1,
    }
)


__all__ = [
    "FACADE_INVOCATION_SCHEMA_DIGEST",
    "FACADE_INVOCATION_SCHEMA_VERSION",
    "FACADE_INVOKER_SIGNATURE",
    "FacadeInvocationOutcome",
    "FacadeInvocationRequest",
    "FacadeInvoker",
]
