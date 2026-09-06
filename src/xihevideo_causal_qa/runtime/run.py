"""Agent run identity and lifecycle contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Mapping
from uuid import uuid4

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.query.causal.contracts import QuerySnapshot
from xihevideo_causal_qa.runtime.definitions import AgentDefinition
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus


RUN_SCHEMA_VERSION = "1.0.0"
RUN_TERMINAL_STATUSES = frozenset(
    {
        ExecutionStatus.SUCCEEDED,
        ExecutionStatus.PROVIDER_UNAVAILABLE,
        ExecutionStatus.FAILED_RETRYABLE,
        ExecutionStatus.FAILED_TERMINAL,
        ExecutionStatus.BUDGET_EXHAUSTED,
        ExecutionStatus.DEADLINE_EXCEEDED,
        ExecutionStatus.CANCELLED,
        ExecutionStatus.ORPHANED,
    }
)
RUN_LIFECYCLE_STATUSES = frozenset(
    {ExecutionStatus.PENDING, ExecutionStatus.RUNNING, *RUN_TERMINAL_STATUSES}
)


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value.strip()


def _optional_text(name: str, value: object | None) -> str | None:
    if value is None:
        return None
    return _require_text(name, value)


def _require_timestamp(name: str, value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be timezone-aware",
            details={"field": name},
        )
    return value


def _freeze_budget(
    name: str,
    value: Mapping[str, int | float],
) -> Mapping[str, int | float]:
    if not isinstance(value, Mapping):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a mapping",
            details={"field": name},
        )
    normalized: dict[str, int | float] = {}
    for raw_key, amount in value.items():
        key = _require_text(f"{name} key", raw_key)
        if (
            isinstance(amount, bool)
            or not isinstance(amount, (int, float))
            or not math.isfinite(amount)
            or amount < 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                f"{name} values must be finite non-negative numbers",
                details={"field": name, "resource": key, "value": amount},
            )
        normalized[key] = amount
    return freeze_value(dict(sorted(normalized.items())))


@dataclass(frozen=True, slots=True)
class RunIdentity:
    run_id: str
    request_id: str
    idempotency_key: str | None
    reserved_at: datetime
    schema_version: str = RUN_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "run_id", _require_text("run_id", self.run_id))
        object.__setattr__(
            self,
            "request_id",
            _require_text("request_id", self.request_id),
        )
        object.__setattr__(
            self,
            "idempotency_key",
            _optional_text("idempotency_key", self.idempotency_key),
        )
        object.__setattr__(
            self,
            "reserved_at",
            _require_timestamp("reserved_at", self.reserved_at),
        )
        object.__setattr__(
            self,
            "schema_version",
            _require_text("schema_version", self.schema_version),
        )

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class AgentRun:
    run_id: str
    request_id: str
    idempotency_key: str | None
    query_snapshot_id: str
    query_snapshot_digest: str
    definition_hash: str
    definition_name: str
    definition_version: str
    trace_id: str
    scope_digest: str
    status: ExecutionStatus
    input_digest: str
    output_digest: str | None
    schema_version: str
    budget_before: Mapping[str, int | float] = field(default_factory=dict)
    budget_after: Mapping[str, int | float] = field(default_factory=dict)
    retry_count: int = 0
    lease_id: str | None = None
    parent_run_id: str | None = None
    reexecutes_run_id: str | None = None
    deadline_at: datetime | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: datetime | None = None
    heartbeat_at: datetime | None = None
    cancel_requested_at: datetime | None = None
    finished_at: datetime | None = None
    reason_code: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "run_id",
            "request_id",
            "query_snapshot_id",
            "query_snapshot_digest",
            "definition_hash",
            "definition_name",
            "definition_version",
            "trace_id",
            "scope_digest",
            "input_digest",
            "schema_version",
        ):
            object.__setattr__(self, name, _require_text(name, getattr(self, name)))
        for name in (
            "idempotency_key",
            "output_digest",
            "lease_id",
            "parent_run_id",
            "reexecutes_run_id",
            "reason_code",
        ):
            object.__setattr__(
                self,
                name,
                _optional_text(name, getattr(self, name)),
            )
        try:
            status = ExecutionStatus(self.status)
        except (TypeError, ValueError) as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "agent run has an unknown execution status",
                details={"status": self.status},
            ) from exc
        if status not in RUN_LIFECYCLE_STATUSES:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "agent run status is outside the runtime lifecycle",
                details={"status": status.value},
            )
        object.__setattr__(self, "status", status)
        if (
            isinstance(self.retry_count, bool)
            or not isinstance(self.retry_count, int)
            or self.retry_count < 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "retry_count must be a non-negative integer",
            )
        object.__setattr__(
            self,
            "budget_before",
            _freeze_budget("budget_before", self.budget_before),
        )
        object.__setattr__(
            self,
            "budget_after",
            _freeze_budget("budget_after", self.budget_after),
        )
        created_at = _require_timestamp("created_at", self.created_at)
        for name in (
            "deadline_at",
            "started_at",
            "heartbeat_at",
            "cancel_requested_at",
            "finished_at",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _require_timestamp(name, value))
        if self.deadline_at is not None and self.deadline_at < created_at:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "deadline_at cannot precede run creation",
            )
        for name in ("started_at", "heartbeat_at", "cancel_requested_at", "finished_at"):
            value = getattr(self, name)
            if value is not None and value < created_at:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    f"{name} cannot precede run creation",
                )
        if self.finished_at is not None and self.started_at is not None:
            if self.finished_at < self.started_at:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "finished_at cannot precede started_at",
                )
        if status is ExecutionStatus.PENDING:
            if self.started_at is not None or self.finished_at is not None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "pending runs cannot have start or terminal timestamps",
                )
        elif status is ExecutionStatus.RUNNING:
            if self.started_at is None or self.finished_at is not None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "running runs require started_at and no finished_at",
                )
        else:
            if self.finished_at is None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "terminal runs require finished_at",
                )
            if status is ExecutionStatus.SUCCEEDED:
                if self.output_digest is None or self.reason_code is not None:
                    raise ContractError(
                        ErrorCode.CONTRACT_INVALID,
                        "successful runs require output_digest and no failure reason",
                    )
            elif self.reason_code is None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "non-success terminal runs require a reason_code",
                )
        if self.parent_run_id == self.run_id or self.reexecutes_run_id == self.run_id:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "run lineage cannot reference the same run",
            )

    @property
    def is_terminal(self) -> bool:
        return self.status in RUN_TERMINAL_STATUSES

    @property
    def succeeded(self) -> bool:
        return self.status is ExecutionStatus.SUCCEEDED

    def start(self, started_at: datetime) -> "AgentRun":
        if self.status is not ExecutionStatus.PENDING:
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "only a pending run can start",
                details={"run_id": self.run_id, "status": self.status.value},
            )
        return replace(
            self,
            status=ExecutionStatus.RUNNING,
            started_at=started_at,
            heartbeat_at=started_at,
        )

    def finish(
        self,
        status: ExecutionStatus,
        *,
        finished_at: datetime,
        output_digest: str | None,
        budget_after: Mapping[str, int | float],
        reason_code: str | None,
    ) -> "AgentRun":
        if self.is_terminal:
            raise ContractError(
                ErrorCode.DUPLICATE_TERMINAL,
                "agent run already has a terminal state",
                details={"run_id": self.run_id, "status": self.status.value},
            )
        try:
            terminal_status = ExecutionStatus(status)
        except (TypeError, ValueError) as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "agent run terminal status is unknown",
            ) from exc
        if terminal_status not in RUN_TERMINAL_STATUSES:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "agent run finish requires a terminal status",
                details={"status": terminal_status.value},
            )
        return replace(
            self,
            status=terminal_status,
            output_digest=output_digest,
            budget_after=budget_after,
            finished_at=finished_at,
            heartbeat_at=finished_at if self.started_at is not None else self.heartbeat_at,
            reason_code=reason_code,
        )

    def digest(self) -> str:
        return sha256_digest(self)


def reserve_run_identity(
    request_id: str,
    *,
    run_id: str | None = None,
    idempotency_key: str | None = None,
    reserved_at: datetime | None = None,
) -> RunIdentity:
    return RunIdentity(
        run_id=run_id or f"run-{uuid4().hex}",
        request_id=request_id,
        idempotency_key=idempotency_key,
        reserved_at=reserved_at or datetime.now(timezone.utc),
    )


def create_run(
    snapshot: QuerySnapshot,
    definition: AgentDefinition,
    reserved_identity: RunIdentity,
    *,
    trace_id: str | None = None,
    parent_run_id: str | None = None,
    reexecutes_run_id: str | None = None,
    lease_id: str | None = None,
    retry_count: int = 0,
    created_at: datetime | None = None,
) -> AgentRun:
    if not isinstance(snapshot, QuerySnapshot):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "create_run requires a frozen QuerySnapshot",
        )
    if not isinstance(definition, AgentDefinition):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "create_run requires an approved AgentDefinition",
        )
    if not isinstance(reserved_identity, RunIdentity):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "create_run requires a reserved RunIdentity",
        )
    if snapshot.run_id != reserved_identity.run_id:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "reserved identity and QuerySnapshot run_id must agree",
            details={
                "reserved_run_id": reserved_identity.run_id,
                "snapshot_run_id": snapshot.run_id,
            },
        )
    resolved_created_at = created_at or datetime.now(timezone.utc)
    if resolved_created_at < reserved_identity.reserved_at:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "AgentRun cannot precede its identity reservation",
        )
    return AgentRun(
        run_id=reserved_identity.run_id,
        request_id=reserved_identity.request_id,
        idempotency_key=reserved_identity.idempotency_key,
        query_snapshot_id=snapshot.query_snapshot_id,
        query_snapshot_digest=snapshot.digest(),
        definition_hash=definition.definition_hash,
        definition_name=definition.name,
        definition_version=definition.version,
        trace_id=trace_id or f"trace-{uuid4().hex}",
        scope_digest=snapshot.scope.digest(),
        status=ExecutionStatus.PENDING,
        input_digest=snapshot.digest(),
        output_digest=None,
        schema_version=RUN_SCHEMA_VERSION,
        budget_before=snapshot.budget,
        budget_after=snapshot.budget,
        retry_count=retry_count,
        lease_id=lease_id,
        parent_run_id=parent_run_id,
        reexecutes_run_id=reexecutes_run_id,
        deadline_at=snapshot.deadline,
        created_at=resolved_created_at,
    )


__all__ = [
    "RUN_LIFECYCLE_STATUSES",
    "RUN_SCHEMA_VERSION",
    "RUN_TERMINAL_STATUSES",
    "AgentRun",
    "RunIdentity",
    "create_run",
    "reserve_run_identity",
]
