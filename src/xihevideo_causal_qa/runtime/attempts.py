"""Tool call and attempt lifecycle contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Mapping
from uuid import uuid4

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.query.causal.contracts import CausalPhase
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus


ATTEMPT_SCHEMA_VERSION = "1.0.0"
ATTEMPT_TERMINAL_STATUSES = frozenset(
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
ATTEMPT_LIFECYCLE_STATUSES = frozenset(
    {ExecutionStatus.PENDING, ExecutionStatus.RUNNING, *ATTEMPT_TERMINAL_STATUSES}
)
ATTEMPT_RETRYABLE_STATUSES = frozenset(
    {ExecutionStatus.FAILED_RETRYABLE, ExecutionStatus.ORPHANED}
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
                details={"resource": key, "value": amount},
            )
        normalized[key] = amount
    return freeze_value(dict(sorted(normalized.items())))


def _validate_budget_bounds(
    *,
    ceiling: Mapping[str, int | float],
    before: Mapping[str, int | float],
    after: Mapping[str, int | float],
) -> None:
    ceiling_keys = set(ceiling)
    before_keys = set(before)
    after_keys = set(after)
    if ceiling_keys != before_keys or before_keys != after_keys:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "budget resource keys cannot change across a tool lifecycle",
        )
    for key in sorted(ceiling_keys):
        if before[key] > ceiling[key]:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "budget_before cannot exceed the tool budget ceiling",
                details={"resource": key},
            )
        if after[key] > before[key]:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "budget_after cannot exceed budget_before",
                details={"resource": key},
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolCall:
    tool_call_id: str
    run_id: str
    phase: CausalPhase
    phase_id: str
    tool_name: str
    provider_name: str | None
    resource_class: str | None
    resource_id: str | None
    input_digest: str
    schema_version: str
    budget_ceiling: Mapping[str, int | float]
    budget_before: Mapping[str, int | float]
    budget_after: Mapping[str, int | float]
    retry_count: int
    lease_id: str | None
    idempotent: bool
    idempotency_key: str | None
    deadline_at: datetime | None
    created_at: datetime
    status: ExecutionStatus = ExecutionStatus.PENDING
    output_digest: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
    reason_code: str | None = None
    error_code: ErrorCode | None = None

    @classmethod
    def create(
        cls,
        *,
        run_id: str,
        phase: CausalPhase,
        phase_id: str,
        tool_name: str,
        input_digest: str,
        schema_version: str = ATTEMPT_SCHEMA_VERSION,
        budget_ceiling: Mapping[str, int | float] | None = None,
        budget_before: Mapping[str, int | float] | None = None,
        provider_name: str | None = None,
        resource_class: str | None = None,
        resource_id: str | None = None,
        lease_id: str | None = None,
        idempotent: bool = False,
        idempotency_key: str | None = None,
        deadline_at: datetime | None = None,
        tool_call_id: str | None = None,
        created_at: datetime | None = None,
    ) -> "ToolCall":
        initial_budget = budget_before or {}
        initial_ceiling = initial_budget if budget_ceiling is None else budget_ceiling
        return cls(
            tool_call_id=tool_call_id or f"tool-call-{uuid4().hex}",
            run_id=run_id,
            phase=phase,
            phase_id=phase_id,
            tool_name=tool_name,
            provider_name=provider_name,
            resource_class=resource_class,
            resource_id=resource_id,
            input_digest=input_digest,
            schema_version=schema_version,
            budget_ceiling=initial_ceiling,
            budget_before=initial_budget,
            budget_after=initial_budget,
            retry_count=0,
            lease_id=lease_id,
            idempotent=idempotent,
            idempotency_key=idempotency_key,
            deadline_at=deadline_at,
            created_at=created_at or datetime.now(timezone.utc),
        )

    def __post_init__(self) -> None:
        for name in (
            "tool_call_id",
            "run_id",
            "phase_id",
            "tool_name",
            "input_digest",
            "schema_version",
        ):
            object.__setattr__(self, name, _require_text(name, getattr(self, name)))
        for name in (
            "provider_name",
            "resource_class",
            "resource_id",
            "lease_id",
            "idempotency_key",
            "output_digest",
            "reason_code",
        ):
            object.__setattr__(
                self,
                name,
                _optional_text(name, getattr(self, name)),
            )
        try:
            object.__setattr__(self, "phase", CausalPhase(self.phase))
            status = ExecutionStatus(self.status)
        except (TypeError, ValueError) as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool call has an unknown phase or status",
            ) from exc
        if status not in ATTEMPT_LIFECYCLE_STATUSES:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool call status is outside the runtime lifecycle",
            )
        object.__setattr__(self, "status", status)
        if not isinstance(self.idempotent, bool):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "idempotent must be a boolean",
            )
        if self.idempotency_key is not None and not self.idempotent:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "idempotency_key requires an idempotent tool call",
            )
        if self.error_code is not None:
            try:
                object.__setattr__(self, "error_code", ErrorCode(self.error_code))
            except (TypeError, ValueError) as exc:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "tool call has an unknown error code",
                ) from exc
        object.__setattr__(
            self,
            "budget_ceiling",
            _freeze_budget("budget_ceiling", self.budget_ceiling),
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
        _validate_budget_bounds(
            ceiling=self.budget_ceiling,
            before=self.budget_before,
            after=self.budget_after,
        )
        if (
            isinstance(self.retry_count, bool)
            or not isinstance(self.retry_count, int)
            or self.retry_count < 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "retry_count must be a non-negative integer",
            )
        created_at = _require_timestamp("created_at", self.created_at)
        if self.deadline_at is not None:
            object.__setattr__(
                self,
                "deadline_at",
                _require_timestamp("deadline_at", self.deadline_at),
            )
        for name in ("started_at", "finished_at"):
            value = getattr(self, name)
            if value is not None:
                timestamp = _require_timestamp(name, value)
                if timestamp < created_at:
                    raise ContractError(
                        ErrorCode.CONTRACT_INVALID,
                        f"{name} cannot precede tool call creation",
                    )
        if self.finished_at is not None and self.started_at is not None:
            if self.finished_at < self.started_at:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "tool call finished_at cannot precede started_at",
                )

    def idempotency_digest(self) -> str:
        return sha256_digest(
            {
                "run_id": self.run_id,
                "phase": self.phase,
                "phase_id": self.phase_id,
                "tool_name": self.tool_name,
                "provider_name": self.provider_name,
                "resource_class": self.resource_class,
                "resource_id": self.resource_id,
                "input_digest": self.input_digest,
                "schema_version": self.schema_version,
                "budget_ceiling": self.budget_ceiling,
                "budget_before": self.budget_before,
                "deadline_at": self.deadline_at,
                "lease_id": self.lease_id,
                "idempotent": self.idempotent,
                "idempotency_key": self.idempotency_key,
            }
        )

    @property
    def is_terminal(self) -> bool:
        return self.status in ATTEMPT_TERMINAL_STATUSES

    @property
    def succeeded(self) -> bool:
        return self.status is ExecutionStatus.SUCCEEDED


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolAttemptTerminal:
    status: ExecutionStatus
    output_digest: str | None
    budget_after: Mapping[str, int | float]
    reason_code: str | None
    error_code: ErrorCode | None
    provider_call_id: str | None
    resource_id: str | None
    lease_id: str | None
    finished_at: datetime

    def __post_init__(self) -> None:
        try:
            status = ExecutionStatus(self.status)
        except (TypeError, ValueError) as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool attempt terminal has an unknown status",
            ) from exc
        if status not in ATTEMPT_TERMINAL_STATUSES:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool attempt terminal requires a terminal status",
                details={"status": status.value},
            )
        object.__setattr__(self, "status", status)
        for name in (
            "output_digest",
            "reason_code",
            "provider_call_id",
            "resource_id",
            "lease_id",
        ):
            object.__setattr__(
                self,
                name,
                _optional_text(name, getattr(self, name)),
            )
        if self.error_code is not None:
            try:
                object.__setattr__(self, "error_code", ErrorCode(self.error_code))
            except (TypeError, ValueError) as exc:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "tool attempt terminal has an unknown error code",
                ) from exc
        object.__setattr__(
            self,
            "budget_after",
            _freeze_budget("budget_after", self.budget_after),
        )
        object.__setattr__(
            self,
            "finished_at",
            _require_timestamp("finished_at", self.finished_at),
        )
        if status is ExecutionStatus.SUCCEEDED:
            if (
                self.output_digest is None
                or self.reason_code is not None
                or self.error_code is not None
            ):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "successful attempts require output_digest and no failure fields",
                )
        elif self.reason_code is None or self.error_code is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "non-success attempts require reason_code and error_code",
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class ToolAttempt:
    attempt_id: str
    tool_call_id: str
    run_id: str
    phase: CausalPhase
    phase_id: str
    tool_name: str
    provider_name: str | None
    provider_call_id: str | None
    resource_class: str | None
    resource_id: str | None
    status: ExecutionStatus
    input_digest: str
    output_digest: str | None
    schema_version: str
    budget_ceiling: Mapping[str, int | float]
    budget_before: Mapping[str, int | float]
    budget_after: Mapping[str, int | float]
    retry_count: int
    lease_id: str | None
    idempotent: bool
    idempotency_key: str | None
    deadline_at: datetime | None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    reason_code: str | None = None
    error_code: ErrorCode | None = None

    def __post_init__(self) -> None:
        for name in (
            "attempt_id",
            "tool_call_id",
            "run_id",
            "phase_id",
            "tool_name",
            "input_digest",
            "schema_version",
        ):
            object.__setattr__(self, name, _require_text(name, getattr(self, name)))
        for name in (
            "provider_name",
            "provider_call_id",
            "resource_class",
            "resource_id",
            "output_digest",
            "lease_id",
            "idempotency_key",
            "reason_code",
        ):
            object.__setattr__(
                self,
                name,
                _optional_text(name, getattr(self, name)),
            )
        try:
            object.__setattr__(self, "phase", CausalPhase(self.phase))
            status = ExecutionStatus(self.status)
        except (TypeError, ValueError) as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool attempt has an unknown phase or status",
            ) from exc
        if status not in ATTEMPT_LIFECYCLE_STATUSES:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "tool attempt status is outside the runtime lifecycle",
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
        if not isinstance(self.idempotent, bool):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "idempotent must be a boolean",
            )
        if self.idempotency_key is not None and not self.idempotent:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "idempotency_key requires an idempotent attempt",
            )
        if self.error_code is not None:
            try:
                object.__setattr__(self, "error_code", ErrorCode(self.error_code))
            except (TypeError, ValueError) as exc:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "tool attempt has an unknown error code",
                ) from exc
        object.__setattr__(
            self,
            "budget_ceiling",
            _freeze_budget("budget_ceiling", self.budget_ceiling),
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
        _validate_budget_bounds(
            ceiling=self.budget_ceiling,
            before=self.budget_before,
            after=self.budget_after,
        )
        created_at = _require_timestamp("created_at", self.created_at)
        if self.deadline_at is not None:
            object.__setattr__(
                self,
                "deadline_at",
                _require_timestamp("deadline_at", self.deadline_at),
            )
        for name in ("started_at", "finished_at"):
            value = getattr(self, name)
            if value is not None:
                timestamp = _require_timestamp(name, value)
                if timestamp < created_at:
                    raise ContractError(
                        ErrorCode.CONTRACT_INVALID,
                        f"{name} cannot precede attempt creation",
                    )
        if self.finished_at is not None and self.started_at is not None:
            if self.finished_at < self.started_at:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "attempt finished_at cannot precede started_at",
                )
        if status is ExecutionStatus.PENDING:
            if self.started_at is not None or self.finished_at is not None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "pending attempts cannot carry lifecycle timestamps",
                )
        elif status is ExecutionStatus.RUNNING:
            if self.started_at is None or self.finished_at is not None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "running attempts require started_at and no finished_at",
                )
        else:
            if self.finished_at is None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "terminal attempts require finished_at",
                )
            if status is ExecutionStatus.SUCCEEDED:
                if (
                    self.output_digest is None
                    or self.reason_code is not None
                    or self.error_code is not None
                ):
                    raise ContractError(
                        ErrorCode.CONTRACT_INVALID,
                        "successful attempts require output_digest and no failure fields",
                    )
            elif self.reason_code is None or self.error_code is None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "non-success attempts require reason_code and error_code",
                )

    @property
    def is_terminal(self) -> bool:
        return self.status in ATTEMPT_TERMINAL_STATUSES

    @property
    def succeeded(self) -> bool:
        return self.status is ExecutionStatus.SUCCEEDED

    def start(
        self,
        *,
        started_at: datetime,
        provider_call_id: str | None = None,
    ) -> "ToolAttempt":
        if self.status is not ExecutionStatus.PENDING:
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "only a pending attempt can start",
                details={"attempt_id": self.attempt_id, "status": self.status.value},
            )
        return replace(
            self,
            status=ExecutionStatus.RUNNING,
            started_at=started_at,
            provider_call_id=provider_call_id or self.provider_call_id,
        )


def begin_attempt(
    tool_call: ToolCall,
    *,
    attempt_id: str | None = None,
    retry_count: int = 0,
    created_at: datetime | None = None,
) -> ToolAttempt:
    if not isinstance(tool_call, ToolCall):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "begin_attempt requires a ToolCall",
        )
    resolved_created_at = created_at or datetime.now(timezone.utc)
    if resolved_created_at < tool_call.created_at:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "attempt cannot precede its tool call",
        )
    return ToolAttempt(
        attempt_id=attempt_id or f"attempt-{uuid4().hex}",
        tool_call_id=tool_call.tool_call_id,
        run_id=tool_call.run_id,
        phase=tool_call.phase,
        phase_id=tool_call.phase_id,
        tool_name=tool_call.tool_name,
        provider_name=tool_call.provider_name,
        provider_call_id=None,
        resource_class=tool_call.resource_class,
        resource_id=tool_call.resource_id,
        status=ExecutionStatus.PENDING,
        input_digest=tool_call.input_digest,
        output_digest=None,
        schema_version=tool_call.schema_version,
        budget_ceiling=tool_call.budget_ceiling,
        budget_before=tool_call.budget_before,
        budget_after=tool_call.budget_before,
        retry_count=retry_count,
        lease_id=tool_call.lease_id,
        idempotent=tool_call.idempotent,
        idempotency_key=tool_call.idempotency_key,
        deadline_at=tool_call.deadline_at,
        created_at=resolved_created_at,
    )


def start_attempt(
    attempt: ToolAttempt,
    *,
    started_at: datetime,
    provider_call_id: str | None = None,
) -> ToolAttempt:
    if not isinstance(attempt, ToolAttempt):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "start_attempt requires a ToolAttempt",
        )
    return attempt.start(
        started_at=started_at,
        provider_call_id=provider_call_id,
    )


def finish_attempt(
    attempt: ToolAttempt,
    terminal: ToolAttemptTerminal,
) -> ToolAttempt:
    if not isinstance(attempt, ToolAttempt) or not isinstance(
        terminal, ToolAttemptTerminal
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "finish_attempt requires a ToolAttempt and ToolAttemptTerminal",
        )
    if attempt.is_terminal:
        raise ContractError(
            ErrorCode.DUPLICATE_TERMINAL,
            "tool attempt already has a terminal state",
            details={"attempt_id": attempt.attempt_id, "status": attempt.status.value},
        )
    if terminal.finished_at < attempt.created_at or (
        attempt.started_at is not None and terminal.finished_at < attempt.started_at
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "attempt terminal timestamp is out of order",
        )
    if (
        attempt.provider_call_id is not None
        and terminal.provider_call_id is not None
        and attempt.provider_call_id != terminal.provider_call_id
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "provider_call_id cannot change at terminal",
        )
    if (
        attempt.resource_id is not None
        and terminal.resource_id is not None
        and attempt.resource_id != terminal.resource_id
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "resource_id cannot change at terminal",
        )
    if (
        attempt.lease_id is not None
        and terminal.lease_id is not None
        and attempt.lease_id != terminal.lease_id
    ):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "lease_id cannot change at terminal",
        )
    return replace(
        attempt,
        status=terminal.status,
        provider_call_id=terminal.provider_call_id or attempt.provider_call_id,
        resource_id=terminal.resource_id or attempt.resource_id,
        output_digest=terminal.output_digest,
        budget_after=terminal.budget_after,
        lease_id=terminal.lease_id or attempt.lease_id,
        finished_at=terminal.finished_at,
        reason_code=terminal.reason_code,
        error_code=terminal.error_code,
    )


AttemptTerminal = ToolAttemptTerminal


__all__ = [
    "ATTEMPT_LIFECYCLE_STATUSES",
    "ATTEMPT_RETRYABLE_STATUSES",
    "ATTEMPT_SCHEMA_VERSION",
    "ATTEMPT_TERMINAL_STATUSES",
    "AttemptTerminal",
    "ToolAttempt",
    "ToolAttemptTerminal",
    "ToolCall",
    "begin_attempt",
    "finish_attempt",
    "start_attempt",
]
