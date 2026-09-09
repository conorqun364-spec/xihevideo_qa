"""Append-only runtime ledger contracts."""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Mapping
from uuid import uuid4

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.query.causal.contracts import CausalPhase
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus


LEDGER_SCHEMA_VERSION = "1.0.0"
LEDGER_TERMINAL_STATUSES = frozenset(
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
LEDGER_LIFECYCLE_STATUSES = frozenset(
    {ExecutionStatus.PENDING, ExecutionStatus.RUNNING, *LEDGER_TERMINAL_STATUSES}
)
LEDGER_LIFECYCLE_TRANSITIONS = {
    None: frozenset({ExecutionStatus.PENDING}),
    ExecutionStatus.PENDING: frozenset(
        {ExecutionStatus.RUNNING, *LEDGER_TERMINAL_STATUSES}
    ),
    ExecutionStatus.RUNNING: LEDGER_TERMINAL_STATUSES,
}


class LedgerSubjectKind(str, Enum):
    RUN = "run"
    PHASE = "phase"
    TOOL_CALL = "tool_call"
    ATTEMPT = "attempt"
    PROVIDER_CALL = "provider_call"
    RESOURCE = "resource"


def validate_ledger_transition(
    previous_status: ExecutionStatus | None,
    next_status: ExecutionStatus,
) -> None:
    resolved_previous = (
        None if previous_status is None else ExecutionStatus(previous_status)
    )
    resolved_next = ExecutionStatus(next_status)
    allowed = LEDGER_LIFECYCLE_TRANSITIONS.get(resolved_previous, frozenset())
    if resolved_next in allowed:
        return
    error_code = (
        ErrorCode.DUPLICATE_TERMINAL
        if resolved_previous in LEDGER_TERMINAL_STATUSES
        and resolved_next in LEDGER_TERMINAL_STATUSES
        else ErrorCode.INVALID_PHASE_TRANSITION
    )
    raise ContractError(
        error_code,
        "ledger lifecycle transition is not allowed",
        details={
            "previous_status": (
                None if resolved_previous is None else resolved_previous.value
            ),
            "next_status": resolved_next.value,
        },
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


@dataclass(frozen=True, slots=True, kw_only=True)
class LedgerEntry:
    entry_id: str
    run_id: str
    subject_kind: LedgerSubjectKind
    subject_id: str
    event_type: str
    status: ExecutionStatus
    input_digest: str
    schema_version: str
    budget_before: Mapping[str, int | float] = field(default_factory=dict)
    budget_after: Mapping[str, int | float] = field(default_factory=dict)
    retry_count: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    sequence_no: int = 0
    phase: CausalPhase | None = None
    phase_id: str | None = None
    tool_name: str | None = None
    tool_call_id: str | None = None
    attempt_id: str | None = None
    provider_name: str | None = None
    provider_call_id: str | None = None
    resource_class: str | None = None
    resource_id: str | None = None
    output_digest: str | None = None
    lease_id: str | None = None
    idempotency_key: str | None = None
    reason_code: str | None = None
    error_code: ErrorCode | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    previous_entry_digest: str | None = None
    entry_digest: str | None = None

    @classmethod
    def create(
        cls,
        *,
        run_id: str,
        subject_kind: LedgerSubjectKind,
        subject_id: str,
        event_type: str,
        status: ExecutionStatus,
        input_digest: str,
        schema_version: str = LEDGER_SCHEMA_VERSION,
        budget_before: Mapping[str, int | float] | None = None,
        budget_after: Mapping[str, int | float] | None = None,
        retry_count: int = 0,
        created_at: datetime | None = None,
        entry_id: str | None = None,
        phase: CausalPhase | None = None,
        phase_id: str | None = None,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
        attempt_id: str | None = None,
        provider_name: str | None = None,
        provider_call_id: str | None = None,
        resource_class: str | None = None,
        resource_id: str | None = None,
        output_digest: str | None = None,
        lease_id: str | None = None,
        idempotency_key: str | None = None,
        reason_code: str | None = None,
        error_code: ErrorCode | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> "LedgerEntry":
        return cls(
            entry_id=entry_id or f"ledger-{uuid4().hex}",
            run_id=run_id,
            subject_kind=subject_kind,
            subject_id=subject_id,
            event_type=event_type,
            status=status,
            input_digest=input_digest,
            schema_version=schema_version,
            budget_before=budget_before or {},
            budget_after=budget_after or {},
            retry_count=retry_count,
            created_at=created_at or datetime.now(timezone.utc),
            phase=phase,
            phase_id=phase_id,
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            attempt_id=attempt_id,
            provider_name=provider_name,
            provider_call_id=provider_call_id,
            resource_class=resource_class,
            resource_id=resource_id,
            output_digest=output_digest,
            lease_id=lease_id,
            idempotency_key=idempotency_key,
            reason_code=reason_code,
            error_code=error_code,
            metadata=metadata or {},
        )

    def __post_init__(self) -> None:
        for name in (
            "entry_id",
            "run_id",
            "subject_id",
            "event_type",
            "input_digest",
            "schema_version",
        ):
            object.__setattr__(self, name, _require_text(name, getattr(self, name)))
        try:
            object.__setattr__(
                self,
                "subject_kind",
                LedgerSubjectKind(self.subject_kind),
            )
            status = ExecutionStatus(self.status)
        except (TypeError, ValueError) as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "ledger entry has an unknown subject or status",
            ) from exc
        if status not in LEDGER_LIFECYCLE_STATUSES:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "ledger entry status is outside the runtime lifecycle",
                details={"status": status.value},
            )
        object.__setattr__(self, "status", status)
        if self.phase is not None:
            try:
                object.__setattr__(self, "phase", CausalPhase(self.phase))
            except (TypeError, ValueError) as exc:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "ledger entry has an unknown causal phase",
                ) from exc
        for name in (
            "phase_id",
            "tool_name",
            "tool_call_id",
            "attempt_id",
            "provider_name",
            "provider_call_id",
            "resource_class",
            "resource_id",
            "output_digest",
            "lease_id",
            "idempotency_key",
            "reason_code",
            "previous_entry_digest",
            "entry_digest",
        ):
            object.__setattr__(
                self,
                name,
                _optional_text(name, getattr(self, name)),
            )
        self._validate_subject_dimensions()
        if self.error_code is not None:
            try:
                object.__setattr__(self, "error_code", ErrorCode(self.error_code))
            except (TypeError, ValueError) as exc:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "ledger entry has an unknown error code",
                ) from exc
        if (
            isinstance(self.sequence_no, bool)
            or not isinstance(self.sequence_no, int)
            or self.sequence_no < 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "ledger sequence_no must be a non-negative integer",
            )
        if (
            isinstance(self.retry_count, bool)
            or not isinstance(self.retry_count, int)
            or self.retry_count < 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "ledger retry_count must be a non-negative integer",
            )
        if not isinstance(self.created_at, datetime) or self.created_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "ledger created_at must be timezone-aware",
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
        if not isinstance(self.metadata, Mapping):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "ledger metadata must be a mapping",
            )
        object.__setattr__(self, "metadata", freeze_value(dict(self.metadata)))
        if self.is_terminal:
            if self.status is ExecutionStatus.SUCCEEDED:
                if self.output_digest is None or self.reason_code is not None:
                    raise ContractError(
                        ErrorCode.CONTRACT_INVALID,
                        "successful ledger terminals require output_digest and no reason",
                    )
            elif self.reason_code is None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "non-success ledger terminals require reason_code",
                )
        if self.sequence_no == 0:
            if self.previous_entry_digest is not None or self.entry_digest is not None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "unpersisted ledger entries cannot carry chain fields",
                )
        else:
            if self.entry_digest is None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "persisted ledger entries require entry_digest",
                )
            if self.entry_digest != sha256_digest(self._digest_payload()):
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "ledger entry digest does not match its contents",
                )

    def _validate_subject_dimensions(self) -> None:
        def reject(message: str) -> None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                message,
                details={
                    "subject_kind": self.subject_kind.value,
                    "subject_id": self.subject_id,
                },
            )

        if (self.phase is None) != (self.phase_id is None):
            reject("ledger phase and phase_id must be provided together")
        if self.tool_call_id is not None and (
            self.phase is None or self.phase_id is None or self.tool_name is None
        ):
            reject("tool_call_id requires phase, phase_id, and tool_name")
        if self.attempt_id is not None and self.tool_call_id is None:
            reject("attempt_id requires tool_call_id")
        if self.provider_call_id is not None and (
            self.provider_name is None or self.attempt_id is None
        ):
            reject("provider_call_id requires provider_name and attempt_id")
        if (self.resource_class is None) != (self.resource_id is None):
            reject("resource_class and resource_id must be provided together")

        if self.subject_kind is LedgerSubjectKind.RUN:
            if self.subject_id != self.run_id:
                reject("run ledger subject_id must equal run_id")
            if any(
                value is not None
                for value in (
                    self.phase,
                    self.phase_id,
                    self.tool_name,
                    self.tool_call_id,
                    self.attempt_id,
                    self.provider_name,
                    self.provider_call_id,
                    self.resource_class,
                    self.resource_id,
                )
            ):
                reject("run ledger entries cannot carry child identity dimensions")
            return

        if self.subject_kind is LedgerSubjectKind.PHASE:
            if self.phase is None or self.phase_id is None:
                reject("phase ledger entries require phase and phase_id")
            if self.subject_id != self.phase_id:
                reject("phase ledger subject_id must equal phase_id")
            if any(
                value is not None
                for value in (
                    self.tool_name,
                    self.tool_call_id,
                    self.attempt_id,
                    self.provider_name,
                    self.provider_call_id,
                    self.resource_class,
                    self.resource_id,
                )
            ):
                reject("phase ledger entries cannot carry child identity dimensions")
            return

        if self.subject_kind is LedgerSubjectKind.TOOL_CALL:
            if any(
                value is None
                for value in (
                    self.phase,
                    self.phase_id,
                    self.tool_name,
                    self.tool_call_id,
                )
            ):
                reject("tool call ledger entries require tool identity dimensions")
            if self.subject_id != self.tool_call_id:
                reject("tool call ledger subject_id must equal tool_call_id")
            if self.attempt_id is not None or self.provider_call_id is not None:
                reject("tool call ledger entries cannot carry attempt/provider IDs")
            return

        if self.subject_kind is LedgerSubjectKind.ATTEMPT:
            if any(
                value is None
                for value in (
                    self.phase,
                    self.phase_id,
                    self.tool_name,
                    self.tool_call_id,
                    self.attempt_id,
                )
            ):
                reject("attempt ledger entries require attempt identity dimensions")
            if self.subject_id != self.attempt_id:
                reject("attempt ledger subject_id must equal attempt_id")
            return

        if self.subject_kind is LedgerSubjectKind.PROVIDER_CALL:
            if any(
                value is None
                for value in (
                    self.phase,
                    self.phase_id,
                    self.tool_name,
                    self.tool_call_id,
                    self.attempt_id,
                    self.provider_name,
                    self.provider_call_id,
                )
            ):
                reject("provider ledger entries require provider identity dimensions")
            if self.subject_id != self.provider_call_id:
                reject("provider ledger subject_id must equal provider_call_id")
            return

        if self.resource_class is None or self.resource_id is None:
            reject("resource ledger entries require resource_class and resource_id")
        if self.subject_id != self.resource_id:
            reject("resource ledger subject_id must equal resource_id")

    @property
    def is_terminal(self) -> bool:
        return self.status in LEDGER_TERMINAL_STATUSES

    def persist(
        self,
        *,
        sequence_no: int,
        previous_entry_digest: str | None,
    ) -> "LedgerEntry":
        if self.sequence_no != 0 or self.entry_digest is not None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "ledger entry was already persisted",
                details={"entry_id": self.entry_id},
            )
        values = {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name != "entry_digest"
        }
        values["sequence_no"] = sequence_no
        values["previous_entry_digest"] = previous_entry_digest
        entry_digest = sha256_digest(values)
        return replace(
            self,
            sequence_no=sequence_no,
            previous_entry_digest=previous_entry_digest,
            entry_digest=entry_digest,
        )

    def _digest_payload(self) -> Mapping[str, Any]:
        return {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name != "entry_digest"
        }


__all__ = [
    "LEDGER_LIFECYCLE_STATUSES",
    "LEDGER_LIFECYCLE_TRANSITIONS",
    "LEDGER_SCHEMA_VERSION",
    "LEDGER_TERMINAL_STATUSES",
    "LedgerEntry",
    "LedgerSubjectKind",
    "validate_ledger_transition",
]
