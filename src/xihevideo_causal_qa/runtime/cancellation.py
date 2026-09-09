"""Hierarchical cancellation and bounded resource cleanup.

The token tree models cancellation intent separately from resource cleanup.  A
token remains ``cancelling`` until provider calls, leases, and finalizers have
all reported completion; cancelling a Python task is never treated as proof
that an external resource was released.
"""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from threading import RLock
from typing import Any, Callable, Mapping
from uuid import uuid4

from xihevideo_causal_qa.contracts import freeze_value
from xihevideo_causal_qa.runtime.budget import BudgetAccount, BudgetSnapshot
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


class CancellationPhase(str, Enum):
    ACTIVE = "active"
    CANCEL_REQUESTED = "cancel_requested"
    CANCELLING = "cancelling"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class CancellationState:
    token_id: str
    run_id: str
    phase: CancellationPhase
    reason: str | None
    reason_code: ErrorCode | None
    requested_at: datetime | None
    cancelling_at: datetime | None
    cancelled_at: datetime | None

    @property
    def status(self) -> CancellationPhase:
        return self.phase

    @property
    def is_terminal(self) -> bool:
        return self.phase is CancellationPhase.CANCELLED


@dataclass(frozen=True, slots=True)
class CleanupReport:
    """Result of one bounded cleanup attempt for a cancellation token."""

    attempted_resource_ids: tuple[str, ...]
    released_resource_ids: tuple[str, ...]
    failed_resources: Mapping[str, str]
    unreleased_lease_ids: tuple[str, ...]
    aborted_provider_call_ids: tuple[str, ...]
    completed_at: datetime
    elapsed_ms: float
    complete: bool

    def __post_init__(self) -> None:
        attempted = tuple(self.attempted_resource_ids)
        released = tuple(self.released_resource_ids)
        leases = tuple(self.unreleased_lease_ids)
        if len(attempted) != len(set(attempted)):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "cleanup resource ids must be unique")
        if len(released) != len(set(released)) or not set(released).issubset(attempted):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "cleanup released resources are inconsistent")
        if len(leases) != len(set(leases)):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "cleanup lease ids must be unique")
        if self.completed_at.tzinfo is None:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "cleanup completed_at must be timezone-aware")
        if self.elapsed_ms < 0:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "cleanup elapsed_ms cannot be negative")
        object.__setattr__(self, "attempted_resource_ids", attempted)
        object.__setattr__(self, "released_resource_ids", released)
        object.__setattr__(self, "unreleased_lease_ids", leases)
        object.__setattr__(self, "failed_resources", freeze_value(dict(self.failed_resources)))
        object.__setattr__(self, "aborted_provider_call_ids", tuple(self.aborted_provider_call_ids))

    @property
    def release_latency_ms(self) -> float:
        return self.elapsed_ms

    @property
    def release_confirmed(self) -> bool:
        return self.complete


@dataclass
class _ResourceHandle:
    resource_id: str
    release: Callable[..., Any]
    lease_id: str | None
    released: bool = False


@dataclass
class _ProviderHandle:
    provider_call_id: str
    abort: Callable[..., Any]
    drain: Callable[..., Any] | None
    aborted: bool = False


@dataclass
class _FinalizerHandle:
    finalizer_id: str
    callback: Callable[..., Any]
    completed: bool = False


_REGISTRY_LOCK = RLock()
_ROOT_TOKENS: dict[str, "CancellationToken"] = {}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value.strip()


def _timestamp(name: str, value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be timezone-aware",
            details={"field": name},
        )
    return value


def _reason_code(value: object) -> ErrorCode | None:
    if isinstance(value, ErrorCode):
        return value
    if isinstance(value, str):
        try:
            return ErrorCode(value)
        except ValueError:
            return None
    return None


def _invoke(callback: Callable[..., Any], token: "CancellationToken") -> Any:
    """Invoke zero-argument callbacks and token-aware callbacks consistently."""

    try:
        parameters = tuple(inspect.signature(callback).parameters.values())
    except (TypeError, ValueError):
        parameters = ()
    positional = tuple(
        item
        for item in parameters
        if item.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    if positional:
        return callback(token)
    return callback()


class CancellationToken:
    """A mutable node in a parent/child cancellation tree."""

    def __init__(
        self,
        *,
        run_id: str,
        deadline: datetime,
        budget: Mapping[str, int | float] | BudgetAccount,
        parent: "CancellationToken | None" = None,
        token_id: str | None = None,
        name: str = "run",
        created_at: datetime | None = None,
        _budget_account: BudgetAccount | None = None,
    ) -> None:
        self.run_id = _text("run_id", run_id)
        self.token_id = _text("token_id", token_id or f"cancel-{uuid4().hex}")
        self.name = _text("name", name)
        self.deadline = _timestamp("deadline", deadline)
        self.created_at = _timestamp("created_at", created_at or _now())
        if self.deadline < self.created_at:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "deadline cannot precede token creation")
        self.parent = parent
        if _budget_account is not None:
            self._budget = _budget_account
        elif isinstance(budget, BudgetAccount):
            self._budget = budget
        else:
            self._budget = BudgetAccount(budget)
        self._lock = RLock()
        self._children: list[CancellationToken] = []
        self._resources: dict[str, _ResourceHandle] = {}
        self._providers: dict[str, _ProviderHandle] = {}
        self._finalizers: dict[str, _FinalizerHandle] = {}
        self._phase = CancellationPhase.ACTIVE
        self._reason: str | None = None
        self._reason_code: ErrorCode | None = None
        self._requested_at: datetime | None = None
        self._cancelling_at: datetime | None = None
        self._cancelled_at: datetime | None = None
        self._last_cleanup: CleanupReport | None = None
        if parent is None:
            with _REGISTRY_LOCK:
                _ROOT_TOKENS[self.run_id] = self
        else:
            if parent.run_id != self.run_id:
                raise ContractError(ErrorCode.CONTRACT_INVALID, "child token run_id must match its parent")
            with parent._lock:
                parent._children.append(self)
                inherited = parent._phase is not CancellationPhase.ACTIVE
                if parent._phase is CancellationPhase.CANCELLED:
                    self._phase = CancellationPhase.CANCELLED
                    self._reason = parent._reason
                    self._reason_code = parent._reason_code
                    self._cancelled_at = parent._cancelled_at
                elif inherited:
                    self._phase = CancellationPhase.CANCEL_REQUESTED
                    self._reason = parent._reason
                    self._reason_code = parent._reason_code
                    self._requested_at = parent._requested_at

    @classmethod
    def root(
        cls,
        *,
        run_id: str,
        deadline: datetime,
        budget: Mapping[str, int | float],
        token_id: str | None = None,
        name: str = "run",
        created_at: datetime | None = None,
    ) -> "CancellationToken":
        return cls(
            run_id=run_id,
            deadline=deadline,
            budget=budget,
            token_id=token_id,
            name=name,
            created_at=created_at,
        )

    @property
    def phase(self) -> CancellationPhase:
        with self._lock:
            return self._phase

    @property
    def status(self) -> CancellationPhase:
        return self.phase

    @property
    def children(self) -> tuple["CancellationToken", ...]:
        with self._lock:
            return tuple(self._children)

    @property
    def budget(self) -> BudgetAccount:
        return self._budget

    @property
    def budget_remaining(self) -> Mapping[str, int | float]:
        return self._budget.remaining

    @property
    def budget_consumed(self) -> Mapping[str, int | float]:
        return self._budget.consumed

    @property
    def cancel_reason(self) -> str | None:
        with self._lock:
            return self._reason

    @property
    def reason_code(self) -> ErrorCode | None:
        with self._lock:
            return self._reason_code

    @property
    def is_cancelled(self) -> bool:
        return self.phase is CancellationPhase.CANCELLED

    @property
    def cancel_requested(self) -> bool:
        return self.phase is not CancellationPhase.ACTIVE

    @property
    def last_cleanup(self) -> CleanupReport | None:
        with self._lock:
            return self._last_cleanup

    def state(self) -> CancellationState:
        with self._lock:
            return CancellationState(
                token_id=self.token_id,
                run_id=self.run_id,
                phase=self._phase,
                reason=self._reason,
                reason_code=self._reason_code,
                requested_at=self._requested_at,
                cancelling_at=self._cancelling_at,
                cancelled_at=self._cancelled_at,
            )

    def _request_local(
        self,
        reason: object,
        *,
        reason_code: ErrorCode | None = None,
        now: datetime | None = None,
        propagate: bool = True,
    ) -> CancellationState:
        resolved_now = _timestamp("requested_at", now or _now())
        resolved_reason = _text("reason", reason.value if isinstance(reason, ErrorCode) else reason)
        resolved_code = reason_code or _reason_code(reason)
        with self._lock:
            if self._phase is CancellationPhase.ACTIVE:
                self._phase = CancellationPhase.CANCEL_REQUESTED
                self._reason = resolved_reason
                self._reason_code = resolved_code
                self._requested_at = resolved_now
            children = tuple(self._children) if propagate else ()
            state = self.state()
        for child in children:
            child._request_local(
                resolved_reason,
                reason_code=resolved_code,
                now=resolved_now,
                propagate=True,
            )
        return state

    def request_cancel(
        self,
        reason: str | ErrorCode,
        *,
        reason_code: ErrorCode | None = None,
        now: datetime | None = None,
    ) -> CancellationState:
        return self._request_local(reason, reason_code=reason_code, now=now)

    def _begin_cancelling(self, *, now: datetime | None = None) -> CancellationState:
        resolved_now = _timestamp("cancelling_at", now or _now())
        with self._lock:
            if self._phase is CancellationPhase.ACTIVE:
                self._phase = CancellationPhase.CANCEL_REQUESTED
                self._reason = self._reason or "cleanup_requested"
                self._requested_at = self._requested_at or resolved_now
            if self._phase is CancellationPhase.CANCEL_REQUESTED:
                self._phase = CancellationPhase.CANCELLING
                self._cancelling_at = resolved_now
            return self.state()

    def _mark_cancelled(self, *, now: datetime | None = None) -> CancellationState:
        resolved_now = _timestamp("cancelled_at", now or _now())
        with self._lock:
            if self._phase is CancellationPhase.CANCELLED:
                return self.state()
            if self._phase is not CancellationPhase.CANCELLING:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "a token must be cancelling before it can be marked cancelled",
                )
            self._phase = CancellationPhase.CANCELLED
            self._cancelled_at = resolved_now
            return self.state()

    def check_deadline(self, now: datetime | None = None) -> CancellationState:
        resolved_now = _timestamp("now", now or _now())
        if resolved_now >= self.deadline and self.phase is CancellationPhase.ACTIVE:
            return self.request_cancel(
                ErrorCode.DEADLINE_EXCEEDED,
                reason_code=ErrorCode.DEADLINE_EXCEEDED,
                now=resolved_now,
            )
        return self.state()

    def consume_budget(
        self,
        cost: Mapping[str, int | float],
        *,
        now: datetime | None = None,
    ) -> BudgetSnapshot:
        self.check_deadline(now)
        self.guard_new_work(now=now)
        try:
            snapshot = self._budget.consume(cost)
        except ContractError as exc:
            if exc.code is ErrorCode.BUDGET_EXHAUSTED:
                self.request_cancel(
                    ErrorCode.BUDGET_EXHAUSTED,
                    reason_code=ErrorCode.BUDGET_EXHAUSTED,
                    now=now,
                )
            raise
        if snapshot.remaining and all(value == 0 for value in snapshot.remaining.values()):
            self.request_cancel(
                ErrorCode.BUDGET_EXHAUSTED,
                reason_code=ErrorCode.BUDGET_EXHAUSTED,
                now=now,
            )
        return snapshot

    def guard_new_work(self, *, now: datetime | None = None) -> None:
        self.check_deadline(now)
        with self._lock:
            if self._phase is CancellationPhase.ACTIVE:
                return
            code = self._reason_code or ErrorCode.CANCELLED
            raise ContractError(
                code,
                "new work is forbidden after cancellation was requested",
                details={"run_id": self.run_id, "token_id": self.token_id},
            )

    def register_resource(
        self,
        resource_id: str,
        release: Callable[..., Any],
        *,
        lease_id: str | None = None,
    ) -> None:
        resolved_id = _text("resource_id", resource_id)
        if not callable(release):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "resource release must be callable")
        if lease_id is not None:
            lease_id = _text("lease_id", lease_id)
        with self._lock:
            if resolved_id in self._resources and not self._resources[resolved_id].released:
                raise ContractError(ErrorCode.CAS_CONFLICT, "resource is already registered")
            self._resources[resolved_id] = _ResourceHandle(resolved_id, release, lease_id)

    def register_provider_abort(
        self,
        provider_call_id: str,
        abort: Callable[..., Any],
        *,
        drain: Callable[..., Any] | None = None,
    ) -> None:
        resolved_id = _text("provider_call_id", provider_call_id)
        if not callable(abort) or (drain is not None and not callable(drain)):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "provider abort callbacks must be callable")
        with self._lock:
            self._providers[resolved_id] = _ProviderHandle(resolved_id, abort, drain)

    def register_cleanup_finalizer(
        self,
        finalizer_id: str,
        callback: Callable[..., Any],
    ) -> None:
        resolved_id = _text("finalizer_id", finalizer_id)
        if not callable(callback):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "cleanup finalizer must be callable")
        with self._lock:
            self._finalizers[resolved_id] = _FinalizerHandle(resolved_id, callback)

    def _release(self) -> CleanupReport:
        if self.phase is CancellationPhase.CANCELLED and self.last_cleanup is not None:
            return self.last_cleanup
        self._begin_cancelling()
        started = time.monotonic()
        attempted: list[str] = []
        released: list[str] = []
        failed: dict[str, str] = {}
        unreleased_leases: list[str] = []
        aborted: list[str] = []

        with self._lock:
            providers = tuple(self._providers.values())
            resources = tuple(self._resources.values())
            finalizers = tuple(self._finalizers.values())

        for provider in providers:
            attempted.append(provider.provider_call_id)
            if provider.aborted:
                aborted.append(provider.provider_call_id)
                continue
            success = False
            try:
                success = _invoke(provider.abort, self) is True
            except Exception as exc:  # cleanup must report, not mask, failures
                failed[provider.provider_call_id] = type(exc).__name__
            if not success and provider.drain is not None:
                try:
                    success = _invoke(provider.drain, self) is True
                except Exception as exc:
                    failed[provider.provider_call_id] = type(exc).__name__
            if success:
                provider.aborted = True
                aborted.append(provider.provider_call_id)
                failed.pop(provider.provider_call_id, None)
            else:
                failed.setdefault(
                    provider.provider_call_id,
                    ErrorCode.RESOURCE_RELEASE_INCOMPLETE.value,
                )

        for resource in resources:
            attempted.append(resource.resource_id)
            if resource.released:
                released.append(resource.resource_id)
                continue
            success = False
            try:
                result = _invoke(resource.release, self)
                success = result is not False
            except Exception as exc:
                failed[resource.resource_id] = type(exc).__name__
            if success:
                resource.released = True
                released.append(resource.resource_id)
            else:
                failed.setdefault(resource.resource_id, ErrorCode.RESOURCE_RELEASE_INCOMPLETE.value)
            if not resource.released and resource.lease_id is not None:
                unreleased_leases.append(resource.lease_id)

        for finalizer in finalizers:
            attempted.append(finalizer.finalizer_id)
            if finalizer.completed:
                released.append(finalizer.finalizer_id)
                continue
            try:
                result = _invoke(finalizer.callback, self)
                if result is False:
                    failed[finalizer.finalizer_id] = ErrorCode.CLEANUP_FAILED.value
                else:
                    finalizer.completed = True
                    released.append(finalizer.finalizer_id)
            except Exception as exc:
                failed[finalizer.finalizer_id] = type(exc).__name__

        attempted_tuple = tuple(dict.fromkeys(attempted))
        released_tuple = tuple(dict.fromkeys(released))
        completed_ids = set(released_tuple) | set(aborted)
        complete = not failed and completed_ids == set(attempted_tuple)
        report = CleanupReport(
            attempted_resource_ids=attempted_tuple,
            released_resource_ids=released_tuple,
            failed_resources=failed,
            unreleased_lease_ids=tuple(dict.fromkeys(unreleased_leases)),
            aborted_provider_call_ids=tuple(dict.fromkeys(aborted)),
            completed_at=_now(),
            elapsed_ms=(time.monotonic() - started) * 1000,
            complete=complete,
        )
        with self._lock:
            self._last_cleanup = report
        if complete:
            self._mark_cancelled(now=report.completed_at)
        return report


def make_child_token(
    parent: CancellationToken,
    deadline: datetime,
    budget: Mapping[str, int | float],
    *,
    name: str = "child",
    token_id: str | None = None,
    created_at: datetime | None = None,
) -> CancellationToken:
    if not isinstance(parent, CancellationToken):
        raise ContractError(ErrorCode.CONTRACT_INVALID, "parent must be a CancellationToken")
    resolved_deadline = _timestamp("deadline", deadline)
    if resolved_deadline > parent.deadline:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "child deadline cannot exceed parent deadline",
        )
    if parent.phase is CancellationPhase.CANCELLED:
        raise ContractError(ErrorCode.CANCELLED, "cannot create a child from a cancelled token")
    account = parent.budget.allocate_child(budget)
    resolved_created_at = _timestamp("created_at", created_at or _now())
    if resolved_created_at < parent.created_at:
        raise ContractError(ErrorCode.CONTRACT_INVALID, "child token cannot precede its parent")
    return CancellationToken(
        run_id=parent.run_id,
        deadline=resolved_deadline,
        budget=account,
        parent=parent,
        token_id=token_id,
        name=name,
        created_at=resolved_created_at,
        _budget_account=account,
    )


def request_cancel(
    run_id: str,
    reason: str | ErrorCode,
    *,
    token: CancellationToken | None = None,
    now: datetime | None = None,
) -> CancellationState:
    resolved_run_id = _text("run_id", run_id)
    if token is None:
        with _REGISTRY_LOCK:
            token = _ROOT_TOKENS.get(resolved_run_id)
    if token is None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "no cancellation token is registered for the run",
            details={"run_id": resolved_run_id},
        )
    if token.run_id != resolved_run_id:
        raise ContractError(ErrorCode.CONTRACT_INVALID, "cancellation run_id does not match token")
    return token.request_cancel(reason, now=now)


def release_resources(token: CancellationToken) -> CleanupReport:
    if not isinstance(token, CancellationToken):
        raise ContractError(ErrorCode.CONTRACT_INVALID, "release_resources requires a CancellationToken")
    return token._release()


__all__ = [
    "CancellationPhase",
    "CancellationState",
    "CancellationToken",
    "CleanupReport",
    "make_child_token",
    "release_resources",
    "request_cancel",
]
