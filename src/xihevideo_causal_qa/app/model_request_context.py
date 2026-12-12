"""Query-scoped request budgets and content-free model call metadata.

Copy the current context for each worker submission. A scope never starts a
thread and never accesses a repository or stores request content.
"""
from __future__ import annotations

import math
import time
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from threading import BoundedSemaphore, Event, Lock
from weakref import WeakValueDictionary, ref

from .telemetry import CURRENT_TELEMETRY, MODEL_CALL_ERRORS, MODEL_CALL_TASKS


@dataclass(frozen=True)
class ModelRequestContext:
    deadline: float | None = None
    cancellations: tuple[Event, ...] = ()
    timeout_seconds: float | None = None


CURRENT_MODEL_REQUEST: ContextVar[ModelRequestContext | None] = ContextVar('model_request', default=None)
CURRENT_MODEL_CALL: ContextVar[dict | None] = ContextVar('model_call_metadata', default=None)
_ACTIVE_CALL: ContextVar[dict | None] = ContextVar('active_model_call', default=None)
_LIMITERS: WeakValueDictionary = WeakValueDictionary()
_LIMITER_LOCK = Lock()


def _minimum(*values):
    present = [value for value in values if value is not None]
    return min(present) if present else None


@contextmanager
def model_request_scope(*, deadline: datetime | None = None, cancellation: Event | None = None,
                        timeout_seconds: float | None = None):
    """Bind a monotonic deadline and per-call timeout; nested scopes only tighten.

    Cancellation prevents new work and is checked at I/O boundaries. An active
    socket operation remains bounded by its HTTP timeout, not an instant abort.
    """
    parent = CURRENT_MODEL_REQUEST.get() or ModelRequestContext()
    monotonic_deadline = None
    if deadline is not None:
        if not isinstance(deadline, datetime) or deadline.tzinfo is None or deadline.utcoffset() is None:
            raise ValueError('Model request deadline must be timezone-aware')
        monotonic_deadline = time.monotonic() + (deadline - datetime.now(timezone.utc)).total_seconds()
    if timeout_seconds is not None and (type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
        raise ValueError('Invalid model request timeout')
    cancellations = parent.cancellations
    if cancellation is not None and cancellation not in cancellations:
        cancellations = (*cancellations, cancellation)
    scope = ModelRequestContext(_minimum(parent.deadline, monotonic_deadline), cancellations,
                                _minimum(parent.timeout_seconds, timeout_seconds))
    token = CURRENT_MODEL_REQUEST.set(scope)
    try:
        yield scope
    finally:
        CURRENT_MODEL_REQUEST.reset(token)


def request_deadline(configured_timeout: float) -> float:
    scope = CURRENT_MODEL_REQUEST.get() or ModelRequestContext()
    timeout = _minimum(configured_timeout, scope.timeout_seconds)
    return _minimum(time.monotonic() + timeout, scope.deadline)


def guard_model_request(deadline: float | None = None) -> float | None:
    # Local import keeps the scope independent of the transport implementation.
    from .providers import ProviderError

    scope = CURRENT_MODEL_REQUEST.get() or ModelRequestContext()
    if any(event.is_set() for event in scope.cancellations):
        raise ProviderError('cancelled')
    effective = _minimum(deadline, scope.deadline)
    remaining = None if effective is None else effective - time.monotonic()
    if remaining is not None and remaining <= 0:
        raise ProviderError('timeout', retryable=True)
    return remaining


def shared_network_limiter(max_workers: int) -> BoundedSemaphore:
    """Share transport capacity across clients with the application configuration."""
    with _LIMITER_LOCK:
        limiter = _LIMITERS.get(max_workers)
        if limiter is None:
            limiter = BoundedSemaphore(max_workers)
            _LIMITERS[max_workers] = limiter
        return limiter


@contextmanager
def network_slot(limiter: BoundedSemaphore, deadline: float):
    acquired = False
    try:
        while not acquired:
            remaining = guard_model_request(deadline)
            acquired = limiter.acquire(timeout=min(0.05, remaining))
        guard_model_request(deadline)
        yield
    finally:
        if acquired:
            limiter.release()


def _count(value):
    return min(value, 1_000_000) if type(value) is int and value >= 0 else 0


@contextmanager
def model_call_scope(task: str, *, candidate_count: int = 0, image_count: int = 0, retry_count: int = 0):
    """Supply bounded code metadata explicitly, never derive it from a prompt."""
    metadata = dict(task=task if isinstance(task, str) and task in MODEL_CALL_TASKS else 'other',
                    candidate_count=_count(candidate_count), image_count=_count(image_count),
                    retry_count=_count(retry_count))
    token = CURRENT_MODEL_CALL.set(metadata)
    try:
        yield
    finally:
        CURRENT_MODEL_CALL.reset(token)


def record_http_status(status: int) -> None:
    record = _ACTIVE_CALL.get()
    if record is not None:
        record['http_status'] = status


@dataclass
class _CallReference:
    telemetry: object
    index: int | None = None


class _ModelResponse(str):
    def __new__(cls, value, diagnostic):
        instance = super().__new__(cls, value)
        instance._model_diagnostic = diagnostic
        return instance


class _ModelPayload(dict):
    pass


def carry_model_diagnostics(value, source):
    """Keep a nonserialized reference while preserving str/dict compatibility."""
    if isinstance(source, _CallReference):
        diagnostic = source
    elif isinstance(source, (_ModelResponse, _ModelPayload)):
        diagnostic = source._model_diagnostic
    else:
        return value
    if diagnostic is None:
        return value
    if isinstance(value, str):
        return _ModelResponse(value, diagnostic)
    if isinstance(value, dict):
        payload = _ModelPayload(value)
        payload._model_diagnostic = diagnostic
        return payload
    return value


def annotate_model_validation(value, *, key='response') -> None:
    """Record parse/schema failure without changing its HTTP outcome or timing."""
    if not isinstance(value, (_ModelResponse, _ModelPayload)):
        return
    with suppress(Exception):
        diagnostic = value._model_diagnostic
        telemetry = diagnostic.telemetry()
        if telemetry is not None and diagnostic.index is not None:
            telemetry.annotate_model_validation(diagnostic.index, key=key)


@contextmanager
def model_call_diagnostics(service: str):
    telemetry = CURRENT_TELEMETRY.get()
    diagnostic = _CallReference(ref(telemetry)) if telemetry is not None else None
    default_task = {'embedding': 'embedding', 'asr': 'transcribe'}.get(service, 'chat')
    metadata = CURRENT_MODEL_CALL.get() or dict(task=default_task, candidate_count=0, image_count=0, retry_count=0)
    record = dict(metadata, service=service, elapsed_ms=0.0, error_code=None, http_status=None)
    token = _ACTIVE_CALL.set(record)
    started = time.monotonic()
    try:
        yield diagnostic
    except BaseException as error:
        from .providers import ProviderError

        code = error.code if type(error) is ProviderError else None
        record['error_code'] = code if isinstance(code, str) and code in MODEL_CALL_ERRORS else 'unexpected_error'
        raise
    finally:
        _ACTIVE_CALL.reset(token)
        record['elapsed_ms'] = round(max(0, time.monotonic() - started) * 1000, 3)
        if telemetry is not None:
            with suppress(Exception):
                diagnostic.index = telemetry.record_model_call(record)
