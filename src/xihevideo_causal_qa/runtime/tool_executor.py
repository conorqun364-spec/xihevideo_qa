"""Durable execution boundary between QueryEngine and the causal facade."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from importlib import import_module
from threading import RLock
from typing import Any, Callable, Mapping

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.query.causal.contracts import (
    CausalPhase,
    GlobalTimeSpan,
    QuerySnapshot,
    resolve_canonical_tool_name,
)
from xihevideo_causal_qa.runtime.artifacts import (
    ModelObservation,
    Observation,
    PROJECTION_SCHEMA_VERSION,
    project_for_model,
    store_observation_with_lease,
)
from xihevideo_causal_qa.runtime.attempts import (
    ATTEMPT_RETRYABLE_STATUSES,
    ATTEMPT_TERMINAL_STATUSES,
    ToolAttempt,
    ToolAttemptTerminal,
    ToolCall,
)
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.runtime.ledger import LedgerEntry, LedgerSubjectKind
from xihevideo_causal_qa.runtime.run import AgentRun
from xihevideo_causal_qa.services.revision_contracts import (
    ScopeContext,
    validate_revision_scope,
)
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactKind, ArtifactRef
from xihevideo_causal_qa.tools.causal.invocation_contracts import (
    FACADE_INVOCATION_SCHEMA_VERSION,
    FacadeInvocationOutcome,
    FacadeInvocationRequest,
)


Clock = Callable[[], datetime]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _text(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )
    return value.strip()


def _aware(name: str, value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be timezone-aware",
            details={"field": name},
        )
    return value


def _json_shape(value: Any) -> Any:
    """Convert typed provider values into an artifact-serializable shape."""

    if isinstance(value, Enum):
        return value.value
    if isinstance(value, datetime):
        return value.isoformat()
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _json_shape(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _json_shape(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_shape(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_json_shape(item) for item in sorted(value, key=lambda item: str(item))]
    return value


def _refs(value: object, default: tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value.strip() else default
    if value is None:
        return default
    try:
        result = tuple(str(item) for item in value)  # type: ignore[arg-type]
    except TypeError:
        return default
    result = tuple(item for item in result if item.strip())
    return result or default


def _coverage_gaps(payload: Mapping[str, Any]) -> tuple[str, ...]:
    coverage = payload.get("coverage")
    if isinstance(coverage, Mapping):
        return _refs(coverage.get("gaps"), ())
    return _refs(payload.get("coverage_gaps"), ())


@dataclass(frozen=True, slots=True)
class _ToolMetadata:
    canonical_name: str
    input_schema_version: str
    output_schema_version: str
    resource_class: str
    allowed_phases: tuple[CausalPhase, ...]
    projection_version: str
    idempotent: bool


_FALLBACK_METADATA: Mapping[str, _ToolMetadata] = {
    "locate_video_candidates": _ToolMetadata(
        "locate_video_candidates",
        "localization-request-v1",
        "localization-result-v1",
        "model",
        (CausalPhase.ANCHOR_LOCALIZE,),
        PROJECTION_SCHEMA_VERSION,
        True,
    ),
    "search_video_embeddings": _ToolMetadata(
        "search_video_embeddings",
        "embedding-search-request-v1",
        "candidate-search-result-v1",
        "vector",
        (CausalPhase.EMBEDDING_DECISION,),
        PROJECTION_SCHEMA_VERSION,
        True,
    ),
    "expand_similar_occurrences": _ToolMetadata(
        "expand_similar_occurrences",
        "embedding-expansion-request-v1",
        "candidate-search-result-v1",
        "vector",
        (CausalPhase.EMBEDDING_DECISION, CausalPhase.EXPAND_SIMILAR_OCCURRENCES),
        PROJECTION_SCHEMA_VERSION,
        True,
    ),
    "verify_video_candidate": _ToolMetadata(
        "verify_video_candidate",
        "candidate-verification-request-v1",
        "verification-aggregate-v1",
        "model",
        (CausalPhase.ANCHOR_CONFIRM,),
        PROJECTION_SCHEMA_VERSION,
        True,
    ),
    "refine_span_boundary": _ToolMetadata(
        "refine_span_boundary",
        "boundary-request-v1",
        "boundary-refinement-v1",
        "model",
        (CausalPhase.BOUNDARY_REFINE,),
        PROJECTION_SCHEMA_VERSION,
        True,
    ),
    "retrieve_causal_evidence": _ToolMetadata(
        "retrieve_causal_evidence",
        "causal-evidence-request-v1",
        "causal-evidence-packet-v1",
        "model",
        (CausalPhase.EVIDENCE_ASSEMBLE,),
        PROJECTION_SCHEMA_VERSION,
        True,
    ),
    "search_temporal_evidence": _ToolMetadata(
        "search_temporal_evidence",
        "temporal-evidence-request-v1",
        "temporal-evidence-result-v1",
        "io",
        (CausalPhase.TEMPORAL_EXPAND, CausalPhase.EVIDENCE_ASSEMBLE),
        PROJECTION_SCHEMA_VERSION,
        True,
    ),
    "check_causal_sufficiency": _ToolMetadata(
        "check_causal_sufficiency",
        "causal-evidence-packet-v1",
        "sufficiency-proposal-v1",
        "cpu",
        (CausalPhase.SUFFICIENCY_DECISION, CausalPhase.SUFFICIENCY_DECISION_ONCE),
        PROJECTION_SCHEMA_VERSION,
        False,
    ),
}


def _metadata_for(name_or_alias: str) -> _ToolMetadata:
    """Read the Phase 1 registry when present, with a narrow branch fallback."""

    try:
        module = import_module("xihevideo_causal_qa.tools.causal.tool_specs")
        ref = module.resolve_canonical_tool(name_or_alias)
        spec = ref.spec
        resource = getattr(spec.resource_class, "value", spec.resource_class)
        retry_policy = getattr(spec.retry_policy, "value", spec.retry_policy)
        projection = getattr(spec, "projection_version", PROJECTION_SCHEMA_VERSION)
        if projection not in {PROJECTION_SCHEMA_VERSION, "1.0.0"}:
            projection = PROJECTION_SCHEMA_VERSION
        return _ToolMetadata(
            canonical_name=spec.canonical_name,
            input_schema_version=spec.input_schema_version,
            output_schema_version=spec.output_schema_version,
            resource_class=str(resource),
            allowed_phases=tuple(CausalPhase(item) for item in spec.allowed_phases),
            projection_version=projection,
            idempotent=str(retry_policy) != "never",
        )
    except ModuleNotFoundError:
        pass
    except ImportError:
        pass

    canonical = resolve_canonical_tool_name(name_or_alias)
    return _FALLBACK_METADATA[canonical]


def _status_for_error(error_code: ErrorCode) -> ExecutionStatus:
    if error_code in {
        ErrorCode.PROVIDER_UNAVAILABLE,
        ErrorCode.LOCALIZATION_UNAVAILABLE,
        ErrorCode.INDEX_NOT_READY,
    }:
        return ExecutionStatus.FAILED_RETRYABLE
    if error_code is ErrorCode.DEADLINE_EXCEEDED:
        return ExecutionStatus.DEADLINE_EXCEEDED
    if error_code is ErrorCode.CANCELLED:
        return ExecutionStatus.CANCELLED
    if error_code is ErrorCode.BUDGET_EXHAUSTED:
        return ExecutionStatus.BUDGET_EXHAUSTED
    return ExecutionStatus.FAILED_TERMINAL


def _attempt_status(status: ExecutionStatus) -> ExecutionStatus:
    resolved = ExecutionStatus(status)
    if resolved in ATTEMPT_TERMINAL_STATUSES:
        return resolved
    if resolved is ExecutionStatus.PARTIAL:
        return ExecutionStatus.FAILED_TERMINAL
    if resolved is ExecutionStatus.NOT_INDEXED:
        return ExecutionStatus.FAILED_RETRYABLE
    return ExecutionStatus.FAILED_TERMINAL


def _error_for_status(status: ExecutionStatus) -> ErrorCode:
    return {
        ExecutionStatus.PROVIDER_UNAVAILABLE: ErrorCode.PROVIDER_UNAVAILABLE,
        ExecutionStatus.FAILED_RETRYABLE: ErrorCode.PROVIDER_UNAVAILABLE,
        ExecutionStatus.NOT_INDEXED: ErrorCode.INDEX_NOT_READY,
        ExecutionStatus.DEADLINE_EXCEEDED: ErrorCode.DEADLINE_EXCEEDED,
        ExecutionStatus.CANCELLED: ErrorCode.CANCELLED,
        ExecutionStatus.BUDGET_EXHAUSTED: ErrorCode.BUDGET_EXHAUSTED,
        ExecutionStatus.ORPHANED: ErrorCode.ORPHANED,
    }.get(status, ErrorCode.CONTRACT_INVALID)


def _scope_candidate(value: object) -> ScopeContext | None:
    if isinstance(value, ScopeContext):
        return value
    if isinstance(value, Mapping):
        required = {
            "tenant_id",
            "organization_id",
            "video_id",
            "source_checksum",
            "revision_id",
            "timeline_version",
        }
        if required.issubset(value):
            try:
                return ScopeContext(
                    tenant_id=str(value["tenant_id"]),
                    organization_id=str(value["organization_id"]),
                    video_id=str(value["video_id"]),
                    source_checksum=str(value["source_checksum"]),
                    revision_id=str(value["revision_id"]),
                    timeline_version=str(value["timeline_version"]),
                    provenance=_refs(value.get("provenance"), ("runtime:scope",)),
                )
            except (ContractError, TypeError, ValueError):
                return None
    return None


def _iter_nested_scopes(value: object):
    if isinstance(value, Mapping):
        for key, item in value.items():
            if str(key).lower() in {"scope", "scope_context", "revision_scope"}:
                candidate = _scope_candidate(item)
                if candidate is not None:
                    yield candidate
            yield from _iter_nested_scopes(item)
    elif isinstance(value, (tuple, list, set, frozenset)):
        for item in value:
            yield from _iter_nested_scopes(item)


@dataclass(frozen=True, slots=True)
class ToolExecutionResult:
    ledger_entry: LedgerEntry
    model_observation: ModelObservation
    attempt: ToolAttempt
    tool_call: ToolCall

    def __post_init__(self) -> None:
        if not isinstance(self.ledger_entry, LedgerEntry):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "tool results require a ledger entry")
        if not isinstance(self.model_observation, ModelObservation):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "tool results require a model observation")
        if not isinstance(self.attempt, ToolAttempt) or not self.attempt.is_terminal:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "tool results require a terminal attempt")
        if not isinstance(self.tool_call, ToolCall):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "tool results require a tool call")
        if self.ledger_entry.subject_kind is not LedgerSubjectKind.ATTEMPT:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "tool result ledger must describe its attempt")
        if self.ledger_entry.subject_id != self.attempt.attempt_id:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "tool result ledger and attempt identity differ")

    @property
    def artifact_ref(self):
        return self.model_observation.artifact_ref

    def __iter__(self):
        yield self.ledger_entry
        yield self.model_observation


class ToolExecutor:
    """Execute exactly one causal facade operation under runtime accounting."""

    def __init__(
        self,
        repository: Any,
        facade_invoker: Any,
        *,
        artifact_store: Any,
        snapshot: QuerySnapshot | None = None,
        trace_id: str | None = None,
        clock: Clock = _utc_now,
        provider_name: str | None = None,
        max_retries: int = 1,
    ) -> None:
        if not hasattr(repository, "begin_attempt") or not hasattr(repository, "finish_attempt"):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "ToolExecutor requires a runtime repository")
        if not callable(getattr(facade_invoker, "invoke", None)):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "ToolExecutor requires a FacadeInvoker")
        if artifact_store is None:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "ToolExecutor requires an artifact store")
        if snapshot is not None and not isinstance(snapshot, QuerySnapshot):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "snapshot must be a QuerySnapshot")
        if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "max_retries must be a non-negative integer")
        self.repository = repository
        self.facade_invoker = facade_invoker
        self.artifact_store = artifact_store
        self.snapshot = snapshot
        self.trace_id = trace_id
        self.clock = clock
        self.provider_name = _text("provider_name", provider_name or getattr(facade_invoker, "provider_name", "causal-facade"))
        self.max_retries = max_retries
        self._lock = RLock()

    def execute(
        self,
        *,
        run_id: str,
        phase: CausalPhase,
        phase_id: str,
        tool_name: str,
        input_payload: Mapping[str, Any],
        trace_id: str | None = None,
        idempotency_key: str | None = None,
        budget_ceiling: Mapping[str, int | float] | None = None,
        resource_class: str | None = None,
        resource_id: str | None = None,
        lease_id: str | None = None,
        projection_budget: Mapping[str, Any] | None = None,
        cancellation_token: Any | None = None,
    ) -> ToolExecutionResult:
        with self._lock:
            return self._execute_locked(
                run_id=run_id,
                phase=phase,
                phase_id=phase_id,
                tool_name=tool_name,
                input_payload=input_payload,
                trace_id=trace_id,
                idempotency_key=idempotency_key,
                budget_ceiling=budget_ceiling,
                resource_class=resource_class,
                resource_id=resource_id,
                lease_id=lease_id,
                projection_budget=projection_budget,
                cancellation_token=cancellation_token,
            )

    execute_tool = execute

    def replay_if_complete(
        self,
        *,
        run_id: str,
        tool_name: str,
        input_payload: Mapping[str, Any],
        idempotency_key: str | None,
    ) -> ToolExecutionResult | None:
        """Restore a completed idempotent call without touching the provider."""

        with self._lock:
            snapshot = self._snapshot_for(run_id)
            metadata = _metadata_for(tool_name)
            digest = sha256_digest(input_payload)
            key = idempotency_key or self._derived_idempotency_key(
                run_id,
                metadata.canonical_name,
                CausalPhase.INTENT_READY,
                digest,
                snapshot,
            )
            attempts = [
                item
                for item in self.repository.list_attempts(run_id=run_id)
                if item.idempotency_key == key
                and item.tool_name == metadata.canonical_name
                and item.input_digest == digest
            ]
            if not attempts:
                return None
            latest = max(attempts, key=lambda item: (item.retry_count, item.created_at))
            if latest.status in ATTEMPT_RETRYABLE_STATUSES:
                return None
            return self._restore_terminal(run_id, latest, snapshot)

    def record_rejection(
        self,
        *,
        run_id: str,
        phase: CausalPhase,
        phase_id: str,
        tool_name: str,
        input_payload: Mapping[str, Any],
        error_code: ErrorCode,
        reason_code: str | None = None,
        trace_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> LedgerEntry:
        """Persist a pre-provider rejection with a complete lifecycle."""

        with self._lock:
            snapshot = self._snapshot_for(run_id)
            try:
                metadata = _metadata_for(tool_name)
                canonical_name = metadata.canonical_name
            except ContractError:
                canonical_name = _text("tool_name", tool_name)
                metadata = _FALLBACK_METADATA.get(canonical_name, _ToolMetadata(
                    canonical_name,
                    "runtime-input-v1",
                    "runtime-output-v1",
                    "cpu",
                    tuple(CausalPhase),
                    PROJECTION_SCHEMA_VERSION,
                    False,
                ))
            key = None
            if metadata.idempotent:
                key = idempotency_key or self._derived_idempotency_key(
                    run_id,
                    canonical_name,
                    CausalPhase(phase),
                    sha256_digest(input_payload),
                    snapshot,
                )
            call, attempt = self._begin_call(
                run_id=run_id,
                phase=CausalPhase(phase),
                phase_id=phase_id,
                tool_name=canonical_name,
                input_payload=input_payload,
                metadata=metadata,
                trace_id=trace_id,
                idempotency_key=key,
                budget_ceiling=None,
                resource_class=None,
                resource_id=None,
                lease_id=None,
            )
            if attempt.is_terminal:
                return self._terminal_ledger(attempt.run_id, attempt.attempt_id)
            finished_at = max(self._now(), attempt.created_at)
            terminal = ToolAttemptTerminal(
                status=ExecutionStatus.FAILED_TERMINAL,
                output_digest=None,
                budget_after=attempt.budget_before,
                reason_code=reason_code or error_code.value,
                error_code=ErrorCode(error_code),
                provider_call_id=None,
                resource_id=attempt.resource_id,
                lease_id=attempt.lease_id,
                finished_at=finished_at,
            )
            completed = self.repository.finish_attempt(attempt.attempt_id, terminal)
            return self._terminal_ledger(completed.run_id, completed.attempt_id)

    def _execute_locked(self, **values: Any) -> ToolExecutionResult:
        run_id = _text("run_id", values["run_id"])
        phase = CausalPhase(values["phase"])
        phase_id = _text("phase_id", values["phase_id"])
        raw_tool_name = _text("tool_name", values["tool_name"])
        input_payload = values["input_payload"]
        if not isinstance(input_payload, Mapping):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "input_payload must be a mapping")
        run = self.repository.get_run(run_id)
        snapshot = self._snapshot_for(run_id)
        trace_id = values.get("trace_id") or self.trace_id or run.trace_id
        if trace_id != run.trace_id:
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "facade execution trace_id must match its AgentRun",
                details={"run_id": run_id, "trace_id": trace_id},
            )
        validate_revision_scope(snapshot.scope, snapshot.scope)
        for candidate in _iter_nested_scopes(input_payload):
            validate_revision_scope(snapshot.scope, candidate)

        metadata = _metadata_for(raw_tool_name)
        if phase not in metadata.allowed_phases:
            raise ContractError(
                ErrorCode.INVALID_PHASE_TRANSITION,
                "tool phase is not allowed by the canonical tool specification",
                details={"tool_name": metadata.canonical_name, "phase": phase.value},
            )
        digest = sha256_digest(input_payload)
        requested_key = values.get("idempotency_key")
        key = requested_key or self._derived_idempotency_key(
            run_id,
            metadata.canonical_name,
            phase,
            digest,
            snapshot,
        )

        restored = self._find_existing(
            run_id=run_id,
            canonical_name=metadata.canonical_name,
            input_digest=digest,
            idempotency_key=key,
            snapshot=snapshot,
        )
        if restored is not None:
            return restored

        cancellation_token = values.get("cancellation_token")
        if cancellation_token is not None:
            cancellation_token.guard_new_work(now=self._now())
        if run.deadline_at is not None and self._now() >= run.deadline_at:
            raise ContractError(
                ErrorCode.DEADLINE_EXCEEDED,
                "tool execution deadline has elapsed",
                details={"run_id": run_id},
            )

        call, attempt = self._begin_call(
            run_id=run_id,
            phase=phase,
            phase_id=phase_id,
            tool_name=metadata.canonical_name,
            input_payload=input_payload,
            metadata=metadata,
            trace_id=trace_id,
            idempotency_key=key,
            budget_ceiling=values.get("budget_ceiling"),
            resource_class=values.get("resource_class"),
            resource_id=values.get("resource_id"),
            lease_id=values.get("lease_id"),
        )

        while True:
            provider_call_id = self._provider_call_id(attempt)
            started = self.repository.start_attempt(
                attempt.attempt_id,
                provider_call_id=provider_call_id,
            )
            request = FacadeInvocationRequest.create(
                run_id=run_id,
                trace_id=trace_id,
                attempt_id=started.attempt_id,
                canonical_tool_name=metadata.canonical_name,
                phase=phase,
                query_snapshot_id=snapshot.query_snapshot_id,
                scope=snapshot.scope,
                input_payload=input_payload,
                input_schema_version=metadata.input_schema_version,
                output_schema_version=metadata.output_schema_version,
                provenance=(
                    f"runtime:tool-executor:{metadata.canonical_name}",
                    f"query_snapshot:{snapshot.query_snapshot_id}",
                ),
            )
            outcome = self._invoke_facade(request)
            if cancellation_token is not None and cancellation_token.cancel_requested:
                outcome = self._synthetic_outcome(
                    request,
                    status=ExecutionStatus.CANCELLED,
                    error_code=ErrorCode.CANCELLED,
                    reason_code="cancel_requested",
                )
            elif run.deadline_at is not None and self._now() >= run.deadline_at:
                outcome = self._synthetic_outcome(
                    request,
                    status=ExecutionStatus.DEADLINE_EXCEEDED,
                    error_code=ErrorCode.DEADLINE_EXCEEDED,
                    reason_code="deadline_exceeded",
                )

            try:
                observation, stored_ref, projected = self._materialize_observation(
                    outcome=outcome,
                    run=run,
                    snapshot=snapshot,
                    phase=phase,
                    phase_id=phase_id,
                    attempt=started,
                    tool_call=call,
                    projection_budget=values.get("projection_budget"),
                    projection_version=metadata.projection_version,
                )
                terminal_status = _attempt_status(outcome.status)
                terminal_error = None if terminal_status is ExecutionStatus.SUCCEEDED else (
                    outcome.error_code or _error_for_status(outcome.status)
                )
                terminal = ToolAttemptTerminal(
                    status=terminal_status,
                    output_digest=stored_ref.artifact_ref.content_digest,
                    budget_after=self._budget_after(started.budget_before),
                    reason_code=None if terminal_error is None else terminal_error.value,
                    error_code=terminal_error,
                    provider_call_id=started.provider_call_id,
                    resource_id=started.resource_id,
                    lease_id=started.lease_id,
                    finished_at=max(
                        self._now(),
                        started.created_at,
                        started.started_at or started.created_at,
                        outcome.completed_at,
                    ),
                )
            except ContractError as exc:
                terminal = ToolAttemptTerminal(
                    status=ExecutionStatus.FAILED_TERMINAL,
                    output_digest=None,
                    budget_after=self._budget_after(started.budget_before),
                    reason_code=exc.code.value,
                    error_code=exc.code,
                    provider_call_id=started.provider_call_id,
                    resource_id=started.resource_id,
                    lease_id=started.lease_id,
                    finished_at=max(self._now(), started.created_at, started.started_at or started.created_at),
                )
                self.repository.finish_attempt(started.attempt_id, terminal)
                raise

            completed = self.repository.finish_attempt(started.attempt_id, terminal)
            if (
                completed.status in ATTEMPT_RETRYABLE_STATUSES
                and completed.idempotent
                and completed.retry_count < self.max_retries
            ):
                attempt = self.repository.begin_attempt(call)
                call = self.repository.get_tool_call(attempt.tool_call_id)
                continue

            final_ledger = self._terminal_ledger(completed.run_id, completed.attempt_id)
            if stored_ref is None or projected is None:
                raise ContractError(ErrorCode.REPLAY_INCOMPLETE, "tool observation projection is unavailable")
            if outcome.status is not ExecutionStatus.SUCCEEDED:
                projected = replace(
                    projected,
                    status=outcome.status,
                    error_code=outcome.error_code or _error_for_status(outcome.status),
                )
            return ToolExecutionResult(
                ledger_entry=final_ledger,
                model_observation=projected,
                attempt=completed,
                tool_call=self.repository.get_tool_call(completed.tool_call_id),
            )

    def _invoke_facade(self, request: FacadeInvocationRequest) -> FacadeInvocationOutcome:
        try:
            outcome = self.facade_invoker.invoke(request)
        except ContractError as exc:
            return self._synthetic_outcome(
                request,
                status=_status_for_error(exc.code),
                error_code=exc.code,
                reason_code=exc.code.value,
            )
        except Exception:
            return self._synthetic_outcome(
                request,
                status=ExecutionStatus.FAILED_RETRYABLE,
                error_code=ErrorCode.PROVIDER_UNAVAILABLE,
                reason_code="provider_transport_failed",
            )
        if not isinstance(outcome, FacadeInvocationOutcome):
            return self._synthetic_outcome(
                request,
                status=ExecutionStatus.FAILED_TERMINAL,
                error_code=ErrorCode.CONTRACT_INVALID,
                reason_code="facade_outcome_type_invalid",
            )
        if outcome.invocation_id != request.invocation_id or outcome.attempt_id != request.attempt_id:
            return self._synthetic_outcome(
                request,
                status=ExecutionStatus.FAILED_TERMINAL,
                error_code=ErrorCode.CONTRACT_INVALID,
                reason_code="facade_outcome_identity_mismatch",
            )
        return outcome

    def _synthetic_outcome(
        self,
        request: FacadeInvocationRequest,
        *,
        status: ExecutionStatus,
        error_code: ErrorCode,
        reason_code: str,
    ) -> FacadeInvocationOutcome:
        started = self._now()
        completed = max(started, _aware("completed_at", started))
        payload = {
            "status": ExecutionStatus(status).value,
            "coverage": {"complete": False, "gaps": (reason_code,)},
            "provenance": ("runtime:tool-executor",),
            "source_refs": (f"runtime:{reason_code}",),
            "technical_error": {
                "error_code": error_code.value,
                "reason_code": reason_code,
            },
        }
        return FacadeInvocationOutcome.create(
            invocation_id=request.invocation_id,
            attempt_id=request.attempt_id,
            status=ExecutionStatus(status),
            observation=payload,
            error_code=error_code,
            started_at=started,
            completed_at=completed,
            provenance=("runtime:tool-executor",),
        )

    def _materialize_observation(
        self,
        *,
        outcome: FacadeInvocationOutcome,
        run: AgentRun,
        snapshot: QuerySnapshot,
        phase: CausalPhase,
        phase_id: str,
        attempt: ToolAttempt,
        tool_call: ToolCall,
        projection_budget: Mapping[str, Any] | None,
        projection_version: str,
    ) -> tuple[Observation, Any, ModelObservation]:
        payload = _json_shape(dict(outcome.observation))
        if not isinstance(payload, Mapping):
            raise ContractError(ErrorCode.OBSERVATION_INVALID, "facade observation must be a mapping")
        payload = dict(payload)
        payload.setdefault("status", outcome.status.value)
        payload.setdefault("query_snapshot_id", snapshot.query_snapshot_id)
        payload.setdefault("scope", _json_shape(snapshot.scope))
        source_refs = _refs(payload.get("source_refs"), (f"facade:{tool_call.tool_name}",))
        provenance = _refs(payload.get("provenance"), outcome.provenance)
        created_at = max(
            self._now(),
            attempt.created_at,
            attempt.started_at or attempt.created_at,
            outcome.completed_at,
        )
        observation = Observation.create(
            observation_id=f"observation-{sha256_digest({'attempt_id': attempt.attempt_id, 'payload': payload}).split(':', 1)[1][:24]}",
            run_id=run.run_id,
            trace_id=run.trace_id,
            scope=snapshot.scope,
            phase=phase,
            phase_id=phase_id,
            tool_call_id=tool_call.tool_call_id,
            attempt_id=attempt.attempt_id,
            payload=payload,
            source_refs=source_refs,
            provenance=provenance,
            coverage_gaps=_coverage_gaps(payload),
            error_code=outcome.error_code,
            created_at=created_at,
        )
        stored = store_observation_with_lease(observation, self.artifact_store)
        self.repository.append_observation_artifact(stored)
        projected = project_for_model(
            stored.artifact_ref,
            projection_version,
            {} if projection_budget is None else projection_budget,
            artifact_store=self.artifact_store,
        )
        return observation, stored, projected

    def _begin_call(self, **values: Any) -> tuple[ToolCall, ToolAttempt]:
        run = self.repository.get_run(values["run_id"])
        snapshot = self._snapshot_for(run.run_id)
        metadata: _ToolMetadata = values["metadata"]
        input_payload = values["input_payload"]
        input_digest = sha256_digest(input_payload)
        remaining = self._remaining_budget(run)
        if "tool_calls" in remaining and remaining["tool_calls"] < 1:
            raise ContractError(
                ErrorCode.BUDGET_EXHAUSTED,
                "runtime tool-call budget is exhausted",
                details={"run_id": run.run_id},
            )
        ceiling = remaining if values.get("budget_ceiling") is None else dict(values["budget_ceiling"])
        if set(ceiling) != set(remaining):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "tool budget keys must match the run budget")
        if any(ceiling[key] > remaining[key] for key in remaining):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "tool budget ceiling exceeds remaining run budget")
        created_at = max(self._now(), run.created_at)
        resolved_resource_class = values.get("resource_class") or metadata.resource_class
        resolved_resource_id = values.get("resource_id")
        if resolved_resource_id is None and resolved_resource_class is not None:
            resolved_resource_id = (
                f"runtime-resource:{run.run_id}:{resolved_resource_class}"
            )
        phase = CausalPhase(values["phase"])
        phase_id = _text("phase_id", values["phase_id"])
        idempotency_key = values.get("idempotency_key")
        retry_call = self._retryable_tool_call(
            run_id=run.run_id,
            phase=phase,
            phase_id=phase_id,
            tool_name=metadata.canonical_name,
            input_digest=input_digest,
            idempotency_key=idempotency_key,
            resource_class=resolved_resource_class,
            resource_id=resolved_resource_id,
            lease_id=values.get("lease_id"),
            budget_ceiling=values.get("budget_ceiling"),
        )
        if retry_call is not None:
            call = retry_call
        else:
            call = ToolCall.create(
                run_id=run.run_id,
                phase=phase,
                phase_id=phase_id,
                tool_name=metadata.canonical_name,
                provider_name=self.provider_name,
                resource_class=resolved_resource_class,
                resource_id=resolved_resource_id,
                input_digest=input_digest,
                schema_version="tool-call-v1",
                budget_ceiling=ceiling,
                budget_before=remaining,
                lease_id=values.get("lease_id"),
                idempotent=metadata.idempotent,
                idempotency_key=idempotency_key,
                deadline_at=run.deadline_at,
                created_at=created_at,
            )
        attempt = self.repository.begin_attempt(call)
        return self.repository.get_tool_call(attempt.tool_call_id), attempt

    def _retryable_tool_call(
        self,
        *,
        run_id: str,
        phase: CausalPhase,
        phase_id: str,
        tool_name: str,
        input_digest: str,
        idempotency_key: str | None,
        resource_class: str | None,
        resource_id: str | None,
        lease_id: str | None,
        budget_ceiling: Mapping[str, int | float] | None,
    ) -> ToolCall | None:
        if idempotency_key is None:
            return None
        attempts = [
            item
            for item in self.repository.list_attempts(run_id=run_id)
            if item.idempotency_key == idempotency_key
        ]
        if not attempts:
            return None
        if any(
            item.tool_name != tool_name or item.input_digest != input_digest
            for item in attempts
        ):
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "idempotency key aliases different immutable tool input",
                details={"idempotency_key": idempotency_key},
            )
        latest = max(attempts, key=lambda item: (item.retry_count, item.created_at))
        if latest.status not in ATTEMPT_RETRYABLE_STATUSES:
            return None
        call = self.repository.get_tool_call(latest.tool_call_id)
        if (
            call.run_id != run_id
            or call.phase is not phase
            or call.phase_id != phase_id
            or call.tool_name != tool_name
            or call.input_digest != input_digest
            or call.resource_class != resource_class
            or call.resource_id != resource_id
            or call.lease_id != lease_id
            or call.idempotency_key != idempotency_key
        ):
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "idempotency key aliases a different immutable tool call",
                details={"idempotency_key": idempotency_key},
            )
        if budget_ceiling is not None and dict(budget_ceiling) != dict(call.budget_ceiling):
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "retry cannot change the immutable tool budget ceiling",
                details={"idempotency_key": idempotency_key},
            )
        return replace(
            call,
            status=ExecutionStatus.PENDING,
            output_digest=None,
            started_at=None,
            finished_at=None,
            reason_code=None,
            error_code=None,
        )

    def _find_existing(
        self,
        *,
        run_id: str,
        canonical_name: str,
        input_digest: str,
        idempotency_key: str,
        snapshot: QuerySnapshot,
    ) -> ToolExecutionResult | None:
        attempts = [
            item
            for item in self.repository.list_attempts(run_id=run_id)
            if item.idempotency_key == idempotency_key
        ]
        if not attempts:
            return None
        if any(item.tool_name != canonical_name or item.input_digest != input_digest for item in attempts):
            raise ContractError(
                ErrorCode.CAS_CONFLICT,
                "idempotency key aliases different immutable tool input",
                details={"idempotency_key": idempotency_key},
            )
        latest = max(attempts, key=lambda item: (item.retry_count, item.created_at))
        if latest.status in ATTEMPT_RETRYABLE_STATUSES:
            return None
        return self._restore_terminal(run_id, latest, snapshot)

    def _restore_terminal(
        self,
        run_id: str,
        attempt: ToolAttempt,
        snapshot: QuerySnapshot,
    ) -> ToolExecutionResult:
        if not attempt.is_terminal:
            raise ContractError(ErrorCode.CAS_CONFLICT, "cannot restore a non-terminal attempt")
        call = self.repository.get_tool_call(attempt.tool_call_id)
        rows = [
            row
            for row in self.repository.list_observation_artifact_refs(run_id=run_id)
            if row["attempt_id"] == attempt.attempt_id
        ]
        if not rows:
            raise ContractError(
                attempt.error_code or ErrorCode.REPLAY_INCOMPLETE,
                "completed tool attempt has no observation artifact reference",
                details={"attempt_id": attempt.attempt_id},
            )
        row = rows[-1]
        reference = self._artifact_ref_from_row(row, snapshot.scope)
        projected = project_for_model(
            reference,
            row["projection_version"] or PROJECTION_SCHEMA_VERSION,
            {},
            artifact_store=self.artifact_store,
        )
        if attempt.status is not ExecutionStatus.SUCCEEDED:
            projected = replace(
                projected,
                status=attempt.status,
                error_code=attempt.error_code,
            )
        return ToolExecutionResult(
            ledger_entry=self._terminal_ledger(run_id, attempt.attempt_id),
            model_observation=projected,
            attempt=attempt,
            tool_call=call,
        )

    def _terminal_ledger(self, run_id: str, attempt_id: str) -> LedgerEntry:
        entries = self.repository.list_ledger(
            run_id=run_id,
            subject_kind=LedgerSubjectKind.ATTEMPT,
            subject_id=attempt_id,
        )
        if not entries or not entries[-1].is_terminal:
            raise ContractError(
                ErrorCode.REPLAY_INCOMPLETE,
                "terminal attempt ledger entry is missing",
                details={"attempt_id": attempt_id},
            )
        return entries[-1]

    def _provider_call_id(self, attempt: ToolAttempt) -> str:
        digest = sha256_digest(
            {
                "run_id": attempt.run_id,
                "attempt_id": attempt.attempt_id,
                "tool_call_id": attempt.tool_call_id,
                "input_digest": attempt.input_digest,
            }
        )
        return f"provider-call-{digest.split(':', 1)[1][:24]}"

    def _derived_idempotency_key(
        self,
        run_id: str,
        canonical_name: str,
        phase: CausalPhase,
        input_digest: str,
        snapshot: QuerySnapshot,
    ) -> str:
        digest = sha256_digest(
            {
                "run_id": run_id,
                "query_snapshot_id": snapshot.query_snapshot_id,
                "scope_digest": snapshot.scope.digest(),
                "canonical_tool_name": canonical_name,
                "phase": phase,
                "input_digest": input_digest,
            }
        )
        return f"runtime-step-{digest.split(':', 1)[1][:32]}"

    def _budget_after(self, before: Mapping[str, int | float]) -> Mapping[str, int | float]:
        result = dict(before)
        if "tool_calls" in result:
            result["tool_calls"] = max(0, result["tool_calls"] - 1)
        return result

    def _remaining_budget(self, run: AgentRun) -> Mapping[str, int | float]:
        remaining = dict(run.budget_before)
        for attempt in self.repository.list_attempts(run_id=run.run_id):
            for key in remaining:
                consumed = attempt.budget_before.get(key, 0) - attempt.budget_after.get(key, 0)
                if consumed > 0:
                    remaining[key] = max(0, remaining[key] - consumed)
        return remaining

    def _snapshot_for(self, run_id: str) -> QuerySnapshot:
        if self.snapshot is not None:
            if self.snapshot.run_id != run_id:
                raise ContractError(ErrorCode.REVISION_MISMATCH, "executor snapshot belongs to another run")
            return self.snapshot
        row = self.repository.connection.execute(
            "SELECT query_snapshot_json, query_snapshot_digest FROM agent_runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()
        if row is None:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "AgentRun snapshot does not exist")
        import json

        values = dict(json.loads(row["query_snapshot_json"]))
        values["scope"] = ScopeContext(**dict(values["scope"]))
        values["search_span"] = GlobalTimeSpan(**dict(values["search_span"]))
        for name in ("optional_query_rewrites", "rewrite_digests", "index_generations"):
            values[name] = tuple(values[name])
        values["deadline"] = datetime.fromisoformat(values["deadline"])
        values["created_at"] = datetime.fromisoformat(values["created_at"])
        snapshot = QuerySnapshot(**values)
        if snapshot.digest() != row["query_snapshot_digest"]:
            raise ContractError(ErrorCode.CONTRACT_INVALID, "persisted query snapshot digest does not match")
        return snapshot

    @staticmethod
    def _artifact_ref_from_row(row: Any, scope: ScopeContext) -> ArtifactRef:
        import json

        return ArtifactRef(
            artifact_id=row["artifact_id"],
            kind=ArtifactKind(row["artifact_kind"]),
            scope=scope,
            storage_key=row["storage_key"],
            content_digest=row["content_digest"],
            size_bytes=int(row["size_bytes"]),
            media_type=row["media_type"],
            source_refs=tuple(json.loads(row["source_refs_json"])),
            provenance=tuple(json.loads(row["provenance_json"])),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    def _now(self) -> datetime:
        return _aware("clock", self.clock())


__all__ = ["ToolExecutionResult", "ToolExecutor"]
