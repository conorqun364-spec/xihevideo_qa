from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any

from xihevideo_causal_qa.query.causal.contracts import CausalRole
from xihevideo_causal_qa.query.causal.observation_validator import (
    coerce_causal_observation,
    validate_causal_observation,
    validate_failure_observation,
)
from xihevideo_causal_qa.runtime.errors import (
    CausalQAError,
    ContractError,
    ErrorCode,
    ExecutionStatus,
)
from xihevideo_causal_qa.services.revision_contracts import validate_revision_scope
from xihevideo_causal_qa.tools.causal.contracts import (
    BoundaryRequest,
    CandidateVerificationBatchRequest,
    CandidateVerificationRequest,
    CausalEvidencePacket,
    CausalEvidenceRequest,
    EmbeddingSearchRequest,
    ExpansionRequest,
    LocalizationRequest,
    TemporalEvidenceRequest,
    TrustedQueryContext,
)
from xihevideo_causal_qa.tools.causal.invocation_contracts import (
    FacadeInvocationOutcome,
    FacadeInvocationRequest,
)
from xihevideo_causal_qa.tools.registry import ToolPool, ToolRegistration


_INPUT_FIELDS: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "locate_video_candidates": (frozenset({"request_id"}), frozenset({"locator_roles"})),
    "search_video_embeddings": (frozenset({"request_id"}), frozenset()),
    "expand_similar_occurrences": (
        frozenset({"request_id", "retrieval_seed_ids"}),
        frozenset(),
    ),
    "verify_video_candidate": (
        frozenset({"request_id", "candidate_id"}),
        frozenset(),
    ),
    "verify_video_candidates": (
        frozenset({"request_id", "candidate_ids"}),
        frozenset(),
    ),
    "refine_span_boundary": (
        frozenset({"request_id", "candidate_id"}),
        frozenset(),
    ),
    "retrieve_causal_evidence": (
        frozenset({"request_id", "target_occurrence_id"}),
        frozenset(),
    ),
    "search_temporal_evidence": (
        frozenset({"request_id", "anchor_occurrence_id"}),
        frozenset(),
    ),
    "check_causal_sufficiency": (frozenset({"packet"}), frozenset()),
}


def _build_input(canonical_name: str, payload: Mapping[str, Any]) -> object:
    required, optional = _INPUT_FIELDS[canonical_name]
    actual = frozenset(payload)
    missing = tuple(sorted(required - actual))
    forbidden = tuple(sorted(actual - required - optional))
    if missing or forbidden:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "facade input does not match the canonical input schema",
            details={"missing_fields": missing, "forbidden_fields": forbidden},
        )
    try:
        if canonical_name == "locate_video_candidates":
            return LocalizationRequest(
                request_id=payload["request_id"],
                locator_roles=tuple(payload.get("locator_roles", ())),
            )
        if canonical_name == "search_video_embeddings":
            return EmbeddingSearchRequest(request_id=payload["request_id"])
        if canonical_name == "expand_similar_occurrences":
            return ExpansionRequest(
                request_id=payload["request_id"],
                retrieval_seed_ids=tuple(payload["retrieval_seed_ids"]),
            )
        if canonical_name == "verify_video_candidate":
            return CandidateVerificationRequest(
                request_id=payload["request_id"],
                candidate_id=payload["candidate_id"],
            )
        if canonical_name == "verify_video_candidates":
            return CandidateVerificationBatchRequest(
                request_id=payload["request_id"],
                candidate_ids=payload["candidate_ids"],
            )
        if canonical_name == "refine_span_boundary":
            return BoundaryRequest(
                request_id=payload["request_id"],
                candidate_id=payload["candidate_id"],
            )
        if canonical_name == "retrieve_causal_evidence":
            return CausalEvidenceRequest(
                request_id=payload["request_id"],
                target_occurrence_id=payload["target_occurrence_id"],
            )
        if canonical_name == "search_temporal_evidence":
            return TemporalEvidenceRequest(
                request_id=payload["request_id"],
                anchor_occurrence_id=payload["anchor_occurrence_id"],
            )
        packet = payload["packet"]
        if not isinstance(packet, CausalEvidencePacket):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "sufficiency input requires a typed causal evidence packet",
            )
        return packet
    except (KeyError, TypeError, ValueError) as exc:
        if isinstance(exc, CausalQAError):
            raise
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "facade input values violate the canonical schema",
        ) from exc


def _failure_status(error_code: ErrorCode) -> ExecutionStatus:
    if error_code in {ErrorCode.PROVIDER_UNAVAILABLE, ErrorCode.LOCALIZATION_UNAVAILABLE}:
        return ExecutionStatus.FAILED_RETRYABLE
    if error_code is ErrorCode.INDEX_NOT_READY:
        return ExecutionStatus.NOT_INDEXED
    return ExecutionStatus.FAILED_TERMINAL


class CausalFacadeExecutor:
    def __init__(
        self,
        *,
        pool: ToolPool,
        trusted_context: TrustedQueryContext,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if not isinstance(pool, ToolPool) or not isinstance(trusted_context, TrustedQueryContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "facade executor requires a typed tool pool and trusted query context",
            )
        self._pool = pool
        self._trusted_context = trusted_context
        self._clock = clock or (lambda: datetime.now(UTC))

    def invoke(self, request: FacadeInvocationRequest) -> FacadeInvocationOutcome:
        started_at = self._clock()
        try:
            registration, handler_input = self._prepare(request, now=started_at)
            result = registration.handler(handler_input, self._trusted_context)
            observation = coerce_causal_observation(result)
            if isinstance(handler_input, CandidateVerificationBatchRequest) and (
                not isinstance(observation.get("candidate_ids"), (tuple, list))
                or tuple(observation["candidate_ids"]) != handler_input.candidate_ids
            ):
                raise ContractError(
                    ErrorCode.OBSERVATION_INVALID, "batch result identities do not match the invocation",
                )
            validation = validate_causal_observation(
                registration.spec,
                observation,
                self._trusted_context,
            )
            if not validation.valid:
                raise ContractError(
                    ErrorCode.OBSERVATION_INVALID,
                    "facade result failed causal observation validation",
                    details={
                        "missing_fields": validation.missing_fields,
                        "forbidden_fields": validation.forbidden_fields,
                    },
                )
            status = ExecutionStatus(observation["status"])
            error_code = None
            if status is ExecutionStatus.PARTIAL:
                error_code = ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE
            elif status is not ExecutionStatus.SUCCEEDED:
                error_code = ErrorCode(observation["technical_error"]["error_code"])
            return self._outcome(
                request=request,
                started_at=started_at,
                status=status,
                observation=self._audited_observation(observation, request),
                error_code=error_code,
                canonical_name=registration.spec.canonical_name,
            )
        except CausalQAError as exc:
            if request.canonical_tool_name == "verify_video_candidates" and exc.code in {
                ErrorCode.CANCELLED, ErrorCode.DEADLINE_EXCEEDED, ErrorCode.BUDGET_EXHAUSTED,
            }:
                raise
            status = _failure_status(exc.code)
            return self._outcome(
                request=request,
                started_at=started_at,
                status=status,
                observation=self._failure_observation(
                    request,
                    status=status,
                    error_code=exc.code,
                    details=exc.details,
                ),
                error_code=exc.code,
                canonical_name=request.canonical_tool_name,
            )
        except Exception as exc:
            return self._outcome(
                request=request,
                started_at=started_at,
                status=ExecutionStatus.FAILED_RETRYABLE,
                observation=self._failure_observation(
                    request,
                    status=ExecutionStatus.FAILED_RETRYABLE,
                    error_code=ErrorCode.PROVIDER_UNAVAILABLE,
                    details={
                        "reason_code": "provider_transport_failed",
                        "exception_type": type(exc).__name__,
                    },
                ),
                error_code=ErrorCode.PROVIDER_UNAVAILABLE,
                canonical_name=request.canonical_tool_name,
            )

    def _prepare(
        self,
        request: FacadeInvocationRequest,
        *,
        now: datetime,
    ) -> tuple[ToolRegistration, object]:
        if not isinstance(request, FacadeInvocationRequest):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "facade executor accepts only typed invocation requests",
            )
        if not self._pool.health_is_fresh(now):
            raise ContractError(
                ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE,
                "facade execution requires a fresh capability health snapshot",
                details={
                    "health_snapshot_id": self._pool.health_snapshot_id,
                    "reason_code": "health_snapshot_expired",
                },
            )
        registration = self._pool.resolve(request.canonical_tool_name)
        spec = registration.spec
        if not registration.available:
            raise ContractError(
                ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE,
                "facade tool is unavailable after ACL and health filtering",
                details={"reasons": registration.unavailability_reasons},
            )
        if spec.canonical_name not in self._trusted_context.allowed_tool_names:
            raise ContractError(
                ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE,
                "facade tool is outside the trusted query allowlist",
            )
        expected_provider_version = self._pool.provider_versions.get(
            spec.canonical_name
        )
        trusted_provider_version = self._trusted_context.provider_versions.get(
            spec.canonical_name
        )
        if (
            expected_provider_version is None
            or trusted_provider_version != expected_provider_version
        ):
            raise ContractError(
                ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE,
                "trusted query provider version does not match capability health",
                details={
                    "canonical_tool_name": spec.canonical_name,
                    "health_snapshot_id": self._pool.health_snapshot_id,
                    "reason_code": "provider_version_mismatch",
                },
            )
        if request.phase not in spec.allowed_phases:
            raise ContractError(
                ErrorCode.INVALID_PHASE_TRANSITION,
                "facade invocation phase is not allowed by the canonical spec",
            )
        if (
            request.input_schema_version != spec.input_schema_version
            or request.output_schema_version != spec.output_schema_version
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "facade invocation schema version does not match the canonical spec",
            )
        snapshot = self._trusted_context.snapshot
        if request.run_id != snapshot.run_id or request.query_snapshot_id != snapshot.query_snapshot_id:
            raise ContractError(
                ErrorCode.REVISION_MISMATCH,
                "facade invocation is bound to another run or query snapshot",
            )
        validate_revision_scope(snapshot.scope, request.scope)
        return registration, _build_input(spec.canonical_name, request.input_payload)

    def _audited_observation(
        self,
        observation: Mapping[str, Any],
        request: FacadeInvocationRequest,
    ) -> Mapping[str, Any]:
        return {
            **observation,
            "query_snapshot_id": request.query_snapshot_id,
            "scope": request.scope,
            "health_snapshot_id": self._pool.health_snapshot_id,
        }

    def _failure_observation(
        self,
        request: FacadeInvocationRequest,
        *,
        status: ExecutionStatus,
        error_code: ErrorCode,
        details: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        # Provider diagnostics are untrusted; only closed audit codes cross this boundary.
        reason_code = details.get("reason_code")
        if not isinstance(reason_code, str) or reason_code not in {"health_snapshot_expired", "provider_version_mismatch", "provider_transport_failed"}:
            reason_code = error_code.value
        gaps = (reason_code,)
        retryable = status in {
            ExecutionStatus.FAILED_RETRYABLE,
            ExecutionStatus.NOT_INDEXED,
        }
        observation = {
            "status": status.value,
            "query_snapshot_id": self._trusted_context.snapshot.query_snapshot_id,
            "scope": self._trusted_context.scope,
            "health_snapshot_id": self._pool.health_snapshot_id,
            "coverage": {"complete": False, "gaps": gaps},
            "provenance": (
                "facade-executor:v1",
                f"health-snapshot:{self._pool.health_snapshot_id}",
            ),
            "source_refs": (
                f"health-snapshot:{self._pool.health_snapshot_id}",
            ),
            "technical_error": {
                "error_code": error_code.value,
                "reason_code": reason_code,
                "retryable": retryable,
            },
        }
        try:
            role = self._pool.resolve(request.canonical_tool_name).spec.role
        except ContractError:
            role = None
        if role is CausalRole.VERIFICATION:
            observation["verification_aggregate"] = {"event_status": "unresolved"}
        elif role is CausalRole.BOUNDARY_REFINEMENT:
            observation["boundary_refinement"] = {"precision": "coarse"}
        elif role is CausalRole.SUFFICIENCY:
            observation["sufficient"] = False
            observation["evidence_refs"] = observation["source_refs"]
        validate_failure_observation(observation, self._trusted_context)
        return observation

    def _outcome(
        self,
        *,
        request: FacadeInvocationRequest,
        started_at: datetime,
        status: ExecutionStatus,
        observation: Mapping[str, Any],
        error_code: ErrorCode | None,
        canonical_name: str,
    ) -> FacadeInvocationOutcome:
        return FacadeInvocationOutcome.create(
            invocation_id=request.invocation_id,
            attempt_id=request.attempt_id,
            status=status,
            observation=observation,
            error_code=error_code,
            started_at=started_at,
            completed_at=self._clock(),
            provenance=(
                "facade-executor:v1",
                f"canonical-tool:{canonical_name}",
                f"query-snapshot:{request.query_snapshot_id}",
                f"health-snapshot:{self._pool.health_snapshot_id}",
            ),
        )


__all__ = ["CausalFacadeExecutor"]
