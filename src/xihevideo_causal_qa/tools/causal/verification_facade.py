from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from xihevideo_causal_qa.query.causal.contracts import BoundaryPrecision
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
from xihevideo_causal_qa.tools.causal.contracts import (
    BoundaryRefinementResult,
    BoundaryRequest,
    CandidateVerificationRequest,
    TrustedQueryContext,
    VerificationAggregate,
)


_VERIFICATION_FIELDS = frozenset(
    {
        "status",
        "event_status",
        "event_fields",
        "conflicts",
        "evidence_refs",
        "coverage_complete",
        "provenance",
    }
)
_BOUNDARY_FIELDS = frozenset(
    {"status", "start_ms", "end_ms", "precision", "evidence_refs", "provenance"}
)


def _validate_payload(payload: Mapping[str, Any], fields: frozenset[str]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ContractError(ErrorCode.OBSERVATION_INVALID, "provider result must be a mapping")
    actual = set(payload)
    if actual != fields:
        raise ContractError(
            ErrorCode.OBSERVATION_INVALID,
            "provider result violates its field ownership whitelist",
            details={
                "missing_fields": tuple(sorted(fields - actual)),
                "forbidden_fields": tuple(sorted(actual - fields)),
            },
        )
    return dict(payload)


class VerificationFacade:
    def __init__(
        self,
        *,
        verification_providers: Sequence[Callable[[CandidateVerificationRequest, TrustedQueryContext], Mapping[str, Any]]],
        boundary_provider: Callable[[BoundaryRequest, TrustedQueryContext], Mapping[str, Any]],
    ) -> None:
        providers = tuple(verification_providers)
        if not providers or any(not callable(provider) for provider in providers) or not callable(boundary_provider):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "verification providers must be callable")
        self._verification_providers = providers
        self._boundary_provider = boundary_provider

    def verify_video_candidate(
        self,
        request: CandidateVerificationRequest,
        context: TrustedQueryContext,
    ) -> VerificationAggregate:
        if "verify_video_candidate" not in context.allowed_tool_names:
            raise ContractError(ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE, "verification is not allowed")
        payloads: list[dict[str, Any]] = []
        gaps: list[str] = []
        for index, provider in enumerate(self._verification_providers):
            try:
                payloads.append(_validate_payload(provider(request, context), _VERIFICATION_FIELDS))
            except TimeoutError:
                gaps.append(f"provider_{index}:timeout")
        if not payloads:
            raise ContractError(ErrorCode.PROVIDER_UNAVAILABLE, "all verification providers are unavailable")
        event_fields: dict[str, Any] = {}
        conflicts: set[str] = set()
        event_statuses: list[str] = []
        evidence_refs: set[str] = set()
        provenance: set[str] = {"verification_facade:v1"}
        coverage_complete = not gaps
        partial = bool(gaps)
        for payload in payloads:
            status = ExecutionStatus(payload["status"])
            partial = partial or status is not ExecutionStatus.SUCCEEDED
            event_statuses.append(payload["event_status"])
            for key, value in dict(payload["event_fields"]).items():
                if key in event_fields and event_fields[key] != value:
                    conflicts.add(key)
                else:
                    event_fields[key] = value
            conflicts.update(tuple(payload["conflicts"]))
            evidence_refs.update(tuple(payload["evidence_refs"]))
            provenance.update(tuple(payload["provenance"]))
            coverage_complete = coverage_complete and bool(payload["coverage_complete"])
        if conflicts or len(set(event_statuses)) != 1 or not coverage_complete:
            event_status = "unresolved"
            partial = True
        else:
            event_status = event_statuses[0]
        return VerificationAggregate(
            candidate_id=request.candidate_id,
            query_snapshot_id=context.snapshot.query_snapshot_id,
            scope=context.scope,
            status=ExecutionStatus.PARTIAL if partial else ExecutionStatus.SUCCEEDED,
            event_status=event_status,
            event_fields=event_fields,
            conflicts=tuple(sorted(conflicts)),
            evidence_refs=tuple(sorted(evidence_refs)),
            coverage_complete=coverage_complete,
            gaps=tuple(gaps),
            provenance=tuple(sorted(provenance)),
        )

    def refine_span_boundary(
        self,
        request: BoundaryRequest,
        context: TrustedQueryContext,
    ) -> BoundaryRefinementResult:
        if "refine_span_boundary" not in context.allowed_tool_names:
            raise ContractError(ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE, "boundary refinement is not allowed")
        payload = _validate_payload(self._boundary_provider(request, context), _BOUNDARY_FIELDS)
        span = GlobalTimeSpan(payload["start_ms"], payload["end_ms"])
        if not (
            context.snapshot.search_span.start_ms <= span.start_ms
            and span.end_ms <= context.snapshot.search_span.end_ms
        ):
            raise ContractError(ErrorCode.TIMELINE_MISMATCH, "refined boundary is outside the query span")
        return BoundaryRefinementResult(
            candidate_id=request.candidate_id,
            query_snapshot_id=context.snapshot.query_snapshot_id,
            scope=context.scope,
            status=ExecutionStatus(payload["status"]),
            span=span,
            precision=BoundaryPrecision(payload["precision"]),
            evidence_refs=tuple(payload["evidence_refs"]),
            provenance=tuple(dict.fromkeys(("verification_facade:v1", *tuple(payload["provenance"])))),
        )


def verify_video_candidate(request, context, *, facade: VerificationFacade):
    return facade.verify_video_candidate(request, context)


def refine_span_boundary(request, context, *, facade: VerificationFacade):
    return facade.refine_span_boundary(request, context)


__all__ = ["VerificationFacade", "refine_span_boundary", "verify_video_candidate"]
