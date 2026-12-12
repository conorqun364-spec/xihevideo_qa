from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from xihevideo_causal_qa.query.causal.contracts import BoundaryPrecision, OccurrenceVerificationStatus
from xihevideo_causal_qa.runtime.errors import (
    CausalQAError,
    ContractError,
    ErrorCode,
    ExecutionStatus,
)
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
from xihevideo_causal_qa.tools.causal.contracts import (
    BoundaryRefinementResult,
    BoundaryRequest,
    CandidateVerificationBatchRequest,
    CandidateVerificationRequest,
    TrustedQueryContext,
    VerificationAggregate,
    require_facade_status,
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
_PREFLIGHT_GAP_CODES = frozenset({
    "verification_sampling_gap", "verification_evidence_truncated",
    "verification_context_truncated",
    "verification_images_missing", "source_audio_verification_missing",
})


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


def _validate_verification_payload(provider_payload: Mapping[str, Any]) -> dict[str, Any]:
    payload = _validate_payload(provider_payload, _VERIFICATION_FIELDS)
    try:
        payload["event_status"] = OccurrenceVerificationStatus(payload["event_status"]).value
    except (TypeError, ValueError) as exc:
        raise ContractError(ErrorCode.OBSERVATION_INVALID, "unknown occurrence verification status") from exc
    if type(payload["coverage_complete"]) is not bool:
        raise ContractError(ErrorCode.OBSERVATION_INVALID, "verification coverage_complete must be boolean")
    return payload


def _candidate_failure(candidate_id: str, context: TrustedQueryContext, error: ContractError) -> Mapping[str, Any]:
    reason_code = error.details.get("reason_code")
    if not isinstance(reason_code, str) or reason_code not in _PREFLIGHT_GAP_CODES:
        reason_code = error.code.value
    if error.code in {ErrorCode.PROVIDER_UNAVAILABLE, ErrorCode.LOCALIZATION_UNAVAILABLE}:
        status = ExecutionStatus.FAILED_RETRYABLE
    elif error.code is ErrorCode.INDEX_NOT_READY:
        status = ExecutionStatus.NOT_INDEXED
    else:
        status = ExecutionStatus.FAILED_TERMINAL
    # A genuine snapshot reference audits this failed attempt; it is not event evidence.
    return {
        "status": status.value,
        "query_snapshot_id": context.snapshot.query_snapshot_id,
        "scope": context.scope,
        "verification_aggregate": {
            "candidate_id": candidate_id, "event_status": "unresolved",
            "event_fields": {}, "conflicts": (),
        },
        "coverage": {"complete": False, "gaps": (reason_code,)},
        "provenance": ("verification_batch_facade:v1",),
        "source_refs": (f"query-snapshot:{context.snapshot.query_snapshot_id}",),
        "technical_error": {
            "error_code": error.code.value, "reason_code": reason_code,
            "retryable": status in {ExecutionStatus.FAILED_RETRYABLE, ExecutionStatus.NOT_INDEXED},
        },
    }


def _uninspected_candidate(
    candidate_id: str, context: TrustedQueryContext, payload: Mapping[str, Any],
) -> Mapping[str, Any]:
    conflicts = payload["conflicts"]
    provenance = payload["provenance"]
    if (require_facade_status(payload["status"]) is not ExecutionStatus.PARTIAL
            or payload["event_status"] != "unresolved"
            or payload["coverage_complete"] is not False
            or not isinstance(payload["event_fields"], Mapping) or payload["event_fields"]
            or not isinstance(conflicts, (tuple, list)) or not conflicts
            or any(not isinstance(code, str) or code not in _PREFLIGHT_GAP_CODES for code in conflicts)
            or not isinstance(provenance, (tuple, list)) or not provenance
            or any(not isinstance(ref, str) or not ref.strip() for ref in provenance)):
        raise ContractError(ErrorCode.OBSERVATION_INVALID, "uninspected candidate must carry only preflight gaps")
    return {
        "status": ExecutionStatus.PARTIAL.value,
        "query_snapshot_id": context.snapshot.query_snapshot_id,
        "scope": context.scope,
        "verification_aggregate": {
            "candidate_id": candidate_id, "event_status": "unresolved",
            "event_fields": {}, "conflicts": tuple(conflicts),
        },
        "coverage": {"complete": False, "gaps": tuple(dict.fromkeys(conflicts))},
        "provenance": tuple(dict.fromkeys(("verification_batch_facade:v1",
            "preflight:no-inspected-evidence", *provenance))),
        "source_refs": (f"query-snapshot:{context.snapshot.query_snapshot_id}",),
    }


class VerificationFacade:
    def __init__(
        self,
        *,
        verification_providers: Sequence[Callable[[CandidateVerificationRequest, TrustedQueryContext], Mapping[str, Any]]],
        boundary_provider: Callable[[BoundaryRequest, TrustedQueryContext], Mapping[str, Any]],
        batch_provider: Callable[[CandidateVerificationBatchRequest, TrustedQueryContext], Mapping[str, Any]] | None = None,
    ) -> None:
        providers = tuple(verification_providers)
        if not providers or any(not callable(provider) for provider in providers) or not callable(boundary_provider):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "verification providers must be callable")
        self._verification_providers = providers
        self._boundary_provider = boundary_provider
        if batch_provider is not None and not callable(batch_provider):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "batch provider must be callable")
        self._batch_provider = batch_provider

    @property
    def batch_provider_configured(self) -> bool:
        return self._batch_provider is not None

    def verify_video_candidate(
        self,
        request: CandidateVerificationRequest,
        context: TrustedQueryContext,
    ) -> VerificationAggregate:
        if "verify_video_candidate" not in context.allowed_tool_names:
            raise ContractError(ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE, "verification is not allowed")
        payloads: list[tuple[int, dict[str, Any]]] = []
        gaps: list[str] = []
        for index, provider in enumerate(self._verification_providers):
            try:
                provider_payload = provider(request, context)
            except TimeoutError:
                gaps.append(f"provider_{index}:timeout")
                continue
            except ConnectionError:
                gaps.append(f"provider_{index}:provider_unavailable")
                continue
            except ContractError as exc:
                if exc.code is ErrorCode.PROVIDER_UNAVAILABLE:
                    gaps.append(f"provider_{index}:provider_unavailable")
                    continue
                raise
            except CausalQAError as exc:
                if exc.code in {
                    ErrorCode.PROVIDER_UNAVAILABLE,
                    ErrorCode.DEADLINE_EXCEEDED,
                    ErrorCode.INDEX_NOT_READY,
                }:
                    gaps.append(f"provider_{index}:{exc.code.value}")
                    continue
                raise
            except OSError:
                gaps.append(f"provider_{index}:provider_unavailable")
                continue
            payload = _validate_verification_payload(provider_payload)
            payloads.append((index, payload))
        return self._aggregate(request, context, payloads, gaps)

    @staticmethod
    def _aggregate(
        request: CandidateVerificationRequest,
        context: TrustedQueryContext,
        payloads: list[tuple[int, dict[str, Any]]],
        gaps: list[str],
    ) -> VerificationAggregate:
        if not payloads:
            raise ContractError(ErrorCode.PROVIDER_UNAVAILABLE, "all verification providers are unavailable")
        event_fields: dict[str, Any] = {}
        conflicts: set[str] = set()
        event_statuses: list[str] = []
        evidence_refs: set[str] = set()
        provenance: set[str] = {"verification_facade:v1"}
        coverage_complete = not gaps
        partial = bool(gaps)
        for index, payload in payloads:
            status = require_facade_status(payload["status"])
            partial = partial or status is not ExecutionStatus.SUCCEEDED
            if status is not ExecutionStatus.SUCCEEDED:
                gaps.append(f"provider_{index}:status_{status.value}")
                coverage_complete = False
            event_statuses.append(payload["event_status"])
            for key, value in dict(payload["event_fields"]).items():
                if key in event_fields and event_fields[key] != value:
                    conflicts.add(key)
                else:
                    event_fields[key] = value
            conflicts.update(tuple(payload["conflicts"]))
            evidence_refs.update(tuple(payload["evidence_refs"]))
            provenance.update(tuple(payload["provenance"]))
            coverage_complete = coverage_complete and payload["coverage_complete"]
            if not payload["coverage_complete"]:
                gaps.append(f"provider_{index}:coverage_incomplete")
        coverage_complete = coverage_complete and not gaps
        if partial or conflicts or len(set(event_statuses)) != 1 or not coverage_complete:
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
            gaps=tuple(dict.fromkeys(gaps)),
            provenance=tuple(sorted(provenance)),
        )

    def verify_video_candidates(
        self,
        request: CandidateVerificationBatchRequest,
        context: TrustedQueryContext,
    ) -> Mapping[str, Any]:
        if "verify_video_candidates" not in context.allowed_tool_names:
            raise ContractError(ErrorCode.CAUSAL_CAPABILITY_UNAVAILABLE, "batch verification is not allowed")
        if not isinstance(request, CandidateVerificationBatchRequest):
            raise ContractError(ErrorCode.CONTRACT_INVALID, "batch verification requires a typed request")
        if self._batch_provider is None:
            raise ContractError(ErrorCode.PROVIDER_UNAVAILABLE, "batch verification provider is not configured")
        payloads = self._batch_provider(request, context)
        if not isinstance(payloads, Mapping) or set(payloads) - set(request.candidate_ids):
            raise ContractError(ErrorCode.OBSERVATION_INVALID, "batch provider returned unknown candidate identities")
        # Import here to retain the one-way contract/spec import graph.
        from xihevideo_causal_qa.query.causal.observation_validator import validate_causal_observation
        from xihevideo_causal_qa.tools.causal.tool_specs import resolve_canonical_tool

        spec = resolve_canonical_tool("verify_video_candidate").spec
        results = []
        for candidate_id in request.candidate_ids:
            try:
                value = payloads.get(candidate_id)
                if isinstance(value, ContractError):
                    raise value
                if value is None:
                    raise ContractError(ErrorCode.OBSERVATION_INVALID, "batch provider omitted a candidate")
                payload = _validate_verification_payload(value)
                if isinstance(payload["evidence_refs"], (tuple, list)) and not payload["evidence_refs"]:
                    result = _uninspected_candidate(candidate_id, context, payload)
                else:
                    result = self._aggregate(
                        CandidateVerificationRequest(request.request_id, candidate_id), context, [(0, payload)], [],
                    ).to_observation()
                if not validate_causal_observation(spec, result, context).valid:
                    raise ContractError(ErrorCode.OBSERVATION_INVALID, "batch candidate failed single observation validation")
            except ContractError as exc:
                if exc.code in {ErrorCode.CANCELLED, ErrorCode.DEADLINE_EXCEEDED, ErrorCode.BUDGET_EXHAUSTED}:
                    raise
                result = _candidate_failure(candidate_id, context, exc)
            except (TypeError, ValueError):
                result = _candidate_failure(candidate_id, context, ContractError(
                    ErrorCode.OBSERVATION_INVALID, "malformed batch candidate payload",
                ))
            results.append(result)
        gaps = tuple(
            f"candidate:{row['verification_aggregate']['candidate_id']}:{gap}"
            for row in results for gap in row["coverage"]["gaps"]
        )
        return {
            "status": ExecutionStatus.SUCCEEDED.value,
            "query_snapshot_id": context.snapshot.query_snapshot_id,
            "scope": context.scope,
            "candidate_ids": request.candidate_ids,
            "results": tuple(results),
            "coverage": {
                "complete": all(row["status"] == "succeeded" and row["coverage"]["complete"] is True for row in results),
                "gaps": gaps,
            },
            "source_refs": tuple(dict.fromkeys(ref for row in results for ref in row["source_refs"])),
            "provenance": tuple(dict.fromkeys(("verification_batch_facade:v1", *(ref for row in results for ref in row["provenance"])))),
        }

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
            status=require_facade_status(payload["status"]),
            span=span,
            precision=BoundaryPrecision(payload["precision"]),
            evidence_refs=tuple(payload["evidence_refs"]),
            provenance=tuple(dict.fromkeys(("verification_facade:v1", *tuple(payload["provenance"])))),
        )


def verify_video_candidate(request, context, *, facade: VerificationFacade):
    return facade.verify_video_candidate(request, context)


def verify_video_candidates(request, context, *, facade: VerificationFacade):
    return facade.verify_video_candidates(request, context)


def refine_span_boundary(request, context, *, facade: VerificationFacade):
    return facade.refine_span_boundary(request, context)


__all__ = ["VerificationFacade", "refine_span_boundary", "verify_video_candidate", "verify_video_candidates"]
