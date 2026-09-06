from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from xihevideo_causal_qa.query.causal.contracts import (
    CausalRole,
    ObservationValidation,
    validate_tool_observation,
)
from xihevideo_causal_qa.retrieval.contracts import CandidateSearchResult
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_contracts import validate_revision_scope
from xihevideo_causal_qa.tools.base import CanonicalToolSpec
from xihevideo_causal_qa.tools.causal.contracts import TrustedQueryContext


_NESTED_FORBIDDEN_FIELDS: dict[CausalRole, frozenset[str]] = {
    CausalRole.LOCALIZATION: frozenset(
        {"confirmed", "excluded", "causal_edge", "answer", "event_status"}
    ),
    CausalRole.RETRIEVAL: frozenset(
        {"confirmed", "excluded", "causal_edge", "answer", "event_status"}
    ),
    CausalRole.VERIFICATION: frozenset(
        {"start_ms", "end_ms", "causal_edge", "answer", "sufficiency"}
    ),
    CausalRole.BOUNDARY_REFINEMENT: frozenset(
        {"event_type", "event_status", "confirmed", "causal_edge", "answer"}
    ),
    CausalRole.CAUSAL_EVIDENCE: frozenset(
        {"answer", "sufficient", "sufficiency_decision"}
    ),
    CausalRole.SUFFICIENCY: frozenset({"new_candidates", "new_facts", "answer"}),
}


def _walk_keys(value: Any) -> tuple[str, ...]:
    keys: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            keys.append(str(key))
            keys.extend(_walk_keys(item))
    elif isinstance(value, (tuple, list)):
        for item in value:
            keys.extend(_walk_keys(item))
    return tuple(keys)


def _candidate_search_observation(result: CandidateSearchResult) -> Mapping[str, Any]:
    candidates = tuple(
        {
            "candidate_id": candidate.candidate_id,
            "start_ms": candidate.span.start_ms,
            "end_ms": candidate.span.end_ms,
            "retrieval_score": candidate.retrieval_score,
            "coverage_complete": candidate.coverage_complete,
            "truncation_status": candidate.truncation_status,
        }
        for candidate in result.candidates
    )
    source_refs = tuple(
        dict.fromkeys(
            ref
            for candidate in result.candidates
            for ref in candidate.eligibility_refs
        )
    )
    if not source_refs:
        source_refs = tuple(
            dict.fromkeys(
                (
                    *result.decision.query_embedding_contract_ids,
                    *result.decision.retrieval_seed_ids,
                )
            )
        )
    coverage_complete = not result.gap_reasons and all(
        candidate.coverage_complete for candidate in result.candidates
    )
    status = ExecutionStatus.SUCCEEDED if coverage_complete else ExecutionStatus.PARTIAL
    provenance = tuple(
        dict.fromkeys(
            (
                *result.decision.provenance,
                *(ref for candidate in result.candidates for ref in candidate.provenance),
            )
        )
    )
    return {
        "status": status.value,
        "candidates": candidates,
        "coverage": {"complete": coverage_complete, "gaps": result.gap_reasons},
        "provenance": provenance,
        "source_refs": source_refs,
    }


def coerce_causal_observation(result: object) -> Mapping[str, Any]:
    if isinstance(result, Mapping):
        return dict(result)
    if isinstance(result, CandidateSearchResult):
        return _candidate_search_observation(result)
    converter = getattr(result, "to_observation", None)
    if callable(converter):
        observation = converter()
        if isinstance(observation, Mapping):
            return dict(observation)
    raise ContractError(
        ErrorCode.OBSERVATION_INVALID,
        "causal facade results must expose a structured observation",
    )


def _typed_identity_issues(
    result: object,
    context: TrustedQueryContext,
) -> tuple[str, ...]:
    identity = result.decision if isinstance(result, CandidateSearchResult) else result
    issues: list[str] = []
    query_snapshot_id = getattr(identity, "query_snapshot_id", None)
    if query_snapshot_id is not None and query_snapshot_id != context.snapshot.query_snapshot_id:
        issues.append("query_snapshot_id")
    scope = getattr(identity, "scope", None)
    if scope is not None:
        try:
            validate_revision_scope(context.scope, scope)
        except ContractError:
            issues.append("scope")
    return tuple(issues)


def _coverage_missing(payload: Mapping[str, Any]) -> tuple[str, ...]:
    coverage = payload.get("coverage")
    if not isinstance(coverage, Mapping) or coverage.get("complete") is not True:
        return ("coverage.complete",)
    gaps = coverage.get("gaps")
    if gaps is None:
        return ("coverage.gaps",)
    return ()


def _succeeded_semantic_missing(
    role: CausalRole,
    payload: Mapping[str, Any],
) -> tuple[str, ...]:
    missing: list[str] = []
    if role is not CausalRole.SUFFICIENCY:
        source_refs = payload.get("source_refs")
        if not isinstance(source_refs, (tuple, list)) or not source_refs:
            missing.append("source_refs")
    if role in {
        CausalRole.LOCALIZATION,
        CausalRole.RETRIEVAL,
        CausalRole.VERIFICATION,
        CausalRole.CAUSAL_EVIDENCE,
    }:
        missing.extend(_coverage_missing(payload))
    if role is CausalRole.LOCALIZATION:
        if not payload.get("localization_observations"):
            missing.append("localization_observations")
        if not payload.get("retrieval_seeds"):
            missing.append("retrieval_seeds")
    elif role is CausalRole.VERIFICATION:
        aggregate = payload.get("verification_aggregate")
        if not isinstance(aggregate, Mapping):
            missing.append("verification_aggregate")
        else:
            if not aggregate.get("candidate_id"):
                missing.append("verification_aggregate.candidate_id")
            if not aggregate.get("event_status"):
                missing.append("verification_aggregate.event_status")
    elif role is CausalRole.BOUNDARY_REFINEMENT:
        boundary = payload.get("boundary_refinement")
        if not isinstance(boundary, Mapping):
            missing.append("boundary_refinement")
        else:
            for name in ("candidate_id", "start_ms", "end_ms", "precision"):
                if boundary.get(name) is None:
                    missing.append(f"boundary_refinement.{name}")
    elif role is CausalRole.CAUSAL_EVIDENCE:
        for name in ("before", "target", "after"):
            if not payload.get(name):
                missing.append(name)
    elif role is CausalRole.SUFFICIENCY:
        if not isinstance(payload.get("sufficient"), bool):
            missing.append("sufficient")
        if not payload.get("reason_code"):
            missing.append("reason_code")
        if not payload.get("evidence_refs"):
            missing.append("evidence_refs")
    return tuple(missing)


def validate_causal_observation(
    spec: CanonicalToolSpec,
    result: object,
    context: TrustedQueryContext,
) -> ObservationValidation:
    if not isinstance(spec, CanonicalToolSpec) or not isinstance(context, TrustedQueryContext):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            "causal observation validation requires typed spec and context",
        )
    try:
        payload = coerce_causal_observation(result)
    except ContractError:
        return ObservationValidation(
            role=spec.role,
            valid=False,
            error_code=ErrorCode.OBSERVATION_INVALID,
        )
    baseline = validate_tool_observation(spec.role, payload)
    missing = list(baseline.missing_fields)
    forbidden = set(baseline.forbidden_fields)
    forbidden.update(
        _NESTED_FORBIDDEN_FIELDS[spec.role].intersection(_walk_keys(payload))
    )
    try:
        status = ExecutionStatus(payload.get("status"))
    except (TypeError, ValueError):
        status = None
    if status is ExecutionStatus.SUCCEEDED:
        missing.extend(_succeeded_semantic_missing(spec.role, payload))
    missing.extend(f"identity.{name}" for name in _typed_identity_issues(result, context))
    resolved_missing = tuple(sorted(set(missing)))
    resolved_forbidden = tuple(sorted(forbidden))
    valid = baseline.valid and not resolved_missing and not resolved_forbidden
    return ObservationValidation(
        role=spec.role,
        valid=valid,
        missing_fields=resolved_missing,
        forbidden_fields=resolved_forbidden,
        error_code=None if valid else ErrorCode.OBSERVATION_INVALID,
    )


__all__ = ["coerce_causal_observation", "validate_causal_observation"]
