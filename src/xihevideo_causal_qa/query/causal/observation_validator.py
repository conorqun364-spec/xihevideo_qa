from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from xihevideo_causal_qa.contracts import freeze_value
from xihevideo_causal_qa.query.causal.contracts import (
    BoundaryPrecision,
    CausalRole,
    OccurrenceVerificationStatus,
    ObservationValidation,
    validate_tool_observation,
)
from xihevideo_causal_qa.retrieval.contracts import CandidateSearchResult
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_contracts import (
    ScopeContext,
    validate_revision_scope,
)
from xihevideo_causal_qa.tools.base import CanonicalToolSpec
from xihevideo_causal_qa.tools.causal.contracts import (
    CandidateVerificationBatchRequest, FACADE_HANDLER_STATUSES, TrustedQueryContext,
)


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

_NONTERMINAL_HANDLER_STATUSES = frozenset(
    {
        ExecutionStatus.PENDING,
        ExecutionStatus.RUNNING,
    }
)
_NON_SUCCESS_SEMANTIC_TOKENS = frozenset(
    {
        "confirmed",
        "excluded",
        "event_absent",
        "event_absence_proof",
        "exhaustive",
        "explicitly_excluded",
        "searched_complete",
    }
)
_TECHNICAL_FAILURE_STATUSES = frozenset(
    {
        ExecutionStatus.NOT_INDEXED,
        ExecutionStatus.PROVIDER_UNAVAILABLE,
        ExecutionStatus.FAILED_RETRYABLE,
        ExecutionStatus.FAILED_TERMINAL,
    }
)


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


def _walk_semantic_tokens(value: Any) -> tuple[str, ...]:
    tokens: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            key_token = str(key).strip().lower()
            if key_token in _NON_SUCCESS_SEMANTIC_TOKENS:
                tokens.append(key_token)
            tokens.extend(_walk_semantic_tokens(item))
    elif isinstance(value, (tuple, list)):
        for item in value:
            tokens.extend(_walk_semantic_tokens(item))
    elif isinstance(value, str):
        token = value.strip().lower()
        if token in _NON_SUCCESS_SEMANTIC_TOKENS:
            tokens.append(token)
    return tuple(tokens)


def _candidate_search_observation(result: CandidateSearchResult) -> Mapping[str, Any]:
    candidates = tuple(
        {
            "candidate_id": candidate.candidate_id,
            "scope": candidate.scope,
            "base_index_revision": candidate.base_index_revision,
            "index_generations": candidate.index_generations,
            "adaptive_candidate_policy_id": candidate.adaptive_candidate_policy_id,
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
    if not source_refs:
        source_refs = tuple(
            f"retrieval-gap:{reason}" for reason in result.gap_reasons
        )
    if any(type(candidate.coverage_complete) is not bool for candidate in result.candidates):
        raise ContractError(ErrorCode.OBSERVATION_INVALID, "candidate coverage must be boolean")
    gaps = tuple(result.gap_reasons) + tuple(
        f"candidate:{candidate.candidate_id}:coverage_incomplete"
        for candidate in result.candidates if candidate.coverage_complete is False
    )
    for name, status in (("query", result.query_branch_status), ("seed", result.seed_branch_status)):
        if status not in {"succeeded", "not_requested"}:
            gaps += (f"{name}_branch:incomplete",)
    coverage_complete = not gaps and all(
        candidate.coverage_complete is True for candidate in result.candidates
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
        "query_snapshot_id": result.decision.query_snapshot_id,
        "scope": result.decision.scope,
        "original_query_digest": result.decision.original_query_digest,
        "span": result.decision.span,
        "base_index_revision": result.decision.base_index_revision,
        "index_generations": result.decision.index_generations,
        "adaptive_candidate_policy_id": result.decision.adaptive_candidate_policy_id,
        "candidates": candidates,
        "coverage": {"complete": coverage_complete, "gaps": gaps},
        "provenance": provenance,
        "source_refs": source_refs,
    }


def coerce_causal_observation(result: object) -> Mapping[str, Any]:
    if isinstance(result, Mapping):
        return freeze_value(dict(result))
    if isinstance(result, CandidateSearchResult):
        return freeze_value(_candidate_search_observation(result))
    converter = getattr(result, "to_observation", None)
    if callable(converter):
        observation = converter()
        if isinstance(observation, Mapping):
            return freeze_value(dict(observation))
    raise ContractError(
        ErrorCode.OBSERVATION_INVALID,
        "causal facade results must expose a structured observation",
    )


def _identity_issues(
    result: object,
    payload: Mapping[str, Any],
    context: TrustedQueryContext,
) -> tuple[str, ...]:
    issues: list[str] = []
    query_snapshot_id = payload.get("query_snapshot_id")
    scope = payload.get("scope")
    if query_snapshot_id != context.snapshot.query_snapshot_id:
        issues.append("query_snapshot_id")
    if not isinstance(scope, ScopeContext):
        issues.append("scope")
    else:
        try:
            validate_revision_scope(context.scope, scope)
        except ContractError:
            issues.append("scope")
    return tuple(issues)


def _retrieval_identity_issues(
    payload: Mapping[str, Any], context: TrustedQueryContext,
) -> tuple[str, ...]:
    snapshot = context.snapshot
    expected = {
        "original_query_digest": snapshot.original_user_query_digest,
        "base_index_revision": snapshot.base_index_revision,
        "index_generations": snapshot.index_generations,
        "span": snapshot.search_span,
        "adaptive_candidate_policy_id": snapshot.adaptive_candidate_policy_id,
    }
    issues = [f"retrieval.{name}" for name, value in expected.items() if payload.get(name) != value]
    candidates = payload.get("candidates")
    if not isinstance(candidates, (tuple, list)):
        return (*issues, "candidates")
    ids = set()
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            issues.append("candidate.schema")
            continue
        identity = candidate.get("candidate_id")
        if not isinstance(identity, str) or not identity or identity in ids:
            issues.append("candidate.candidate_id")
        else:
            ids.add(identity)
        scope = candidate.get("scope")
        try:
            if not isinstance(scope, ScopeContext):
                raise ValueError("untyped scope")
            validate_revision_scope(context.scope, scope)
        except ValueError:
            issues.append("candidate.scope")
        for name in ("base_index_revision", "adaptive_candidate_policy_id"):
            if candidate.get(name) != expected[name]:
                issues.append(f"candidate.{name}")
        generations = candidate.get("index_generations")
        if (not isinstance(generations, (tuple, list)) or not generations
                or any(item not in snapshot.index_generations for item in generations)):
            issues.append("candidate.index_generations")
        start, end = candidate.get("start_ms"), candidate.get("end_ms")
        if (type(start) is not int or type(end) is not int
                or not snapshot.search_span.start_ms <= start < end <= snapshot.search_span.end_ms):
            issues.append("candidate.span")
        complete = candidate.get("coverage_complete")
        if type(complete) is not bool or (payload.get("status") == "succeeded" and complete is not True):
            issues.append("candidate.coverage_complete")
    return tuple(issues)


def _coverage_missing(payload: Mapping[str, Any]) -> tuple[str, ...]:
    coverage = payload.get("coverage")
    if not isinstance(coverage, Mapping) or coverage.get("complete") is not True:
        return ("coverage.complete",)
    gaps = coverage.get("gaps")
    if not isinstance(gaps, (tuple, list)) or gaps:
        return ("coverage.gaps",)
    return ()


def _non_success_missing(
    role: CausalRole,
    status: ExecutionStatus,
    payload: Mapping[str, Any],
) -> tuple[str, ...]:
    missing: list[str] = []
    coverage = payload.get("coverage")
    if not isinstance(coverage, Mapping) or coverage.get("complete") is not False:
        missing.append("coverage.complete")
    gaps = coverage.get("gaps") if isinstance(coverage, Mapping) else None
    if not isinstance(gaps, (tuple, list)) or not gaps:
        missing.append("coverage.gaps")
    provenance = payload.get("provenance")
    if not isinstance(provenance, (tuple, list)) or not provenance:
        missing.append("provenance")
    reference_field = (
        "evidence_refs" if role is CausalRole.SUFFICIENCY else "source_refs"
    )
    references = payload.get(reference_field)
    if not isinstance(references, (tuple, list)) or not references:
        missing.append(reference_field)
    if status in _TECHNICAL_FAILURE_STATUSES:
        technical_error = payload.get("technical_error")
        if not isinstance(technical_error, Mapping):
            missing.append("technical_error")
        else:
            try:
                ErrorCode(technical_error.get("error_code"))
            except (TypeError, ValueError):
                missing.append("technical_error.error_code")
            reason_code = technical_error.get("reason_code")
            if not isinstance(reason_code, str) or not reason_code.strip():
                missing.append("technical_error.reason_code")
            if not isinstance(technical_error.get("retryable"), bool):
                missing.append("technical_error.retryable")
            code = technical_error.get("error_code")
            retryable = technical_error.get("retryable")
            if status in {ExecutionStatus.FAILED_RETRYABLE, ExecutionStatus.PROVIDER_UNAVAILABLE}:
                if code not in {ErrorCode.PROVIDER_UNAVAILABLE.value, ErrorCode.LOCALIZATION_UNAVAILABLE.value}:
                    missing.append("technical_error.status")
                if status is ExecutionStatus.FAILED_RETRYABLE and retryable is not True:
                    missing.append("technical_error.retryable")
            elif status is ExecutionStatus.NOT_INDEXED:
                if code != ErrorCode.INDEX_NOT_READY.value or retryable is not True:
                    missing.append("technical_error.status")
            elif retryable is not False or code in {
                ErrorCode.PROVIDER_UNAVAILABLE.value, ErrorCode.LOCALIZATION_UNAVAILABLE.value,
                ErrorCode.INDEX_NOT_READY.value,
            }:
                missing.append("technical_error.status")
    return tuple(missing)


def _non_success_role_missing(
    role: CausalRole,
    payload: Mapping[str, Any],
) -> tuple[str, ...]:
    if role is CausalRole.VERIFICATION:
        aggregate = payload.get("verification_aggregate")
        if not isinstance(aggregate, Mapping) or aggregate.get("event_status") != "unresolved":
            return ("verification_aggregate.event_status",)
    elif role is CausalRole.SUFFICIENCY and payload.get("sufficient") is not False:
        return ("sufficient",)
    elif role is CausalRole.BOUNDARY_REFINEMENT:
        boundary = payload.get("boundary_refinement")
        if not isinstance(boundary, Mapping) or boundary.get("precision") != BoundaryPrecision.COARSE.value:
            return ("boundary_refinement.precision",)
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
            if aggregate.get("event_status") not in {item.value for item in OccurrenceVerificationStatus}:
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
        direction = payload.get('search_direction')
        names = (direction,) if direction in ('before', 'target', 'after') else ('before', 'target', 'after')
        for name in names:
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
    if spec.canonical_name == "verify_video_candidates":
        return _validate_verification_batch(spec, payload, context)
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
        if 'search_direction' in payload and (
            spec.canonical_name != 'search_temporal_evidence' or
            payload['search_direction'] not in ('before', 'target', 'after') or
            any(payload.get(name) for name in ('before', 'target', 'after') if name != payload['search_direction'])
        ):
            forbidden.add('search_direction')
    elif status in _NONTERMINAL_HANDLER_STATUSES:
        missing.append("status.terminal")
    elif status is not None:
        missing.extend(_non_success_missing(spec.role, status, payload))
        missing.extend(_non_success_role_missing(spec.role, payload))
        forbidden.update(
            f"semantic:{token}"
            for token in _walk_semantic_tokens(payload)
        )
    if status not in FACADE_HANDLER_STATUSES:
        missing.append("status.handler_owned")
    if spec.role is CausalRole.RETRIEVAL and status in {ExecutionStatus.SUCCEEDED, ExecutionStatus.PARTIAL}:
        missing.extend(_retrieval_identity_issues(payload, context))
    missing.extend(
        f"identity.{name}"
        for name in _identity_issues(result, payload, context)
    )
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


def _validate_verification_batch(
    spec: CanonicalToolSpec, payload: Mapping[str, Any], context: TrustedQueryContext,
) -> ObservationValidation:
    """Batch success records execution; only its individual observations claim events."""
    from xihevideo_causal_qa.tools.causal.tool_specs import resolve_canonical_tool

    required = {"status", "query_snapshot_id", "scope", "candidate_ids", "results",
                "coverage", "source_refs", "provenance"}
    missing = list(required - set(payload))
    forbidden = set(payload) - required - {"health_snapshot_id"}
    missing.extend(f"identity.{name}" for name in _identity_issues(payload, payload, context))
    if payload.get("status") != ExecutionStatus.SUCCEEDED.value:
        missing.append("status.batch_executed")
    if spec.role is not CausalRole.VERIFICATION:
        missing.append("role")
    try:
        ids = CandidateVerificationBatchRequest("batch-observation", payload.get("candidate_ids")).candidate_ids
    except ContractError:
        ids = ()
        missing.append("candidate_ids")
    rows = payload.get("results")
    if not isinstance(rows, (tuple, list)) or not rows or len(rows) != len(ids):
        rows = ()
        missing.append("results")
    single_spec = resolve_canonical_tool("verify_video_candidate").spec
    all_complete = bool(rows)
    source_refs: list[str] = []
    expected_gaps: list[str] = []
    for index, row in enumerate(rows):
        prefix = f"results.{index}"
        if not isinstance(row, Mapping):
            missing.append(prefix)
            all_complete = False
            continue
        validation = validate_causal_observation(single_spec, row, context)
        if not validation.valid:
            missing.extend(f"{prefix}.{field}" for field in validation.missing_fields)
            forbidden.update(f"{prefix}.{field}" for field in validation.forbidden_fields)
            missing.append(f"{prefix}.observation")
        aggregate = row.get("verification_aggregate")
        if not isinstance(aggregate, Mapping) or aggregate.get("candidate_id") != ids[index]:
            missing.append(f"{prefix}.candidate_id")
        coverage = row.get("coverage")
        complete = isinstance(coverage, Mapping) and coverage.get("complete") is True
        all_complete = all_complete and complete and row.get("status") == "succeeded"
        child_gaps = coverage.get("gaps") if isinstance(coverage, Mapping) else None
        if not isinstance(child_gaps, (tuple, list)) or any(not isinstance(gap, str) or not gap.strip() for gap in child_gaps):
            missing.append(f"{prefix}.coverage.gaps")
        else:
            expected_gaps.extend(f"candidate:{ids[index]}:{gap}" for gap in child_gaps)
        refs = row.get("source_refs")
        if not isinstance(refs, (tuple, list)) or not refs or any(not isinstance(ref, str) or not ref.strip() for ref in refs):
            missing.append(f"{prefix}.source_refs")
        else:
            source_refs.extend(refs)
            diagnostic_refs = tuple(ref for ref in refs if ref.startswith("query-snapshot:"))
            if diagnostic_refs:
                if (row.get("status") == "succeeded" or complete
                        or tuple(refs) != (f"query-snapshot:{context.snapshot.query_snapshot_id}",)
                        or not isinstance(aggregate, Mapping)
                        or aggregate.get("event_status") != "unresolved"
                        or aggregate.get("event_fields")):
                    missing.append(f"{prefix}.diagnostic_only")
    coverage = payload.get("coverage")
    if (not isinstance(coverage, Mapping) or set(coverage) != {"complete", "gaps"}
            or type(coverage.get("complete")) is not bool or coverage["complete"] != all_complete):
        missing.append("coverage.complete")
    gaps = coverage.get("gaps") if isinstance(coverage, Mapping) else None
    if not isinstance(gaps, (tuple, list)) or tuple(gaps) != tuple(expected_gaps):
        missing.append("coverage.gaps")
    refs = payload.get("source_refs")
    if not isinstance(refs, (tuple, list)) or tuple(refs) != tuple(dict.fromkeys(source_refs)):
        missing.append("source_refs.union")
    provenance = payload.get("provenance")
    if not isinstance(provenance, (tuple, list)) or not provenance or any(not isinstance(ref, str) or not ref.strip() for ref in provenance):
        missing.append("provenance")
    valid = not missing and not forbidden
    return ObservationValidation(
        role=spec.role, valid=valid, missing_fields=tuple(sorted(set(missing))),
        forbidden_fields=tuple(sorted(forbidden)),
        error_code=None if valid else ErrorCode.OBSERVATION_INVALID,
    )


def validate_failure_observation(payload: Mapping[str, Any], context: TrustedQueryContext) -> None:
    """Validate executor-generated diagnostics without granting evidence authority."""
    status = ExecutionStatus(payload.get("status"))
    invalid = (
        status not in _TECHNICAL_FAILURE_STATUSES
        or _non_success_missing(CausalRole.LOCALIZATION, status, payload)
        or _identity_issues(payload, payload, context)
        or _walk_semantic_tokens(payload)
        or {"answer", "final_answer", "causal_edge"}.intersection(_walk_keys(payload))
    )
    if invalid:
        raise ContractError(ErrorCode.OBSERVATION_INVALID, "invalid executor failure diagnostics")


__all__ = ["coerce_causal_observation", "validate_causal_observation", "validate_failure_observation"]
