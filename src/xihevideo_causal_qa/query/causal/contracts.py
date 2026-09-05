from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Mapping

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.revision_contracts import ScopeContext


CAUSAL_SCHEMA_VERSION = "1.0.0"


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )


class CausalRole(str, Enum):
    LOCALIZATION = "localization"
    RETRIEVAL = "retrieval"
    VERIFICATION = "verification"
    BOUNDARY_REFINEMENT = "boundary_refinement"
    CAUSAL_EVIDENCE = "causal_evidence"
    SUFFICIENCY = "sufficiency"


class CausalPhase(str, Enum):
    INTENT_READY = "intent_ready"
    LOCALIZATION_PLANNING = "localization_planning"
    ANCHOR_LOCALIZE = "anchor_localize"
    ANCHOR_RANK = "anchor_rank"
    EMBEDDING_DECISION = "embedding_decision"
    EXPAND_SIMILAR_OCCURRENCES = "expand_similar_occurrences"
    ANCHOR_CONFIRM = "anchor_confirm"
    QUERY_ONLY_FALLBACK = "query_only_fallback"
    SELECTED_ANCHOR = "selected_anchor"
    BOUNDARY_REFINE = "boundary_refine"
    TEMPORAL_EXPAND = "temporal_expand"
    EVIDENCE_ASSEMBLE = "evidence_assemble"
    SUFFICIENCY_DECISION = "sufficiency_decision"
    MEDIA_CONTEXT = "media_context"
    MEDIA_ANALYZE = "media_analyze"
    SUFFICIENCY_DECISION_ONCE = "sufficiency_decision_once"
    ANSWER_COMPOSE = "answer_compose"
    UNRESOLVED = "unresolved"


_TRANSITIONS: dict[tuple[CausalPhase, str], CausalPhase] = {
    (CausalPhase.INTENT_READY, "localization_planning"): CausalPhase.LOCALIZATION_PLANNING,
    (CausalPhase.LOCALIZATION_PLANNING, "anchor_localize"): CausalPhase.ANCHOR_LOCALIZE,
    (CausalPhase.ANCHOR_LOCALIZE, "anchor_rank"): CausalPhase.ANCHOR_RANK,
    (CausalPhase.ANCHOR_RANK, "embedding_decision"): CausalPhase.EMBEDDING_DECISION,
    (CausalPhase.ANCHOR_RANK, "query_only_fallback"): CausalPhase.QUERY_ONLY_FALLBACK,
    (
        CausalPhase.EMBEDDING_DECISION,
        "expand_similar_occurrences",
    ): CausalPhase.EXPAND_SIMILAR_OCCURRENCES,
    (CausalPhase.EMBEDDING_DECISION, "anchor_confirm"): CausalPhase.ANCHOR_CONFIRM,
    (
        CausalPhase.EXPAND_SIMILAR_OCCURRENCES,
        "anchor_confirm",
    ): CausalPhase.ANCHOR_CONFIRM,
    (CausalPhase.ANCHOR_CONFIRM, "selected_anchor"): CausalPhase.SELECTED_ANCHOR,
    (CausalPhase.ANCHOR_CONFIRM, "query_only_fallback"): CausalPhase.QUERY_ONLY_FALLBACK,
    (CausalPhase.ANCHOR_CONFIRM, "unresolved"): CausalPhase.UNRESOLVED,
    (CausalPhase.QUERY_ONLY_FALLBACK, "anchor_confirm"): CausalPhase.ANCHOR_CONFIRM,
    (CausalPhase.QUERY_ONLY_FALLBACK, "unresolved"): CausalPhase.UNRESOLVED,
    (CausalPhase.SELECTED_ANCHOR, "boundary_refine"): CausalPhase.BOUNDARY_REFINE,
    (CausalPhase.SELECTED_ANCHOR, "temporal_expand"): CausalPhase.TEMPORAL_EXPAND,
    (CausalPhase.BOUNDARY_REFINE, "temporal_expand"): CausalPhase.TEMPORAL_EXPAND,
    (CausalPhase.TEMPORAL_EXPAND, "evidence_assemble"): CausalPhase.EVIDENCE_ASSEMBLE,
    (
        CausalPhase.EVIDENCE_ASSEMBLE,
        "sufficiency_decision",
    ): CausalPhase.SUFFICIENCY_DECISION,
    (CausalPhase.SUFFICIENCY_DECISION, "answer_compose"): CausalPhase.ANSWER_COMPOSE,
    (CausalPhase.SUFFICIENCY_DECISION, "unresolved"): CausalPhase.UNRESOLVED,
    (CausalPhase.SUFFICIENCY_DECISION, "media_context"): CausalPhase.MEDIA_CONTEXT,
    (CausalPhase.MEDIA_CONTEXT, "media_analyze"): CausalPhase.MEDIA_ANALYZE,
    (
        CausalPhase.MEDIA_ANALYZE,
        "sufficiency_decision_once",
    ): CausalPhase.SUFFICIENCY_DECISION_ONCE,
    (
        CausalPhase.SUFFICIENCY_DECISION_ONCE,
        "answer_compose",
    ): CausalPhase.ANSWER_COMPOSE,
    (CausalPhase.SUFFICIENCY_DECISION_ONCE, "unresolved"): CausalPhase.UNRESOLVED,
}


_PRE_LOCALIZATION_PHASES = {
    CausalPhase.INTENT_READY,
    CausalPhase.LOCALIZATION_PLANNING,
    CausalPhase.ANCHOR_LOCALIZE,
    CausalPhase.ANCHOR_RANK,
}


@dataclass(frozen=True, slots=True)
class TransitionDecision:
    current_phase: CausalPhase
    action: str
    allowed: bool
    next_phase: CausalPhase | None
    error_code: ErrorCode | None
    reason: str


def validate_phase_transition(
    current: CausalPhase,
    action: str,
) -> TransitionDecision:
    try:
        current_phase = CausalPhase(current)
    except ValueError:
        return TransitionDecision(
            current_phase=CausalPhase.UNRESOLVED,
            action=action,
            allowed=False,
            next_phase=None,
            error_code=ErrorCode.INVALID_PHASE_TRANSITION,
            reason="current phase is unknown",
        )
    target = _TRANSITIONS.get((current_phase, action))
    if target is not None:
        return TransitionDecision(
            current_phase=current_phase,
            action=action,
            allowed=True,
            next_phase=target,
            error_code=None,
            reason="transition allowed by frozen phase matrix",
        )

    if action == "expand_similar_occurrences" and current_phase in _PRE_LOCALIZATION_PHASES:
        error_code = ErrorCode.EMBEDDING_BEFORE_LOCALIZATION
        reason = "embedding expansion requires completed localization and an explicit decision"
    elif action in {"answer_compose", "final_answer"}:
        error_code = ErrorCode.SUFFICIENCY_FAILED
        reason = "answer composition requires a successful code-owned sufficiency decision"
    else:
        error_code = ErrorCode.INVALID_PHASE_TRANSITION
        reason = "transition is not present in the frozen phase matrix"
    return TransitionDecision(
        current_phase=current_phase,
        action=action,
        allowed=False,
        next_phase=None,
        error_code=error_code,
        reason=reason,
    )


@dataclass(frozen=True, slots=True)
class ObservationValidation:
    role: CausalRole
    valid: bool
    missing_fields: tuple[str, ...] = ()
    forbidden_fields: tuple[str, ...] = ()
    error_code: ErrorCode | None = None


_REQUIRED_SUCCESS_FIELDS: dict[CausalRole, frozenset[str]] = {
    CausalRole.LOCALIZATION: frozenset(
        {
            "status",
            "localization_observations",
            "retrieval_seeds",
            "coverage",
            "provenance",
            "source_refs",
        }
    ),
    CausalRole.RETRIEVAL: frozenset(
        {"status", "candidates", "coverage", "provenance", "source_refs"}
    ),
    CausalRole.VERIFICATION: frozenset(
        {"status", "verification_aggregate", "coverage", "provenance", "source_refs"}
    ),
    CausalRole.BOUNDARY_REFINEMENT: frozenset(
        {"status", "boundary_refinement", "provenance", "source_refs"}
    ),
    CausalRole.CAUSAL_EVIDENCE: frozenset(
        {
            "status",
            "before",
            "target",
            "after",
            "coverage",
            "provenance",
            "source_refs",
        }
    ),
    CausalRole.SUFFICIENCY: frozenset(
        {"status", "sufficient", "reason_code", "evidence_refs"}
    ),
}


_FORBIDDEN_FIELDS: dict[CausalRole, frozenset[str]] = {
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


def validate_tool_observation(
    role: CausalRole,
    payload: Mapping[str, Any],
) -> ObservationValidation:
    resolved_role = CausalRole(role)
    if not isinstance(payload, Mapping):
        return ObservationValidation(
            role=resolved_role,
            valid=False,
            error_code=ErrorCode.OBSERVATION_INVALID,
        )
    forbidden = tuple(sorted(_FORBIDDEN_FIELDS[resolved_role].intersection(payload)))
    missing: tuple[str, ...] = ()
    if payload.get("status") == "succeeded":
        missing = tuple(sorted(_REQUIRED_SUCCESS_FIELDS[resolved_role].difference(payload)))
    elif "status" not in payload:
        missing = ("status",)
    valid = not missing and not forbidden
    return ObservationValidation(
        role=resolved_role,
        valid=valid,
        missing_fields=missing,
        forbidden_fields=forbidden,
        error_code=None if valid else ErrorCode.OBSERVATION_INVALID,
    )


@dataclass(frozen=True, slots=True)
class QueryRequest:
    run_id: str
    original_user_query_text: str
    optional_query_rewrites: tuple[str, ...]
    scope: ScopeContext
    media_fingerprint: str
    base_index_revision: str
    index_generations: tuple[str, ...]
    created_at: datetime

    def __post_init__(self) -> None:
        for name in (
            "run_id",
            "original_user_query_text",
            "media_fingerprint",
            "base_index_revision",
        ):
            _require_text(name, getattr(self, name))
        if not self.index_generations or any(not item for item in self.index_generations):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "index_generations must contain at least one immutable generation",
            )
        rewrites = tuple(self.optional_query_rewrites)
        if any(not isinstance(item, str) or not item.strip() for item in rewrites):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "optional query rewrites must be non-empty strings",
            )
        object.__setattr__(self, "optional_query_rewrites", rewrites)
        object.__setattr__(self, "index_generations", tuple(self.index_generations))
        if self.created_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "created_at must be timezone-aware",
            )


@dataclass(frozen=True, slots=True)
class PolicySnapshot:
    policy_version: str
    retrieval_profile_version: str
    adaptive_candidate_policy_id: str
    adaptive_candidate_policy_version: str
    sufficiency_policy_version: str
    main_model_id: str
    main_model_version: str
    allowed_tools_digest: str
    deadline: datetime
    budget: Mapping[str, int | float]

    def __post_init__(self) -> None:
        for name in (
            "policy_version",
            "retrieval_profile_version",
            "adaptive_candidate_policy_id",
            "adaptive_candidate_policy_version",
            "sufficiency_policy_version",
            "main_model_id",
            "main_model_version",
            "allowed_tools_digest",
        ):
            _require_text(name, getattr(self, name))
        if self.deadline.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "deadline must be timezone-aware",
            )
        frozen_budget = freeze_value(dict(self.budget))
        if any(value < 0 for value in frozen_budget.values()):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "budget values cannot be negative",
            )
        object.__setattr__(self, "budget", frozen_budget)


@dataclass(frozen=True, slots=True)
class QuerySnapshot:
    query_snapshot_id: str
    run_id: str
    scope: ScopeContext
    media_fingerprint: str
    original_user_query_text: str
    original_user_query_digest: str
    optional_query_rewrites: tuple[str, ...]
    rewrite_digests: tuple[str, ...]
    base_index_revision: str
    index_generations: tuple[str, ...]
    policy_version: str
    retrieval_profile_version: str
    adaptive_candidate_policy_id: str
    adaptive_candidate_policy_version: str
    sufficiency_policy_version: str
    main_model_id: str
    main_model_version: str
    allowed_tools_digest: str
    deadline: datetime
    budget: Mapping[str, int | float]
    created_at: datetime

    def digest(self) -> str:
        return sha256_digest(self)


def build_query_snapshot(request: QueryRequest, policy: PolicySnapshot) -> QuerySnapshot:
    original_digest = sha256_digest(request.original_user_query_text)
    rewrite_digests = tuple(sha256_digest(item) for item in request.optional_query_rewrites)
    snapshot_payload = {
        "run_id": request.run_id,
        "scope": request.scope,
        "media_fingerprint": request.media_fingerprint,
        "original_user_query_digest": original_digest,
        "rewrite_digests": rewrite_digests,
        "base_index_revision": request.base_index_revision,
        "index_generations": request.index_generations,
        "policy": policy,
        "created_at": request.created_at,
    }
    snapshot_digest = sha256_digest(snapshot_payload)
    return QuerySnapshot(
        query_snapshot_id=f"snapshot-{snapshot_digest.split(':', 1)[1][:24]}",
        run_id=request.run_id,
        scope=request.scope,
        media_fingerprint=request.media_fingerprint,
        original_user_query_text=request.original_user_query_text,
        original_user_query_digest=original_digest,
        optional_query_rewrites=request.optional_query_rewrites,
        rewrite_digests=rewrite_digests,
        base_index_revision=request.base_index_revision,
        index_generations=request.index_generations,
        policy_version=policy.policy_version,
        retrieval_profile_version=policy.retrieval_profile_version,
        adaptive_candidate_policy_id=policy.adaptive_candidate_policy_id,
        adaptive_candidate_policy_version=policy.adaptive_candidate_policy_version,
        sufficiency_policy_version=policy.sufficiency_policy_version,
        main_model_id=policy.main_model_id,
        main_model_version=policy.main_model_version,
        allowed_tools_digest=policy.allowed_tools_digest,
        deadline=policy.deadline,
        budget=policy.budget,
        created_at=request.created_at,
    )


CAUSAL_SCHEMA_DIGEST = sha256_digest(
    {
        "version": CAUSAL_SCHEMA_VERSION,
        "roles": tuple(role.value for role in CausalRole),
        "phases": tuple(phase.value for phase in CausalPhase),
        "transitions": tuple(
            sorted((current.value, action, target.value) for (current, action), target in _TRANSITIONS.items())
        ),
        "query_snapshot_fields": tuple(QuerySnapshot.__dataclass_fields__),
    }
)


__all__ = [
    "CAUSAL_SCHEMA_DIGEST",
    "CAUSAL_SCHEMA_VERSION",
    "CausalPhase",
    "CausalRole",
    "ObservationValidation",
    "PolicySnapshot",
    "QueryRequest",
    "QuerySnapshot",
    "TransitionDecision",
    "build_query_snapshot",
    "validate_phase_transition",
    "validate_tool_observation",
]
