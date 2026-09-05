from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping

from xihevideo_causal_qa.contracts import freeze_value, sha256_digest
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.services.revision_contracts import (
    GlobalTimeSpan,
    ScopeContext,
    validate_revision_scope,
)


CAUSAL_SCHEMA_VERSION = "1.1.0"


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must be a non-empty string",
            details={"field": name},
        )


def _freeze_refs(
    name: str,
    values: tuple[str, ...],
    *,
    required: bool = False,
) -> tuple[str, ...]:
    frozen = tuple(values)
    if required and not frozen:
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must contain at least one reference",
        )
    if any(not isinstance(value, str) or not value.strip() for value in frozen):
        raise ContractError(
            ErrorCode.CONTRACT_INVALID,
            f"{name} must contain only non-empty references",
        )
    return frozen


class CausalRole(str, Enum):
    LOCALIZATION = "localization"
    RETRIEVAL = "retrieval"
    VERIFICATION = "verification"
    BOUNDARY_REFINEMENT = "boundary_refinement"
    CAUSAL_EVIDENCE = "causal_evidence"
    SUFFICIENCY = "sufficiency"


CANONICAL_TOOL_ALIASES: Mapping[str, str] = MappingProxyType(
    {
        "locate_video_candidates": "locate_video_candidates",
        "locate_with_small_model": "locate_video_candidates",
        "locate_candidate": "locate_video_candidates",
        "search_video_embeddings": "search_video_embeddings",
        "expand_similar_occurrences": "expand_similar_occurrences",
        "verify_video_candidate": "verify_video_candidate",
        "verify_candidate": "verify_video_candidate",
        "refine_span_boundary": "refine_span_boundary",
        "retrieve_causal_evidence": "retrieve_causal_evidence",
        "search_temporal_evidence": "search_temporal_evidence",
        "check_causal_sufficiency": "check_causal_sufficiency",
    }
)


def resolve_canonical_tool_name(name_or_alias: str) -> str:
    _require_text("name_or_alias", name_or_alias)
    canonical = CANONICAL_TOOL_ALIASES.get(name_or_alias)
    if canonical is None:
        raise ContractError(
            ErrorCode.UNKNOWN_TOOL_ALIAS,
            "tool name or alias is not present in the frozen causal registry",
            details={"name_or_alias": name_or_alias},
        )
    return canonical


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

_CONTROLLER_OWNED_ACTIONS = frozenset(
    {
        "query_only_fallback",
        "sufficiency_decision",
        "sufficiency_decision_once",
        "answer_compose",
    }
)


def _transition_state_id(payload: Mapping[str, Any]) -> str:
    digest = sha256_digest(payload)
    return f"transition-state-{digest.split(':', 1)[1][:24]}"


@dataclass(frozen=True, slots=True)
class TransitionState:
    state_id: str
    controller_id: str
    query_snapshot_id: str
    run_id: str
    scope: ScopeContext
    current_phase: CausalPhase
    base_index_revision: str
    index_generations: tuple[str, ...]
    query_only_fallback_used: bool
    sequence_no: int
    previous_state_id: str | None
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "state_id",
            "controller_id",
            "query_snapshot_id",
            "run_id",
            "base_index_revision",
        ):
            _require_text(name, getattr(self, name))
        if not isinstance(self.scope, ScopeContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "transition states require a typed revision scope",
            )
        object.__setattr__(self, "current_phase", CausalPhase(self.current_phase))
        object.__setattr__(
            self,
            "index_generations",
            _freeze_refs("index_generations", self.index_generations, required=True),
        )
        if not isinstance(self.query_only_fallback_used, bool):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "query_only_fallback_used must be a boolean",
            )
        if (
            isinstance(self.sequence_no, bool)
            or not isinstance(self.sequence_no, int)
            or self.sequence_no < 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "transition sequence_no must be a non-negative integer",
            )
        if self.sequence_no == 0:
            if self.current_phase is not CausalPhase.INTENT_READY:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "the initial transition state must be intent_ready",
                )
            if self.previous_state_id is not None:
                raise ContractError(
                    ErrorCode.CONTRACT_INVALID,
                    "the initial transition state cannot have a predecessor",
                )
        else:
            _require_text("previous_state_id", self.previous_state_id)
        object.__setattr__(
            self,
            "provenance",
            _freeze_refs("provenance", self.provenance, required=True),
        )
        payload = {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name != "state_id"
        }
        expected_state_id = _transition_state_id(payload)
        if self.state_id != expected_state_id:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "transition state identity does not match its immutable contents",
                details={
                    "expected_state_id": expected_state_id,
                    "actual_state_id": self.state_id,
                },
            )

    @classmethod
    def _create(cls, **values: Any) -> "TransitionState":
        payload = dict(values)
        return cls(state_id=_transition_state_id(payload), **payload)


@dataclass(frozen=True, slots=True)
class TransitionDecision:
    current_phase: CausalPhase
    action: str
    allowed: bool
    next_phase: CausalPhase | None
    error_code: ErrorCode | None
    reason: str
    next_state: TransitionState | None = None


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
        if action in _CONTROLLER_OWNED_ACTIONS:
            return TransitionDecision(
                current_phase=current_phase,
                action=action,
                allowed=False,
                next_phase=None,
                error_code=(
                    ErrorCode.SUFFICIENCY_FAILED
                    if action == "answer_compose"
                    else ErrorCode.INVALID_PHASE_TRANSITION
                ),
                reason="controller-owned transition requires registered one-shot state",
            )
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
    try:
        status = ExecutionStatus(payload.get("status"))
    except (TypeError, ValueError):
        return ObservationValidation(
            role=resolved_role,
            valid=False,
            error_code=ErrorCode.OBSERVATION_INVALID,
        )
    if status is ExecutionStatus.SUCCEEDED:
        missing = tuple(sorted(_REQUIRED_SUCCESS_FIELDS[resolved_role].difference(payload)))
    valid = not missing and not forbidden
    return ObservationValidation(
        role=resolved_role,
        valid=valid,
        missing_fields=missing,
        forbidden_fields=forbidden,
        error_code=None if valid else ErrorCode.OBSERVATION_INVALID,
    )


class ActionPhase(str, Enum):
    ONSET = "onset"
    ONGOING = "ongoing"
    OFFSET = "offset"
    TERMINAL = "terminal"
    OPPOSITE = "opposite"
    UNKNOWN = "unknown"


class BoundaryPrecision(str, Enum):
    COARSE = "coarse"
    REFINED = "refined"
    EXACT = "exact"


class ObservationStatus(str, Enum):
    OBSERVED = "observed"
    UNRESOLVED = "unresolved"
    STALE = "stale"
    INVALID = "invalid"


class VisibilityScope(str, Enum):
    BASE_REVISION = "base_revision"
    QUERY_OVERLAY = "query_overlay"


class OccurrenceVerificationStatus(str, Enum):
    CANDIDATE = "candidate"
    CONFIRMED = "confirmed"
    EXCLUDED = "excluded"
    UNRESOLVED = "unresolved"


class OccurrenceFreshness(str, Enum):
    FRESH = "fresh"
    STALE = "stale"
    INVALID = "invalid"


class AnswerStatus(str, Enum):
    ANSWERED = "answered"
    ANSWERED_WITH_LIMITATIONS = "answered_with_limitations"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    UNRESOLVED = "unresolved"
    EVENT_ABSENT = "event_absent"


@dataclass(frozen=True, slots=True)
class ActionObservation:
    observation_id: str
    scope: ScopeContext
    span: GlobalTimeSpan
    processing_shard_id: str
    analysis_window_id: str
    physical_segment_id: str | None
    action_type: str
    normalized_action_type: str
    action_phase: ActionPhase
    subject_refs: tuple[str, ...]
    object_refs: tuple[str, ...]
    source_model: str
    model_version: str
    evidence_refs: tuple[str, ...]
    root_evidence_family_ids: tuple[str, ...]
    status: ObservationStatus
    visibility_scope: VisibilityScope
    run_id: str | None
    provenance: tuple[str, ...]
    created_at: datetime

    def __post_init__(self) -> None:
        for name in (
            "observation_id",
            "processing_shard_id",
            "analysis_window_id",
            "action_type",
            "normalized_action_type",
            "source_model",
            "model_version",
        ):
            _require_text(name, getattr(self, name))
        if self.physical_segment_id is not None:
            _require_text("physical_segment_id", self.physical_segment_id)
        if not isinstance(self.scope, ScopeContext) or not isinstance(
            self.span, GlobalTimeSpan
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "action observations require typed scope and global PTS span",
            )
        try:
            object.__setattr__(self, "action_phase", ActionPhase(self.action_phase))
            object.__setattr__(self, "status", ObservationStatus(self.status))
            object.__setattr__(
                self,
                "visibility_scope",
                VisibilityScope(self.visibility_scope),
            )
        except ValueError as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "action observation contains an unknown enum value",
            ) from exc
        object.__setattr__(self, "subject_refs", _freeze_refs("subject_refs", self.subject_refs))
        object.__setattr__(self, "object_refs", _freeze_refs("object_refs", self.object_refs))
        object.__setattr__(
            self,
            "evidence_refs",
            _freeze_refs("evidence_refs", self.evidence_refs, required=True),
        )
        object.__setattr__(
            self,
            "root_evidence_family_ids",
            _freeze_refs(
                "root_evidence_family_ids",
                self.root_evidence_family_ids,
                required=True,
            ),
        )
        object.__setattr__(
            self,
            "provenance",
            _freeze_refs("provenance", self.provenance, required=True),
        )
        if self.visibility_scope is VisibilityScope.QUERY_OVERLAY:
            _require_text("run_id", self.run_id)
        elif self.run_id is not None:
            _require_text("run_id", self.run_id)
        if self.created_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "created_at must be timezone-aware",
            )

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class EventOccurrence:
    occurrence_id: str
    occurrence_revision_id: str
    occurrence_revision: int
    canonical_event_id: str | None
    scope: ScopeContext
    span: GlobalTimeSpan
    action_type: str
    subject_refs: tuple[str, ...]
    object_refs: tuple[str, ...]
    member_observation_ids: tuple[str, ...]
    supporting_evidence_ids: tuple[str, ...]
    contradicting_evidence_ids: tuple[str, ...]
    verification_aggregate_id: str
    boundary_refinement_result_id: str | None
    boundary_precision: BoundaryPrecision
    verification_status: OccurrenceVerificationStatus
    stale_status: OccurrenceFreshness
    base_index_revision: str
    index_generations: tuple[str, ...]
    provenance: tuple[str, ...]
    created_at: datetime

    def __post_init__(self) -> None:
        for name in (
            "occurrence_id",
            "occurrence_revision_id",
            "action_type",
            "verification_aggregate_id",
            "base_index_revision",
        ):
            _require_text(name, getattr(self, name))
        if self.canonical_event_id is not None:
            _require_text("canonical_event_id", self.canonical_event_id)
        if self.boundary_refinement_result_id is not None:
            _require_text(
                "boundary_refinement_result_id",
                self.boundary_refinement_result_id,
            )
        if (
            isinstance(self.occurrence_revision, bool)
            or not isinstance(self.occurrence_revision, int)
            or self.occurrence_revision <= 0
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "occurrence_revision must be a positive integer",
            )
        if not isinstance(self.scope, ScopeContext) or not isinstance(
            self.span, GlobalTimeSpan
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "event occurrences require typed scope and global PTS span",
            )
        try:
            object.__setattr__(
                self,
                "boundary_precision",
                BoundaryPrecision(self.boundary_precision),
            )
            object.__setattr__(
                self,
                "verification_status",
                OccurrenceVerificationStatus(self.verification_status),
            )
            object.__setattr__(
                self,
                "stale_status",
                OccurrenceFreshness(self.stale_status),
            )
        except ValueError as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "event occurrence contains an unknown enum value",
            ) from exc
        for name, required in (
            ("subject_refs", False),
            ("object_refs", False),
            ("member_observation_ids", True),
            ("supporting_evidence_ids", True),
            ("contradicting_evidence_ids", False),
            ("index_generations", True),
            ("provenance", True),
        ):
            object.__setattr__(
                self,
                name,
                _freeze_refs(name, getattr(self, name), required=required),
            )
        if self.created_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "created_at must be timezone-aware",
            )

    def digest(self) -> str:
        return sha256_digest(self)


@dataclass(frozen=True, slots=True)
class AnswerEnvelope:
    answer_status: AnswerStatus
    occurrences: tuple[EventOccurrence, ...]
    scope: ScopeContext
    base_index_revision: str
    index_generations: tuple[str, ...]
    sufficiency_decision_id: str
    provenance: tuple[str, ...]
    event_absence_proof_id: str | None = None

    def __post_init__(self) -> None:
        try:
            object.__setattr__(self, "answer_status", AnswerStatus(self.answer_status))
        except ValueError as exc:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "answer_status is not recognized",
            ) from exc
        if not isinstance(self.scope, ScopeContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "answer envelopes require a typed revision scope",
            )
        _require_text("base_index_revision", self.base_index_revision)
        object.__setattr__(
            self,
            "index_generations",
            _freeze_refs("index_generations", self.index_generations, required=True),
        )
        _require_text("sufficiency_decision_id", self.sufficiency_decision_id)
        occurrences = tuple(self.occurrences)
        if self.answer_status in {
            AnswerStatus.ANSWERED,
            AnswerStatus.ANSWERED_WITH_LIMITATIONS,
        } and not occurrences:
            raise ContractError(
                ErrorCode.CANDIDATE_UNVERIFIED,
                "answered envelopes require at least one confirmed occurrence",
            )
        if self.answer_status not in {
            AnswerStatus.ANSWERED,
            AnswerStatus.ANSWERED_WITH_LIMITATIONS,
        } and occurrences:
            raise ContractError(
                ErrorCode.CANDIDATE_UNVERIFIED,
                "non-answer terminal envelopes cannot carry event occurrences",
            )
        if self.answer_status is AnswerStatus.EVENT_ABSENT:
            if (
                not isinstance(self.event_absence_proof_id, str)
                or not self.event_absence_proof_id.strip()
            ):
                raise ContractError(
                    ErrorCode.INVALID_SEMANTIC_CONVERSION,
                    "event_absent envelopes require a typed absence proof reference",
                )
        elif self.event_absence_proof_id is not None:
            raise ContractError(
                ErrorCode.INVALID_SEMANTIC_CONVERSION,
                "only event_absent envelopes may reference an absence proof",
            )
        for occurrence in occurrences:
            if not isinstance(occurrence, EventOccurrence):
                raise ContractError(
                    ErrorCode.CANDIDATE_UNVERIFIED,
                    "answer references must resolve to EventOccurrence objects",
                )
            if (
                occurrence.verification_status
                is not OccurrenceVerificationStatus.CONFIRMED
                or occurrence.stale_status is not OccurrenceFreshness.FRESH
            ):
                raise ContractError(
                    ErrorCode.CANDIDATE_UNVERIFIED,
                    "answers may reference only confirmed fresh event occurrences",
                    details={"occurrence_id": occurrence.occurrence_id},
                )
            validate_revision_scope(self.scope, occurrence.scope)
            if (
                occurrence.base_index_revision != self.base_index_revision
                or occurrence.index_generations != self.index_generations
            ):
                raise ContractError(
                    ErrorCode.CANDIDATE_UNVERIFIED,
                    "answer occurrence is bound to another index snapshot",
                    details={"occurrence_id": occurrence.occurrence_id},
                )
        object.__setattr__(self, "occurrences", occurrences)
        object.__setattr__(
            self,
            "provenance",
            _freeze_refs("provenance", self.provenance, required=True),
        )


@dataclass(frozen=True, slots=True)
class QueryRequest:
    run_id: str
    original_user_query_text: str
    optional_query_rewrites: tuple[str, ...]
    scope: ScopeContext
    search_span: GlobalTimeSpan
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
        if not isinstance(self.scope, ScopeContext) or not isinstance(
            self.search_span, GlobalTimeSpan
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "query requests require typed scope and global search span",
            )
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
    search_span: GlobalTimeSpan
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

    def __post_init__(self) -> None:
        for name in (
            "query_snapshot_id",
            "run_id",
            "media_fingerprint",
            "original_user_query_text",
            "original_user_query_digest",
            "base_index_revision",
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
        if not isinstance(self.scope, ScopeContext) or not isinstance(
            self.search_span, GlobalTimeSpan
        ):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "query snapshots require typed scope and global search span",
            )
        rewrites = tuple(self.optional_query_rewrites)
        rewrite_digests = tuple(self.rewrite_digests)
        index_generations = _freeze_refs(
            "index_generations",
            self.index_generations,
            required=True,
        )
        if any(not isinstance(item, str) or not item.strip() for item in rewrites):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "optional query rewrites must be non-empty strings",
            )
        expected_original_digest = sha256_digest(self.original_user_query_text)
        expected_rewrite_digests = tuple(sha256_digest(item) for item in rewrites)
        if self.original_user_query_digest != expected_original_digest:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "original query text and digest diverged",
            )
        if rewrite_digests != expected_rewrite_digests:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "query rewrite text and digest sequence diverged",
            )
        if self.deadline.tzinfo is None or self.created_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "query snapshot timestamps must be timezone-aware",
            )
        frozen_budget = freeze_value(dict(self.budget))
        if any(value < 0 for value in frozen_budget.values()):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "budget values cannot be negative",
            )
        object.__setattr__(self, "optional_query_rewrites", rewrites)
        object.__setattr__(self, "rewrite_digests", rewrite_digests)
        object.__setattr__(self, "index_generations", index_generations)
        object.__setattr__(self, "budget", frozen_budget)
        identity_payload = {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name != "query_snapshot_id"
        }
        expected_snapshot_id = _query_snapshot_id(identity_payload)
        if self.query_snapshot_id != expected_snapshot_id:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "query snapshot identity does not match its immutable contents",
                details={
                    "expected_query_snapshot_id": expected_snapshot_id,
                    "actual_query_snapshot_id": self.query_snapshot_id,
                },
            )

    def digest(self) -> str:
        return sha256_digest(self)


def _query_snapshot_id(snapshot_payload: Mapping[str, Any]) -> str:
    snapshot_digest = sha256_digest(snapshot_payload)
    return f"snapshot-{snapshot_digest.split(':', 1)[1][:24]}"


def build_query_snapshot(request: QueryRequest, policy: PolicySnapshot) -> QuerySnapshot:
    original_digest = sha256_digest(request.original_user_query_text)
    rewrite_digests = tuple(sha256_digest(item) for item in request.optional_query_rewrites)
    snapshot_payload = {
        "run_id": request.run_id,
        "scope": request.scope,
        "search_span": request.search_span,
        "media_fingerprint": request.media_fingerprint,
        "original_user_query_text": request.original_user_query_text,
        "original_user_query_digest": original_digest,
        "optional_query_rewrites": request.optional_query_rewrites,
        "rewrite_digests": rewrite_digests,
        "base_index_revision": request.base_index_revision,
        "index_generations": request.index_generations,
        "policy_version": policy.policy_version,
        "retrieval_profile_version": policy.retrieval_profile_version,
        "adaptive_candidate_policy_id": policy.adaptive_candidate_policy_id,
        "adaptive_candidate_policy_version": policy.adaptive_candidate_policy_version,
        "sufficiency_policy_version": policy.sufficiency_policy_version,
        "main_model_id": policy.main_model_id,
        "main_model_version": policy.main_model_version,
        "allowed_tools_digest": policy.allowed_tools_digest,
        "deadline": policy.deadline,
        "budget": policy.budget,
        "created_at": request.created_at,
    }
    return QuerySnapshot(
        query_snapshot_id=_query_snapshot_id(snapshot_payload),
        **snapshot_payload,
    )


def _sufficiency_receipt_id(payload: Mapping[str, Any]) -> str:
    digest = sha256_digest(payload)
    return f"sufficiency-receipt-{digest.split(':', 1)[1][:24]}"


@dataclass(frozen=True, slots=True)
class SufficiencyReceipt:
    receipt_id: str
    controller_id: str
    query_snapshot_id: str
    run_id: str
    scope: ScopeContext
    base_index_revision: str
    index_generations: tuple[str, ...]
    transition_state_id: str
    decision_phase: CausalPhase
    passed: bool
    reason_code: str
    evidence_refs: tuple[str, ...]
    claim_audit_digest: str
    final_gate_digest: str
    decided_at: datetime
    provenance: tuple[str, ...]

    def __post_init__(self) -> None:
        for name in (
            "receipt_id",
            "controller_id",
            "query_snapshot_id",
            "run_id",
            "base_index_revision",
            "transition_state_id",
            "reason_code",
            "claim_audit_digest",
            "final_gate_digest",
        ):
            _require_text(name, getattr(self, name))
        if not isinstance(self.scope, ScopeContext):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "sufficiency receipts require a typed revision scope",
            )
        object.__setattr__(
            self,
            "index_generations",
            _freeze_refs("index_generations", self.index_generations, required=True),
        )
        object.__setattr__(self, "decision_phase", CausalPhase(self.decision_phase))
        if self.decision_phase not in {
            CausalPhase.SUFFICIENCY_DECISION,
            CausalPhase.SUFFICIENCY_DECISION_ONCE,
        }:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "sufficiency receipt must bind a sufficiency decision phase",
            )
        if not isinstance(self.passed, bool):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "sufficiency receipt passed must be a boolean",
            )
        object.__setattr__(
            self,
            "evidence_refs",
            _freeze_refs("evidence_refs", self.evidence_refs, required=self.passed),
        )
        object.__setattr__(
            self,
            "provenance",
            _freeze_refs("provenance", self.provenance, required=True),
        )
        if self.decided_at.tzinfo is None:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "sufficiency receipt decided_at must be timezone-aware",
            )
        payload = {
            name: getattr(self, name)
            for name in self.__dataclass_fields__
            if name != "receipt_id"
        }
        expected_receipt_id = _sufficiency_receipt_id(payload)
        if self.receipt_id != expected_receipt_id:
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "sufficiency receipt identity does not match its immutable contents",
                details={
                    "expected_receipt_id": expected_receipt_id,
                    "actual_receipt_id": self.receipt_id,
                },
            )

    @classmethod
    def _create(cls, **values: Any) -> "SufficiencyReceipt":
        payload = dict(values)
        return cls(receipt_id=_sufficiency_receipt_id(payload), **payload)


class CausalTransitionController:
    def __init__(
        self,
        snapshot: QuerySnapshot,
        *,
        controller_id: str,
        provenance: tuple[str, ...],
    ) -> None:
        if not isinstance(snapshot, QuerySnapshot):
            raise ContractError(
                ErrorCode.CONTRACT_INVALID,
                "transition controller requires a frozen QuerySnapshot",
            )
        _require_text("controller_id", controller_id)
        self._snapshot = snapshot
        self._controller_id = controller_id
        self._provenance = _freeze_refs("provenance", provenance, required=True)
        self._states: dict[str, TransitionState] = {}
        self._consumed_state_ids: set[str] = set()
        self._receipts: dict[str, SufficiencyReceipt] = {}

    def initial_state(self) -> TransitionState:
        state = TransitionState._create(
            controller_id=self._controller_id,
            query_snapshot_id=self._snapshot.query_snapshot_id,
            run_id=self._snapshot.run_id,
            scope=self._snapshot.scope,
            current_phase=CausalPhase.INTENT_READY,
            base_index_revision=self._snapshot.base_index_revision,
            index_generations=self._snapshot.index_generations,
            query_only_fallback_used=False,
            sequence_no=0,
            previous_state_id=None,
            provenance=tuple(
                dict.fromkeys(
                    (*self._provenance, f"query_snapshot:{self._snapshot.query_snapshot_id}")
                )
            ),
        )
        registered = self._states.setdefault(state.state_id, state)
        return registered

    def apply_model_action(
        self,
        state: TransitionState,
        action: str,
    ) -> TransitionDecision:
        rejection = self._state_rejection(state, action)
        if rejection is not None:
            return rejection
        if action in _CONTROLLER_OWNED_ACTIONS:
            return self._reject(
                state,
                action,
                ErrorCode.SUFFICIENCY_FAILED
                if action == "answer_compose"
                else ErrorCode.INVALID_PHASE_TRANSITION,
                "model actions cannot invoke controller-owned transitions",
            )
        decision = validate_phase_transition(state.current_phase, action)
        if not decision.allowed or decision.next_phase is None:
            return decision
        return self._commit_transition(state, action, decision.next_phase)

    def apply_query_only_fallback(
        self,
        state: TransitionState,
    ) -> TransitionDecision:
        action = "query_only_fallback"
        rejection = self._state_rejection(state, action)
        if rejection is not None:
            return rejection
        if state.query_only_fallback_used:
            return self._reject(
                state,
                action,
                ErrorCode.INVALID_PHASE_TRANSITION,
                "query-only fallback budget was already used for this query",
            )
        target = _TRANSITIONS.get((state.current_phase, action))
        if target is None:
            return self._reject(
                state,
                action,
                ErrorCode.INVALID_PHASE_TRANSITION,
                "query-only fallback is not available from the current phase",
            )
        return self._commit_transition(
            state,
            action,
            target,
            query_only_fallback_used=True,
        )

    def record_sufficiency(
        self,
        state: TransitionState,
        *,
        passed: bool,
        reason_code: str,
        evidence_refs: tuple[str, ...],
        claim_audit_digest: str,
        final_gate_digest: str,
        decided_at: datetime,
    ) -> tuple[TransitionDecision, SufficiencyReceipt | None]:
        if not isinstance(state, TransitionState):
            rejection = self._state_rejection(state, "sufficiency_decision")
            assert rejection is not None
            return rejection, None
        action = (
            "sufficiency_decision_once"
            if state.current_phase is CausalPhase.MEDIA_ANALYZE
            else "sufficiency_decision"
        )
        rejection = self._state_rejection(state, action)
        if rejection is not None:
            return rejection, None
        target = _TRANSITIONS.get((state.current_phase, action))
        if target is None:
            return (
                self._reject(
                    state,
                    action,
                    ErrorCode.INVALID_PHASE_TRANSITION,
                    "sufficiency can only be recorded at a controller decision boundary",
                ),
                None,
            )
        next_state = self._next_state(state, action, target)
        receipt = SufficiencyReceipt._create(
            controller_id=self._controller_id,
            query_snapshot_id=self._snapshot.query_snapshot_id,
            run_id=self._snapshot.run_id,
            scope=self._snapshot.scope,
            base_index_revision=self._snapshot.base_index_revision,
            index_generations=self._snapshot.index_generations,
            transition_state_id=next_state.state_id,
            decision_phase=target,
            passed=passed,
            reason_code=reason_code,
            evidence_refs=evidence_refs,
            claim_audit_digest=claim_audit_digest,
            final_gate_digest=final_gate_digest,
            decided_at=decided_at,
            provenance=tuple(
                dict.fromkeys((*self._provenance, "sufficiency-policy:v1"))
            ),
        )
        decision = self._register_transition(state, action, next_state)
        self._receipts[receipt.receipt_id] = receipt
        return decision, receipt

    def compose_answer(
        self,
        state: TransitionState,
        receipt: SufficiencyReceipt,
    ) -> TransitionDecision:
        action = "answer_compose"
        rejection = self._state_rejection(state, action)
        if rejection is not None:
            return rejection
        target = _TRANSITIONS.get((state.current_phase, action))
        if target is None:
            return self._reject(
                state,
                action,
                ErrorCode.SUFFICIENCY_FAILED,
                "answer composition is not available from the current phase",
            )
        if (
            not isinstance(receipt, SufficiencyReceipt)
            or self._receipts.get(receipt.receipt_id) is not receipt
        ):
            return self._reject(
                state,
                action,
                ErrorCode.SUFFICIENCY_FAILED,
                "answer composition requires a controller-issued sufficiency receipt",
            )
        if (
            not receipt.passed
            or receipt.controller_id != self._controller_id
            or receipt.query_snapshot_id != self._snapshot.query_snapshot_id
            or receipt.run_id != self._snapshot.run_id
            or receipt.scope != self._snapshot.scope
            or receipt.base_index_revision != self._snapshot.base_index_revision
            or receipt.index_generations != self._snapshot.index_generations
            or receipt.transition_state_id != state.state_id
            or receipt.decision_phase is not state.current_phase
        ):
            return self._reject(
                state,
                action,
                ErrorCode.SUFFICIENCY_FAILED,
                "sufficiency receipt is failed, stale, or bound to another query state",
            )
        return self._commit_transition(state, action, target)

    def _state_rejection(
        self,
        state: object,
        action: str,
    ) -> TransitionDecision | None:
        if not isinstance(state, TransitionState):
            return TransitionDecision(
                current_phase=CausalPhase.UNRESOLVED,
                action=action,
                allowed=False,
                next_phase=None,
                error_code=ErrorCode.INVALID_PHASE_TRANSITION,
                reason="transition state was not issued by this controller",
            )
        if self._states.get(state.state_id) is not state:
            return self._reject(
                state,
                action,
                ErrorCode.INVALID_PHASE_TRANSITION,
                "transition state was not issued by this controller",
            )
        if state.state_id in self._consumed_state_ids:
            return self._reject(
                state,
                action,
                ErrorCode.INVALID_PHASE_TRANSITION,
                "transition state was already consumed",
            )
        return None

    @staticmethod
    def _reject(
        state: TransitionState,
        action: str,
        error_code: ErrorCode,
        reason: str,
    ) -> TransitionDecision:
        return TransitionDecision(
            current_phase=state.current_phase,
            action=action,
            allowed=False,
            next_phase=None,
            error_code=error_code,
            reason=reason,
        )

    def _next_state(
        self,
        state: TransitionState,
        action: str,
        target: CausalPhase,
        *,
        query_only_fallback_used: bool | None = None,
    ) -> TransitionState:
        return TransitionState._create(
            controller_id=self._controller_id,
            query_snapshot_id=self._snapshot.query_snapshot_id,
            run_id=self._snapshot.run_id,
            scope=self._snapshot.scope,
            current_phase=target,
            base_index_revision=self._snapshot.base_index_revision,
            index_generations=self._snapshot.index_generations,
            query_only_fallback_used=(
                state.query_only_fallback_used
                if query_only_fallback_used is None
                else query_only_fallback_used
            ),
            sequence_no=state.sequence_no + 1,
            previous_state_id=state.state_id,
            provenance=tuple(
                dict.fromkeys((*state.provenance, f"transition:{action}"))
            ),
        )

    def _register_transition(
        self,
        state: TransitionState,
        action: str,
        next_state: TransitionState,
    ) -> TransitionDecision:
        self._consumed_state_ids.add(state.state_id)
        self._states[next_state.state_id] = next_state
        return TransitionDecision(
            current_phase=state.current_phase,
            action=action,
            allowed=True,
            next_phase=next_state.current_phase,
            error_code=None,
            reason="transition allowed by controller-owned one-shot state",
            next_state=next_state,
        )

    def _commit_transition(
        self,
        state: TransitionState,
        action: str,
        target: CausalPhase,
        *,
        query_only_fallback_used: bool | None = None,
    ) -> TransitionDecision:
        next_state = self._next_state(
            state,
            action,
            target,
            query_only_fallback_used=query_only_fallback_used,
        )
        return self._register_transition(state, action, next_state)


CAUSAL_SCHEMA_DIGEST = sha256_digest(
    {
        "version": CAUSAL_SCHEMA_VERSION,
        "roles": tuple(role.value for role in CausalRole),
        "phases": tuple(phase.value for phase in CausalPhase),
        "transitions": tuple(
            sorted((current.value, action, target.value) for (current, action), target in _TRANSITIONS.items())
        ),
        "controller_owned_actions": tuple(sorted(_CONTROLLER_OWNED_ACTIONS)),
        "shared_fallback_action": "query_only_fallback",
        "transition_state_fields": tuple(TransitionState.__dataclass_fields__),
        "sufficiency_receipt_fields": tuple(SufficiencyReceipt.__dataclass_fields__),
        "transition_state_rule": "controller_registered_and_consumed_once",
        "answer_compose_rule": "matching_controller_issued_sufficiency_receipt",
        "canonical_tool_aliases": dict(CANONICAL_TOOL_ALIASES),
        "required_success_fields": {
            role.value: tuple(sorted(fields))
            for role, fields in _REQUIRED_SUCCESS_FIELDS.items()
        },
        "forbidden_role_fields": {
            role.value: tuple(sorted(fields))
            for role, fields in _FORBIDDEN_FIELDS.items()
        },
        "action_observation_fields": tuple(ActionObservation.__dataclass_fields__),
        "event_occurrence_fields": tuple(EventOccurrence.__dataclass_fields__),
        "answer_envelope_fields": tuple(AnswerEnvelope.__dataclass_fields__),
        "observation_statuses": tuple(item.value for item in ObservationStatus),
        "occurrence_verification_statuses": tuple(
            item.value for item in OccurrenceVerificationStatus
        ),
        "query_snapshot_fields": tuple(QuerySnapshot.__dataclass_fields__),
    }
)


__all__ = [
    "ActionObservation",
    "ActionPhase",
    "AnswerEnvelope",
    "AnswerStatus",
    "BoundaryPrecision",
    "CANONICAL_TOOL_ALIASES",
    "CAUSAL_SCHEMA_DIGEST",
    "CAUSAL_SCHEMA_VERSION",
    "CausalPhase",
    "CausalRole",
    "EventOccurrence",
    "ObservationValidation",
    "ObservationStatus",
    "OccurrenceFreshness",
    "OccurrenceVerificationStatus",
    "PolicySnapshot",
    "QueryRequest",
    "QuerySnapshot",
    "CausalTransitionController",
    "SufficiencyReceipt",
    "TransitionDecision",
    "TransitionState",
    "VisibilityScope",
    "build_query_snapshot",
    "resolve_canonical_tool_name",
    "validate_phase_transition",
    "validate_tool_observation",
]
