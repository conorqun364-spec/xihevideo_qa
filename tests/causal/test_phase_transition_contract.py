from __future__ import annotations

import pytest

from xihevideo_causal_qa.query.causal.contracts import (
    CausalPhase,
    CausalRole,
    validate_phase_transition,
)
from xihevideo_causal_qa.runtime.errors import ErrorCode


@pytest.mark.parametrize(
    ("current", "action", "expected"),
    [
        (CausalPhase.INTENT_READY, "localization_planning", CausalPhase.LOCALIZATION_PLANNING),
        (CausalPhase.LOCALIZATION_PLANNING, "anchor_localize", CausalPhase.ANCHOR_LOCALIZE),
        (CausalPhase.ANCHOR_LOCALIZE, "anchor_rank", CausalPhase.ANCHOR_RANK),
        (CausalPhase.ANCHOR_RANK, "embedding_decision", CausalPhase.EMBEDDING_DECISION),
        (
            CausalPhase.EMBEDDING_DECISION,
            "expand_similar_occurrences",
            CausalPhase.EXPAND_SIMILAR_OCCURRENCES,
        ),
        (
            CausalPhase.EXPAND_SIMILAR_OCCURRENCES,
            "anchor_confirm",
            CausalPhase.ANCHOR_CONFIRM,
        ),
        (CausalPhase.ANCHOR_CONFIRM, "selected_anchor", CausalPhase.SELECTED_ANCHOR),
        (CausalPhase.SELECTED_ANCHOR, "temporal_expand", CausalPhase.TEMPORAL_EXPAND),
        (CausalPhase.TEMPORAL_EXPAND, "evidence_assemble", CausalPhase.EVIDENCE_ASSEMBLE),
        (
            CausalPhase.EVIDENCE_ASSEMBLE,
            "sufficiency_decision",
            CausalPhase.SUFFICIENCY_DECISION,
        ),
        (CausalPhase.SUFFICIENCY_DECISION, "answer_compose", CausalPhase.ANSWER_COMPOSE),
    ],
)
def test_main_phase_transition_path_is_explicit(
    current: CausalPhase,
    action: str,
    expected: CausalPhase,
) -> None:
    decision = validate_phase_transition(current, action)

    assert decision.allowed
    assert decision.next_phase is expected
    assert decision.error_code is None


def test_skip_embedding_and_single_query_fallback_have_explicit_edges() -> None:
    skipped = validate_phase_transition(CausalPhase.EMBEDDING_DECISION, "anchor_confirm")
    no_candidates = validate_phase_transition(CausalPhase.ANCHOR_RANK, "query_only_fallback")
    unconfirmed = validate_phase_transition(CausalPhase.ANCHOR_CONFIRM, "query_only_fallback")
    fallback = validate_phase_transition(CausalPhase.QUERY_ONLY_FALLBACK, "anchor_confirm")

    assert skipped.allowed
    assert no_candidates.allowed
    assert unconfirmed.allowed
    assert fallback.allowed


@pytest.mark.parametrize(
    ("current", "action", "error_code"),
    [
        (
            CausalPhase.INTENT_READY,
            "expand_similar_occurrences",
            ErrorCode.EMBEDDING_BEFORE_LOCALIZATION,
        ),
        (
            CausalPhase.ANCHOR_CONFIRM,
            "expand_similar_occurrences",
            ErrorCode.INVALID_PHASE_TRANSITION,
        ),
        (
            CausalPhase.ANCHOR_LOCALIZE,
            "answer_compose",
            ErrorCode.SUFFICIENCY_FAILED,
        ),
        (
            CausalPhase.ANCHOR_LOCALIZE,
            "unknown-action",
            ErrorCode.INVALID_PHASE_TRANSITION,
        ),
    ],
)
def test_illegal_transitions_fail_closed(
    current: CausalPhase,
    action: str,
    error_code: ErrorCode,
) -> None:
    decision = validate_phase_transition(current, action)

    assert not decision.allowed
    assert decision.next_phase is None
    assert decision.error_code is error_code


def test_causal_roles_are_not_collapsed_into_generic_capability() -> None:
    assert {
        CausalRole.LOCALIZATION.value,
        CausalRole.VERIFICATION.value,
        CausalRole.CAUSAL_EVIDENCE.value,
        CausalRole.SUFFICIENCY.value,
    } == {"localization", "verification", "causal_evidence", "sufficiency"}
