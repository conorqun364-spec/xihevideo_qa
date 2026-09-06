from __future__ import annotations

from datetime import datetime, timezone

import pytest

from xihevideo_causal_qa.query.causal import contracts as causal_contracts
from xihevideo_causal_qa.query.causal.contracts import (
    CausalPhase,
    CausalRole,
    PolicySnapshot,
    QueryRequest,
    build_query_snapshot,
    validate_phase_transition,
)
from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan

from tests.media.test_revision_scope_contract import make_scope


def make_snapshot(*, run_id: str = "run-1") -> object:
    return build_query_snapshot(
        QueryRequest(
            run_id=run_id,
            original_user_query_text="Why did the vehicle stop?",
            optional_query_rewrites=(),
            scope=make_scope(),
            search_span=GlobalTimeSpan(0, 60_000),
            media_fingerprint="sha256:media-1",
            base_index_revision="base-1",
            index_generations=("generation-1",),
            created_at=datetime(2026, 9, 5, 1, 0, tzinfo=timezone.utc),
        ),
        PolicySnapshot(
            policy_version="policy-v1",
            retrieval_profile_version="retrieval-v1",
            adaptive_candidate_policy_id="adaptive-v1",
            adaptive_candidate_policy_version="1",
            sufficiency_policy_version="sufficiency-v1",
            main_model_id="model-main",
            main_model_version="1",
            allowed_tools_digest="sha256:tools",
            deadline=datetime(2026, 9, 5, 2, 0, tzinfo=timezone.utc),
            budget={"tool_calls": 12},
        ),
    )


def advance_model_actions(controller: object, state: object, *actions: str) -> object:
    current = state
    for action in actions:
        decision = controller.apply_model_action(current, action)
        assert decision.allowed
        assert decision.next_state is not None
        current = decision.next_state
    return current


def test_stateless_transition_api_cannot_authorize_controller_actions() -> None:
    decision = validate_phase_transition(
        CausalPhase.SUFFICIENCY_DECISION,
        "answer_compose",
    )

    assert not decision.allowed
    assert decision.error_code is ErrorCode.SUFFICIENCY_FAILED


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

    assert skipped.allowed


def test_transition_controller_consumes_state_and_shared_fallback_budget() -> None:
    controller = causal_contracts.CausalTransitionController(
        make_snapshot(),
        controller_id="controller-1",
        trace_id="trace-1",
        provenance=("query-engine:controller-1",),
    )
    anchor_rank = advance_model_actions(
        controller,
        controller.initial_state(),
        "localization_planning",
        "anchor_localize",
        "anchor_rank",
    )

    fallback = controller.apply_query_only_fallback(anchor_rank)
    assert fallback.allowed
    assert fallback.next_state is not None
    assert fallback.next_state.query_only_fallback_used

    replayed_state = controller.apply_query_only_fallback(anchor_rank)
    assert not replayed_state.allowed
    assert "consumed" in replayed_state.reason

    anchor_confirm = advance_model_actions(
        controller,
        fallback.next_state,
        "anchor_confirm",
    )
    second_fallback = controller.apply_query_only_fallback(anchor_confirm)
    assert not second_fallback.allowed
    assert "already used" in second_fallback.reason


def test_answer_compose_consumes_identity_bound_controller_receipt() -> None:
    snapshot = make_snapshot()
    controller = causal_contracts.CausalTransitionController(
        snapshot,
        controller_id="controller-1",
        trace_id="trace-1",
        provenance=("query-engine:controller-1",),
    )
    evidence_assemble = advance_model_actions(
        controller,
        controller.initial_state(),
        "localization_planning",
        "anchor_localize",
        "anchor_rank",
        "embedding_decision",
        "anchor_confirm",
        "selected_anchor",
        "temporal_expand",
        "evidence_assemble",
    )
    sufficiency, receipt = controller.record_sufficiency(
        evidence_assemble,
        passed=True,
        reason_code="minimum_evidence_satisfied",
        evidence_refs=("evidence-1",),
        claim_audit_digest="sha256:claim-audit",
        final_gate_digest="sha256:final-gate",
        decided_at=datetime(2026, 9, 5, 1, 30, tzinfo=timezone.utc),
    )

    assert sufficiency.allowed
    assert sufficiency.next_state is not None
    assert receipt.transition_state_id == sufficiency.next_state.state_id

    model_attempt = controller.apply_model_action(
        sufficiency.next_state,
        "answer_compose",
    )
    assert not model_attempt.allowed
    assert model_attempt.error_code is ErrorCode.SUFFICIENCY_FAILED

    other_controller = causal_contracts.CausalTransitionController(
        snapshot,
        controller_id="controller-2",
        trace_id="trace-2",
        provenance=("query-engine:controller-2",),
    )
    other_evidence = advance_model_actions(
        other_controller,
        other_controller.initial_state(),
        "localization_planning",
        "anchor_localize",
        "anchor_rank",
        "embedding_decision",
        "anchor_confirm",
        "selected_anchor",
        "temporal_expand",
        "evidence_assemble",
    )
    other_sufficiency, _ = other_controller.record_sufficiency(
        other_evidence,
        passed=True,
        reason_code="minimum_evidence_satisfied",
        evidence_refs=("evidence-1",),
        claim_audit_digest="sha256:claim-audit",
        final_gate_digest="sha256:final-gate",
        decided_at=datetime(2026, 9, 5, 1, 30, tzinfo=timezone.utc),
    )
    assert other_sufficiency.next_state is not None

    cross_controller = other_controller.compose_answer(
        other_sufficiency.next_state,
        receipt,
    )
    assert not cross_controller.allowed
    assert cross_controller.error_code is ErrorCode.SUFFICIENCY_FAILED

    allowed = controller.compose_answer(sufficiency.next_state, receipt)

    assert allowed.allowed
    assert allowed.next_phase is CausalPhase.ANSWER_COMPOSE
    assert allowed.next_state is not None


def test_controller_rejects_untyped_state_before_reading_its_phase() -> None:
    controller = causal_contracts.CausalTransitionController(
        make_snapshot(),
        controller_id="controller-1",
        trace_id="trace-1",
        provenance=("query-engine:controller-1",),
    )

    decision, receipt = controller.record_sufficiency(
        object(),  # type: ignore[arg-type]
        passed=True,
        reason_code="minimum_evidence_satisfied",
        evidence_refs=("evidence-1",),
        claim_audit_digest="sha256:claim-audit",
        final_gate_digest="sha256:final-gate",
        decided_at=datetime(2026, 9, 5, 1, 30, tzinfo=timezone.utc),
    )

    assert not decision.allowed
    assert decision.error_code is ErrorCode.INVALID_PHASE_TRANSITION
    assert receipt is None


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
