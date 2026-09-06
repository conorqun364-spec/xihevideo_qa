from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import pytest

from xihevideo_causal_qa import contracts as contract_core
from xihevideo_causal_qa.query.causal import contracts as causal_contracts
from xihevideo_causal_qa.query.causal.contracts import (
    AnswerStatus,
    BoundaryPrecision,
    CausalPhase,
)
from xihevideo_causal_qa.runtime import trace_contracts
from xihevideo_causal_qa.runtime.errors import ErrorCode
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan

from tests.causal.test_phase_transition_contract import (
    advance_model_actions,
    make_snapshot,
)


NOW = datetime(2026, 9, 5, 1, 30, tzinfo=timezone.utc)


class AcceptAllAuthority:
    def is_issued_occurrence(self, _value: object) -> bool:
        return True


def test_answer_authorities_require_one_phase0_authority_root() -> None:
    snapshot = make_snapshot()

    with pytest.raises(ValueError) as occurrence_error:
        causal_contracts.OccurrenceVerificationAuthority(
            snapshot,
            trace_id="trace-1",
            authority_id="forged-occurrence-authority",
            provenance=("caller:untrusted",),
        )
    assert getattr(occurrence_error.value, "code", None) is ErrorCode.CONTRACT_INVALID

    with pytest.raises(ValueError) as coverage_error:
        trace_contracts.SearchCoverageAuthority(
            snapshot,
            trace_id="trace-1",
            authority_id="forged-coverage-authority",
            provenance=("caller:untrusted",),
        )
    assert getattr(coverage_error.value, "code", None) is ErrorCode.CONTRACT_INVALID

    root = contract_core.create_phase0_authority_root(
        root_id="phase0-answer-root-1",
        provenance=("composition-root:v1",),
    )
    occurrence_authority = root.create_occurrence_verification_authority(
        snapshot,
        trace_id="trace-1",
        authority_id="occurrence-verifier-1",
        provenance=("verification-controller:v1",),
    )
    coverage_authority = root.create_search_coverage_authority(
        snapshot,
        trace_id="trace-1",
        authority_id="coverage-authority-1",
        provenance=("coverage-controller:v1",),
    )
    verifier_authority = root.create_verifier_exclusion_authority(
        snapshot,
        trace_id="trace-1",
        authority_id="verifier-authority-1",
        verifier_id="absence-verifier-1",
        provenance=("absence-verifier:v1",),
    )
    proof_authority = root.create_event_absence_proof_authority(
        snapshot,
        trace_id="trace-1",
        authority_id="absence-authority-1",
        verifier_id="absence-verifier-1",
        coverage_authority=coverage_authority,
        verifier_authority=verifier_authority,
        provenance=("absence-controller:v1",),
    )

    controller = causal_contracts.CausalTransitionController(
        snapshot,
        controller_id="controller-1",
        trace_id="trace-1",
        occurrence_authority=occurrence_authority,
        absence_proof_authority=proof_authority,
        provenance=("query-engine:controller-1",),
    )
    assert controller.initial_state().query_snapshot_id == snapshot.query_snapshot_id

    def is_issued_absence_proof(self, _value: object) -> bool:
        return True


def _advance_to_answer_compose(
    controller: object,
) -> tuple[object, object]:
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
        decided_at=NOW,
    )
    assert sufficiency.next_state is not None
    assert receipt is not None
    answer_compose = controller.compose_answer(sufficiency.next_state, receipt)
    assert answer_compose.allowed
    assert answer_compose.next_state is not None
    return answer_compose.next_state, receipt


def _make_occurrence_authority(snapshot: object) -> object:
    assert hasattr(causal_contracts, "OccurrenceVerificationAuthority")
    root = contract_core.create_phase0_authority_root(
        root_id="phase0-occurrence-root-1",
        provenance=("composition-root:v1",),
    )
    return root.create_occurrence_verification_authority(
        snapshot,
        trace_id="trace-1",
        authority_id="occurrence-verifier-1",
        provenance=("verification-controller:v1",),
    )


def _issue_occurrence(authority: object) -> object:
    return authority.issue_confirmed_occurrence(
        occurrence_revision=1,
        canonical_event_id=None,
        span=GlobalTimeSpan(1_000, 2_000),
        action_type="vehicle_stop",
        subject_refs=("vehicle-1",),
        object_refs=(),
        member_observation_ids=("observation-1",),
        supporting_evidence_ids=("evidence-1",),
        contradicting_evidence_ids=(),
        verification_aggregate_id="verification-1",
        boundary_refinement_result_id=None,
        boundary_precision=BoundaryPrecision.COARSE,
        created_at=NOW,
    )


def _make_absence_authorities(
    snapshot: object,
    *,
    suffix: str,
) -> tuple[object, object, object]:
    root = contract_core.create_phase0_authority_root(
        root_id=f"phase0-absence-root-{suffix}",
        provenance=("composition-root:v1",),
    )
    coverage_authority = root.create_search_coverage_authority(
        snapshot,
        trace_id="trace-1",
        authority_id=f"coverage-authority-{suffix}",
        provenance=("coverage-controller:v1",),
    )
    verifier_authority = root.create_verifier_exclusion_authority(
        snapshot,
        trace_id="trace-1",
        authority_id=f"verifier-authority-{suffix}",
        verifier_id=f"absence-verifier-{suffix}",
        provenance=("absence-verifier:v1",),
    )
    proof_authority = root.create_event_absence_proof_authority(
        snapshot,
        trace_id="trace-1",
        authority_id=f"absence-authority-{suffix}",
        verifier_id=f"absence-verifier-{suffix}",
        coverage_authority=coverage_authority,
        verifier_authority=verifier_authority,
        provenance=("absence-controller:v1",),
    )
    return proof_authority, coverage_authority, verifier_authority


def _issue_absence_proof(
    proof_authority: object,
    coverage_authority: object,
    verifier_authority: object,
) -> object:
    coverage_receipt = coverage_authority.issue(
        searched_complete=True,
        gap_ranges=(),
        evidence_ids=("evidence-1",),
        created_at=NOW,
    )
    verifier_receipt = verifier_authority.issue(
        verification_aggregate_id="verification-1",
        evidence_ids=("evidence-1",),
        verification_status="succeeded",
        explicitly_excluded=True,
        created_at=NOW,
    )
    return proof_authority.issue(
        question_type="existence",
        coverage_receipt=coverage_receipt,
        verifier_receipt=verifier_receipt,
        created_at=NOW,
    )


def test_answer_envelope_constructor_is_not_a_public_authority_boundary() -> None:
    with pytest.raises(ValueError) as exc_info:
        causal_contracts.AnswerEnvelope()

    assert getattr(exc_info.value, "code", None) is ErrorCode.SUFFICIENCY_FAILED


def test_controller_rejects_duck_typed_answer_authorities() -> None:
    snapshot = make_snapshot()

    with pytest.raises(ValueError) as occurrence_error:
        causal_contracts.CausalTransitionController(
            snapshot,
            controller_id="controller-1",
            trace_id="trace-1",
            occurrence_authority=AcceptAllAuthority(),
            provenance=("query-engine:controller-1",),
        )
    assert getattr(occurrence_error.value, "code", None) is ErrorCode.CONTRACT_INVALID

    with pytest.raises(ValueError) as absence_error:
        causal_contracts.CausalTransitionController(
            snapshot,
            controller_id="controller-1",
            trace_id="trace-1",
            absence_proof_authority=AcceptAllAuthority(),
            provenance=("query-engine:controller-1",),
        )
    assert getattr(absence_error.value, "code", None) is ErrorCode.CONTRACT_INVALID


def test_controller_issues_answer_only_from_registered_occurrence_and_receipt() -> None:
    snapshot = make_snapshot()
    occurrence_authority = _make_occurrence_authority(snapshot)
    controller = causal_contracts.CausalTransitionController(
        snapshot,
        controller_id="controller-1",
        trace_id="trace-1",
        occurrence_authority=occurrence_authority,
        provenance=("query-engine:controller-1",),
    )
    answer_state, receipt = _advance_to_answer_compose(controller)
    occurrence = _issue_occurrence(occurrence_authority)

    envelope = controller.issue_answer_envelope(
        answer_state,
        receipt,
        answer_status=AnswerStatus.ANSWERED,
        occurrences=(occurrence,),
        provenance=("answer-gate:v1",),
    )

    assert envelope.sufficiency_receipt is receipt
    assert envelope.occurrences == (occurrence,)
    assert envelope.query_snapshot_id == snapshot.query_snapshot_id
    assert envelope.run_id == snapshot.run_id
    assert envelope.trace_id == "trace-1"
    assert controller.is_issued_answer(envelope)


def test_structurally_valid_but_unregistered_occurrence_is_rejected() -> None:
    snapshot = make_snapshot()
    occurrence_authority = _make_occurrence_authority(snapshot)
    controller = causal_contracts.CausalTransitionController(
        snapshot,
        controller_id="controller-1",
        trace_id="trace-1",
        occurrence_authority=occurrence_authority,
        provenance=("query-engine:controller-1",),
    )
    answer_state, receipt = _advance_to_answer_compose(controller)
    forged = replace(_issue_occurrence(occurrence_authority), provenance=("forged",))

    with pytest.raises(ValueError) as exc_info:
        controller.issue_answer_envelope(
            answer_state,
            receipt,
            answer_status=AnswerStatus.ANSWERED,
            occurrences=(forged,),
            provenance=("answer-gate:v1",),
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.CANDIDATE_UNVERIFIED


def test_event_absent_requires_proof_issued_for_same_query_trace_and_evidence() -> None:
    snapshot = make_snapshot()
    assert hasattr(trace_contracts, "EventAbsenceProofAuthority")
    proof_authority, coverage_authority, verifier_authority = (
        _make_absence_authorities(snapshot, suffix="1")
    )
    controller = causal_contracts.CausalTransitionController(
        snapshot,
        controller_id="controller-1",
        trace_id="trace-1",
        absence_proof_authority=proof_authority,
        provenance=("query-engine:controller-1",),
    )
    answer_state, receipt = _advance_to_answer_compose(controller)
    proof = _issue_absence_proof(
        proof_authority,
        coverage_authority,
        verifier_authority,
    )

    envelope = controller.issue_answer_envelope(
        answer_state,
        receipt,
        answer_status=AnswerStatus.EVENT_ABSENT,
        occurrences=(),
        event_absence_proof=proof,
        provenance=("answer-gate:v1",),
    )

    assert envelope.event_absence_proof is proof
    assert envelope.event_absence_proof_id == proof.proof_id
    assert controller.is_issued_answer(envelope)


def test_absence_proof_from_another_authority_is_rejected() -> None:
    snapshot = make_snapshot()
    trusted, _, _ = _make_absence_authorities(snapshot, suffix="1")
    other, other_coverage, other_verifier = _make_absence_authorities(
        snapshot,
        suffix="2",
    )
    controller = causal_contracts.CausalTransitionController(
        snapshot,
        controller_id="controller-1",
        trace_id="trace-1",
        absence_proof_authority=trusted,
        provenance=("query-engine:controller-1",),
    )
    answer_state, receipt = _advance_to_answer_compose(controller)
    proof = _issue_absence_proof(other, other_coverage, other_verifier)

    with pytest.raises(ValueError) as exc_info:
        controller.issue_answer_envelope(
            answer_state,
            receipt,
            answer_status=AnswerStatus.EVENT_ABSENT,
            event_absence_proof=proof,
            provenance=("answer-gate:v1",),
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.INVALID_SEMANTIC_CONVERSION


def test_answer_envelope_issuance_is_one_shot() -> None:
    snapshot = make_snapshot()
    occurrence_authority = _make_occurrence_authority(snapshot)
    controller = causal_contracts.CausalTransitionController(
        snapshot,
        controller_id="controller-1",
        trace_id="trace-1",
        occurrence_authority=occurrence_authority,
        provenance=("query-engine:controller-1",),
    )
    answer_state, receipt = _advance_to_answer_compose(controller)
    occurrence = _issue_occurrence(occurrence_authority)
    controller.issue_answer_envelope(
        answer_state,
        receipt,
        answer_status=AnswerStatus.ANSWERED,
        occurrences=(occurrence,),
        provenance=("answer-gate:v1",),
    )

    with pytest.raises(ValueError) as exc_info:
        controller.issue_answer_envelope(
            answer_state,
            receipt,
            answer_status=AnswerStatus.ANSWERED,
            occurrences=(occurrence,),
            provenance=("answer-gate:v1",),
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.SUFFICIENCY_FAILED
    assert answer_state.current_phase is CausalPhase.ANSWER_COMPOSE
