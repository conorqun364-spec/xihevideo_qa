from __future__ import annotations

from dataclasses import fields, replace
from datetime import datetime, timezone

import pytest

import xihevideo_causal_qa.runtime as runtime_contracts
from xihevideo_causal_qa.contracts import create_phase0_authority_root
from xihevideo_causal_qa.query.causal.contracts import CausalPhase
from xihevideo_causal_qa.runtime.errors import ErrorCode, ExecutionStatus
from xihevideo_causal_qa.runtime import trace_contracts as trace_contracts
from xihevideo_causal_qa.runtime.trace_contracts import (
    QueryTrace,
    QueryTraceEvent,
    SemanticOutcome,
    TraceEventKind,
)
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan

from tests.media.test_revision_scope_contract import make_scope
from tests.causal.test_phase_transition_contract import make_snapshot


def make_event(**overrides: object) -> QueryTraceEvent:
    snapshot = make_snapshot()
    values: dict[str, object] = {
        "event_id": "event-1",
        "query_snapshot_id": snapshot.query_snapshot_id,
        "trace_id": "trace-1",
        "run_id": "run-1",
        "sequence_no": 1,
        "kind": TraceEventKind.DECISION,
        "phase": CausalPhase.EMBEDDING_DECISION,
        "scope": make_scope(),
        "span": GlobalTimeSpan(0, 60_000),
        "base_index_revision": "base-1",
        "index_generations": ("generation-1",),
        "execution_status": ExecutionStatus.SUCCEEDED,
        "semantic_outcome": "unresolved",
        "reason_code": "multiple_seeds",
        "decision_category": "embedding_policy",
        "action_name": "use_embedding",
        "observation_refs": ("observation-1",),
        "evidence_refs": ("evidence-1",),
        "provenance": ("controller:step-1",),
        "payload": {"requested_policy": "use_embedding", "effective_policy": "use_embedding"},
        "created_at": datetime(2026, 9, 5, 1, 0, tzinfo=timezone.utc),
    }
    values.update(overrides)
    return QueryTraceEvent(**values)


def make_absence_proof(**overrides: object) -> object:
    assert hasattr(trace_contracts, "EventAbsenceProof")
    verifier_id = str(overrides.pop("verifier_id", "verifier-1"))
    question_type = overrides.pop("question_type", "existence")
    created_at = overrides.pop(
        "created_at",
        datetime(2026, 9, 5, 1, 0, tzinfo=timezone.utc),
    )
    searched_complete = overrides.pop("searched_complete", True)
    gap_ranges = overrides.pop("gap_ranges", ())
    coverage_evidence_ids = overrides.pop(
        "coverage_evidence_ids",
        ("evidence-1",),
    )
    verification_aggregate_id = overrides.pop(
        "verification_aggregate_id",
        "verification-1",
    )
    verifier_evidence_ids = overrides.pop(
        "verifier_evidence_ids",
        ("evidence-1",),
    )
    verification_status = overrides.pop(
        "verification_status",
        ExecutionStatus.SUCCEEDED,
    )
    explicitly_excluded = overrides.pop("explicitly_excluded", True)
    assert not overrides
    snapshot = make_snapshot()
    root = create_phase0_authority_root(
        root_id="phase0-trace-root-1",
        provenance=("composition-root:v1",),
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
        verifier_id=verifier_id,
        provenance=("absence-verifier:1",),
    )
    authority = root.create_event_absence_proof_authority(
        snapshot,
        trace_id="trace-1",
        authority_id="absence-authority-1",
        verifier_id=verifier_id,
        coverage_authority=coverage_authority,
        verifier_authority=verifier_authority,
        provenance=("absence-verifier:1",),
    )
    coverage_receipt = coverage_authority.issue(
        searched_complete=searched_complete,
        gap_ranges=gap_ranges,
        evidence_ids=coverage_evidence_ids,
        created_at=created_at,
    )
    verifier_receipt = verifier_authority.issue(
        verification_aggregate_id=verification_aggregate_id,
        evidence_ids=verifier_evidence_ids,
        verification_status=verification_status,
        explicitly_excluded=explicitly_excluded,
        created_at=created_at,
    )
    return authority.issue(
        question_type=question_type,
        coverage_receipt=coverage_receipt,
        verifier_receipt=verifier_receipt,
        created_at=created_at,
    )


def test_absence_proof_constructor_is_not_a_public_authority_boundary() -> None:
    with pytest.raises(ValueError) as exc_info:
        trace_contracts.EventAbsenceProof()

    assert getattr(exc_info.value, "code", None) is ErrorCode.INVALID_SEMANTIC_CONVERSION


def test_absence_proof_requires_registered_coverage_and_verifier_receipts() -> None:
    assert hasattr(trace_contracts, "SearchCoverageAuthority")
    assert hasattr(trace_contracts, "VerifierExclusionAuthority")
    snapshot = make_snapshot()
    root = create_phase0_authority_root(
        root_id="phase0-trace-root-registered-receipts",
        provenance=("composition-root:v1",),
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
        verifier_id="verifier-1",
        provenance=("absence-verifier:v1",),
    )
    coverage = coverage_authority.issue(
        searched_complete=True,
        gap_ranges=(),
        evidence_ids=("coverage-evidence-1",),
        created_at=datetime(2026, 9, 5, 1, 0, tzinfo=timezone.utc),
    )
    exclusion = verifier_authority.issue(
        verification_aggregate_id="verification-1",
        evidence_ids=("verifier-evidence-1",),
        verification_status=ExecutionStatus.SUCCEEDED,
        explicitly_excluded=True,
        created_at=datetime(2026, 9, 5, 1, 1, tzinfo=timezone.utc),
    )
    authority = root.create_event_absence_proof_authority(
        snapshot,
        trace_id="trace-1",
        authority_id="absence-authority-1",
        verifier_id="verifier-1",
        coverage_authority=coverage_authority,
        verifier_authority=verifier_authority,
        provenance=("absence-controller:v1",),
    )

    proof = authority.issue(
        question_type="existence",
        coverage_receipt=coverage,
        verifier_receipt=exclusion,
        created_at=datetime(2026, 9, 5, 1, 2, tzinfo=timezone.utc),
    )

    assert proof.coverage_receipt_id == coverage.receipt_id
    assert proof.verification_aggregate_id == exclusion.verification_aggregate_id
    with pytest.raises(ValueError) as coverage_error:
        authority.issue(
            question_type="existence",
            coverage_receipt=replace(coverage),
            verifier_receipt=exclusion,
            created_at=datetime(2026, 9, 5, 1, 3, tzinfo=timezone.utc),
        )
    assert getattr(coverage_error.value, "code", None) is ErrorCode.INVALID_SEMANTIC_CONVERSION


def test_absence_proof_cannot_be_reused_by_another_query_snapshot() -> None:
    proof = make_absence_proof()

    with pytest.raises(ValueError) as exc_info:
        make_event(
            query_snapshot_id="snapshot-from-another-query",
            execution_status=ExecutionStatus.SEARCHED_COMPLETE,
            semantic_outcome=SemanticOutcome.EVENT_ABSENT,
            event_absence_proof=proof,
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.INVALID_SEMANTIC_CONVERSION
    assert "query_snapshot_id_mismatch" in getattr(exc_info.value, "details", {}).get(
        "issues", ()
    )



def test_trace_contract_binds_typed_semantics_and_frozen_index_scope() -> None:
    required = {
        "span",
        "base_index_revision",
        "index_generations",
        "provenance",
        "semantic_outcome",
    }

    assert hasattr(trace_contracts, "SemanticOutcome")
    assert required.issubset({field.name for field in fields(QueryTraceEvent)})


def test_runtime_package_exports_typed_trace_contracts() -> None:
    assert runtime_contracts.AbsenceQuestionType is trace_contracts.AbsenceQuestionType
    assert runtime_contracts.EventAbsenceProof is trace_contracts.EventAbsenceProof
    assert (
        runtime_contracts.EventAbsenceProofAuthority
        is trace_contracts.EventAbsenceProofAuthority
    )
    assert runtime_contracts.QueryTrace is trace_contracts.QueryTrace
    assert runtime_contracts.QueryTraceEvent is trace_contracts.QueryTraceEvent
    assert runtime_contracts.SearchCoverageAuthority is trace_contracts.SearchCoverageAuthority
    assert runtime_contracts.SearchCoverageReceipt is trace_contracts.SearchCoverageReceipt
    assert (
        runtime_contracts.VerifierExclusionAuthority
        is trace_contracts.VerifierExclusionAuthority
    )
    assert (
        runtime_contracts.VerifierExclusionReceipt
        is trace_contracts.VerifierExclusionReceipt
    )


def test_trace_digest_is_stable_for_equivalent_structured_payloads() -> None:
    first = make_event(payload={"requested_policy": "use_embedding", "effective_policy": "use_embedding"})
    second = make_event(payload={"effective_policy": "use_embedding", "requested_policy": "use_embedding"})

    assert first.digest() == second.digest()
    assert QueryTrace((first,)).digest() == QueryTrace((second,)).digest()


@pytest.mark.parametrize("forbidden_key", ["chain_of_thought", "private_reasoning", "hidden_thoughts"])
def test_trace_rejects_model_private_reasoning(forbidden_key: str) -> None:
    with pytest.raises(ValueError) as exc_info:
        make_event(payload={forbidden_key: "private model text"})

    assert getattr(exc_info.value, "code", None) is ErrorCode.PRIVATE_REASONING_FORBIDDEN


def test_technical_failure_cannot_be_recorded_as_event_absent() -> None:
    with pytest.raises(ValueError) as exc_info:
        make_event(
            execution_status=ExecutionStatus.PROVIDER_UNAVAILABLE,
            payload={"answer_status": "event_absent"},
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.INVALID_SEMANTIC_CONVERSION


def test_nested_event_absent_payload_is_rejected_for_technical_failure() -> None:
    with pytest.raises(ValueError) as exc_info:
        make_event(
            execution_status=ExecutionStatus.PROVIDER_UNAVAILABLE,
            payload={"result": {"answer_status": "event_absent"}},
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.INVALID_SEMANTIC_CONVERSION


@pytest.mark.parametrize(
    "proof_overrides",
    [
        {"question_type": "causal"},
        {"searched_complete": False},
        {"gap_ranges": (GlobalTimeSpan(10_000, 11_000),)},
        {"gap_ranges": ""},
        {"verification_status": ExecutionStatus.FAILED_TERMINAL},
        {"explicitly_excluded": False},
        {"verifier_id": ""},
        {"verifier_evidence_ids": ()},
    ],
)
def test_event_absence_proof_requires_exhaustive_gap_free_verified_exclusion(
    proof_overrides: dict[str, object],
) -> None:
    with pytest.raises(ValueError) as exc_info:
        make_absence_proof(**proof_overrides)

    assert getattr(exc_info.value, "code", None) in {
        ErrorCode.CONTRACT_INVALID,
        ErrorCode.INVALID_SEMANTIC_CONVERSION,
    }


@pytest.mark.parametrize("question_type", ["existence", "exhaustive"])
def test_event_absent_accepts_complete_gap_free_verified_exclusion(
    question_type: str,
) -> None:
    proof = make_absence_proof(question_type=question_type)
    event = make_event(
        execution_status=ExecutionStatus.SEARCHED_COMPLETE,
        semantic_outcome=SemanticOutcome.EVENT_ABSENT,
        event_absence_proof=proof,
        payload={},
    )

    assert event.semantic_outcome is SemanticOutcome.EVENT_ABSENT
    assert event.event_absence_proof is proof


def test_event_absent_rejects_untyped_payload_even_when_it_looks_complete() -> None:
    with pytest.raises(ValueError) as exc_info:
        make_event(
            execution_status=ExecutionStatus.SEARCHED_COMPLETE,
            semantic_outcome=SemanticOutcome.EVENT_ABSENT,
            payload={
                "question_type": "existence",
                "coverage": {"searched_complete": True, "gap_ranges": []},
                "verification": {"status": "succeeded", "explicitly_excluded": True},
            },
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.INVALID_SEMANTIC_CONVERSION


@pytest.mark.parametrize(
    "event_overrides",
    [
        {"trace_id": "trace-other"},
        {"run_id": "run-other"},
        {"scope": make_scope(revision_id="revision-2")},
        {"span": GlobalTimeSpan(0, 30_000)},
        {"base_index_revision": "base-other"},
        {"index_generations": ("generation-other",)},
        {"evidence_refs": ("evidence-other",)},
    ],
)
def test_event_absence_proof_is_bound_to_the_trace_identity(
    event_overrides: dict[str, object],
) -> None:
    with pytest.raises(ValueError) as exc_info:
        make_event(
            execution_status=ExecutionStatus.SEARCHED_COMPLETE,
            semantic_outcome=SemanticOutcome.EVENT_ABSENT,
            event_absence_proof=make_absence_proof(),
            payload={},
            **event_overrides,
        )

    assert getattr(exc_info.value, "code", None) is ErrorCode.INVALID_SEMANTIC_CONVERSION


def test_non_absence_trace_event_cannot_carry_an_absence_proof() -> None:
    with pytest.raises(ValueError) as exc_info:
        make_event(event_absence_proof=make_absence_proof())

    assert getattr(exc_info.value, "code", None) is ErrorCode.INVALID_SEMANTIC_CONVERSION


def test_trace_requires_monotonic_sequence_and_common_scope() -> None:
    first = make_event()
    with pytest.raises(ValueError):
        QueryTrace((first, make_event(event_id="event-2", sequence_no=1)))

    with pytest.raises(ValueError):
        QueryTrace(
            (
                first,
                make_event(
                    event_id="event-2",
                    sequence_no=2,
                    scope=make_scope(revision_id="revision-2"),
                ),
            )
        )
