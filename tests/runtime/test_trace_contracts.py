from __future__ import annotations

from dataclasses import fields
from datetime import datetime, timezone

import pytest

import xihevideo_causal_qa.runtime as runtime_contracts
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


def make_event(**overrides: object) -> QueryTraceEvent:
    values: dict[str, object] = {
        "event_id": "event-1",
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
    values: dict[str, object] = {
        "trace_id": "trace-1",
        "run_id": "run-1",
        "question_type": "existence",
        "scope": make_scope(),
        "span": GlobalTimeSpan(0, 60_000),
        "base_index_revision": "base-1",
        "index_generations": ("generation-1",),
        "coverage_receipt_id": "coverage-1",
        "verifier_id": "verifier-1",
        "verification_aggregate_id": "verification-1",
        "coverage_evidence_ids": ("evidence-1",),
        "verifier_evidence_ids": ("evidence-1",),
        "searched_complete": True,
        "gap_ranges": (),
        "verification_status": ExecutionStatus.SUCCEEDED,
        "explicitly_excluded": True,
        "provenance": ("absence-verifier:1",),
        "created_at": datetime(2026, 9, 5, 1, 0, tzinfo=timezone.utc),
    }
    values.update(overrides)
    return trace_contracts.EventAbsenceProof.create(**values)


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
    assert runtime_contracts.QueryTrace is trace_contracts.QueryTrace
    assert runtime_contracts.QueryTraceEvent is trace_contracts.QueryTraceEvent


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
