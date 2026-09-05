from __future__ import annotations

from datetime import datetime, timezone

import pytest

from xihevideo_causal_qa.query.causal.contracts import CausalPhase
from xihevideo_causal_qa.runtime.errors import ErrorCode, ExecutionStatus
from xihevideo_causal_qa.runtime.trace_contracts import (
    QueryTrace,
    QueryTraceEvent,
    TraceEventKind,
)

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
        "execution_status": ExecutionStatus.SUCCEEDED,
        "reason_code": "multiple_seeds",
        "decision_category": "embedding_policy",
        "action_name": "use_embedding",
        "observation_refs": ("observation-1",),
        "evidence_refs": ("evidence-1",),
        "payload": {"requested_policy": "use_embedding", "effective_policy": "use_embedding"},
        "created_at": datetime(2026, 9, 5, 1, 0, tzinfo=timezone.utc),
    }
    values.update(overrides)
    return QueryTraceEvent(**values)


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
