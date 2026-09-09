from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from xihevideo_causal_qa.query.causal.contracts import (
    CausalPhase,
    CausalTransitionController,
    QueryRequest,
)
from xihevideo_causal_qa.runtime.artifacts import ModelObservation
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.runtime.ledger import LedgerSubjectKind
from xihevideo_causal_qa.runtime.query_engine import QueryEngine
from xihevideo_causal_qa.runtime.tool_executor import ToolExecutionResult
from xihevideo_causal_qa.services.agent_service import AgentService
from xihevideo_causal_qa.tools.causal.invocation_contracts import (
    FacadeInvocationOutcome,
)

from tests.runtime.test_ledger_lifecycle import (
    NOW,
    create_persisted_run,
    make_repository,
    make_snapshot,
)
from tests.runtime.test_replay_projection import MemoryArtifactStore
from tests.runtime.test_agent_definition import definitions_module, make_definition


class CountingFacade:
    def __init__(self, *, status: ExecutionStatus = ExecutionStatus.SUCCEEDED) -> None:
        self.calls = 0
        self.requests = []
        self.status = status

    def invoke(self, request):
        self.calls += 1
        self.requests.append(request)
        error_code = None if self.status is ExecutionStatus.SUCCEEDED else ErrorCode.PROVIDER_UNAVAILABLE
        payload = {
            "status": self.status.value,
            "verification_aggregate": {
                "candidate_id": "candidate-1",
                "event_status": "confirmed",
            },
            "coverage": {"complete": self.status is ExecutionStatus.SUCCEEDED, "gaps": ()},
            "provenance": ("fixture:facade",),
            "source_refs": ("evidence:fixture",),
        }
        return FacadeInvocationOutcome.create(
            invocation_id=request.invocation_id,
            attempt_id=request.attempt_id,
            status=self.status,
            observation=payload,
            error_code=error_code,
            started_at=NOW,
            completed_at=NOW + timedelta(milliseconds=1),
            provenance=("fixture:facade",),
        )


def make_runtime_definition():
    module = definitions_module()
    return make_definition(
        module,
        allowed_phases=(CausalPhase.ANCHOR_CONFIRM,),
        tools=("verify_video_candidate",),
    )


def make_query_engine(*, facade=None, trace_id=None, max_retries=1):
    repository = make_repository()
    run = create_persisted_run(repository, "query-engine")
    definition = make_runtime_definition()
    # The fixture run uses the broad definition; the engine only needs the
    # persisted run identity and the controller-bound snapshot for these tests.
    snapshot = make_snapshot(run.run_id)
    controller = CausalTransitionController(
        snapshot,
        controller_id="controller-query-engine",
        trace_id=run.trace_id,
        provenance=("test:query-engine",),
    )
    executor = QueryEngine(
        repository,
        facade or CountingFacade(),
        artifact_store=MemoryArtifactStore(),
        controller=controller,
        definition=definition,
        trace_id=trace_id,
        max_retries=max_retries,
    )
    return repository, run, executor, facade


def advance_to_anchor_confirm(controller, state):
    current = state
    for action in (
        "localization_planning",
        "anchor_localize",
        "anchor_rank",
        "embedding_decision",
    ):
        decision = controller.apply_model_action(current, action)
        assert decision.allowed, decision.reason
        current = decision.next_state
    return current


def test_query_engine_external_step_has_tool_attempt_and_terminal_ledger() -> None:
    facade = CountingFacade()
    repository, run, engine, _ = make_query_engine(facade=facade)
    state = advance_to_anchor_confirm(engine.controller, engine.controller.initial_state())

    result = engine.execute_step(
        run_id=run.run_id,
        state=state,
        action="anchor_confirm",
        tool_name="verify_video_candidate",
        input_payload={"candidate_id": "candidate-1"},
    )

    assert isinstance(result, ToolExecutionResult)
    assert isinstance(result.model_observation, ModelObservation)
    assert result.ledger_entry.status is ExecutionStatus.SUCCEEDED
    assert facade.calls == 1
    tool_entries = repository.list_ledger(
        run_id=run.run_id,
        subject_kind=LedgerSubjectKind.TOOL_CALL,
    )
    attempt_entries = repository.list_ledger(
        run_id=run.run_id,
        subject_kind=LedgerSubjectKind.ATTEMPT,
    )
    assert [entry.status for entry in tool_entries] == [
        ExecutionStatus.PENDING,
        ExecutionStatus.RUNNING,
        ExecutionStatus.SUCCEEDED,
    ]
    assert [entry.status for entry in attempt_entries] == [
        ExecutionStatus.PENDING,
        ExecutionStatus.RUNNING,
        ExecutionStatus.SUCCEEDED,
    ]


def test_query_engine_reentrant_idempotency_does_not_call_provider_twice() -> None:
    facade = CountingFacade()
    repository, run, engine, _ = make_query_engine(facade=facade)
    state = advance_to_anchor_confirm(engine.controller, engine.controller.initial_state())
    kwargs = {
        "run_id": run.run_id,
        "state": state,
        "action": "anchor_confirm",
        "tool_name": "verify_video_candidate",
        "input_payload": {"candidate_id": "candidate-1"},
        "idempotency_key": "same-step",
    }

    first = engine.execute_step(**kwargs)
    second = engine.execute_step(**kwargs)

    assert first.ledger_entry.entry_digest == second.ledger_entry.entry_digest
    assert first.attempt.attempt_id == second.attempt.attempt_id
    assert facade.calls == 1
    assert len(repository.list_attempts(run_id=run.run_id)) == 1


def test_query_engine_load_validation_rejection_is_persisted() -> None:
    facade = CountingFacade()
    repository, run, engine, _ = make_query_engine(
        facade=facade,
        trace_id="trace-attacker",
    )
    state = advance_to_anchor_confirm(engine.controller, engine.controller.initial_state())

    with pytest.raises(ContractError) as exc_info:
        engine.execute_step(
            run_id=run.run_id,
            state=state,
            action="anchor_confirm",
            tool_name="verify_video_candidate",
            input_payload={"candidate_id": "candidate-1"},
        )

    assert exc_info.value.code is ErrorCode.CAS_CONFLICT
    assert facade.calls == 0
    attempt_entries = repository.list_ledger(
        run_id=run.run_id,
        subject_kind=LedgerSubjectKind.ATTEMPT,
    )
    assert attempt_entries[-1].status is ExecutionStatus.FAILED_TERMINAL
    assert attempt_entries[-1].error_code is ErrorCode.CAS_CONFLICT


def test_provider_retryable_failure_does_not_consume_controller_state() -> None:
    class FlakyFacade(CountingFacade):
        def __init__(self) -> None:
            super().__init__()
            self.statuses = (
                ExecutionStatus.FAILED_RETRYABLE,
                ExecutionStatus.SUCCEEDED,
            )

        def invoke(self, request):
            self.status = self.statuses[min(self.calls, len(self.statuses) - 1)]
            return super().invoke(request)

    facade = FlakyFacade()
    repository, run, engine, _ = make_query_engine(
        facade=facade,
        max_retries=0,
    )
    state = advance_to_anchor_confirm(engine.controller, engine.controller.initial_state())
    kwargs = {
        "run_id": run.run_id,
        "state": state,
        "action": "anchor_confirm",
        "tool_name": "verify_video_candidate",
        "input_payload": {"candidate_id": "candidate-1"},
        "idempotency_key": "provider-retry-step",
    }

    first = engine.execute_step(**kwargs)
    assert first.attempt.status is ExecutionStatus.FAILED_RETRYABLE
    assert engine.last_state is state

    second = engine.execute_step(**kwargs)

    assert second.attempt.status is ExecutionStatus.SUCCEEDED
    assert engine.last_state is not state
    assert facade.calls == 2
    assert repository.list_ledger(
        run_id=run.run_id,
        subject_kind=LedgerSubjectKind.ATTEMPT,
    )[-1].status is ExecutionStatus.SUCCEEDED


def test_controller_owned_sufficiency_action_is_rejected_and_never_reaches_facade() -> None:
    facade = CountingFacade()
    repository, run, engine, _ = make_query_engine(facade=facade)
    state = advance_to_anchor_confirm(engine.controller, engine.controller.initial_state())

    with pytest.raises(ContractError) as exc_info:
        engine.execute_step(
            run_id=run.run_id,
            state=state,
            action="sufficiency_decision",
            tool_name="check_causal_sufficiency",
            input_payload={"packet": "untrusted"},
        )

    assert exc_info.value.code is ErrorCode.INVALID_PHASE_TRANSITION
    assert facade.calls == 0
    assert any(
        entry.status is ExecutionStatus.FAILED_TERMINAL
        and entry.error_code is ErrorCode.INVALID_PHASE_TRANSITION
        for entry in repository.list_ledger(run_id=run.run_id)
    )


def test_agent_service_reserves_identity_before_snapshot_and_starts_runtime_run() -> None:
    repository = make_repository()
    facade = CountingFacade()
    service = AgentService(
        repository,
        facade_invoker=facade,
        artifact_store=MemoryArtifactStore(),
        runtime_enabled=True,
    )
    identity_order = []
    original_reserve = repository.reserve_run_identity
    original_create = repository.create_run

    def reserve(*args, **kwargs):
        identity_order.append("reserve")
        return original_reserve(*args, **kwargs)

    def create(*args, **kwargs):
        identity_order.append("create")
        return original_create(*args, **kwargs)

    repository.reserve_run_identity = reserve
    repository.create_run = create
    run = service.start_run(
        request_id="request-service",
        idempotency_key="service-key",
        original_user_query_text="Why did the vehicle stop?",
        optional_query_rewrites=(),
        scope=make_snapshot("placeholder").scope,
        search_span=make_snapshot("placeholder").search_span,
        media_fingerprint="sha256:media-a",
        base_index_revision="base-7",
        index_generations=("generation-7",),
        policy={
            "policy_version": "policy-v1",
            "retrieval_profile_version": "retrieval-v1",
            "adaptive_candidate_policy_id": "adaptive-v1",
            "adaptive_candidate_policy_version": "1",
            "sufficiency_policy_version": "sufficiency-v1",
            "main_model_id": "model-main",
            "main_model_version": "1",
            "allowed_tools_digest": "sha256:tools",
            "deadline": NOW + timedelta(hours=1),
            "budget": {"tool_calls": 4, "tokens": 4096},
        },
    )

    assert run.status is ExecutionStatus.RUNNING
    assert identity_order[:2] == ["reserve", "create"]
    assert repository.get_run(run.run_id).trace_id == run.trace_id


def _agent_service_values(*, query: str = "Why did the vehicle stop?") -> dict:
    fixture = make_snapshot("service-input")
    return {
        "request_id": "request-service-idempotent",
        "idempotency_key": "service-idempotency-key",
        "original_user_query_text": query,
        "optional_query_rewrites": tuple(fixture.optional_query_rewrites),
        "scope": fixture.scope,
        "search_span": fixture.search_span,
        "media_fingerprint": fixture.media_fingerprint,
        "base_index_revision": fixture.base_index_revision,
        "index_generations": tuple(fixture.index_generations),
        "created_at": NOW,
        "policy": {
            "policy_version": fixture.policy_version,
            "retrieval_profile_version": fixture.retrieval_profile_version,
            "adaptive_candidate_policy_id": fixture.adaptive_candidate_policy_id,
            "adaptive_candidate_policy_version": fixture.adaptive_candidate_policy_version,
            "sufficiency_policy_version": fixture.sufficiency_policy_version,
            "main_model_id": fixture.main_model_id,
            "main_model_version": fixture.main_model_version,
            "allowed_tools_digest": fixture.allowed_tools_digest,
            "deadline": fixture.deadline,
            "budget": dict(fixture.budget),
        },
    }


def _make_runtime_service(repository):
    return AgentService(
        repository,
        facade_invoker=CountingFacade(),
        artifact_store=MemoryArtifactStore(),
        runtime_enabled=True,
    )


def test_agent_service_idempotent_retry_returns_existing_run() -> None:
    repository = make_repository()
    service = _make_runtime_service(repository)
    values = _agent_service_values()

    first = service.start_run(**values)
    second = service.start_run(**values)

    assert second.run_id == first.run_id
    assert second.trace_id == first.trace_id
    assert second.status is ExecutionStatus.RUNNING
    assert repository.connection.execute("SELECT COUNT(*) FROM agent_runs").fetchone()[0] == 1
    assert service.query_engine(first.run_id) is service.query_engine(second.run_id)


def test_agent_service_idempotency_rejects_different_frozen_input() -> None:
    repository = make_repository()
    service = _make_runtime_service(repository)
    first_values = _agent_service_values()
    service.start_run(**first_values)
    changed_values = dict(first_values)
    changed_values["original_user_query_text"] = "What caused the collision?"

    with pytest.raises(ContractError) as exc_info:
        service.start_run(**changed_values)

    assert exc_info.value.code is ErrorCode.CAS_CONFLICT
    assert repository.connection.execute("SELECT COUNT(*) FROM agent_runs").fetchone()[0] == 1


def test_agent_service_rejects_request_and_snapshot_together_before_reservation() -> None:
    repository = make_repository()
    service = _make_runtime_service(repository)
    fixture = make_snapshot("service-both-sources")
    request = QueryRequest(
        run_id="request-source-run",
        original_user_query_text=fixture.original_user_query_text,
        optional_query_rewrites=tuple(fixture.optional_query_rewrites),
        scope=fixture.scope,
        search_span=fixture.search_span,
        media_fingerprint=fixture.media_fingerprint,
        base_index_revision=fixture.base_index_revision,
        index_generations=tuple(fixture.index_generations),
        created_at=fixture.created_at,
    )

    with pytest.raises(ContractError) as exc_info:
        service.start_run(
            request,
            snapshot=fixture,
            request_id="request-both-sources",
        )

    assert exc_info.value.code is ErrorCode.CONTRACT_INVALID
    assert repository.connection.execute(
        "SELECT COUNT(*) FROM run_id_reservations"
    ).fetchone()[0] == 0
