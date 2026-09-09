from __future__ import annotations

from datetime import timedelta

import pytest

from xihevideo_causal_qa.query.causal.contracts import CausalPhase, CausalTransitionController
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.runtime.ledger import LedgerSubjectKind
from xihevideo_causal_qa.runtime.query_engine import QueryEngine

from tests.media.test_revision_scope_contract import make_scope
from tests.runtime.test_ledger_lifecycle import create_persisted_run, make_repository, make_snapshot
from tests.runtime.test_queryengine_runtime_integration import (
    CountingFacade,
    MemoryArtifactStore,
    advance_to_anchor_confirm,
    make_runtime_definition,
)


def make_engine(*, facade=None, scope=None):
    repository = make_repository()
    run = create_persisted_run(repository, "security")
    snapshot = make_snapshot(run.run_id)
    controller = CausalTransitionController(
        snapshot,
        controller_id="controller-security",
        trace_id=run.trace_id,
        provenance=("test:security",),
    )
    engine = QueryEngine(
        repository,
        facade or CountingFacade(),
        artifact_store=MemoryArtifactStore(),
        controller=controller,
        definition=make_runtime_definition(),
    )
    return repository, run, engine


def test_scope_leakage_is_rejected_before_provider_call() -> None:
    facade = CountingFacade()
    repository, run, engine = make_engine(facade=facade)
    state = advance_to_anchor_confirm(engine.controller, engine.controller.initial_state())
    other_scope = make_scope(tenant_id="tenant-attacker")

    with pytest.raises(ContractError) as exc_info:
        engine.execute_step(
            run_id=run.run_id,
            state=state,
            action="anchor_confirm",
            tool_name="verify_video_candidate",
            input_payload={"candidate_id": "candidate-1", "scope": other_scope},
        )

    assert exc_info.value.code is ErrorCode.REVISION_MISMATCH
    assert facade.calls == 0
    assert any(
        entry.error_code is ErrorCode.REVISION_MISMATCH
        for entry in repository.list_ledger(run_id=run.run_id)
    )


def test_trace_id_override_is_rejected() -> None:
    facade = CountingFacade()
    _, run, engine = make_engine(facade=facade)
    state = advance_to_anchor_confirm(engine.controller, engine.controller.initial_state())

    with pytest.raises(ContractError) as exc_info:
        engine.execute_step(
            run_id=run.run_id,
            trace_id="trace-attacker",
            state=state,
            action="anchor_confirm",
            tool_name="verify_video_candidate",
            input_payload={"candidate_id": "candidate-1"},
        )

    assert exc_info.value.code is ErrorCode.CAS_CONFLICT
    assert facade.calls == 0


def test_model_projection_rejects_private_reasoning_without_exposing_it() -> None:
    class SensitiveFacade(CountingFacade):
        def invoke(self, request):
            outcome = super().invoke(request)
            payload = dict(outcome.observation)
            payload["private_reasoning"] = "do not expose"
            return type(outcome).create(
                invocation_id=request.invocation_id,
                attempt_id=request.attempt_id,
                status=ExecutionStatus.SUCCEEDED,
                observation=payload,
                error_code=None,
                started_at=outcome.started_at,
                completed_at=outcome.completed_at,
                provenance=outcome.provenance,
            )

    facade = SensitiveFacade()
    repository, run, engine = make_engine(facade=facade)
    state = advance_to_anchor_confirm(engine.controller, engine.controller.initial_state())

    with pytest.raises(ContractError) as exc_info:
        engine.execute_step(
            run_id=run.run_id,
            state=state,
            action="anchor_confirm",
            tool_name="verify_video_candidate",
            input_payload={"candidate_id": "candidate-1"},
        )

    assert exc_info.value.code is ErrorCode.PRIVATE_REASONING_FORBIDDEN
    assert facade.calls == 1
    assert all(
        "private_reasoning" not in entry.metadata
        for entry in repository.list_ledger(run_id=run.run_id)
    )


def test_projection_cannot_be_promoted_to_canonical_evidence() -> None:
    facade = CountingFacade()
    repository, run, engine = make_engine(facade=facade)
    state = advance_to_anchor_confirm(engine.controller, engine.controller.initial_state())
    result = engine.execute_step(
        run_id=run.run_id,
        state=state,
        action="anchor_confirm",
        tool_name="verify_video_candidate",
        input_payload={"candidate_id": "candidate-1"},
    )

    assert not result.model_observation.is_canonical_evidence
    assert result.model_observation.artifact_ref.scope == make_snapshot(run.run_id).scope


def test_runtime_feature_flag_off_keeps_causal_runtime_closed() -> None:
    repository = make_repository()
    calls = []

    def legacy_handler(**kwargs):
        calls.append(kwargs)
        return "legacy-result"

    from xihevideo_causal_qa.services.agent_service import AgentService

    service = AgentService(
        repository,
        runtime_enabled=False,
        legacy_handler=legacy_handler,
    )
    result = service.start_run(request_id="legacy-request", query="legacy query")

    assert result == "legacy-result"
    assert calls and calls[0]["query"] == "legacy query"
    assert repository.connection.execute("SELECT COUNT(*) FROM agent_runs").fetchone()[0] == 0

