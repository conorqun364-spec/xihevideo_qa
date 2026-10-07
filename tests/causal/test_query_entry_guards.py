from datetime import timedelta

import pytest

from xihevideo_causal_qa.runtime.cancellation import CancellationToken
from xihevideo_causal_qa.runtime.definitions import AgentDefinition
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus
from xihevideo_causal_qa.runtime.ledger import LedgerSubjectKind
from tests.causal.test_react_workflow import execute, setup, NOW


@pytest.mark.parametrize('mode', ['child', 'disguised_child', 'delegated', 'child_reexecute'])
@pytest.mark.parametrize('enabled', [True, False])
def test_public_query_rejects_child_before_authority_or_callbacks(mode, enabled):
    child = mode != 'delegated'
    f = setup(definition_overrides={'is_child': child, 'can_spawn_child': False},
        parent_kind='reexecute' if mode == 'child_reexecute' else 'child' if mode == 'delegated' else None)
    if mode == 'disguised_child':
        values = dict(f.engine.definition.to_mapping())
        values.pop('definition_hash')
        values['is_child'] = False
        f.engine.definition = AgentDefinition.create(**values)
    callbacks = []
    original_controller = f.engine.controller
    authorities = {kind: dict(items) for kind, items in f.context.authority_root._authorities.items()}
    with pytest.raises(ContractError) as error:
        execute(f, progressive_causal_qa_enabled=enabled, port_overrides={
            'model': lambda obs: callbacks.append('model') or {'action': obs['allowed_actions'][0]},
            'legacy_handler': lambda *_: callbacks.append('legacy')})
    assert error.value.code is ErrorCode.DEFINITION_INVALID
    assert callbacks == f.invoker.calls == []
    assert f.context.authority_root._authorities == authorities
    assert f.engine.controller is original_controller
    assert f.repo.list_attempts(run_id=f.run.run_id) == ()
    assert f.repo.list_transcript_entries(run_id=f.run.run_id) == ()


def test_root_reexecution_relationship_still_allows_complete_query():
    f = setup(parent_kind='reexecute')
    assert f.run.parent_run_id == f.run.reexecutes_run_id
    answer = execute(f)
    assert answer.answer_status.value == 'answered_with_limitations'
    assert f.repo.get_run(f.run.run_id).status is ExecutionStatus.SUCCEEDED


@pytest.mark.parametrize('source', ['token_cancel', 'token_deadline', 'run_cancel', 'run_deadline'])
@pytest.mark.parametrize('when', ['before_query', 'before_verification'])
def test_model_guard_checks_current_lifecycle_before_every_proposal(source, when):
    f = setup()
    token = CancellationToken(run_id=f.run.run_id, deadline=NOW + timedelta(minutes=30),
        budget={'tool_calls': 40}, created_at=NOW)
    model_calls = []

    def stop(*_):
        if source == 'token_cancel':
            token.request_cancel('user_requested', now=NOW + timedelta(seconds=1))
        elif source == 'token_deadline':
            f.engine.clock = lambda: token.deadline
        elif source == 'run_cancel':
            with f.repo.connection:
                f.repo.connection.execute('UPDATE agent_runs SET cancel_requested_at = ? WHERE run_id = ?',
                    ((NOW + timedelta(seconds=1)).isoformat(), f.run.run_id))
        else:
            with f.repo.connection:
                f.repo.connection.execute('UPDATE agent_runs SET deadline_at = ? WHERE run_id = ?',
                    ((NOW + timedelta(seconds=1)).isoformat(), f.run.run_id))
            f.engine.clock = lambda: NOW + timedelta(seconds=2)

    def model(observation):
        model_calls.append(observation['allowed_actions'][0])
        return {'action': observation['allowed_actions'][0]}

    if when == 'before_query':
        stop()
    answer = execute(f, port_overrides={'model': model, 'cancellation_token': token,
        'candidate_sink': stop if when == 'before_verification' else None})
    expected_code = ErrorCode.CANCELLED if source.endswith('cancel') else ErrorCode.DEADLINE_EXCEEDED
    expected_calls = [] if when == 'before_query' else ['locate_video_candidates', 'embedding_decision']
    assert model_calls == expected_calls
    assert f.invoker.calls == ([] if when == 'before_query' else ['locate_video_candidates'])
    assert answer.answer_status.value == 'unresolved'
    assert expected_code.value in answer.gaps
    run = f.repo.get_run(f.run.run_id)
    assert run.status is ExecutionStatus(expected_code.value)
    assert run.reason_code == expected_code.value
    ledger = f.repo.list_ledger(run_id=run.run_id, subject_kind=LedgerSubjectKind.RUN)
    assert [entry.status for entry in ledger] == [ExecutionStatus.PENDING, ExecutionStatus.RUNNING, run.status]
    assert ledger[-1].budget_after == run.budget_after
    assert run.output_digest
    assert len(f.repo.list_attempts(run_id=run.run_id)) == (0 if when == 'before_query' else 1)
