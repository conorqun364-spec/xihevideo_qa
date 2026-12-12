"""Application failure identity and low-overhead audited query regression tests."""
from threading import Event

import pytest

from tests.app.test_query_service import fixture
from tests.causal.test_react_workflow import setup, execute


def test_forced_actions_do_not_need_remote_model_choices():
    seen = []
    def model(payload):
        seen.append(payload['allowed_actions'][0])
        return {'action': payload['allowed_actions'][0], 'requested_policy': 'skip_embedding'}
    f = setup(text='When did the vehicle stop?')
    result = execute(f, port_overrides={'model': model, 'deterministic_actions': True})
    assert result.answer_status.value == 'answered_with_limitations'
    assert seen == ['embedding_decision']
    assert f.invoker.calls == ['locate_video_candidates', 'verify_video_candidate']


def test_remote_failure_is_failed_and_remains_failed_on_replay(fixture):
    f = fixture
    original = f.models.chat
    def chat(*args, **kwargs):
        if kwargs.get('agent'):
            raise TimeoutError('private provider endpoint and credential')
        return original(*args, **kwargs)
    f.models.chat = chat
    result = f.service.answer(f.query['id'], Event())
    assert result['status'] == 'failed'
    assert result['error'] == 'provider_unavailable'
    assert not result['citations']
    assert 'private' not in str(result)
    assert f.repository.get_query(f.query['id'])['status'] == 'failed'
    f.models.calls.clear()
    assert f.service.answer(f.query['id'], Event())['status'] == 'failed'
    assert not f.models.calls


def test_historical_failure_projection_does_not_change_saved_query(fixture):
    f = fixture
    f.repository.update_query(f.query['id'], status='unresolved', answer='Old generic refusal',
                              gaps=['bounded_frame_sampling', 'provider_unavailable'])
    stored = f.repository.get_query(f.query['id'])
    shown = f.service.present(stored)
    assert shown['status'] == 'failed'
    assert shown['failure_code'] == 'provider_unavailable'
    assert shown['answer_status'] == 'failed'
    assert shown['answer'] != stored['answer']
    assert f.repository.get_query(f.query['id']) == stored


def test_limited_success_is_preserved_as_usable_answer(fixture):
    f = fixture
    f.repository.update_query(f.query['id'], status='succeeded', answer='Grounded answer',
                              gaps=['bounded_frame_sampling', 'coarse_boundary'])
    shown = f.service.present(f.repository.get_query(f.query['id']))
    assert shown['status'] == 'succeeded'
    assert shown['answer_status'] == 'answered_with_limitations'
    assert shown['failure_code'] is None


@pytest.mark.parametrize('code', ['provider_unavailable', 'deadline_exceeded', 'observation_invalid'])
def test_runtime_failure_text_does_not_claim_evidence_absence(code):
    from xihevideo_causal_qa.query.causal.answer_renderer import unresolved_text
    text = unresolved_text('为什么停车？', reason=code)
    assert '现有证据不足' not in text


def test_cause_without_mechanism_explains_what_is_missing(fixture):
    f = fixture
    f.models.missing = True
    result = f.service.answer(f.query['id'], Event())
    assert result['status'] == 'unresolved'
    assert 'cause' in result['answer'].lower() or 'causal' in result['answer'].lower()
    assert not result.get('error')


def test_progress_port_reports_stages_without_new_model_work():
    stages = []
    f = setup(text='When did the vehicle stop?')
    result = execute(f, port_overrides={'progress': stages.append, 'deterministic_actions': True})
    assert result.occurrences
    assert stages[:2] == ['localization_planning', 'anchor_localize']
    assert 'anchor_confirm' in stages


def test_one_malformed_candidate_does_not_discard_another_verified_candidate():
    from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
    f = setup(text='When did the vehicle stop?', count=2)
    original = f.invoker.verification._verification_providers[0]
    calls = []
    def provider(request, context):
        calls.append(request)
        if len(calls) == 1:
            raise ContractError(ErrorCode.OBSERVATION_INVALID, 'bad candidate response')
        return original(request, context)
    f.invoker.verification._verification_providers = (provider,)
    result = execute(f)
    assert len(result.occurrences) == 1
    assert 'observation_invalid' in result.gaps


@pytest.mark.parametrize('reason', ['candidate_unverified', 'sufficiency_failed', 'causal_evidence_incomplete'])
@pytest.mark.parametrize('source', ['envelope', 'projection'])
def test_final_semantic_reason_wins_over_accumulated_candidate_errors(reason, source):
    from xihevideo_causal_qa.app.query_outcomes import failure_code, project_outcome

    query = dict(status='unresolved', question='Why did this happen?', answer='Insufficient causal evidence.',
                 gaps=['observation_invalid', 'provider_unavailable', 'anchor_ambiguous', reason])
    if source == 'envelope':
        query['envelope'] = {'sufficiency_receipt': {'reason_code': reason}}
    else:
        query['final_reason_code'] = reason
    assert failure_code(query) is None
    shown = project_outcome(query)
    assert shown['status'] == 'unresolved' and shown['answer_status'] == 'unresolved'
    assert shown['failure_code'] is None and shown['answer'] == query['answer']
    assert shown['gaps'] == query['gaps']


def test_final_technical_reason_wins_over_earlier_different_failure():
    from xihevideo_causal_qa.app.query_outcomes import failure_code

    query = dict(status='unresolved', gaps=['observation_invalid', 'deadline_exceeded'],
                 envelope={'sufficiency_receipt': {'reason_code': 'deadline_exceeded'}})
    assert failure_code(query) == 'deadline_exceeded'


@pytest.mark.parametrize('envelope', [None, {}, {'sufficiency_receipt': {}}, {'sufficiency_receipt': None}])
def test_historical_provider_error_without_final_reason_stays_technical(envelope):
    from xihevideo_causal_qa.app.query_outcomes import failure_code

    assert failure_code(dict(status='unresolved', envelope=envelope,
        gaps=['provider_unavailable', 'candidate_unverified'])) == 'provider_unavailable'


def test_application_replay_failure_is_not_hidden_by_semantic_core_receipt():
    from xihevideo_causal_qa.app.query_outcomes import failure_code

    assert failure_code(dict(status='failed', error='replay_incomplete',
        envelope={'sufficiency_receipt': {'reason_code': 'candidate_unverified'}})) == 'replay_incomplete'


def test_malformed_candidate_then_ambiguous_anchors_keep_semantic_result_on_replay(fixture, monkeypatch):
    import json
    from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
    from xihevideo_causal_qa.app.query_outcomes import project_outcome

    f = fixture
    original = f.models.chat
    calls = []

    def chat(messages, **kwargs):
        content = messages[-1]['content']
        payload = json.loads(content[0]['text'] if isinstance(content, list) else content)
        if payload['task'] == 'localize':
            return json.dumps({'matches': [dict(evidence_id=row['id'], score=.95, subject='vehicle-1')
                                           for row in payload['evidence']]})
        if payload['task'] == 'verify':
            calls.append(payload['candidate_id'])
            if len(calls) == 1:
                raise ContractError(ErrorCode.OBSERVATION_INVALID, 'bad first candidate')
            row = payload['evidence'][0]
            return json.dumps(dict(event_status='confirmed', matches_question=True, action_type='vehicle_stop',
                subject_refs=['vehicle-1'], object_refs=[], description=row['description'],
                evidence_refs=[row['id']], conflicts=[]))
        return original(messages, **kwargs)

    f.models.chat = chat
    result = f.service.answer(f.query['id'], Event())
    receipt = result['envelope']['sufficiency_receipt']
    assert receipt['reason_code'] == 'candidate_unverified'
    assert {'observation_invalid', 'anchor_ambiguous'} <= set(result['gaps'])
    assert result['status'] == 'unresolved' and not result.get('error')
    replay = f.service.answer(f.query['id'], Event())
    assert replay['status'] == 'unresolved' and not replay.get('error')
    assert replay['envelope'] == result['envelope']
    saved = f.repository.get_query(f.query['id'])
    shown = project_outcome({**saved, 'final_reason_code': receipt['reason_code']})
    assert shown['status'] == 'unresolved' and shown['failure_code'] is None
    monkeypatch.setattr(f.service, 'history', lambda *_: pytest.fail('presentation must not replay'))
    monkeypatch.setattr(f.service.objects, 'read', lambda *_: pytest.fail('presentation must not read artifacts'))
    shown = f.service.present(saved)
    assert shown['status'] == 'unresolved' and shown['failure_code'] is None


@pytest.mark.parametrize('damage', ['other_query', 'other_video', 'answer_digest'])
def test_final_reason_projection_rejects_foreign_or_corrupt_run_receipt(fixture, damage):
    from contextlib import closing

    f = fixture
    f.models.missing = True
    result = f.service.answer(f.query['id'], Event())
    assert result['status'] == 'unresolved'
    query = f.repository.get_query(f.query['id'])
    if damage == 'other_query':
        query['id'] = 'foreign-query'
    elif damage == 'other_video':
        query['video_id'] = 'foreign-video'
    else:
        with closing(f.repository.connection()) as connection, connection:
            connection.execute("UPDATE causal_query_records SET payload_json='{}' WHERE run_id=? AND record_kind='answer'",
                               (result['run_id'],))
    shown = f.service.present(query)
    assert shown['status'] == 'failed' and shown['failure_code'] == 'replay_incomplete'
