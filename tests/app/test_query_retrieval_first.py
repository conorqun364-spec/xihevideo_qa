import json
from contextlib import closing
from dataclasses import replace
from threading import Event

import pytest

from tests.app.test_query_service import fixture
from xihevideo_causal_qa.app.settings import Settings
from xihevideo_causal_qa.query.causal.contracts import CausalPhase, validate_phase_transition, resolve_canonical_tool_name
from xihevideo_causal_qa.query.query_snapshot import QueryConfig


def test_explicit_retrieval_first_transition_and_batch_name():
    decision = validate_phase_transition(CausalPhase.LOCALIZATION_PLANNING, 'retrieval_first')
    assert decision.allowed and decision.next_phase is CausalPhase.EMBEDDING_DECISION
    assert resolve_canonical_tool_name('verify_video_candidates') == 'verify_video_candidates'


def test_query_settings_parse_and_freeze_policy():
    settings = Settings.from_env(environ={'XIHE_QUERY_OPTIMIZATION_ENABLED':'true',
        'XIHE_QUERY_VERIFICATION_CONCURRENCY':'2','XIHE_QUERY_VERIFICATION_BATCH_SIZE':'4',
        'XIHE_QUERY_MODEL_TIMEOUT_SECONDS':'40','XIHE_QUERY_TIMEOUT_SECONDS':'120'})
    assert settings.query_optimization_enabled is True
    assert settings.query_verification_concurrency == 2
    assert settings.query_verification_batch_size == 4
    assert settings.query_model_timeout_seconds == 40
    assert QueryConfig(retrieval_first_enabled=True).digest() != QueryConfig().digest()


@pytest.mark.parametrize('field,value', [('query_verification_concurrency',0),
    ('query_verification_batch_size',5),('query_model_timeout_seconds',float('inf'))])
def test_query_settings_reject_unbounded_configuration(field,value):
    with pytest.raises(ValueError):
        Settings(**{field:value})


def test_temporal_query_retrieves_before_any_localization_model(fixture):
    f = fixture
    f.query = f.repository.create_query(video_id=f.video['id'], question='When did the vehicle stop?')
    f.service.settings = replace(f.settings, query_optimization_enabled=True)
    original = f.models.chat
    def chat(messages, **kwargs):
        content=messages[-1]['content']
        payload=json.loads(content if isinstance(content,str) else content[0]['text'])
        if payload['task']=='verify_batch':
            f.models.calls.append(('verify_batch',payload))
            return json.dumps({'results':[dict(candidate_id=item['candidate_id'],
                event_status='confirmed' if any(row['id']=='event' for row in item['evidence']) else 'excluded',
                matches_question=any(row['id']=='event' for row in item['evidence']),
                action_type='vehicle_stop',subject_refs=['vehicle-1'],object_refs=[],
                description='The vehicle stops.',evidence_refs=[row['id'] for row in item['evidence']],conflicts=[])
                for item in payload['candidates']]})
        return original(messages,**kwargs)
    f.models.chat=chat
    result=f.service.answer(f.query['id'],Event())
    assert result['status']=='succeeded',result
    tasks=[task for task,_ in f.models.calls]
    assert tasks[0]=='embed'
    assert 'localize' not in tasks
    assert {c['evidence_id'] for c in result['citations']} == {'event'}
    with closing(f.repository.connection()) as connection:
        tools=[r[0] for r in connection.execute('SELECT tool_name FROM tool_calls WHERE run_id=? ORDER BY created_at',(result['run_id'],))]
        config=json.loads(connection.execute('SELECT config_json FROM causal_query_snapshots WHERE run_id=?',(result['run_id'],)).fetchone()[0])
    assert tools[0]=='search_video_embeddings'
    assert config['retrieval_first_enabled'] is True
    assert 'localization_unavailable' not in result['gaps']
    assert f.service.history(f.query['id'])['complete'] is True
