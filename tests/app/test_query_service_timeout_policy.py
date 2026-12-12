from dataclasses import replace
from datetime import datetime, timezone
from threading import Event
from types import SimpleNamespace

import httpx
import pytest

from tests.app.test_query_service import fixture
from xihevideo_causal_qa.app.model_request_context import CURRENT_MODEL_REQUEST
from xihevideo_causal_qa.app.providers import ModelClient
from xihevideo_causal_qa.app.query_service import QueryService
from xihevideo_causal_qa.app.settings import Settings
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


@pytest.mark.parametrize('question,enabled,optimized', [
    ('When does the first ceremony appear?', True, False),
    ('When is the earliest ceremony?', True, False),
    ('When are all ceremonies shown?', True, False),
    ('Describe every event.', True, False),
    ('Why does the vehicle stop?', True, False),
    ('What happened after the stop?', True, False),
    ('执绋礼首次出现在什么时候？', True, False),
    ('列出所有仪式。', True, False),
    ('When does the ceremony appear?', True, True),
    ('Summarize the video.', True, True),
    ('Summarize the video.', False, False),
])
def test_scoped_http_budget_uses_same_eligibility_as_optimized_workflow(monkeypatch, question, enabled, optimized):
    settings = Settings(model_base_url='https://models.invalid/v1', timeout=120,
        query_optimization_enabled=enabled, query_model_timeout_seconds=45, query_timeout_seconds=180)
    query = dict(id='policy-query', question=question, status='pending')
    repository = SimpleNamespace(get_query=lambda _: query)
    service = QueryService(settings, repository, None, None)
    observed = {}

    def handler(request):
        observed['http_timeout'] = request.extensions['timeout']
        return httpx.Response(200, json={'choices': [{'message': {'content': 'answer'}}]})

    with ModelClient(settings, transport=httpx.MockTransport(handler)) as client:
        def answer(saved, cancellation):
            observed['scope'] = CURRENT_MODEL_REQUEST.get()
            observed['deadline'] = cancellation.deadline
            observed['response'] = client.chat([])
            return {'status': 'succeeded'}
        monkeypatch.setattr(service, '_answer', answer)
        assert service._answer_saved(query['id'], Event()) == {'status': 'succeeded'}
    assert observed['response'] == 'answer'
    expected = 45 if optimized else 120
    assert all(expected - 1 <= value <= expected + 1e-8 for value in observed['http_timeout'].values())
    if optimized:
        assert observed['scope'].timeout_seconds == 45
        assert 178 <= (observed['deadline'] - datetime.now(timezone.utc)).total_seconds() <= 180
    else:
        assert observed['scope'].timeout_seconds is None
        assert observed['scope'].deadline is None
        assert observed['deadline'] is None
    assert CURRENT_MODEL_REQUEST.get() is None


@pytest.mark.parametrize('question,timeout,expected', [
    ('When does the first vehicle stop?', 120, 480),
    ('When are all vehicle stops shown?', 120, 480),
    ('Why does the vehicle stop?', 120, 480),
    ('Why does the vehicle stop?', 17, 68),
    ('Why does the vehicle stop?', 1, 30),
    ('Why does the vehicle stop?', 300, 900),
    ('When does the vehicle stop?', 120, 180),
    ('Summarize the video.', 120, 180),
])
def test_frozen_runtime_budget_retains_legacy_limits_for_strict_questions(
        fixture, monkeypatch, question, timeout, expected):
    f = fixture
    f.service.settings = replace(f.settings, query_optimization_enabled=True, timeout=timeout,
                                 query_model_timeout_seconds=45, query_timeout_seconds=180)
    query = f.repository.create_query(video_id=f.video['id'], question=question)
    captured = {}

    def start_run(self, **kwargs):
        captured.update(kwargs)
        # Stop at the persistence boundary: no model or remote provider is used.
        raise ContractError(ErrorCode.PROVIDER_UNAVAILABLE, 'test stops before creating run')

    monkeypatch.setattr('xihevideo_causal_qa.app.query_service.AgentService.start_run', start_run)
    result = f.service.answer(query['id'], Event())
    assert result['status'] == 'failed'
    assert captured['budget']['wall_time_ms'] == expected * 1000
    assert expected - 5 <= (captured['deadline'] - datetime.now(timezone.utc)).total_seconds() <= expected
    assert f.models.calls == []
