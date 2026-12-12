"""Application answers must come from the evidence-grounded model response."""
import json
from contextlib import closing
from threading import Event

import pytest

from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.storage.query_repository import QueryRepository
from tests.app.test_query_service import fixture


def generation_model(f, monkeypatch, text, *, refs=None, error=None, cancel=None):
    original = f.models.chat
    calls = []

    def chat(messages, **kwargs):
        content = messages[-1]['content']
        payload = json.loads(content if isinstance(content, str) else content[0]['text'])
        if payload['task'] != 'compose_answer':
            return original(messages, **kwargs)
        calls.append((messages, payload, kwargs))
        if error:
            raise error
        if cancel:
            cancel.set()
        return json.dumps(dict(answer_text=text, evidence_refs=(
            payload['verified_evidence_refs'] if refs is None else refs)))

    monkeypatch.setattr(f.models, 'chat', chat)
    return calls


def test_model_writes_answer_verbatim_and_replay_does_not_regenerate(fixture, monkeypatch):
    f = fixture
    text = 'The vehicle stops because the visible brake engages. The footage supports that mechanism.'
    calls = generation_model(f, monkeypatch, text)
    result = f.service.answer(f.query['id'], Event())
    assert result['status'] == 'succeeded', result
    assert result['answer'] == text
    assert len(calls) == 1
    messages, payload, kwargs = calls[0]
    assert kwargs['agent'] is True
    assert payload['question'] == f.query['question']
    assert payload['answerable'] is True
    assert payload['causal_level'] == 'observed_mechanism'
    assert {'before', 'event'} <= set(payload['verified_evidence_refs'])
    assert any('brake' in row['description'] for row in payload['evidence'])
    assert 'bounded_frame_sampling' in payload['gaps']
    assert 'red square' not in messages[0]['content'].lower()
    assert result['envelope']['answer_text'] == text
    assert result['citations']
    with closing(f.repository.connection()) as connection:
        records = QueryRepository(connection)
        output = records.get(result['run_id'], 'model', 'answer-generation')
        assert output['answer_text'] == text
        assert records.get(result['run_id'], 'model', 'answer-context')['payload'] == payload
    assert f.service.history(f.query['id'])['envelope']['answer_text'] == text
    assert f.service.answer(f.query['id'], Event())['answer'] == text
    assert len(calls) == 1


@pytest.mark.parametrize('kind', ['missing_cause', 'unverified_target'])
def test_model_explains_specific_evidence_gaps(fixture, monkeypatch, kind):
    f = fixture
    if kind == 'missing_cause':
        f.models.missing = True
    else:
        f.models.verify_status = 'unresolved'
        f.models.unrelated = True
        from types import SimpleNamespace
        monkeypatch.setattr(f.module, 'prepare_refinement', lambda *args: SimpleNamespace(
            gaps=[], prepare=lambda *args, **kwargs: None))
    text = 'The retrieved footage does not establish why the vehicle stops; its cause remains uncertain.'
    calls = generation_model(f, monkeypatch, text)
    result = f.service.answer(f.query['id'], Event())
    assert result['status'] == 'unresolved', result
    assert result['answer'] == text
    assert len(calls) == 1
    payload = calls[0][1]
    assert payload['answerable'] is False
    assert payload['reason'] in {'sufficiency_failed', 'candidate_unverified'}
    assert payload['gaps'] and payload['evidence']
    assert not result['citations']


@pytest.mark.parametrize('text,refs', [('', None), ('  ', None), ('A made up answer.', ['other-video'])])
def test_invalid_generation_is_not_replaced_with_a_template(fixture, monkeypatch, text, refs):
    calls = generation_model(fixture, monkeypatch, text, refs=refs)
    result = fixture.service.answer(fixture.query['id'], Event())
    assert len(calls) == 1
    assert result['status'] == 'failed', result
    assert 'observation_invalid' in result['gaps']
    assert not result['citations']


def test_generation_failure_is_operational_not_evidence_insufficiency(fixture, monkeypatch):
    calls = generation_model(fixture, monkeypatch, '', error=RuntimeError('upstream failure'))
    result = fixture.service.answer(fixture.query['id'], Event())
    assert len(calls) == 1
    assert result['status'] == 'failed', result
    assert 'provider_unavailable' in result['gaps']


@pytest.mark.parametrize('missing', [False, True])
def test_cancel_during_generation_never_publishes_model_answer(fixture, monkeypatch, missing):
    fixture.models.missing = missing
    cancel = Event()
    calls = generation_model(fixture, monkeypatch, 'Must not publish.', cancel=cancel)
    result = fixture.service.answer(fixture.query['id'], cancel)
    assert len(calls) == 1
    assert 'cancelled' in result['gaps']
    assert result['answer'] != 'Must not publish.'
    assert not result['citations']


def test_deadline_after_generation_does_not_publish_answer(fixture, monkeypatch):
    calls = generation_model(fixture, monkeypatch, 'Must not publish.',
                             error=ContractError(ErrorCode.DEADLINE_EXCEEDED, 'expired'))
    result = fixture.service.answer(fixture.query['id'], Event())
    assert len(calls) == 1
    assert 'deadline_exceeded' in result['gaps']
    assert result['status'] == 'failed'


def test_temporal_generation_receives_verified_description_and_precision(fixture, monkeypatch):
    f = fixture
    query = f.repository.create_query(video_id=f.video['id'], question='When does the vehicle first stop?')
    text = 'I can confirm the stopped vehicle at 4 seconds, but cannot establish its first occurrence.'
    calls = generation_model(f, monkeypatch, text)
    result = f.service.answer(query['id'], Event())
    assert result['answer'] == text
    payload = calls[0][1]
    assert payload['claims'][0]['description'] == 'The vehicle stops.'
    assert payload['claims'][0]['observation_time_ms'] == 4000
    assert 'first_visible_ms' not in payload['claims'][0]
    assert 'first_occurrence_unverified' in payload['gaps']
    assert 'coarse_boundary' in payload['gaps']


def corrected_verification(f, monkeypatch):
    original = f.models.chat

    def chat(messages, **kwargs):
        content = messages[-1]['content']
        payload = json.loads(content if isinstance(content, str) else content[0]['text'])
        value = json.loads(original(messages, **kwargs))
        if payload['task'] == 'verify':
            value['description'] = 'The vehicle brakes to a stop.'
        if payload['task'] == 'directional' and payload['direction'] == 'after':
            value['relations'][0]['description'] = 'The vehicle moves again.'
        return json.dumps(value)

    monkeypatch.setattr(f.models, 'chat', chat)


def test_generation_receives_verification_corrections_not_promoted_retrieval_captions(fixture, monkeypatch):
    f = fixture
    corrected_verification(f, monkeypatch)
    calls = generation_model(f, monkeypatch, 'The vehicle brakes to a stop, then moves again.')
    result = f.service.answer(f.query['id'], Event())
    assert result['status'] == 'succeeded', result
    payload = calls[0][1]
    assert payload['observations'][0]['description'] == 'The vehicle brakes to a stop.'
    assert any(row['evidence_ref'] == 'after' and row['description'] == 'The vehicle moves again.'
               for row in payload['context_claims'])
    assert all(row['verification'] == 'retrieval_only' for row in payload['evidence'])


@pytest.mark.parametrize('refs', [['before', 'event', 'after'], ['before']])
def test_model_selected_verified_sources_are_cited_and_replayed(fixture, monkeypatch, refs):
    f = fixture
    corrected_verification(f, monkeypatch)
    generation_model(f, monkeypatch, 'The brake engages; the vehicle stops and later moves again.', refs=refs)
    result = f.service.answer(f.query['id'], Event())
    assert result['status'] == 'succeeded', result
    assert {row['evidence_id'] for row in result['citations']} == set(refs)
    if 'after' in refs:
        citation = next(row for row in result['citations'] if row['evidence_id'] == 'after')
        assert citation['start_ms'] == 6000
        assert citation['description'] == 'The vehicle moves again.'
    history = f.service.history(f.query['id'])
    assert history['complete']
    assert history['citations'] == result['citations']


def test_overview_request_exposes_missing_late_verified_samples(fixture, monkeypatch):
    f = fixture
    query = f.repository.create_query(video_id=f.video['id'], question='Summarize the video.')
    calls = generation_model(f, monkeypatch, 'The checked middle portion shows a stopped vehicle; the ending remains unverified.')
    result = f.service.answer(query['id'], Event())
    assert result['status'] == 'succeeded'
    coverage = calls[0][1]['overview_coverage']
    assert coverage['verified_regions'] == ['middle']
    assert coverage['missing_regions'] == ['beginning', 'ending']
    assert coverage['representative_span_verified'] is False
    assert coverage['verified_sample_times_ms'] == [4000]


def test_specific_factual_question_does_not_get_whole_video_coverage(fixture, monkeypatch):
    f = fixture
    query = f.repository.create_query(video_id=f.video['id'], question='What color is the vehicle?')
    calls = generation_model(f, monkeypatch, 'The checked image shows the vehicle.')
    result = f.service.answer(query['id'], Event())
    assert result['status'] == 'succeeded'
    assert 'overview_coverage' not in calls[0][1]
