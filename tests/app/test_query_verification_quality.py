"""Verification must distinguish observed events, mechanisms and reported speech."""
from __future__ import annotations

import json
from threading import Event
from types import SimpleNamespace

import pytest

from xihevideo_causal_qa.app.query_providers import (
    QueryCancellation, QueryEvidenceProviders, StoredEvidence,
)
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode


def setup_provider(question, *, rows=None, images=True, chat=None, **kwargs):
    evidence = StoredEvidence.__new__(StoredEvidence)
    evidence.rows = rows or {'target': dict(id='target', start_ms=100, end_ms=200,
        description='The red square is present.', modality='vlm')}
    evidence.images = {key: 'data:image/png;base64,AA==' for key in evidence.rows} if images else {}
    evidence.references = {}
    evidence.verified_transcripts = set()
    seen = []

    def model(messages, **options):
        content = messages[-1]['content']
        payload = json.loads(content[0]['text'] if isinstance(content, list) else content)
        seen.append((messages[0]['content'], payload, content))
        if chat:
            return chat(messages, payload)
        return json.dumps(dict(event_status='confirmed', matches_question=True, action_type='present',
            subject_refs=['square'], object_refs=[], description='The red square is present.',
            evidence_refs=[payload['evidence'][0]['id']], conflicts=[]))

    providers = QueryEvidenceProviders(evidence, SimpleNamespace(chat=model), None,
                                       QueryCancellation(Event()), **kwargs)
    context = SimpleNamespace(scope=SimpleNamespace(source_checksum='sha256:' + 'a' * 64,
        timeline_version='timeline-1'), snapshot=SimpleNamespace(original_user_query_text=question))
    candidate = SimpleNamespace(candidate_id='candidate', scope=context.scope, span=GlobalTimeSpan(100, 200))
    providers.candidate_sink(candidate, context)
    return providers, candidate, context, seen


@pytest.mark.parametrize('question', ['Why did the red square appear?', '\u4e3a\u4ec0\u4e48\u51fa\u73b0\u4e86\u7ea2\u8272\u65b9\u5757\uff1f'])
def test_why_target_verification_does_not_require_mechanism(question):
    provider, candidate, context, seen = setup_provider(question)
    result = provider.verify(candidate, context)
    instructions, payload, _ = seen[0]
    assert payload.get('verification_target') == {
        'start_ms': 100, 'end_ms': 200,
        'proposals': [{'evidence_id': 'target', 'description': 'The red square is present.'}],
    }
    assert 'do not require a cause or mechanism' in instructions.lower()
    assert 'event occurrence' in instructions.lower()
    assert payload['question_context'] == question
    assert result['event_status'] == 'confirmed'


@pytest.mark.parametrize('question', ['What did the narrator say?', 'When is the word hello spoken?',
    '\u89c6\u9891\u91cc\u8bf4\u4e86\u4ec0\u4e48\uff1f'])
def test_audio_question_never_confirms_using_a_static_image(question):
    provider, candidate, context, seen = setup_provider(question)
    with pytest.raises(ContractError) as error:
        provider.verify(candidate, context)
    assert error.value.code == ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE
    assert error.value.details['reason_code'] == 'source_audio_verification_missing'
    assert seen == []


def test_first_occurrence_verification_inspects_all_prior_distinct_source_frames():
    from xihevideo_causal_qa.app.query_providers import QueryEvidenceProviders
    rows = {
        'green': dict(id='green', start_ms=0, end_ms=100, description='A green square.', modality='vlm'),
        'red': dict(id='red', start_ms=3000, end_ms=3100, description='A red square.', modality='vlm'),
    }
    def chat(messages, payload):
        assert [item['id'] for item in payload['context_evidence']] == ['green']
        assert [item['id'] for item in payload['evidence']] == ['red']
        return json.dumps(dict(event_status='confirmed', matches_question=True, action_type='square_present',
            subject_refs=['square'], object_refs=[], description='The red square is visible.',
            evidence_refs=['red'], conflicts=[], prior_target_absent=True))
    provider, candidate, context, seen = setup_provider('When does the first red square appear?', rows=rows, chat=chat)
    provider.refinement = SimpleNamespace(temporal_complete=True, temporal_ids=('green', 'red'),
        temporal_window=(0, 6000), temporal_prior_frame_ms=lambda _: 2900)
    candidate.span = GlobalTimeSpan(3000, 3100)
    result = provider.verify(candidate, context)
    assert result['event_status'] == 'confirmed'
    assert result['event_fields']['first_visible_ms'] == 3000
    assert result['event_fields']['prior_frame_ms'] == 2900
    assert any('green' in str(item) for item in seen[0][2])


def test_first_occurrence_claim_not_issued_for_incomplete_temporal_scan():
    rows = {'red': dict(id='red', start_ms=3000, end_ms=3100,
                        description='A red square.', modality='vlm')}
    provider, candidate, context, seen = setup_provider('When does the first red square appear?', rows=rows)
    provider.refinement = SimpleNamespace(temporal_complete=False, temporal_ids=('red',),
        temporal_window=(0, 6000))
    candidate.span = GlobalTimeSpan(3000, 3100)
    result = provider.verify(candidate, context)
    assert result['event_status'] == 'confirmed'
    assert 'first_visible_ms' not in result['event_fields']


def test_independently_transcribed_speech_is_labeled_reported_and_not_visual():
    rows = {'speech': dict(id='speech', start_ms=100, end_ms=200,
                           description='The door opened.', modality='asr')}
    provider, candidate, context, seen = setup_provider('What did the narrator say?', rows=rows, images=False)
    provider.evidence.verified_transcripts.add('speech')
    result = provider.verify(candidate, context)
    assert result['event_status'] == 'confirmed'
    assert result['event_fields']['action_type'] == 'reported_speech'
    assert result['event_fields']['description'] == 'Transcript: "The door opened."'
    assert result['event_fields']['subject_refs'] == ['source-audio']
    assert result['provenance'] == ('application:source-audio-verification:v1',)
    assert seen[0][1]['verification_mode'] == 'reported_speech'
    assert isinstance(seen[0][2], str)


def test_ingestion_transcript_alone_does_not_count_as_independent_audio_verification():
    rows = {'speech': dict(id='speech', start_ms=100, end_ms=200, description='Hello.', modality='asr')}
    provider, candidate, context, seen = setup_provider('What is said?', rows=rows, images=False)
    with pytest.raises(ContractError) as error:
        provider.verify(candidate, context)
    assert error.value.code == ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE
    assert error.value.details['reason_code'] == 'source_audio_verification_missing'
    assert seen == []


def test_no_inspected_images_raises_content_gap_without_inventing_refs():
    provider, candidate, context, seen = setup_provider('Why did the square appear?', images=False)
    with pytest.raises(ContractError) as error:
        provider.verify(candidate, context)
    assert error.value.code == ErrorCode.CAUSAL_EVIDENCE_INCOMPLETE
    assert error.value.details['reason_code'] == 'verification_images_missing'
    assert seen == []


@pytest.mark.parametrize('status', ['unresolved', 'excluded'])
def test_empty_model_citations_keep_inspected_refs_but_never_claim_coverage(status):
    def chat(messages, payload):
        return json.dumps(dict(event_status=status, matches_question=False, action_type='',
            subject_refs=[], object_refs=[], description='', evidence_refs=[], conflicts=[]))

    provider, candidate, context, _ = setup_provider('Why did the square appear?', chat=chat)
    result = provider.verify(candidate, context)
    assert result['evidence_refs'] == ('target',)
    assert result['event_status'] == 'unresolved'
    assert result['coverage_complete'] is False


def test_narrow_citations_do_not_confirm_a_wide_event():
    provider, candidate, context, _ = setup_provider('Why did the square appear?')
    candidate.span = GlobalTimeSpan(0, 2000)
    result = provider.verify(candidate, context)
    assert result['event_status'] == 'unresolved'
    assert result['coverage_complete'] is False
    assert 'verification_sampling_gap' in result['conflicts']


def test_verification_still_caps_target_images_at_eight():
    rows = {str(i): dict(id=str(i), start_ms=i * 100, end_ms=i * 100 + 100,
                        description='Square visible.', modality='vlm') for i in range(12)}
    provider, candidate, context, seen = setup_provider('Describe the square.', rows=rows)
    candidate.span = GlobalTimeSpan(0, 1200)
    result = provider.verify(candidate, context)
    assert len(seen[0][1]['evidence']) == 8
    assert result['coverage_complete'] is False
    assert 'verification_evidence_truncated' in result['conflicts']


def test_guarded_models_capture_telemetry_across_worker_threads(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from xihevideo_causal_qa.app.query_providers import GuardedModels
    from xihevideo_causal_qa.app.telemetry import QueryTelemetry

    model = SimpleNamespace(chat=lambda *args, **kw: 'ok', embed=lambda texts: [[1.]],
                            transcribe=lambda path: {'text': 'hello'})
    with QueryTelemetry('query-a', tmp_path) as telemetry:
        guarded = GuardedModels(model, QueryCancellation(Event()))
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(guarded.chat, []).result() == 'ok'
            assert pool.submit(guarded.chat, [], agent=True).result() == 'ok'
            assert pool.submit(guarded.embed, ['hello']).result() == [[1.]]
            assert pool.submit(guarded.transcribe, 'unused.wav').result() == {'text': 'hello'}
        counts = {item['name']: item['count'] for item in telemetry.snapshot()['stages']}
    assert counts == {'model.vlm': 1, 'model.agent': 1, 'model.embedding': 1, 'model.asr': 1}


def test_guarded_model_records_failure_and_preserves_cancellation(tmp_path):
    from xihevideo_causal_qa.app.query_providers import GuardedModels
    from xihevideo_causal_qa.app.telemetry import QueryTelemetry
    from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode

    cancel = Event()

    def fail(*args, **kwargs):
        cancel.set()
        raise TimeoutError('provider timeout')

    with QueryTelemetry('query-b', tmp_path) as telemetry:
        guarded = GuardedModels(SimpleNamespace(chat=fail), QueryCancellation(cancel))
        with pytest.raises(ContractError) as error:
            guarded.chat([])
        assert error.value.code == ErrorCode.CANCELLED
        assert telemetry.snapshot()['stages'][0]['name'] == 'model.vlm'


def test_initial_dependencies_are_protected_before_refinement_or_models(tmp_path, monkeypatch):
    from contextlib import closing
    from tests.app.test_query_service import fixture

    f = fixture.__wrapped__(tmp_path, monkeypatch)
    original_factory = f.module.prepare_refinement
    original_chat = f.models.chat
    checked = []

    def require_protected(stage):
        with closing(f.repository.connection()) as connection:
            _, artifacts = f.service._stores(connection)
            reference = artifacts.get_reference(f.rows[1]['artifact_id'])
            for ref in (reference, artifacts.get_reference(reference.source_refs[0])):
                with pytest.raises(ValueError, match='protected'):
                    artifacts.delete(ref)
            checked.append(stage)

    def factory(*args, **kwargs):
        require_protected('before_prepare')
        return original_factory(*args, **kwargs)

    def chat(*args, **kwargs):
        if 'model' not in checked:
            require_protected('model')
        return original_chat(*args, **kwargs)

    monkeypatch.setattr(f.module, 'prepare_refinement', factory)
    monkeypatch.setattr(f.models, 'chat', chat)
    result = f.service.answer(f.query['id'], Event())
    assert result['status'] == 'succeeded', result
    assert checked == ['before_prepare', 'model']


@pytest.mark.parametrize('failure,expected', [('invalid_json', 'observation_invalid'),
    ('timeout', 'deadline_exceeded'), ('connection', 'provider_unavailable'), ('empty', None)])
def test_refinement_localization_preserves_technical_failure_and_semantic_no_match(tmp_path, monkeypatch, failure, expected):
    from contextlib import closing
    from tests.app.test_query_service import fixture
    from tests.app.test_query_refinement_integration import _visual_setup, _payload
    from xihevideo_causal_qa.storage.query_repository import QueryRepository

    f = fixture.__wrapped__(tmp_path, monkeypatch)
    case = _visual_setup(f, monkeypatch)
    original = f.models.chat

    def chat(messages, **kwargs):
        payload = _payload(messages)
        if payload['task'] == 'localize' and all(row['id'] == case.refined_id for row in payload['evidence']):
            if failure == 'invalid_json':
                return 'invalid refined localization'
            if failure == 'timeout':
                raise TimeoutError('private provider text')
            if failure == 'connection':
                raise ConnectionError('private provider text')
            return json.dumps({'matches': []})
        return original(messages, **kwargs)

    monkeypatch.setattr(f.models, 'chat', chat)
    result = f.service.answer(case.query['id'], Event())
    assert result['status'] == ('failed' if expected else 'unresolved'), result
    assert result.get('error') == expected
    assert result['envelope']['sufficiency_receipt']['reason_code'] == (expected or 'candidate_unverified')
    assert 'private provider text' not in str(result)
    with closing(f.repository.connection()) as connection:
        records = QueryRepository(connection)
        observation = records.get(result['run_id'], 'overlay', 'query-refinement-localization')
        assert observation['coverage']['gaps']
        manifest = records.get(result['run_id'], 'overlay', 'application-evidence-manifest-v1')
        assert case.refined_id in {row['id'] for row in manifest['rows']}
