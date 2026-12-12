"""A matching sampled frame must not become the claimed event onset."""
from threading import Event

from tests.causal.test_react_workflow import setup, execute
from tests.app.test_query_service import fixture


def test_source_scan_runs_before_localization_and_recovers_first_visible_frame(fixture, monkeypatch):
    from tests.app.test_query_refinement_integration import _append_frame, _payload
    import json
    f = fixture
    query = f.repository.create_query(video_id=f.video['id'], question='When does the first red square appear?')
    calls = []
    original_chat = f.models.chat

    class SourceScan:
        gaps = []
        temporal_ids = ()
        temporal_complete = True
        temporal_window = (0, 10000)
        def __init__(self, evidence, artifacts, scope, revision, cancellation):
            self.evidence, self.artifacts, self.scope = evidence, artifacts, scope
            self.revision, self.cancellation = revision, cancellation
        def temporal_prior_frame_ms(self, value):
            return 2900 if value == 3000 else None
        def prepare_temporal(self, question):
            calls.append('source_scan')
            assert question == query['question']
            _append_frame(self.evidence, self.artifacts, self.scope, self.revision.duration_ms,
                          self.cancellation, evidence_id='green-prior', start=2900, end=3000,
                          description='A green square is visible.')
            _append_frame(self.evidence, self.artifacts, self.scope, self.revision.duration_ms,
                          self.cancellation, evidence_id='red-first', start=3000, end=3100,
                          description='A red square is visible.')
            self.temporal_ids = ('green-prior', 'red-first')
            return self
        def prepare(self, *args, **kwargs):
            raise AssertionError('source scan must not fall back to late-only refinement')

    def factory(evidence, settings, objects, artifacts, scope, revision, query_id, models, cancellation):
        assert query_id == query['id']
        return SourceScan(evidence, artifacts, scope, revision, cancellation)

    def chat(messages, **kwargs):
        payload = _payload(messages)
        task = payload['task']
        if task == 'localize':
            calls.append('localize')
            assert [row['id'] for row in payload['evidence']] == ['green-prior', 'red-first']
            return json.dumps({'matches': [dict(evidence_id='red-first', score=.9, subject='square')]})
        if task == 'verify':
            calls.append('verify')
            assert [row['id'] for row in payload['evidence']] == ['red-first']
            assert [row['id'] for row in payload['context_evidence']] == ['green-prior']
            return json.dumps(dict(event_status='confirmed', matches_question=True,
                action_type='square_present', subject_refs=['square'], object_refs=[],
                description='The red square is visible.', evidence_refs=['red-first'],
                conflicts=[], prior_target_absent=True))
        if task == 'compose_answer':
            calls.append('compose_answer')
            assert payload['claims'][0]['first_visible_ms'] == 3000
            assert payload['claims'][0]['prior_frame_ms'] == 2900
            return json.dumps(dict(answer_text='The red square is visible at 3 seconds, after its absence at 2.9 seconds.',
                                   evidence_refs=['red-first']))
        return original_chat(messages, **kwargs)

    monkeypatch.setattr(f.module, 'prepare_refinement', factory)
    monkeypatch.setattr(f.models, 'chat', chat)
    answer = f.service.answer(query['id'], Event())
    assert answer['status'] == 'succeeded', answer
    assert calls == ['source_scan', 'localize', 'verify', 'compose_answer']
    assert answer['citations'][0]['evidence_id'] == 'red-first'
    assert '3' in answer['answer'] and '2.9' in answer['answer']
    assert 'first_occurrence_unverified' not in answer['gaps']
    assert f.service.history(query['id'])['complete']


def test_first_occurrence_ranks_chronologically_not_by_later_similarity_score():
    from xihevideo_causal_qa.tools.causal.localization_facade import LocalizationFacade
    from xihevideo_causal_qa.tools.causal.adapters.action_adapter import ActionLocalizationAdapter
    f = setup(text='When does the first red square appear?', count=2)
    original = f.invoker.locate
    def locate(request, context):
        rows = original(request, context)
        return [dict(row, raw_score=.65 if index == 0 else .99) for index, row in enumerate(rows)]
    f.invoker.localization = LocalizationFacade((ActionLocalizationAdapter('fixture:action', locate),))
    answer = execute(f)
    assert len(answer.occurrences) == 1
    assert answer.occurrences[0].span.start_ms == 10000
    assert 'first_occurrence_unverified' in answer.gaps


def test_precise_frame_timestamp_does_not_claim_a_precise_event_boundary(fixture):
    f = fixture
    query = f.repository.create_query(video_id=f.video['id'], question='When does the first red square appear?')
    answer = f.service.answer(query['id'], Event())
    assert answer['status'] == 'succeeded', answer
    payload = next(payload for task, payload in f.models.calls if task == 'compose_answer')
    assert payload['claims'][0]['observation_time_ms'] == 4000
    assert 'first_visible_ms' not in payload['claims'][0]
    assert answer['answer'] == 'The vehicle stops.'
    assert 'first_occurrence_unverified' in answer['gaps']


def test_coarse_first_timestamp_without_new_frames_is_qualified():
    f = setup(text='When does the first red square appear?')
    answer = execute(f)
    assert 'first_occurrence_unverified' in answer.gaps
    assert 'first' in answer.answer_text.lower() and 'unverified' in answer.answer_text.lower()
