"""Application composition tests using the real query, facade and storage stack."""
from __future__ import annotations

import hashlib
import importlib
import io
import json
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from threading import Event
from types import SimpleNamespace

import pytest
from PIL import Image

from xihevideo_causal_qa.app.repository import AppRepository
from xihevideo_causal_qa.app.settings import Settings
from xihevideo_causal_qa.events.observation import EvidenceSpan
from xihevideo_causal_qa.retrieval.encoders import EncoderContract
from xihevideo_causal_qa.retrieval.milvus_store import MilvusStore
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactKind, ArtifactRef
from xihevideo_causal_qa.storage.filesystem_store import FileSystemArtifactStore, FileSystemObjectStore
from xihevideo_causal_qa.storage.media_repository import MediaRepository
from xihevideo_causal_qa.storage.occurrence_repository import OccurrenceRepository
from tests.indexing.vector_support import FakeMilvusClient
from tests.storage.test_artifact_gc import make_scope


def digest(value):
    return 'sha256:' + hashlib.sha256(value).hexdigest()


class ModelProtocolFixture:
    """Only model/remote SDK protocols are replaced; no answer or core double."""

    def __init__(self):
        self.calls = []
        self.missing = False
        self.unrelated = False
        self.cancel = None
        self.bad_relation = None
        self.verify_status = 'confirmed'
        self.embedding_policy = 'skip_embedding'

    def embed(self, texts):
        self.calls.append(('embed', texts))
        return [[1., 0., 0.] for _ in texts]

    def chat(self, messages, *, model=None, json_mode=False, agent=False):
        assert json_mode
        content = messages[-1]['content']
        payload = json.loads(content if isinstance(content, str) else content[0]['text'])
        task = payload['task']
        self.calls.append((task, payload))
        if self.cancel is not None:
            self.cancel.set()
        if task == 'proposal':
            action = payload['allowed_actions'][0]
            return json.dumps({'action': action, **({'requested_policy': self.embedding_policy}
                                                    if action == 'embedding_decision' else {})})
        if task == 'compose_answer':
            text = (' '.join(row['description'] for row in payload['claims']) if payload['answerable'] else
                    'The available observations do not establish the cause of the event.')
            return json.dumps(dict(answer_text=text, evidence_refs=payload['verified_evidence_refs']))
        if task == 'localize':
            if self.unrelated:
                return json.dumps({'matches': []})
            return json.dumps({'matches': [dict(evidence_id='event', score=.95, subject='vehicle-1')]})
        if task == 'verify':
            assert any(item.get('type') == 'image_url' for item in content)
            return json.dumps(dict(event_status=self.verify_status, matches_question=True,
                action_type='vehicle_stop', subject_refs=['vehicle-1'], object_refs=[],
                description='The vehicle stops.', evidence_refs=([] if self.unrelated else ['event']), conflicts=[]))
        if task == 'directional':
            assert any(item.get('type') == 'image_url' for item in content)
            if self.missing:
                return json.dumps({'relations': []})
            row = payload['evidence'][0]
            relation = dict(evidence_ref=row['id'], start_ms=row['start_ms'], end_ms=row['end_ms'],
                subject_refs=['vehicle-1'], relation='mechanism' if payload['direction'] == 'before' else 'outcome',
                causal_level='observed_mechanism', description=row['description'])
            if self.bad_relation:
                relation.update(self.bad_relation)
            return json.dumps({'relations': [relation]})
        raise AssertionError(task)


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    module = importlib.import_module('xihevideo_causal_qa.app.query_service')
    repository = AppRepository(tmp_path / 'app.sqlite')
    objects = FileSystemObjectStore(tmp_path / 'objects')
    source = b'original-media-fixture'
    objects.put('original/video-1.mp4', source)
    scope = make_scope()
    scope = type(scope)(**{**asdict(scope), 'source_checksum': digest(source)})
    with closing(repository.connection()) as conn, conn:
        now = datetime.now(timezone.utc).isoformat()
        conn.execute('INSERT INTO processing_policy_snapshots VALUES(?,?,?,?,?,?)',
                     ('policy-1', '1', '{}', 'policy-hash', 'sampling-hash', now))
        conn.execute('INSERT INTO original_videos(tenant_id,organization_id,video_id,created_at,updated_at) VALUES(?,?,?,?,?)',
                     (scope.tenant_id, scope.organization_id, scope.video_id, now, now))
        conn.execute('''INSERT INTO original_video_revisions(revision_id,tenant_id,organization_id,video_id,
            source_checksum,storage_checksum,media_fingerprint,timeline_version,policy_snapshot_id,
            policy_config_hash,sampling_profile_hash,storage_key,duration_ms,source_timebase,status,
            provenance_json,created_at,status_updated_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
            (scope.revision_id, scope.tenant_id, scope.organization_id, scope.video_id, scope.source_checksum,
             scope.source_checksum, 'media-fingerprint', scope.timeline_version, 'policy-1', 'policy-hash',
             'sampling-hash', 'original/video-1.mp4', 10000, '1/1000', 'active', '["fixture"]', now, now))
    video = repository.create_video(name='braking.mp4', storage_key='original/video-1.mp4',
        checksum=scope.source_checksum, size_bytes=len(source), video_id=scope.video_id)
    models = ModelProtocolFixture()
    settings = Settings(data_dir=tmp_path, embedding_model='fixture-embedding',
                        model_base_url='http://fixture.invalid/v1')
    contract = EncoderContract('semantic_text', settings.embedding_model, '1', 3, 'l2', 'cosine',
                               'fixture-text-v1', ('vlm', 'asr', 'ocr'))
    client = FakeMilvusClient()
    monkeypatch.setattr('xihevideo_causal_qa.app.indexing.create_vector_store', lambda settings: MilvusStore(client))
    rows = []
    with closing(repository.connection()) as conn:
        artifacts = FileSystemArtifactStore(objects, MediaRepository(conn,
            storage_checksum_reader=lambda key: digest(objects.read(key))))
        evidence = []
        for name, start, end, text, color in (
            ('before', 1000, 2000, 'The visible brake engages on vehicle-1.', 'red'),
            ('event', 4000, 5000, 'The vehicle stops.', 'green'),
            ('after', 6000, 7000, 'The vehicle remains stationary.', 'yellow'),
        ):
            image = io.BytesIO()
            Image.new('RGB', (32, 24), color).save(image, 'PNG')
            def put(payload, key, kind, media_type, sources):
                ref = ArtifactRef.create(kind=kind, scope=scope, storage_key=key,
                    content_digest=digest(payload), size_bytes=len(payload), media_type=media_type,
                    source_refs=sources, provenance=('fixture:media',), created_at=datetime.now(timezone.utc))
                artifacts.put(payload, ref)
                return ref
            frame = put(image.getvalue(), f'frames/{name}.png', ArtifactKind.FRAME, 'image/png', (scope.revision_id,))
            ref = put(text.encode(), f'evidence/{name}.txt', ArtifactKind.EVIDENCE, 'text/plain', (frame.artifact_id,))
            evidence.append(EvidenceSpan(name, ref.artifact_id, ref.storage_key, ref.content_digest,
                'vlm', scope.video_id, scope.revision_id, start, end, 'fixture-vlm', '1', '1',
                name, f'family-{name}', 'pts-1', scope.timeline_version, scope.source_checksum, ('fixture:media',)))
            rows.append(dict(id=name, artifact_id=ref.artifact_id, start_ms=start, end_ms=end,
                             description=text, thumbnail_key=frame.storage_key, modality='vlm'))
        OccurrenceRepository(conn).append_evidence_spans(evidence)
        from xihevideo_causal_qa.app.indexing import build_index_runtime
        runtime, _ = build_index_runtime(conn, objects, models, settings, contract=contract)
        built = runtime.index_evidence_revision(scope, tuple(e.evidence_id for e in evidence), contract,
                                                generation='generation-1', base_index_revision='base-1')
        assert built.status == 'ready', built
        assert runtime.publish_base_index_revision(('generation-1',), None).published
    repository.save_evidence(video['id'], rows)
    repository.update_video(video['id'], duration_ms=10000, status='ready', revision_id=scope.revision_id,
        metadata=dict(scope=asdict(scope), encoder_contract=asdict(contract),
                      index_generation='generation-1', base_index_revision='base-1',
                      gaps=['bounded_frame_sampling', 'asr_unavailable', 'occurrence_verification_pending']))
    query = repository.create_query(video_id=video['id'], question='Why did the vehicle stop?')
    models.calls.clear()
    service = module.QueryService(settings, repository, objects, models)
    return SimpleNamespace(**locals())


def test_real_query_composition_confirms_mechanism_and_replays_without_calls(fixture):
    f = fixture
    answer = f.service.answer(f.query['id'], Event())
    assert answer['status'] == 'succeeded', answer
    assert answer['answer_status'] == 'answered_with_limitations'
    assert {'bounded_frame_sampling', 'asr_unavailable'}.issubset(answer['gaps'])
    assert 'occurrence_verification_pending' not in answer['gaps']
    assert answer['envelope']['causal_level'] == 'observed_mechanism'
    assert 'visible brake engages' in answer['answer']
    assert answer['answer'] == answer['envelope']['answer_text']
    assert {c['evidence_id'] for c in answer['citations']} >= {'before', 'event'}
    assert all(c['video_id'] == f.video['id'] and c['start_ms'] < c['end_ms'] for c in answer['citations'])
    assert any(task == 'verify' for task, _ in f.models.calls)
    saved_calls = list(f.models.calls)
    with closing(f.repository.connection()) as conn:
        assert conn.execute('SELECT COUNT(*) FROM agent_runs').fetchone()[0] == 1
        assert conn.execute('SELECT COUNT(*) FROM tool_attempts').fetchone()[0] >= 5
        config = json.loads(conn.execute('SELECT config_json FROM causal_query_snapshots').fetchone()[0])
        assert config['phase3c_ready'] and config['phase3d_ready']
    replay = f.service.history(f.query['id'])
    assert replay['complete'] is True
    assert replay['envelope']['answer_text'] == answer['answer']
    assert replay['trace'] and replay['ledger']
    assert f.models.calls == saved_calls
    assert f.service.answer(f.query['id'], Event())['answer'] == answer['answer']
    assert f.models.calls == saved_calls


def test_missing_directional_evidence_is_unresolved(fixture):
    fixture.models.missing = True
    result = fixture.service.answer(fixture.query['id'], Event())
    assert result['status'] == 'unresolved', result
    assert result['answer_status'] == 'unresolved'
    assert result['gaps'] and not result['citations']


def test_cancelled_query_makes_no_model_or_vector_calls(fixture):
    cancel = Event()
    cancel.set()
    before = len(fixture.client.calls)
    result = fixture.service.answer(fixture.query['id'], cancel)
    assert result['status'] in {'failed', 'unresolved'}
    assert 'cancelled' in result['gaps']
    assert fixture.models.calls == []
    assert len(fixture.client.calls) == before


def test_source_mismatch_fails_before_model_calls(fixture):
    f = fixture
    video = f.repository.get_video(f.video['id'])
    video['metadata']['scope']['source_checksum'] = 'sha256:' + 'b' * 64
    f.repository.update_video(f.video['id'], metadata=video['metadata'])
    result = f.service.answer(f.query['id'], Event())
    assert result['status'] != 'succeeded'
    assert 'revision_mismatch' in result['gaps']
    assert f.models.calls == []


@pytest.mark.parametrize('bad_relation', [
    {'evidence_ref': 'another-video-evidence'}, {'start_ms': 0},
    {'subject_refs': ['unrelated-person']}, {'source_checksum': 'wrong'},
])
def test_invalid_model_relation_cannot_become_a_claim(fixture, bad_relation):
    fixture.models.bad_relation = bad_relation
    result = fixture.service.answer(fixture.query['id'], Event())
    assert result['status'] == 'failed', result
    assert result['error'] == 'observation_invalid'
    assert not result['citations']


def test_unrelated_video_does_not_fall_back_to_first_event(fixture):
    fixture.models.unrelated = True
    fixture.models.verify_status = 'excluded'
    result = fixture.service.answer(fixture.query['id'], Event())
    assert result['status'] == 'unresolved', result
    assert not result['citations']


def test_cancellation_after_first_provider_stops_further_work(fixture):
    cancel = Event()
    fixture.models.cancel = cancel
    result = fixture.service.answer(fixture.query['id'], cancel)
    assert result['status'] != 'succeeded'
    assert [task for task, _ in fixture.models.calls] == ['localize']
    assert 'cancelled' in result['gaps']


def test_common_general_question_uses_verified_core_flow(fixture):
    f = fixture
    query = f.repository.create_query(video_id=f.video['id'], question='\u8fd9\u4e2a\u89c6\u9891\u53d1\u751f\u4e86\u4ec0\u4e48')
    result = f.service.answer(query['id'], Event())
    assert result['status'] == 'succeeded', result
    assert result['envelope']['question_kind'] == 'general'
    assert 'vehicle' in result['answer']
    assert any(task == 'compose_answer' and payload['question'] == query['question']
               for task, payload in f.models.calls)
    assert any(task == 'verify' for task, _ in f.models.calls)
    assert not any(task == 'directional' for task, _ in f.models.calls)
    with closing(f.repository.connection()) as conn:
        snapshot = json.loads(conn.execute('SELECT snapshot_json FROM causal_query_snapshots').fetchone()[0])
    assert snapshot['original_user_query_text'] == query['question']


def test_video_not_ready_never_calls_providers(fixture):
    fixture.repository.update_video(fixture.video['id'], status='processing')
    result = fixture.service.answer(fixture.query['id'], Event())
    assert result['status'] == 'failed', result
    assert 'index_not_ready' in result['gaps']
    assert fixture.models.calls == []


def test_embedding_uses_published_runtime_and_original_query(fixture):
    f = fixture
    f.models.embedding_policy = 'use_embedding'
    # Keep retrieval on the localized interval so unrelated fixtures cannot be anchors.
    f.client.scores.update(before=.01, event=.99, after=.01)
    result = f.service.answer(f.query['id'], Event())
    assert result['status'] == 'succeeded', result['gaps']
    assert ('embed', [f.query['question']]) in f.models.calls
    assert any(name == 'search' for name, _ in f.client.calls)


@pytest.mark.parametrize('refine', [False, True])
def test_core_general_questions_require_verified_events_and_keep_english(refine):
    from tests.causal.test_react_workflow import setup, execute
    f = setup(text='Describe what happens in the video.', count=1 if refine else 2)
    answer = execute(f, boundary_refinement_enabled=refine)
    assert answer.answer_status.value == 'answered_with_limitations'
    assert answer.question_kind == 'general'
    assert answer.causal_level is None
    assert 'vehicle_stop' in answer.answer_text
    assert ('Approximately' in answer.answer_text) is not refine
    assert len(answer.occurrences) == (1 if refine else 2)
    assert f.directions == []
    rejected = setup(text='Describe what happens in the video.', rejected=(1,))
    answer = execute(rejected)
    assert answer.answer_status.value == 'unresolved'
    assert answer.answer_text == 'The available evidence cannot resolve this question.'
    assert not answer.citations


def test_core_chinese_canned_causal_and_unresolved_text():
    from tests.causal.test_react_workflow import setup, execute
    f = setup(text='\u8f66\u8f86\u4e3a\u4ec0\u4e48\u505c\u4e0b\u6765\uff1f')
    answer = execute(f)
    assert '\u89c2\u5bdf\u5230\u7684\u673a\u5236\u662f' in answer.answer_text
    assert 'Approximately' not in answer.answer_text
    rejected = setup(text='\u8fd9\u4e2a\u89c6\u9891\u53d1\u751f\u4e86\u4ec0\u4e48', rejected=(1,))
    answer = execute(rejected)
    assert answer.answer_status.value == 'unresolved'
    assert answer.answer_text == '\u73b0\u6709\u8bc1\u636e\u4e0d\u8db3\uff0c\u65e0\u6cd5\u56de\u7b54\u8fd9\u4e2a\u95ee\u9898\u3002'


@pytest.mark.parametrize('question', ['When did the vehicle stop?', 'Why did the vehicle stop?', 'Describe the video.'])
def test_core_source_gaps_limit_every_answer_without_discarding_verified_claims(question):
    from tests.causal.test_react_workflow import setup, execute
    f = setup(text=question)
    gaps = ['bounded_frame_sampling', 'asr_unavailable', 'occurrence_verification_pending']
    answer = execute(f, port_overrides={'evidence_gaps': gaps})
    assert answer.answer_status.value == 'answered_with_limitations'
    assert {'bounded_frame_sampling', 'asr_unavailable'}.issubset(answer.gaps)
    assert 'occurrence_verification_pending' not in answer.gaps
    assert answer.occurrences and answer.citations
    if question.startswith('Why'):
        assert answer.causal_level == 'observed_mechanism'
    failed = execute(setup(text=question, rejected=(1,)), port_overrides={'evidence_gaps': gaps})
    assert failed.answer_status.value == 'unresolved'
    assert 'asr_unavailable' in failed.gaps
    assert 'occurrence_verification_pending' in failed.gaps


@pytest.mark.parametrize('gaps', ['asr_unavailable', (None,), ('',), ('x' * 257,)])
def test_core_evidence_gap_port_rejects_invalid_metadata(gaps):
    from xihevideo_causal_qa.query.workflow import QueryPorts
    from xihevideo_causal_qa.runtime.errors import ContractError
    with pytest.raises(ContractError):
        QueryPorts(evidence_gaps=gaps)


def test_ui_citations_merge_occurrence_and_claim_without_losing_metadata():
    from xihevideo_causal_qa.app.query_service import QueryService
    rows = [dict(id='frame', artifact_id='artifact', start_ms=0, end_ms=100,
                 description='Stored caption', thumbnail_key='image.png')]
    repo = SimpleNamespace(list_evidence=lambda video_id: rows)
    service = QueryService(None, repo, None, None)
    query = dict(id='query', video_id='video')
    occurrence = dict(start_ms=0, end_ms=100, evidence_refs=['frame'], precision='coarse')
    claim = dict(start_ms=0, end_ms=100, evidence_ref='frame', claim='Verified green square',
                 relation='observed_event', causal_level=None)
    envelope = dict(answer_status='answered_with_limitations', answer_text='Verified green square',
                    gaps=['coarse_boundary'], citations=[occurrence, claim, claim])
    projected = service._result(query, envelope, 'run', rows)
    assert len(projected['citations']) == 1
    citation = projected['citations'][0]
    assert citation['precision'] == 'coarse' and citation['relation'] == 'observed_event'
    assert citation['description'] == 'Verified green square'
    assert 'causal_level' in citation and citation['causal_level'] is None
    other = {**claim, 'claim': 'Verified white background', 'relation': 'identity'}
    envelope['citations'].append(other)
    projected = service._result(query, envelope, 'run', rows)
    assert len(projected['citations']) == 1
    assert {c['relation'] for c in projected['citations'][0]['claims']} == {'observed_event', 'identity'}


def test_general_verifier_checks_visible_states_separately_from_event_motion():
    from xihevideo_causal_qa.app.query_providers import QueryEvidenceProviders, QueryCancellation
    from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan
    from xihevideo_causal_qa.query.intent_router import QuestionKind
    rows = {name: dict(id=name, start_ms=start, end_ms=start + 100, description=name)
            for name, start in [('green', 0), ('red', 4000)]}
    evidence = SimpleNamespace(rows=rows, images={name: 'data:image/png;base64,AA==' for name in rows},
        in_span=lambda span: [row for row in rows.values() if row['start_ms'] == span.start_ms],
        neighbors=lambda span: [row for row in rows.values() if row['start_ms'] != span.start_ms])
    seen = []
    def chat(messages, **kwargs):
        payload = json.loads(messages[-1]['content'][0]['text'])
        seen.append(payload)
        mode = payload.get('verification_mode')
        row = payload['evidence'][0]
        return json.dumps(dict(event_status='confirmed' if mode == 'visible_state' else 'unresolved',
            matches_question=True, action_type='present', subject_refs=[row['id']], object_refs=[],
            description=row['description'], evidence_refs=[row['id']], conflicts=[]))
    providers = QueryEvidenceProviders(evidence, SimpleNamespace(chat=chat), None, QueryCancellation(Event()))
    context = SimpleNamespace(scope='scope', snapshot=SimpleNamespace(original_user_query_text='Describe the video.'))
    for name, row in rows.items():
        candidate = SimpleNamespace(candidate_id=name, scope='scope', span=GlobalTimeSpan(row['start_ms'], row['end_ms']))
        providers.candidate_sink(candidate, context)
        result = providers.verify(SimpleNamespace(candidate_id=name), context)
        assert result['event_status'] == 'confirmed'
    assert {p['evidence'][0]['id'] for p in seen} == {'green', 'red'}
    assert all(p['question_kind'] == QuestionKind.GENERAL.value for p in seen)


def test_stale_source_revision_blocks_new_query_before_provider_calls(fixture):
    from xihevideo_causal_qa.services.revision_contracts import ScopeContext

    f = fixture
    video = f.repository.get_video(f.video['id'])
    scope = ScopeContext(**video['metadata']['scope'])
    with closing(f.repository.connection()) as conn:
        MediaRepository(conn, storage_checksum_reader=lambda key: digest(f.objects.read(key))).mark_revision_stale(
            scope.revision_id, 'source_invalidated', marked_at=datetime.now(timezone.utc))
    result = f.service.answer(f.query['id'], Event())
    assert result['status'] != 'succeeded', result
    assert 'revision_mismatch' in result['gaps']
    assert f.models.calls == []


def test_replay_uses_frozen_manifest_after_app_evidence_is_mutated_or_removed(fixture):
    f = fixture
    answer = f.service.answer(f.query['id'], Event())
    f.models.calls.clear()
    original = {item['evidence_id']: item for item in answer['citations']}
    f.repository.save_evidence(f.video['id'], [{
        'id': 'event', 'start_ms': 4000, 'end_ms': 5000,
        'description': 'UNVERIFIED REPLACEMENT', 'artifact_id': 'unrelated-artifact',
        'thumbnail_key': 'unrelated.png', 'modality': 'vlm',
    }])
    replay = f.service.answer(f.query['id'], Event())
    assert replay['status'] == 'succeeded', replay
    projected = {item['evidence_id']: item for item in replay['citations']}
    assert projected['event']['artifact_id'] == original['event']['artifact_id']
    assert projected['event']['description'] == original['event']['description']

    f.repository.save_evidence(f.video['id'], [])
    replay_without_rows = f.service.answer(f.query['id'], Event())
    assert replay_without_rows['status'] == 'succeeded', replay_without_rows
    assert {item['evidence_id'] for item in replay_without_rows['citations']} == set(original)
    assert f.models.calls == []


def test_missing_frozen_source_image_makes_history_incomplete_without_provider_calls(fixture):
    f = fixture
    f.service.answer(f.query['id'], Event())
    f.models.calls.clear()
    f.objects.delete('frames/event.png')
    history = f.service.history(f.query['id'])
    assert history['complete'] is False
    assert history['missing_artifact_ids']
    result = f.service.answer(f.query['id'], Event())
    assert result['status'] != 'succeeded', result
    assert 'replay_incomplete' in result['gaps']
    assert f.models.calls == []


def test_wide_sparse_verification_is_partial_and_cannot_confirm_full_span():
    from xihevideo_causal_qa.app.query_providers import QueryCancellation, QueryEvidenceProviders
    from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan

    rows = {f'frame-{index}': dict(id=f'frame-{index}', start_ms=index * 2000,
                                   end_ms=index * 2000 + 100, description='visible state')
            for index in range(10)}
    evidence = SimpleNamespace(
        rows=rows,
        images={key: 'data:image/png;base64,AA==' for key in rows},
        in_span=lambda span: [row for row in rows.values()
                              if span.start_ms <= row['start_ms'] < row['end_ms'] <= span.end_ms],
        neighbors=lambda span: [],
    )

    def chat(messages, **kwargs):
        payload = json.loads(messages[-1]['content'][0]['text'])
        row = payload['evidence'][0]
        return json.dumps(dict(event_status='confirmed', matches_question=True,
            action_type='present', subject_refs=[row['id']], object_refs=[],
            description='visible state', evidence_refs=[row['id']], conflicts=[]))

    providers = QueryEvidenceProviders(evidence, SimpleNamespace(chat=chat), None,
                                       QueryCancellation(Event()))
    context = SimpleNamespace(scope=SimpleNamespace(source_checksum='sha256:' + 'a' * 64,
                                                     timeline_version='timeline-1'),
                              snapshot=SimpleNamespace(original_user_query_text='Why did this happen?'))
    candidate = SimpleNamespace(candidate_id='wide', scope=context.scope,
                                span=GlobalTimeSpan(0, 18100))
    providers.candidate_sink(candidate, context)
    result = providers.verify(candidate, context)
    assert result['status'] == 'partial'
    assert result['event_status'] == 'unresolved'
    assert result['coverage_complete'] is False


def test_final_return_cancellation_is_durable_across_replay(fixture, monkeypatch):
    from xihevideo_causal_qa.app import query_service as module

    f = fixture
    cancel = Event()
    original = module.AgentService.run_query

    def return_then_cancel(agent, run_id, context, *, ports=None):
        value = original(agent, run_id, context, ports=ports)
        cancel.set()
        return value

    monkeypatch.setattr(module.AgentService, 'run_query', return_then_cancel)
    first = f.service.answer(f.query['id'], cancel)
    assert first['status'] == 'unresolved'
    assert 'cancelled' in first['gaps']
    assert f.repository.get_query(f.query['id'])['error'] == 'cancelled'
    second = f.service.answer(f.query['id'], Event())
    assert second['status'] == 'unresolved'
    assert 'cancelled' in second['gaps']
    assert second['answer'] == ''
    assert f.models.calls


def test_managed_query_returns_terminal_result_without_publishing_application_state(fixture):
    f = fixture
    job = f.repository.create_job(video_id=f.video['id'], kind='query', query_id=f.query['id'])
    result = f.service.answer(f.query['id'], Event())
    assert result['status'] in {'succeeded', 'unresolved', 'failed', 'cancelled'}
    assert f.repository.get_query(f.query['id'])['status'] == 'pending'
    assert f.repository.get_job(job['id'])['status'] == 'pending'


def test_job_manager_cancellation_after_core_success_clears_and_fences_replay(fixture, monkeypatch):
    from xihevideo_causal_qa.app import query_service as module
    from xihevideo_causal_qa.app.jobs import JobManager
    from concurrent.futures import ThreadPoolExecutor

    f = fixture
    returned, release = Event(), Event()
    original = module.AgentService.run_query
    def finish_core(agent, run_id, context, *, ports=None):
        answer = original(agent, run_id, context, ports=ports)
        returned.set()
        assert release.wait(30)
        return answer
    monkeypatch.setattr(module.AgentService, 'run_query', finish_core)
    job = f.repository.create_job(video_id=f.video['id'], kind='query', query_id=f.query['id'])
    manager = JobManager(f.repository, None, f.service.answer, max_workers=1)
    # Drive the real worker directly to make the finalization race deterministic.
    with ThreadPoolExecutor(max_workers=1) as pool:
        running = pool.submit(manager._execute, job['id'])
        try:
            assert returned.wait(90)
            pending = f.repository.get_query(f.query['id'])
            assert pending['status'] == 'running' and pending['answer'] is None
            manager.cancel(job['id'])
        finally:
            release.set()
        running.result(timeout=45)
    saved = f.repository.get_query(f.query['id'])
    assert saved['status'] == 'cancelled'
    assert not saved['answer'] and saved['citations'] == [] and saved['gaps'] == []
    assert saved['run_id']
    f.models.calls.clear()
    replay = f.service.answer(f.query['id'], Event())
    assert replay['status'] != 'succeeded' and not replay['answer']
    assert f.service.history(f.query['id'])['core_status'] == 'succeeded'
    assert f.service.history(f.query['id'])['envelope'] == {}
    assert f.models.calls == []


@pytest.mark.parametrize('retrieval', ['localization', 'embedding'])
def test_wide_transcript_candidate_never_becomes_full_span_occurrence(fixture, monkeypatch, retrieval):
    from xihevideo_causal_qa.app.indexing import build_index_runtime

    f = fixture
    text = 'A vehicle is discussed throughout the video.'
    with closing(f.repository.connection()) as conn:
        store = FileSystemArtifactStore(f.objects, MediaRepository(conn,
            storage_checksum_reader=lambda key: digest(f.objects.read(key))))
        artifact = ArtifactRef.create(kind=ArtifactKind.EVIDENCE, scope=f.scope,
            storage_key='evidence/transcript.txt', content_digest=digest(text.encode()), size_bytes=len(text),
            media_type='text/plain', source_refs=(f.scope.revision_id,), provenance=('fixture:asr',),
            created_at=datetime.now(timezone.utc))
        store.put(text.encode(), artifact)
        span = EvidenceSpan('transcript', artifact.artifact_id, artifact.storage_key, artifact.content_digest,
            'asr', f.scope.video_id, f.scope.revision_id, 0, 10000, 'fixture-asr', '1', '1',
            'transcript', 'family-transcript', 'pts-1', f.scope.timeline_version, f.scope.source_checksum, ('fixture:asr',))
        OccurrenceRepository(conn).append_evidence_spans((span,))
        runtime, _ = build_index_runtime(conn, f.objects, f.models, f.settings, contract=f.contract)
        assert runtime.index_evidence_revision(f.scope, tuple(row['id'] for row in f.rows) + ('transcript',),
            f.contract, generation='generation-2', base_index_revision='base-2').status == 'ready'
        assert runtime.publish_base_index_revision(('generation-2',), 'base-1').published
    rows = [*f.rows, dict(id='transcript', artifact_id=artifact.artifact_id, start_ms=0, end_ms=10000,
                          description=text, modality='asr', thumbnail_key=None)]
    f.repository.save_evidence(f.video['id'], rows)
    metadata = f.repository.get_video(f.video['id'])['metadata']
    metadata.update(index_generation='generation-2', base_index_revision='base-2')
    f.repository.update_video(f.video['id'], metadata=metadata)
    f.client.scores.update(before=.01, event=.01, after=.01, transcript=.99)
    f.models.embedding_policy = 'use_embedding' if retrieval == 'embedding' else 'skip_embedding'
    original = f.models.chat
    def chat(messages, **kwargs):
        content = messages[-1]['content']
        payload = json.loads(content if isinstance(content, str) else content[0]['text'])
        if payload['task'] == 'localize':
            return json.dumps({'matches': [] if retrieval == 'embedding' else [
                dict(evidence_id='transcript', score=.95, subject='vehicle-1')]})
        return original(messages, **kwargs)
    monkeypatch.setattr(f.models, 'chat', chat)
    result = f.service.answer(f.query['id'], Event())
    assert result['status'] == 'unresolved', result
    assert not result['envelope']['occurrences'] and not result['citations']
    assert any('coverage_incomplete' in gap for gap in result['gaps'])


def test_frozen_manifest_retains_source_artifacts_and_rejects_corrupt_image(fixture):
    f = fixture
    result = f.service.answer(f.query['id'], Event())
    f.models.calls.clear()
    citation = next(row for row in result['citations'] if row['evidence_id'] == 'event')
    assert citation['thumbnail_artifact_id']
    assert citation['thumbnail_url'] == '/api/artifacts/' + citation['thumbnail_artifact_id']
    with closing(f.repository.connection()) as conn:
        _, artifacts = f.service._stores(conn)
        image = artifacts.get_reference(citation['thumbnail_artifact_id'])
        with pytest.raises(ValueError, match='protected'):
            artifacts.delete(image)
    # Simulate external disk corruption bypassing the protected artifact API.
    f.objects.path_for('frames/event.png').write_bytes(b'corrupted image')
    history = f.service.history(f.query['id'])
    assert history['complete'] is False and history['envelope'] == {}
    assert citation['thumbnail_artifact_id'] in history['missing_artifact_ids']
    assert f.models.calls == []


def test_replay_without_frozen_manifest_is_incomplete_and_history_is_redacted(fixture):
    f = fixture
    answer = f.service.answer(f.query['id'], Event())
    f.models.calls.clear()
    history = f.service.history(f.query['id'])
    assert history['complete'] is True
    assert all('payload' not in row and 'metadata' not in row for row in history['trace'] + history['ledger'])
    with closing(f.repository.connection()) as conn, conn:
        conn.execute("DELETE FROM causal_query_records WHERE run_id=? AND record_kind='overlay' "
                     "AND record_id='application-evidence-manifest-v1'", (answer['run_id'],))
    history = f.service.history(f.query['id'])
    assert history['complete'] is False and history['envelope'] == {}
    assert f.service.answer(f.query['id'], Event())['error'] == 'replay_incomplete'
    assert f.models.calls == []
