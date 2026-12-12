"""Offline composition checks for query-owned evidence and frozen replay."""
from __future__ import annotations

import importlib
import io
import json
from contextlib import closing
from dataclasses import asdict, replace
from datetime import datetime, timezone
from threading import Event
from types import SimpleNamespace

import pytest
from PIL import Image

from tests.app.test_query_refinement import media_fixture
from tests.app.test_query_service import digest, fixture
from tests.indexing.vector_support import FakeMilvusClient
from xihevideo_causal_qa.app.indexing import build_index_runtime
from xihevideo_causal_qa.app.query_providers import StoredEvidence
from xihevideo_causal_qa.app.query_service import QueryService
from xihevideo_causal_qa.events.observation import EvidenceSpan
from xihevideo_causal_qa.retrieval.encoders import EncoderContract
from xihevideo_causal_qa.retrieval.milvus_store import MilvusStore
from xihevideo_causal_qa.storage.artifact_contracts import ArtifactKind, ArtifactRef
from xihevideo_causal_qa.storage.occurrence_repository import OccurrenceRepository
from xihevideo_causal_qa.storage.query_repository import QueryRepository


def _append_frame(evidence, artifacts, scope, duration, cancellation, *, evidence_id,
                  start=4200, end=4300, description='A red square appears.', mapping='pts-1'):
    image = io.BytesIO()
    Image.new('RGB', (32, 24), 'red').save(image, 'PNG')

    def put(payload, suffix, kind, media_type, sources):
        ref = ArtifactRef.create(kind=kind, scope=scope,
            storage_key=f'integration/{evidence_id}/{suffix}', content_digest=digest(payload),
            size_bytes=len(payload), media_type=media_type, source_refs=sources,
            provenance=('test:query-refinement',), created_at=datetime.now(timezone.utc))
        artifacts.put(payload, ref)
        return ref

    frame = put(image.getvalue(), 'frame.png', ArtifactKind.FRAME, 'image/png', (scope.revision_id,))
    ref = put(description.encode(), 'caption.txt', ArtifactKind.EVIDENCE, 'text/plain', (frame.artifact_id,))
    span = EvidenceSpan(evidence_id, ref.artifact_id, ref.storage_key, ref.content_digest, 'vlm',
        scope.video_id, scope.revision_id, start, end, 'fixture-vlm', '1', '1', evidence_id,
        f'family-{evidence_id}', mapping, scope.timeline_version, scope.source_checksum,
        ('test:query-refinement',))
    OccurrenceRepository(artifacts._connection).append_evidence_spans((span,))
    row = dict(id=evidence_id, artifact_id=ref.artifact_id, start_ms=start, end_ms=end,
               description=description, thumbnail_key=frame.storage_key, modality='vlm')
    loaded = StoredEvidence(artifacts._connection, artifacts, [row], scope, duration, cancellation)
    evidence.rows.update(loaded.rows)
    evidence.images.update(loaded.images)
    evidence.references.update(loaded.references)
    return SimpleNamespace(row=row, frame=frame, reference=ref)


def _payload(messages):
    content = messages[-1]['content']
    return json.loads(content if isinstance(content, str) else content[0]['text'])


def _verification(row, confirmed):
    return json.dumps(dict(event_status='confirmed' if confirmed else 'unresolved',
        matches_question=confirmed, action_type='square_appears', subject_refs=['square-1'],
        object_refs=[], description=row['description'], evidence_refs=[row['id']], conflicts=[]))


def _visual_setup(f, monkeypatch, *, original_confirmed=False):
    events, created = [], []
    original_chat = f.models.chat
    query = f.repository.create_query(video_id=f.video['id'], question='When does the red square appear?')
    refined_id = f'refined-{query["id"]}'

    def chat(messages, **kwargs):
        payload = _payload(messages)
        task = payload['task']
        if task not in {'localize', 'verify'}:
            return original_chat(messages, **kwargs)
        f.models.calls.append((task, payload))
        events.append((task, tuple(row['id'] for row in payload['evidence'])))
        if task == 'localize':
            row = next((row for row in payload['evidence'] if row['id'] == refined_id), None)
            row = row or next(row for row in payload['evidence'] if row['id'] == 'event')
            return json.dumps({'matches': [dict(evidence_id=row['id'], score=.95, subject='square-1')]})
        row = next((row for row in payload['evidence'] if row['id'] == refined_id), payload['evidence'][0])
        return _verification(row, original_confirmed or row['id'] == refined_id)

    class Refinement:
        gaps = []

        def __init__(self, evidence, artifacts, scope, revision, cancellation):
            self.evidence, self.artifacts, self.scope = evidence, artifacts, scope
            self.revision, self.cancellation = revision, cancellation
            self.gaps = []

        def prepare(self, question, span=None):
            events.append(('prepare', span))
            assert question == query['question']
            if not created:
                created.append(_append_frame(self.evidence, self.artifacts, self.scope,
                    self.revision.duration_ms, self.cancellation, evidence_id=refined_id))
                self.gaps.append('bounded_query_frame_sampling')
            return self

    def prepare(evidence, settings, objects, artifacts, scope, revision, query_id, models, cancellation):
        assert query_id == query['id']
        events.append(('factory', query_id))
        return Refinement(evidence, artifacts, scope, revision, cancellation)

    monkeypatch.setattr(f.models, 'chat', chat)
    monkeypatch.setattr(f.module, 'prepare_refinement', prepare)
    return SimpleNamespace(query=query, refined_id=refined_id, events=events, created=created)


def _manifest(f, run_id):
    with closing(f.repository.connection()) as connection:
        return QueryRepository(connection).get(run_id, 'overlay', 'application-evidence-manifest-v1')


def _disable_remote(f, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('Replay must not invoke providers, refinement, or the vector runtime')

    monkeypatch.setattr(f.models, 'chat', forbidden)
    monkeypatch.setattr(f.models, 'embed', forbidden)
    if hasattr(f.models, 'transcribe'):
        monkeypatch.setattr(f.models, 'transcribe', forbidden)
    module = importlib.import_module('xihevideo_causal_qa.app.query_service')
    monkeypatch.setattr(module, 'prepare_refinement', forbidden)
    monkeypatch.setattr(module, 'build_index_runtime', forbidden)


def test_visual_refinement_after_failed_verification_freezes_new_citations_and_replays(fixture, monkeypatch):
    f = fixture
    case = _visual_setup(f, monkeypatch)
    original = f.repository.list_evidence(f.video['id'])
    answer = f.service.answer(case.query['id'], Event())
    assert answer['status'] == 'succeeded', answer
    assert answer['answer_status'] == 'answered_with_limitations'
    assert 'bounded_query_frame_sampling' in answer['gaps']
    assert {row['evidence_id'] for row in answer['citations']} == {case.refined_id}
    assert all((row['start_ms'], row['end_ms']) == (4200, 4300) for row in answer['citations'])
    assert f.repository.list_evidence(f.video['id']) == original
    stages = [name for name, _ in case.events]
    assert stages.count('prepare') == 1
    assert stages.index('verify') < stages.index('prepare')
    assert ('localize', (case.refined_id,)) in case.events
    manifest = _manifest(f, answer['run_id'])
    assert {row['id'] for row in manifest['rows']} == {row['id'] for row in original} | {case.refined_id}
    dependencies = {row['artifact_id'] for row in manifest['dependencies']}
    assert {case.created[0].frame.artifact_id, case.created[0].reference.artifact_id} <= dependencies
    with closing(f.repository.connection()) as connection:
        ranking = QueryRepository(connection).get(answer['run_id'], 'ranking', 'query-refinement')
        assert ranking['qualified_count'] == 1 and ranking['seeds']
        assert ranking['candidates'][0]['eligibility_refs']
    _disable_remote(f, monkeypatch)
    restarted = QueryService(f.settings, f.repository, f.objects, f.models)
    history = restarted.history(case.query['id'])
    assert history['complete'] is True
    assert history['citations'] == answer['citations']
    replay = restarted.answer(case.query['id'], Event())
    assert replay['status'] == 'succeeded'
    assert replay['answer'] == answer['answer'] and replay['citations'] == answer['citations']
    assert f.repository.list_evidence(f.video['id']) == original


def test_successful_original_verification_keeps_refinement_lazy(fixture, monkeypatch):
    f = fixture
    case = _visual_setup(f, monkeypatch, original_confirmed=True)
    original = f.repository.list_evidence(f.video['id'])
    answer = f.service.answer(case.query['id'], Event())
    assert answer['status'] == 'succeeded', answer
    assert any(name == 'verify' for name, _ in case.events)
    assert not any(name == 'prepare' for name, _ in case.events)
    assert not case.created
    assert {row['evidence_id'] for row in answer['citations']} == {'event'}
    assert f.repository.list_evidence(f.video['id']) == original


@pytest.mark.parametrize('artifact', ['frame', 'reference'])
def test_corrupted_refined_artifact_blocks_replay_without_provider_work(fixture, monkeypatch, artifact):
    f = fixture
    case = _visual_setup(f, monkeypatch)
    answer = f.service.answer(case.query['id'], Event())
    assert answer['status'] == 'succeeded', answer
    reference = getattr(case.created[0], artifact)
    _disable_remote(f, monkeypatch)
    # Deliberately bypass the immutable artifact API to simulate disk corruption.
    f.objects.path_for(reference.storage_key).write_bytes(b'corrupted query artifact')
    history = f.service.history(case.query['id'])
    assert history['complete'] is False and history['envelope'] == {} and history['citations'] == []
    assert reference.artifact_id in history['missing_artifact_ids']
    assert 'replay_incomplete' in history['gaps']
    replay = f.service.answer(case.query['id'], Event())
    assert replay['status'] == 'failed' and replay['error'] == 'replay_incomplete'
    assert not replay['answer'] and not replay['citations']


def test_audio_query_uses_new_source_transcript_and_replays_real_media_dependencies(media_fixture, monkeypatch):
    f = media_fixture
    stored = _append_frame(f.evidence, f.artifacts, f.scope, f.revision.duration_ms, f.cancellation,
        evidence_id='original-vlm', start=0, end=100, description='A VLM caption, not spoken words.',
        mapping=f.mapping.timestamp_mapping_version)
    settings = replace(f.settings, embedding_model='fixture-embedding', model_base_url='http://fixture.invalid/v1')
    contract = EncoderContract('semantic_text', settings.embedding_model, '1', 3, 'l2', 'cosine',
                               'fixture-text-v1', ('vlm', 'asr', 'ocr'))
    client = FakeMilvusClient()
    monkeypatch.setattr('xihevideo_causal_qa.app.indexing.create_vector_store', lambda settings: MilvusStore(client))
    calls = []
    original_transcribe = f.models.transcribe

    def transcribe(path):
        calls.append(('transcribe', None))
        return original_transcribe(path)

    def chat(messages, **kwargs):
        payload = _payload(messages)
        task = payload['task']
        calls.append((task, payload))
        if task == 'proposal':
            return json.dumps({'action': payload['allowed_actions'][0], 'requested_policy': 'skip_embedding'})
        if task == 'compose_answer':
            assert all(row['relation'] == 'reported' for row in payload['claims'])
            return json.dumps(dict(answer_text='The narrator says: Hello from the source.',
                                   evidence_refs=payload['verified_evidence_refs']))
        assert task in {'localize', 'verify'}
        assert payload['evidence'] and all(row['modality'] == 'asr' for row in payload['evidence'])
        assert all(row['id'] != 'original-vlm' for row in payload['evidence'])
        row = payload['evidence'][0]
        if task == 'localize':
            return json.dumps({'matches': [dict(evidence_id=row['id'], score=.95, subject='source-audio')]})
        assert payload['verification_mode'] == 'reported_speech'
        assert payload['context_evidence'] == []
        return _verification(row, True)

    models = SimpleNamespace(chat=chat, transcribe=transcribe, embed=lambda texts: [[1., 0., 0.] for _ in texts])
    runtime, _ = build_index_runtime(f.connection, f.objects, models, settings, contract=contract)
    built = runtime.index_evidence_revision(f.scope, ('original-vlm',), contract,
        generation='audio-generation', base_index_revision='audio-base')
    assert built.status == 'ready'
    assert runtime.publish_base_index_revision(('audio-generation',), None).published
    video = f.repository.create_video(name='source.mp4', storage_key=f.revision.storage_key,
        checksum=f.scope.source_checksum, size_bytes=f.path.stat().st_size, video_id=f.scope.video_id)
    f.repository.save_evidence(video['id'], [stored.row])
    f.repository.update_video(video['id'], status='ready', duration_ms=f.revision.duration_ms,
        revision_id=f.scope.revision_id, metadata=dict(scope=asdict(f.scope), encoder_contract=asdict(contract),
            index_generation='audio-generation', base_index_revision='audio-base', gaps=['bounded_frame_sampling']))
    with closing(f.repository.connection()) as connection, connection:
        connection.execute('UPDATE original_video_revisions SET status=? WHERE revision_id=?',
            ('active', f.scope.revision_id))
    original = f.repository.list_evidence(video['id'])
    query = f.repository.create_query(video_id=video['id'], question='What did the narrator say?')
    service = QueryService(settings, f.repository, f.objects, models)
    answer = service.answer(query['id'], Event())
    assert answer['status'] == 'succeeded', answer
    assert [task for task, _ in calls][:2] == ['transcribe', 'localize']
    assert sum(task == 'transcribe' for task, _ in calls) == 1
    assert answer['answer'] == 'The narrator says: Hello from the source.'
    assert 'VLM caption' not in answer['answer']
    assert answer['citations'] and all(row['evidence_id'] != 'original-vlm' for row in answer['citations'])
    assert all(row['relation'] == row['causal_level'] == 'reported' for row in answer['citations'])
    assert f.repository.list_evidence(video['id']) == original
    manifest = _manifest(f, answer['run_id'])
    cited = {row['evidence_id'] for row in answer['citations']}
    assert all(row['modality'] == 'asr' for row in manifest['rows'] if row['id'] in cited)
    assert any(row['media_type'] == 'audio/wav' for row in manifest['dependencies'])
    _disable_remote(SimpleNamespace(models=models), monkeypatch)
    restarted = QueryService(settings, f.repository, f.objects, models)
    history = restarted.history(query['id'])
    assert history['complete'] is True and history['citations'] == answer['citations']
    replay = restarted.answer(query['id'], Event())
    assert replay['status'] == 'succeeded' and replay['answer'] == answer['answer']
    assert f.repository.list_evidence(video['id']) == original
