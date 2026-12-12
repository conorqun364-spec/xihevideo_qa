"""Offline source-media tests for bounded query-scoped refinement."""
from __future__ import annotations

import importlib
import json
import subprocess
from datetime import datetime, timezone
from fractions import Fraction
from threading import Event
from types import SimpleNamespace
from dataclasses import replace

import pytest

from xihevideo_causal_qa.app.preprocessing_adapter import ProbeRunner, source_mapping
from xihevideo_causal_qa.app.query_providers import QueryCancellation, StoredEvidence
from xihevideo_causal_qa.app.repository import AppRepository
from xihevideo_causal_qa.app.settings import Settings
from xihevideo_causal_qa.services.media_fingerprint import compute_source_checksum
from xihevideo_causal_qa.services.revision_contracts import ProcessingPolicySnapshot, ScopeContext
from xihevideo_causal_qa.services.revision_service import MediaRevisionKey, RevisionService
from xihevideo_causal_qa.storage.filesystem_store import FileSystemArtifactStore, FileSystemObjectStore
from xihevideo_causal_qa.storage.media_repository import MediaRepository
from xihevideo_causal_qa.storage.occurrence_repository import OccurrenceRepository


@pytest.fixture
def media_fixture(tmp_path):
    source = tmp_path / 'source.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
        'testsrc2=size=96x64:rate=10:duration=3.2', '-f', 'lavfi', '-i',
        'sine=frequency=440:duration=3.2', '-c:v', 'mpeg4', '-c:a', 'aac',
        '-output_ts_offset', '2', '-shortest', '-y', str(source)],
        check=True, capture_output=True, timeout=30)
    settings = Settings(data_dir=tmp_path)
    repository = AppRepository(tmp_path / 'test.sqlite')
    objects = FileSystemObjectStore(tmp_path / 'objects')
    objects.put('original/source.mp4', source.read_bytes())
    checksum = compute_source_checksum(str(source))
    path = objects.path_for('original/source.mp4')
    connection = repository.connection()
    connection.row_factory = None
    media = MediaRepository(connection, storage_checksum_reader=lambda key:
                            compute_source_checksum(str(objects.path_for(key))))
    artifacts = FileSystemArtifactStore(objects, media)
    policy = ProcessingPolicySnapshot.freeze({'frame_sampling_method': 'fps_change', 'mapping_max_error_ms': 2})
    runner = ProbeRunner(settings, Event())
    revisions = RevisionService(media, policy_snapshot=policy, probe_runner=runner,
                                clock=lambda: datetime.now(timezone.utc))
    revision = revisions.create_or_get_source_revision(
        MediaRevisionKey('local', 'local', 'video', checksum), str(path), 'original/source.mp4')
    mapping, packets = source_mapping(path, revision.revision, policy, runner, media, revisions)
    scope = ScopeContext('local', 'local', 'video', checksum, revision.revision.revision_id,
                         revision.revision.timeline_version, ('test:query-refinement',))
    cancellation = QueryCancellation(Event())
    evidence = StoredEvidence(connection, artifacts, [], scope, revision.duration_ms, cancellation)
    calls = []

    def chat(messages, **kwargs):
        payload = json.loads(messages[-1]['content'][0]['text'])
        calls.append(payload)
        return json.dumps({'frames': [{'timestamp_ms': frame['timestamp_ms'],
            'caption': 'A patterned test frame.', 'actions': [], 'objects': ['pattern']}
            for frame in payload['frames']]})

    def transcribe(audio):
        # This protocol stub represents a provider response, not actual speech
        # in the generated tone. Production must pass newly decoded source audio.
        data = audio.read_bytes()
        assert data[:4] == b'RIFF' and len(data) > 44
        calls.append({'task': 'transcribe', 'size': len(data)})
        return {'text': 'Hello from the source.',
                'segments': [{'start': .1, 'end': .4, 'text': 'Hello from the source.'}]}

    models = SimpleNamespace(chat=chat, transcribe=transcribe)
    yield SimpleNamespace(**locals())
    connection.close()


def refiner(f, query_id='query-a'):
    module = importlib.import_module('xihevideo_causal_qa.app.query_refinement')
    return module.prepare_refinement(f.evidence, f.settings, f.objects, f.artifacts, f.scope,
                                     f.revision, query_id, f.models, f.cancellation)


def test_refined_frames_use_actual_source_pts_and_preserve_query_lineage(media_fixture):
    f = media_fixture
    before = f.connection.execute('SELECT count(*) FROM app_evidence').fetchone()[0]
    r = refiner(f)
    r.prepare('When does the pattern appear?')
    rows = list(f.evidence.rows.values())
    assert 2 < len(rows) <= 8
    assert len(f.calls) == 1
    assert min(row['start_ms'] for row in rows) == 0
    actual = {(int(Fraction(p.pts) * Fraction(p.time_base) * 1000 - f.mapping.source_origin_ms),
               int(Fraction(p.pts + p.duration_pts) * Fraction(p.time_base) * 1000 - f.mapping.source_origin_ms))
              for p in f.packets}
    assert all((row['start_ms'], row['end_ms']) in actual for row in rows)
    assert all(row['end_ms'] - row['start_ms'] <= 100 for row in rows)
    assert f.connection.execute('SELECT count(*) FROM app_evidence').fetchone()[0] == before
    occurrences = OccurrenceRepository(f.connection)
    assert all(occurrences.get_evidence_span(row['id']).source_checksum == f.scope.source_checksum for row in rows)
    manifest = f.evidence.manifest(f.artifacts, f.scope, 'run-a')
    dependencies = {ref.artifact_id: ref for ref in manifest['dependencies']}
    assert all(row['artifact_id'] in dependencies and row['thumbnail_artifact_id'] in dependencies for row in rows)
    audits = [ref for ref in dependencies.values() if ref.media_type == 'application/json']
    assert audits
    assert all('query-' in ref.storage_key for ref in dependencies.values())
    snapshot = dict(f.evidence.rows)
    calls = len(f.calls)
    r.prepare('When does the pattern appear?')
    assert f.evidence.rows == snapshot and len(f.calls) == calls
    image_ref = dependencies[rows[0]['thumbnail_artifact_id']]
    f.objects.path_for(image_ref.storage_key).write_bytes(b'corrupt')
    with pytest.raises(ValueError):
        f.evidence.manifest(f.artifacts, f.scope, 'run-a')


def test_audio_preparation_retranscribes_source_and_registers_only_real_reported_words(media_fixture):
    f = media_fixture
    refiner(f).prepare('What did the narrator say?')
    assert [call['task'] for call in f.calls] == ['transcribe']
    assert len(f.evidence.verified_transcripts) == 1
    row = f.evidence.rows[next(iter(f.evidence.verified_transcripts))]
    assert row['modality'] == 'asr' and row['description'] == 'Hello from the source.'
    assert row['id'] not in f.evidence.images
    assert row['end_ms'] - row['start_ms'] == 300
    assert 100 <= row['start_ms'] <= 101
    manifest = f.evidence.manifest(f.artifacts, f.scope, 'run-audio')
    assert any(ref.media_type == 'audio/wav' for ref in manifest['dependencies'])
    assert any(ref.media_type == 'application/json' for ref in manifest['dependencies'])


def test_empty_transcription_never_fabricates_speech(media_fixture):
    f = media_fixture
    f.models.transcribe = lambda path: {'text': ''}
    refiner(f).prepare('What is said?')
    assert not f.evidence.verified_transcripts
    assert not f.evidence.rows


def test_refinement_respects_precancel_without_new_artifacts_or_models(media_fixture):
    f = media_fixture
    f.cancellation.event.set()
    from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
    with pytest.raises(ContractError) as error:
        refiner(f).prepare('When does the pattern appear?')
    assert error.value.code == ErrorCode.CANCELLED
    assert f.calls == [] and not f.evidence.rows


def test_query_ids_do_not_share_refinement_artifacts(media_fixture):
    f = media_fixture
    refiner(f, 'first-query').prepare('When does the pattern appear?')
    first = set(f.evidence.references)
    f.evidence = StoredEvidence(f.connection, f.artifacts, [], f.scope, f.revision.duration_ms, f.cancellation)
    refiner(f, 'second-query').prepare('When does the pattern appear?')
    assert first.isdisjoint(f.evidence.references)


def test_long_visual_video_does_not_decode_or_guess_a_window(media_fixture):
    f = media_fixture
    f.revision = replace(f.revision, duration_ms=60_000)
    r = refiner(f)
    r.prepare('When did the object fall?')
    assert f.calls == [] and not f.evidence.rows
    assert 'query_refinement_window_limited' in r.gaps


def test_general_visual_question_keeps_existing_fast_path(media_fixture):
    f = media_fixture
    r = refiner(f)
    r.prepare('What is visible in the video?')
    assert f.calls == [] and not f.evidence.rows


def test_missing_source_mapping_stays_unresolved_without_decoding(media_fixture, monkeypatch):
    f = media_fixture
    monkeypatch.setattr(f.media, 'list_pts_mappings', lambda _: ())
    r = refiner(f)
    r.prepare('When does the pattern appear?')
    assert f.calls == [] and not f.evidence.rows
    assert 'query_refinement_mapping_missing' in r.gaps


def test_source_checksum_change_fails_before_model_calls(media_fixture):
    f = media_fixture
    f.path.write_bytes(b'changed-source')
    from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
    with pytest.raises(ContractError) as error:
        refiner(f).prepare('When does the pattern appear?')
    assert error.value.code == ErrorCode.REVISION_MISMATCH
    assert not f.calls


def test_failed_span_targets_one_bounded_refinement_request(media_fixture):
    from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan

    f = media_fixture
    refiner(f).prepare('When does the pattern appear?', GlobalTimeSpan(1000, 2200))
    rows = list(f.evidence.rows.values())
    assert rows and len(rows) <= 8
    assert all(1000 <= row['start_ms'] < row['end_ms'] <= 2200 for row in rows)
    assert min(row['start_ms'] for row in rows) <= 1100
    assert len(f.calls) == 1


def test_long_video_refines_explicit_span_with_seek_not_global_scan(media_fixture, monkeypatch):
    from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan

    f = media_fixture
    f.revision = replace(f.revision, duration_ms=60_000)
    r = refiner(f)
    commands = []
    original = r._run

    def run(command):
        commands.append(command)
        return original(command)

    monkeypatch.setattr(r, '_run', run)
    r.prepare('When does the pattern appear?', GlobalTimeSpan(1000, 2200))
    assert f.evidence.rows
    assert all(1000 <= row['start_ms'] < row['end_ms'] <= 2200 for row in f.evidence.rows.values())
    decode = next(command for command in commands if '-vf' in command)
    assert '-ss' in decode[:decode.index('-i')]
    assert float(decode[decode.index('-ss') + 1]) > 0
    assert len(f.calls) == 1


def test_audio_without_source_audio_stream_never_calls_asr(media_fixture, monkeypatch):
    f = media_fixture
    r = refiner(f)
    original = r._run

    def run(command):
        result = original(command)
        if command[0] == f.settings.ffprobe and '-show_streams' in command:
            value = json.loads(result.stdout)
            value['streams'] = [stream for stream in value['streams'] if stream['codec_type'] != 'audio']
            return subprocess.CompletedProcess(command, 0, json.dumps(value).encode(), b'')
        return result

    monkeypatch.setattr(r, '_run', run)
    r.prepare('What did the narrator say?')
    assert not f.calls and not f.evidence.rows
    assert 'source_audio_verification_missing' in r.gaps


@pytest.mark.parametrize('question', ['When does the pattern appear?', 'What did the narrator say?'])
def test_new_artifacts_are_protected_immediately_and_share_final_manifest_owner(media_fixture, monkeypatch, question):
    f = media_fixture
    f.cancellation.run_id = 'run-protected'
    r = refiner(f)
    original_put = r._put
    inspected = []

    def put(*args, **kwargs):
        reference = original_put(*args, **kwargs)
        with pytest.raises(ValueError, match='protected'):
            f.artifacts.delete(reference)
        inspected.append(reference.artifact_id)
        return reference

    monkeypatch.setattr(r, '_put', put)
    r.prepare(question)
    assert inspected
    manifest = f.evidence.manifest(f.artifacts, f.scope, f.cancellation.run_id)
    assert set(inspected) == {ref.artifact_id for ref in manifest['dependencies']}
    owners = f.connection.execute('SELECT artifact_id,owner_id,count(*) FROM active_artifact_references '
        "WHERE reference_type='query_evidence' GROUP BY artifact_id,owner_id").fetchall()
    assert len(owners) == len(inspected)
    assert all(owner == 'run-protected' and count == 1 for _, owner, count in owners)
