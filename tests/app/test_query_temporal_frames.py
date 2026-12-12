"""Real source decoding with offline image-based captions and immutable audits."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import subprocess
from dataclasses import replace
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from PIL import Image

from xihevideo_causal_qa.app.preprocessing_adapter import ProbeRunner, source_mapping
from xihevideo_causal_qa.app.query_providers import QueryCancellation, StoredEvidence
from xihevideo_causal_qa.app.query_refinement import prepare_refinement
from xihevideo_causal_qa.app.repository import AppRepository
from xihevideo_causal_qa.app.settings import Settings
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.services.media_fingerprint import compute_source_checksum
from xihevideo_causal_qa.services.revision_contracts import GlobalTimeSpan, ProcessingPolicySnapshot, ScopeContext
from xihevideo_causal_qa.services.revision_service import MediaRevisionKey, RevisionService
from xihevideo_causal_qa.storage.filesystem_store import FileSystemArtifactStore, FileSystemObjectStore
from xihevideo_causal_qa.storage.media_repository import MediaRepository
from xihevideo_causal_qa.storage.occurrence_repository import OccurrenceRepository


SCENE = ('color=white:size=96x64:rate=10:duration=5.2,'
         "drawbox=x=24:y=16:w=48:h=32:color=red:t=fill:enable='between(t,3.1,3.29)'")
REAL_SOURCE = Path('C:/Users/hl/AppData/Local/XiheVideo/causal-qa-20261012/objects/videos/'
                   '3f8c54e8ff574a5c8beb5e3a75838a6d.mp4')


@pytest.fixture
def source_factory(tmp_path):
    connections = []

    def make(filters=SCENE, *, origin=0, source=None):
        directory = tmp_path / str(len(connections))
        directory.mkdir()
        if source is None:
            source = directory / 'source.mov'
            subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-filter_threads', '1',
                '-f', 'lavfi', '-i', filters, '-c:v', 'qtrle', '-pix_fmt', 'rgb24',
                '-threads', '1', '-output_ts_offset', str(origin), '-y', str(source)],
                check=True, capture_output=True, timeout=30)
        settings = Settings(data_dir=directory)
        repository = AppRepository(directory / 'test.sqlite')
        objects = FileSystemObjectStore(directory / 'objects')
        objects.put('original/source.mov', source.read_bytes())
        path = objects.path_for('original/source.mov')
        checksum = compute_source_checksum(str(path))
        connection = repository.connection()
        connections.append(connection)
        connection.row_factory = None
        media = MediaRepository(connection, storage_checksum_reader=lambda key:
                                compute_source_checksum(str(objects.path_for(key))))
        artifacts = FileSystemArtifactStore(objects, media)
        policy = ProcessingPolicySnapshot.freeze({'frame_sampling_method': 'fps_change', 'mapping_max_error_ms': 2})
        runner = ProbeRunner(settings, Event())
        revisions = RevisionService(media, policy_snapshot=policy, probe_runner=runner,
                                    clock=lambda: datetime.now(timezone.utc))
        revision = revisions.create_or_get_source_revision(
            MediaRevisionKey('local', 'local', 'video', checksum), str(path), 'original/source.mov')
        mapping, packets = source_mapping(path, revision.revision, policy, runner, media, revisions)
        scope = ScopeContext('local', 'local', 'video', checksum, revision.revision.revision_id,
                             revision.revision.timeline_version, ('test:temporal',))
        cancellation = QueryCancellation(Event(), run_id='temporal-run')
        evidence = StoredEvidence(connection, artifacts, [], scope, revision.duration_ms, cancellation)
        calls = []

        def chat(messages, **kwargs):
            payload = json.loads(messages[-1]['content'][0]['text'])
            images = [item['image_url']['url'] for item in messages[-1]['content'] if item['type'] == 'image_url']
            assert 1 <= len(images) == len(payload['frames']) <= 8
            assert 'red' not in messages[0]['content'].lower()
            captions = []
            for frame, url in zip(payload['frames'], images):
                data = base64.b64decode(url.split(',', 1)[1])
                with Image.open(io.BytesIO(data)) as image:
                    red, green, blue = image.convert('RGB').getpixel((48, 32))
                caption = 'A red square is visible.' if red > 180 and green < 70 and blue < 70 else 'A background is visible.'
                captions.append(dict(timestamp_ms=frame['timestamp_ms'], caption=caption, actions=[], objects=[]))
            calls.append(dict(payload=payload, images=images))
            return json.dumps({'frames': captions})

        models = SimpleNamespace(chat=chat)
        r = prepare_refinement(evidence, settings, objects, artifacts, scope, revision,
                               'temporal-query', models, cancellation)
        return SimpleNamespace(**locals())

    yield make
    for connection in connections:
        connection.close()


def scan_audit(f):
    manifest = f.evidence.manifest(f.artifacts, f.scope, f.cancellation.run_id)
    audits = [(ref, json.loads(f.artifacts.read(ref))) for ref in manifest['dependencies']
              if ref.media_type == 'application/json']
    return next((ref, data) for ref, data in audits if data.get('task') == 'temporal_frame_scan')


@pytest.mark.parametrize('origin', [0, 2])
def test_temporal_scan_finds_brief_unaligned_observation_and_retains_earliest_exact_images(source_factory, origin):
    f = source_factory(origin=origin)
    before = f.connection.execute('SELECT count(*) FROM app_evidence').fetchone()[0]
    assert f.r.temporal_ids == () and f.r.temporal_complete is False and f.r.temporal_window is None
    assert not f.calls and not f.evidence.rows
    assert f.r.prepare_temporal('When is the red square visible?') is f.r
    rows = [f.evidence.rows[key] for key in f.r.temporal_ids]
    assert [row['start_ms'] for row in rows] == [0, 3100]
    assert rows[1]['description'] == 'A red square is visible.'
    assert [(row['start_ms'], row['end_ms']) for row in rows] == [(0, 100), (3100, 3200)]
    assert f.r.temporal_complete is True and f.r.temporal_window == (0, 5200)
    assert f.r.temporal_prior_frame_ms(3100) == 3000
    assert f.r.temporal_prior_frame_ms(0) is None
    assert f.r.temporal_prior_frame_ms(3200) is None
    assert f.connection.execute('SELECT count(*) FROM app_evidence').fetchone()[0] == before
    _, audit = scan_audit(f)
    assert audit['complete'] is True and audit['coverage'] == 'decoded_frame_observations'
    assert audit['source_origin_ms'] == str(f.mapping.source_origin_ms)
    assert audit['mapping_version'] == f.mapping.timestamp_mapping_version
    frames = audit['frames']
    assert len(frames) == len(f.packets) == 52
    assert [frame['pts'] for frame in frames] == sorted(packet.pts for packet in f.packets)
    assert len({frame['digest'] for frame in frames}) == 2
    assert [frame['start_ms'] for frame in frames if frame['selected']] == [0, 3100]
    by_pts = {frame['pts']: frame for frame in frames}
    for frame in frames:
        representative = by_pts[frame['representative_pts']]
        assert representative['selected'] and representative['digest'] == frame['digest']
        assert representative['start_ms'] <= frame['start_ms']
    assert all(frame['duration_pts'] > 0 for frame in frames)
    for row in rows:
        ref = f.artifacts.get_reference(row['thumbnail_artifact_id'])
        digest = 'sha256:' + hashlib.sha256(f.artifacts.read(ref)).hexdigest()
        assert digest == next(frame['digest'] for frame in frames if frame['start_ms'] == row['start_ms'])
    snapshot = (f.r.temporal_ids, tuple(f.calls), tuple(f.evidence.references))
    f.r.prepare_temporal('When is the red square visible?')
    assert (f.r.temporal_ids, tuple(f.calls), tuple(f.evidence.references)) == snapshot


def test_many_distinct_frames_mix_time_grid_and_adjacent_changes_with_32_image_budget(source_factory):
    f = source_factory('testsrc2=size=96x64:rate=10:duration=8,'
        "drawbox=x=0:y=0:w=iw:h=ih:color=white:t=fill:enable='between(t,3.1,3.19)'")
    f.r.prepare_temporal('When does the scene change?')
    _, audit = scan_audit(f)
    assert len({frame['digest'] for frame in audit['frames']}) > 32
    selected = [f.evidence.rows[key]['start_ms'] for key in f.r.temporal_ids]
    assert 0 in selected and 3100 in selected and max(selected) >= 7500
    assert selected == sorted(selected) and len(selected) == 32
    assert len({url for call in f.calls for url in call['images']}) == 32
    assert len(f.calls) == 4 and len(audit['frames']) == 80
    assert f.r.temporal_complete is False and audit['complete'] is False
    assert f.r.temporal_prior_frame_ms(3100) is None
    assert 'query_temporal_image_budget_limited' in f.r.gaps
    assert all(any(lo <= value < lo + 1000 for value in selected) for lo in range(0, 8000, 1000))
    assert any(frame['representative_pts'] is None for frame in audit['frames'])


def test_decode_limit_never_claims_complete_even_for_identical_images(source_factory):
    f = source_factory('color=white:size=96x64:rate=30:duration=10')
    f.r.prepare_temporal('When does the scene change?')
    _, audit = scan_audit(f)
    assert len(audit['frames']) == 240
    assert len(f.r.temporal_ids) == 1
    assert not f.r.temporal_complete and not audit['complete']
    assert 'query_temporal_decode_limited' in f.r.gaps


def test_exact_240_frame_limit_can_still_be_complete(source_factory):
    f = source_factory('color=white:size=96x64:rate=20:duration=12')
    f.r.prepare_temporal('When does the scene change?')
    _, audit = scan_audit(f)
    assert len(audit['frames']) == 240
    assert audit['complete'] and f.r.temporal_complete
    assert [f.evidence.rows[key]['start_ms'] for key in f.r.temporal_ids] == [0]
    assert 'query_temporal_decode_limited' not in f.r.gaps


def test_long_source_requires_explicit_bounded_span_and_nonzero_span_is_incomplete(source_factory, monkeypatch):
    f = source_factory(origin=2)
    f.r.revision = replace(f.revision, duration_ms=60_000)
    commands = []
    original = f.r._run

    def run(command):
        commands.append(command)
        return original(command)

    monkeypatch.setattr(f.r, '_run', run)
    f.r.prepare_temporal('When is the square visible?')
    assert not commands and not f.calls and not f.r.temporal_complete
    assert 'query_refinement_window_limited' in f.r.gaps
    f.r.prepare_temporal('When is the square visible?', GlobalTimeSpan(2800, 3500))
    assert f.r.temporal_window == (2800, 3500) and not f.r.temporal_complete
    assert f.r.temporal_prior_frame_ms(3100) is None
    assert [f.evidence.rows[key]['start_ms'] for key in f.r.temporal_ids] == [2800, 3100]
    decode = next(command for command in commands if '-vf' in command)
    assert float(decode[decode.index('-ss') + 1]) == pytest.approx(2.8)
    assert len(scan_audit(f)[1]['frames']) == 7


@pytest.mark.parametrize('span', [(0, 13_000), (0, 61_000)])
def test_temporal_span_must_be_within_source_and_at_most_12_seconds(source_factory, span):
    f = source_factory()
    f.r.revision = replace(f.revision, duration_ms=60_000)
    with pytest.raises(ContractError) as error:
        f.r.prepare_temporal('When does it appear?', GlobalTimeSpan(*span))
    assert error.value.code == ErrorCode.TIMELINE_MISMATCH
    assert not f.calls and not f.evidence.references


def test_ordinary_prepare_remains_lazy_and_independent_of_temporal_preparation(source_factory):
    f = source_factory()
    f.r.prepare('What is visible?')
    assert not f.calls and not f.evidence.rows and f.r.temporal_ids == ()
    f.r.prepare_temporal('What is visible?')
    assert f.r.temporal_complete and len(f.r.temporal_ids) == 2
    snapshot = (f.r.temporal_ids, len(f.calls))
    f.r.prepare_temporal('When is the square visible?')
    assert (f.r.temporal_ids, len(f.calls)) == snapshot


@pytest.mark.parametrize('corrupt', ['scan', 'frame', 'captions'])
def test_transitive_temporal_dependencies_are_protected_and_corruption_blocks_reloaded_manifest(source_factory, corrupt):
    f = source_factory()
    f.r.prepare_temporal('When is the square visible?')
    manifest = f.evidence.manifest(f.artifacts, f.scope, f.cancellation.run_id)
    dependencies = {ref.artifact_id: ref for ref in manifest['dependencies']}
    for ref in dependencies.values():
        with pytest.raises(ValueError, match='protected'):
            f.artifacts.delete(ref)
    assert all(ref.storage_key.startswith('query-refinement/') for ref in dependencies.values())
    assert all(OccurrenceRepository(f.connection).get_evidence_span(key).source_checksum == f.scope.source_checksum
               for key in f.r.temporal_ids)
    rows = [dict(row, thumbnail_key=dependencies[row['thumbnail_artifact_id']].storage_key)
            for row in manifest['rows']]
    reloaded = StoredEvidence(f.connection, f.artifacts, rows, f.scope, f.revision.duration_ms, f.cancellation)
    assert {ref.artifact_id for ref in reloaded.manifest(f.artifacts, f.scope, 'replay')['dependencies']} == set(dependencies)
    scan, _ = scan_audit(f)
    frame = dependencies[rows[0]['thumbnail_artifact_id']]
    caption = next(ref for ref in dependencies.values() if ref.media_type == 'application/json' and ref != scan)
    target = dict(scan=scan, frame=frame, captions=caption)[corrupt]
    f.objects.path_for(target.storage_key).write_bytes(b'corrupted dependency')
    with pytest.raises(ValueError):
        reloaded.manifest(f.artifacts, f.scope, 'replay')


@pytest.mark.parametrize('stage', ['before', 'decode', 'caption'])
def test_cancellation_cannot_publish_complete_temporal_coverage(source_factory, monkeypatch, stage):
    f = source_factory()
    original_run, original_chat = f.r._run, f.models.chat

    def run(command):
        if '-vf' in command:
            f.cancellation.event.set()
        return original_run(command)

    def chat(*args, **kwargs):
        value = original_chat(*args, **kwargs)
        f.cancellation.event.set()
        return value

    if stage == 'before':
        f.cancellation.event.set()
    elif stage == 'decode':
        monkeypatch.setattr(f.r, '_run', run)
    else:
        monkeypatch.setattr(f.models, 'chat', chat)
    with pytest.raises(ContractError) as error:
        f.r.prepare_temporal('When is the square visible?')
    assert error.value.code == ErrorCode.CANCELLED
    assert not f.r.temporal_complete and not f.r.temporal_ids and not f.evidence.rows
    assert len(f.calls) == (1 if stage == 'caption' else 0)


def test_temporal_source_checksum_mismatch_fails_before_models(source_factory):
    f = source_factory()
    f.path.write_bytes(b'changed source')
    with pytest.raises(ContractError) as error:
        f.r.prepare_temporal('When is the square visible?')
    assert error.value.code == ErrorCode.REVISION_MISMATCH
    assert not f.calls and not f.r.temporal_complete


@pytest.mark.skipif(not REAL_SOURCE.is_file(), reason='local regression source unavailable')
def test_real_h264_source_keeps_three_second_transition_in_bounded_representatives(source_factory):
    f = source_factory(source=REAL_SOURCE)
    f.r.prepare_temporal('When is the red square visible?')
    selected = [f.evidence.rows[key]['start_ms'] for key in f.r.temporal_ids]
    assert selected[0] == 0 and 3000 in selected and len(selected) <= 32
    _, audit = scan_audit(f)
    assert len(audit['frames']) == 60
    assert next(frame for frame in audit['frames'] if frame['start_ms'] == 3000)['selected']
    assert audit['complete'] == f.r.temporal_complete
    if f.r.temporal_complete:
        assert f.r.temporal_prior_frame_ms(3000) == 2900
    else:
        assert f.r.temporal_prior_frame_ms(3000) is None


def test_temporal_scan_retries_invalid_multi_image_captions_one_frame_at_a_time(source_factory):
    f = source_factory()
    original = f.models.chat
    seen = []

    def chat(messages, **kwargs):
        payload = json.loads(messages[-1]['content'][0]['text'])
        seen.append([frame['timestamp_ms'] for frame in payload['frames']])
        if len(payload['frames']) > 1:
            frames = payload['frames']
            return json.dumps({'frames': [
                dict(timestamp_ms=frame['timestamp_ms'], caption='frame', actions=[], objects=[])
                for frame in (*frames, frames[-1])
            ]})
        return original(messages, **kwargs)

    f.models.chat = chat
    f.r.prepare_temporal('When did the square appear?')
    assert seen == [[0, 3100], [0], [3100]]
    assert [f.evidence.rows[key]['start_ms'] for key in f.r.temporal_ids] == [0, 3100]
    assert f.r.temporal_complete


def test_temporal_scan_rejects_invalid_single_frame_retry_without_publishing_evidence(source_factory):
    f = source_factory()

    def chat(messages, **kwargs):
        frames = json.loads(messages[-1]['content'][0]['text'])['frames']
        return json.dumps({'frames': [dict(timestamp_ms=9999, caption='frame', actions=[], objects=[])
                                      for _ in frames]})

    f.models.chat = chat
    with pytest.raises(ContractError) as error:
        f.r.prepare_temporal('When did the square appear?')
    assert error.value.code == ErrorCode.OBSERVATION_INVALID
    assert not f.r.temporal_complete and not f.r.temporal_ids and not f.evidence.rows


def test_missing_mapping_never_creates_temporal_evidence(source_factory, monkeypatch):
    f = source_factory()
    monkeypatch.setattr(f.media, 'list_pts_mappings', lambda _: ())
    f.r.prepare_temporal('When is the square visible?')
    assert not f.calls and not f.r.temporal_complete and not f.r.temporal_ids
    assert 'query_refinement_mapping_missing' in f.r.gaps


@pytest.mark.parametrize('fault', ['duration', 'mapping_count', 'time_gap'])
def test_incomplete_timing_cannot_prove_temporal_completeness(source_factory, monkeypatch, fault):
    f = source_factory()
    original = f.r._run

    def run(command):
        result = original(command)
        if '-show_packets' in command:
            value = json.loads(result.stdout)
            if fault == 'duration':
                value['packets'][4].pop('duration')
            else:
                value['packets'][4]['duration'] = int(value['packets'][4]['duration']) // 2
            return subprocess.CompletedProcess(command, 0, json.dumps(value).encode(), result.stderr)
        return result

    if fault == 'mapping_count':
        mapping = f.media.list_pts_mappings(f.scope.revision_id)[0]
        monkeypatch.setattr(f.media, 'list_pts_mappings', lambda _: (replace(mapping, rows=mapping.rows[:4] + mapping.rows[5:]),))
    else:
        monkeypatch.setattr(f.r, '_run', run)
    if fault in {'duration', 'mapping_count'}:
        with pytest.raises(ContractError) as error:
            f.r.prepare_temporal('When is the square visible?')
        assert error.value.code == ErrorCode.TIMELINE_MISMATCH
    else:
        try:
            f.r.prepare_temporal('When is the square visible?')
        except ContractError as error:
            assert error.code == ErrorCode.TIMELINE_MISMATCH
        else:
            assert not scan_audit(f)[1]['complete']
    assert not f.r.temporal_complete
