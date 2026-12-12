import json
from contextlib import closing
from types import SimpleNamespace

import pytest

from tests.app.test_query_service import fixture


def service_for(f, **providers):
    from xihevideo_causal_qa.model_tools.service import ModelToolService
    return ModelToolService(f.settings, f.repository, f.objects, f.models, providers=providers)


class Vision:
    def __init__(self):
        self.calls = []

    def detect_objects(self, frames, args):
        self.calls.append((frames, args))
        row = frames['frames'][0]
        return dict(provider_status='remote_model', objects=[dict(frame_id=row['frame_id'],
            timestamp_ms=row['timestamp_ms'], class_name='vehicle', confidence=.9)], frames_scanned=len(frames['frames']))

    def recognize_ocr(self, args):
        self.calls.append(args)
        return dict(status='succeeded', full_text='SOURCE TEXT', text_blocks=[], provider_status='remote_ocr_model')


def test_catalog_contains_migrated_model_tools_without_loading_heavy_models(fixture):
    service = service_for(fixture)
    tools = {row['name']: row for row in service.catalog()}
    assert {'detect_objects', 'extract_vehicle_features', 'recognize_plate', 'classify_sensitive_content',
        'detect_faces', 'detect_traffic_accident', 'track_objects', 'recognize_video_actions', 'recognize_ocr',
        'vlm_analyze_clip', 'transcribe_audio', 'detect_keywords', 'detect_sound_events'} <= set(tools)
    assert tools['detect_sound_events']['semantics'] == 'audio_energy_only'
    assert tools['recognize_video_actions']['inference_status'] == 'unchecked'
    assert 'api_key' not in json.dumps(tools) and 'fixture.invalid' not in json.dumps(tools)


def test_tool_reads_actual_scoped_frames_and_keeps_source_timestamps(fixture):
    f = fixture
    vision = Vision()
    service = service_for(f, vision=vision)
    result = service.invoke(f.video['id'], 'detect_objects', {'start_ms':3000, 'end_ms':5500})
    assert result['status'] == 'succeeded'
    assert result['observation_only'] is True
    assert result['data']['objects'][0]['timestamp_ms'] == 4000
    assert result['source_frames'][0]['timestamp_ms'] == 4000
    assert vision.calls[0][0]['frames'][0]['image_path']
    assert result['artifact_id'].startswith('artifact-')
    replay = service.read_result(f.video['id'], result['artifact_id'])
    assert replay == result
    assert len(vision.calls) == 1
    assert 'image_path' not in json.dumps(result)
    assert all(row['id'] in {'event','before','after'} for row in f.repository.list_evidence(f.video['id']))


def test_ocr_runs_each_selected_frame_with_its_actual_timestamp(fixture):
    vision = Vision()
    service = service_for(fixture, ocr=vision)
    result = service.invoke(fixture.video['id'], 'recognize_ocr', {'max_frames':2})
    assert len(vision.calls) == 2
    assert all(row['full_text'] == 'SOURCE TEXT' for row in result['data']['frames'])
    assert [row['timestamp_ms'] for row in result['data']['frames']] == [1000,6000]


@pytest.mark.parametrize('args', [{'image_path':'C:/private.png'}, {'storage_key':'../secret'},
    {'model_id':'other-model'}, {'start_ms':True}, {'start_ms':-1}, {'end_ms':11000},
    {'max_frames':10000}, {'frame_ids':['foreign-evidence']}, {'backend':'unknown'}])
def test_tool_rejects_untrusted_paths_times_models_and_foreign_frames(fixture, args):
    from xihevideo_causal_qa.model_tools.service import ModelToolError
    vision = Vision()
    with pytest.raises(ModelToolError):
        service_for(fixture, vision=vision).invoke(fixture.video['id'], 'detect_objects', args)
    assert not vision.calls


def test_result_cannot_be_read_under_another_video(fixture):
    from xihevideo_causal_qa.model_tools.service import ModelToolError
    service = service_for(fixture, vision=Vision())
    result = service.invoke(fixture.video['id'], 'detect_objects', {})
    with pytest.raises(ModelToolError):
        service.read_result('other-video',result['artifact_id'])


def test_upstream_failure_does_not_become_empty_success_or_leak_provider_details(fixture):
    from xihevideo_causal_qa.model_tools.service import ModelToolError
    def fail(*args):
        raise RuntimeError('private provider endpoint api-key secret')
    with pytest.raises(ModelToolError) as failure:
        service_for(fixture, vision=SimpleNamespace(detect_objects=fail)).invoke(fixture.video['id'], 'detect_objects', {})
    assert failure.value.code == 'model_tool_provider_failed'
    assert 'private' not in str(failure.value)


def test_invalid_provider_time_or_frame_identity_is_rejected(fixture):
    from xihevideo_causal_qa.model_tools.service import ModelToolError
    def invalid(*args):
        return dict(objects=[dict(frame_id='foreign-frame',timestamp_ms=999999)], provider_status='remote_model')
    with pytest.raises(ModelToolError) as failure:
        service_for(fixture, vision=SimpleNamespace(detect_objects=invalid)).invoke(fixture.video['id'], 'detect_objects', {})
    assert failure.value.code == 'model_tool_result_invalid'


def test_explicit_unavailable_runtime_is_not_published_as_success(fixture):
    from xihevideo_causal_qa.model_tools.service import ModelToolError
    runtime = SimpleNamespace(recognize_video_actions=lambda args: dict(status='unavailable', provider_status='model_missing',segments=[]))
    with pytest.raises(ModelToolError) as failure:
        service_for(fixture, action=runtime).invoke(fixture.video['id'], 'recognize_video_actions', {'labels':['walk']})
    assert failure.value.code == 'model_tool_unavailable'


def test_unsupported_action_is_not_reported_as_success(fixture):
    runtime = SimpleNamespace(recognize_video_actions=lambda args: dict(
        status='unsupported_action',provider_status='unsupported_action',target_supported=False,supported_actions=['walk']))
    result=service_for(fixture,action=runtime).invoke(fixture.video['id'],'recognize_video_actions',{'labels':['invented']})
    assert result['status']=='unsupported'
    assert result['data']['supported_actions']==['walk']


def test_tool_cannot_invoke_after_service_is_closed(fixture):
    from xihevideo_causal_qa.model_tools.service import ModelToolError
    service=service_for(fixture,vision=Vision())
    service.close()
    with pytest.raises(ModelToolError):
        service.invoke(fixture.video['id'],'detect_objects',{})


def test_service_and_remote_http_adapter_share_deadline_contract(fixture, monkeypatch):
    import httpx
    from xihevideo_causal_qa.model_tools.providers.model_providers import RemoteModelProvider

    real_client = httpx.Client
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={'model':'actual-vision-runtime', 'choices':[{
            'message':{'content':json.dumps({'objects':[]})}}]})

    monkeypatch.setattr(httpx, 'Client', lambda **kwargs:
        real_client(**kwargs, transport=httpx.MockTransport(handler)))
    provider = RemoteModelProvider(api_key='test', base_url='https://models.invalid/v1',
        storage_root=fixture.objects.root)
    service = service_for(fixture, vision=provider)
    try:
        result = service.invoke(fixture.video['id'], 'detect_objects', {'max_frames':1})
        assert result['status'] == 'succeeded'
        assert len(calls) == 1
        assert result['inference_models'] == ['actual-vision-runtime']
        assert next(row for row in service.catalog() if row['name']=='detect_objects')['inference_status']=='succeeded'
    finally:
        service.close()


def test_audio_visual_fusion_rejects_visual_only_results(fixture):
    from xihevideo_causal_qa.model_tools.service import ModelToolError
    service = service_for(fixture, vision=Vision())
    result = service.invoke(fixture.video['id'], 'detect_objects', {})
    other = service.invoke(fixture.video['id'], 'detect_objects', {})
    with pytest.raises(ModelToolError) as failure:
        service.invoke(fixture.video['id'], 'audio_visual_fusion', {
            'result_artifact_ids':[result['artifact_id'],other['artifact_id']]})
    assert failure.value.code == 'model_tool_arguments_invalid'


def test_deadline_runs_callbacks_and_cleans_up_timer():
    from threading import Event
    from xihevideo_causal_qa.model_tools.service import _Deadline, ModelToolError
    cancelled = Event()
    token = _Deadline(.02)
    token.add_cancel_callback(cancelled.set)
    try:
        assert cancelled.wait(1)
        with pytest.raises(ModelToolError) as failure:
            token.raise_if_cancelled()
        assert failure.value.status == 504
    finally:
        token.close()


def test_reversed_result_interval_is_rejected(fixture):
    from xihevideo_causal_qa.model_tools.service import ModelToolError
    service = service_for(fixture, vision=SimpleNamespace(detect_objects=lambda *_:
        {'objects':[{'frame_id':'event','timestamp_ms':2000,'start_ms':8000,'end_ms':1000}],
         'provider_status':'remote_model'}))
    with pytest.raises(ModelToolError) as failure:
        service.invoke(fixture.video['id'], 'detect_objects', {'timestamp_ms':1000})
    assert failure.value.code == 'model_tool_result_invalid'


def test_result_dependencies_must_be_same_video_and_relevant_tool(fixture):
    from xihevideo_causal_qa.model_tools.service import ModelToolError
    service = service_for(fixture, vision=Vision())
    result = service.invoke(fixture.video['id'], 'detect_objects', {})
    with pytest.raises(ModelToolError) as failure:
        service.invoke(fixture.video['id'], 'detect_objects', {'result_artifact_ids':[result['artifact_id']]})
    assert failure.value.code == 'model_tool_arguments_invalid'
