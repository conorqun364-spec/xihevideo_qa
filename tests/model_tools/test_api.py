from types import SimpleNamespace

from fastapi.testclient import TestClient

from tests.app.test_api import context, client_for, login


def test_model_tool_endpoints_require_authentication_and_preserve_video_binding(context):
    calls = []
    tools = SimpleNamespace(catalog=lambda:[{'name':'recognize_ocr','status':'configured'}],
        invoke=lambda video_id,name,args: calls.append((video_id,name,args)) or {
            'video_id':video_id,'tool_name':name,'artifact_id':'artifact-result','observation_only':True},
        read_result=lambda video_id,artifact_id:{'video_id':video_id,'artifact_id':artifact_id})
    with client_for(context,model_tools=tools) as client:
        assert client.get('/api/model-tools').status_code == 401
        assert client.post('/api/videos/missing/model-tools/recognize_ocr',json={}).status_code == 401
        login(client)
        assert client.get('/api/model-tools').json()['items'][0]['name']=='recognize_ocr'
        video=context.repository.create_video(name='clip.mp4',storage_key='source/clip.mp4',checksum='sha256:test',size_bytes=1)
        url=f'/api/videos/{video["id"]}/model-tools/recognize_ocr'
        result=client.post(url,json={'start_ms':0,'end_ms':1000})
        assert result.status_code == 200,result.text
        assert calls == [(video['id'],'recognize_ocr',{'start_ms':0,'end_ms':1000})]
        saved=client.get(f'/api/videos/{video["id"]}/model-tool-results/artifact-result')
        assert saved.status_code==200
        assert saved.json()['video_id']==video['id']


def test_model_tool_api_reports_stable_errors(context):
    from xihevideo_causal_qa.model_tools.service import ModelToolError
    def invoke(*args):
        raise ModelToolError('model_tool_unavailable',503)
    tools=SimpleNamespace(catalog=lambda:[],invoke=invoke)
    with client_for(context,model_tools=tools) as client:
        login(client)
        video=context.repository.create_video(name='clip.mp4',storage_key='source/clip.mp4',checksum='sha256:test',size_bytes=1)
        response=client.post(f'/api/videos/{video["id"]}/model-tools/detect_faces',json={})
        assert response.status_code==503
        assert response.json()['code']=='model_tool_unavailable'


def test_lifespan_closes_fallback_tools_when_injected_services_have_none(context, monkeypatch):
    from xihevideo_causal_qa.app.api import create_app
    closed = []
    fallback = SimpleNamespace(close=lambda:closed.append('tools'))
    monkeypatch.setattr('xihevideo_causal_qa.model_tools.service.ModelToolService',lambda *args:fallback)
    services = SimpleNamespace(repository=context.repository,jobs=context.jobs,objects=context.objects,
        media=context.media,models=None,status=lambda:{},close=lambda:closed.append('services'))
    with TestClient(create_app(context.settings,services=services)):
        pass
    assert closed == ['tools','services']
