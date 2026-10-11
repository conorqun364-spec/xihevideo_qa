import httpx
import pytest

from scripts import smoke_application


@pytest.mark.parametrize('complete,status,valid', [
    (True, 'unresolved', True),
    (True, 'provider_unavailable', False),
    (False, 'succeeded', False),
])
def test_smoke_distinguishes_audited_evidence_gaps_from_execution_failure(
        tmp_path, monkeypatch, complete, status, valid):
    source = tmp_path / 'source.mp4'
    source.write_bytes(b'video')
    monkeypatch.setattr('sys.argv', ['smoke', str(source), '--question', 'Why?'])
    checked = []

    def handle(request):
        path = request.url.path
        if path == '/api/videos':
            result = {'items': [{'id': 'v', 'name': source.name}]}
        elif path.endswith('/analyze'):
            result = {'id': 'j'}
        elif path == '/api/jobs':
            result = {'items': [{'id': 'j', 'status': 'completed', 'stage': 'completed', 'progress': 1}]}
        elif path.endswith('/evidence'):
            result = {'items': [{'id': 'e'}]}
        elif path.endswith('/media'):
            return httpx.Response(206, content=b'x' * 128)
        elif path.endswith('/trace'):
            checked.append(path)
            result = {'complete': complete, 'status': status}
        else:
            result = {'id': 'q', 'status': 'unresolved', 'answer': 'Insufficient evidence.'}
        return httpx.Response(200, json=result)

    client = httpx.Client
    monkeypatch.setattr(smoke_application.httpx, 'Client',
        lambda **kwargs: client(transport=httpx.MockTransport(handle), **kwargs))
    if valid:
        smoke_application.main()
    else:
        with pytest.raises(AssertionError):
            smoke_application.main()
    assert checked == ['/api/queries/q/trace']
