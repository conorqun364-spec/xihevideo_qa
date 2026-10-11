from types import SimpleNamespace


def test_dependency_status_does_not_claim_remote_inference_without_check(monkeypatch, tmp_path):
    from xihevideo_causal_qa.app.bootstrap import check_dependencies
    from xihevideo_causal_qa.app.settings import Settings
    settings = Settings(data_dir=tmp_path, model_base_url='https://models.invalid', model_api_key='secret')
    result = check_dependencies(settings, live=False)
    assert result['status'] == 'unchecked'
    assert 'secret' not in str(result)
    providers = {item['service']: item for item in result['providers']}
    assert providers['vlm']['status'] == 'configured'
    assert providers['milvus']['status'] == 'unchecked'


def test_missing_media_executable_is_a_reported_dependency_failure(monkeypatch, tmp_path):
    from xihevideo_causal_qa.app.bootstrap import check_dependencies
    from xihevideo_causal_qa.app.settings import Settings
    result = check_dependencies(Settings(data_dir=tmp_path, ffmpeg='no-such-ffmpeg-xyz'), live=False)
    assert result['status'] == 'degraded'
    providers = {item['service']: item for item in result['providers']}
    assert providers['ffmpeg']['status'] == 'unavailable'


def test_cached_status_is_available_while_live_check_is_running(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from xihevideo_causal_qa.app import bootstrap
    from xihevideo_causal_qa.app.settings import Settings
    started, release = Event(), Event()
    def check(settings, *, live=False):
        if live:
            started.set()
            release.wait(3)
        return {'status': 'ok' if live else 'unchecked', 'providers': [], 'live': live}
    monkeypatch.setattr(bootstrap, 'check_dependencies', check)
    monkeypatch.setattr(bootstrap, 'check_storage', lambda *args, **kwargs: {'status': 'available'})
    health = bootstrap.DependencyHealth(Settings())
    with ThreadPoolExecutor(max_workers=2) as pool:
        active = pool.submit(health.get, live=True)
        assert started.wait(1)
        cached = pool.submit(health.get)
        try:
            assert cached.result(timeout=.2)['status'] == 'unchecked'
        finally:
            release.set()
        assert active.result()['status'] == 'ok'


def test_service_shutdown_keeps_models_open_until_workers_drain():
    from xihevideo_causal_qa.app.bootstrap import ApplicationServices
    from xihevideo_causal_qa.app.settings import Settings
    calls = []
    services = ApplicationServices(Settings(), None, None,
        SimpleNamespace(close=lambda: calls.append('closed')), None,
        SimpleNamespace(close=lambda **kw: False), None)
    assert services.close() is False
    assert not calls


def test_live_health_reuses_inference_client_and_requires_agent(monkeypatch):
    import sys
    from xihevideo_causal_qa.app.bootstrap import check_dependencies
    from xihevideo_causal_qa.app.settings import Settings
    monkeypatch.setattr('shutil.which', lambda _: 'available')
    monkeypatch.setitem(sys.modules, 'pymilvus', SimpleNamespace(MilvusClient=lambda **_: SimpleNamespace(
        list_collections=lambda **_: [], close=lambda: None)))
    models = SimpleNamespace(health=lambda: [
        {'service': name, 'status': 'unavailable' if name == 'agent' else 'available',
         'inference_status': 'unavailable' if name == 'agent' else 'available'}
        for name in ('vlm', 'agent', 'embedding', 'asr')])
    result = check_dependencies(Settings(model_base_url='https://model.invalid'), live=True, models=models)
    assert result['status'] == 'degraded'
    assert next(p for p in result['providers'] if p['service'] == 'agent')['inference_status'] == 'unavailable'


def test_catalog_only_health_is_unchecked(monkeypatch):
    import sys
    from xihevideo_causal_qa.app.bootstrap import check_dependencies
    from xihevideo_causal_qa.app.settings import Settings
    monkeypatch.setattr('shutil.which', lambda _: 'available')
    monkeypatch.setitem(sys.modules, 'pymilvus', SimpleNamespace(MilvusClient=lambda **_: SimpleNamespace(
        list_collections=lambda **_: [], close=lambda: None)))
    models = SimpleNamespace(health=lambda: [
        {'service': name, 'status': 'unchecked', 'catalog_status': 'available'}
        for name in ('vlm', 'agent', 'embedding', 'asr')])
    result = check_dependencies(Settings(model_base_url='https://model.invalid'), live=True, models=models)
    assert result['status'] == 'unchecked'


def test_storage_check_detects_unwritable_objects_without_exposing_paths(tmp_path):
    from xihevideo_causal_qa.app.bootstrap import check_storage
    from xihevideo_causal_qa.app.settings import Settings
    from xihevideo_causal_qa.app.repository import AppRepository
    repo = AppRepository(tmp_path / 'app.sqlite3')
    root = tmp_path / 'not-a-directory'
    root.write_bytes(b'blocked')
    result = check_storage(Settings(data_dir=tmp_path), repo, SimpleNamespace(root=root), live=True)
    assert result['status'] == 'unavailable'
    assert result['database'] == 'available'
    assert str(tmp_path) not in str(result)
