from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace

import pytest

from xihevideo_causal_qa.app import bootstrap
from xihevideo_causal_qa.app.jobs import JobManager
from xihevideo_causal_qa.app.repository import AppRepository
from xihevideo_causal_qa.app.settings import Settings
from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore


def completed(health):
    deadline = monotonic() + 2
    while monotonic() < deadline:
        value = health.get()
        if not value.get('checking', False):
            return value
        sleep(.005)
    pytest.fail('Health check did not finish')


@pytest.fixture
def probe(monkeypatch, tmp_path):
    started, release = Event(), Event()
    clock = [0.0]
    calls = []
    failure = []

    def check(settings, *, live=False, **kwargs):
        if live:
            calls.append(live)
            started.set()
            release.wait(2)
            if failure:
                raise RuntimeError('https://private.example/?token=provider-secret')
        return {'status': 'unchecked', 'live': live, 'providers': [
            {'service': 'vlm', 'status': 'unchecked' if live else 'configured',
             **({'catalog_status': 'available', 'inference_status': 'unchecked'} if live else {})}]}

    monkeypatch.setattr(bootstrap, 'check_dependencies', check)
    monkeypatch.setattr(bootstrap, 'check_storage', lambda *args, live=False: {
        'status': 'available' if live else 'unchecked'})
    monkeypatch.setattr(bootstrap, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    settings = Settings(data_dir=tmp_path, api_token='test-token')
    health = bootstrap.DependencyHealth(settings)
    yield SimpleNamespace(health=health, settings=settings, started=started, release=release,
                          clock=clock, calls=calls, failure=failure)
    release.set()
    if hasattr(health, 'close'):
        health.close(timeout=3)


def test_first_check_runs_even_at_zero_monotonic_time(probe):
    probe.health.get(live=True)
    assert probe.started.wait(.5), 'An unchecked cache must trigger its first probe immediately'


def test_checks_return_immediately_and_share_one_worker(probe):
    probe.clock[0] = 100
    with ThreadPoolExecutor(max_workers=8) as pool:
        requests = [pool.submit(probe.health.get, live=True) for _ in range(16)]
        try:
            assert probe.started.wait(.5)
            values = [request.result(timeout=.5) for request in requests]
            assert all(value['checking'] is True and value['live'] is False for value in values)
            assert probe.calls == [True]
            assert probe.health.get()['providers'][0]['status'] == 'configured'
        finally:
            probe.release.set()
    value = completed(probe.health)
    assert value['live'] is True
    assert value['providers'][0]['status'] == 'unchecked'
    assert value['providers'][0]['inference_status'] == 'unchecked'


def test_ttl_starts_at_completion_and_snapshots_are_independent(probe):
    probe.clock[0] = 100
    with ThreadPoolExecutor(max_workers=1) as pool:
        request = pool.submit(probe.health.get, live=True)
        assert probe.started.wait(.5)
        probe.clock[0] = 150
        probe.release.set()
        request.result(timeout=1)
    value = completed(probe.health)
    value['providers'][0]['status'] = 'available'
    value['storage']['status'] = 'unavailable'
    probe.clock[0] = 179
    assert probe.health.get(live=True)['providers'][0]['status'] == 'unchecked'
    assert probe.health.get()['storage']['status'] == 'available'
    assert probe.calls == [True]
    probe.clock[0] = 180
    probe.health.get(live=True)
    completed(probe.health)
    assert probe.calls == [True, True]


def test_probe_exception_is_sanitized_and_failure_is_cached(probe):
    probe.clock[0] = 100
    probe.failure.append(True)
    probe.release.set()
    probe.health.get(live=True)
    value = completed(probe.health)
    assert value['status'] == 'degraded'
    assert value['check_error'] == 'health_check_failed'
    assert value['live'] is False
    assert 'provider-secret' not in str(value) and 'private.example' not in str(value)
    probe.health.get(live=True)
    assert probe.calls == [True]
    probe.failure.clear()
    probe.clock[0] = 130
    probe.health.get(live=True)
    assert completed(probe.health).get('check_error') is None
    assert probe.calls == [True, True]


def test_shutdown_keeps_model_client_open_during_probe(probe):
    probe.clock[0] = 100
    closed = []
    services = bootstrap.ApplicationServices(
        SimpleNamespace(timeout=0), None, None,
        SimpleNamespace(close=lambda: closed.append(True)), None,
        SimpleNamespace(close=lambda **kwargs: True), probe.health)
    with ThreadPoolExecutor(max_workers=1) as pool:
        request = pool.submit(probe.health.get, live=True)
        try:
            assert probe.started.wait(.5)
            assert hasattr(probe.health, 'close'), 'The health worker must participate in shutdown'
            assert probe.health.close(timeout=0) is False
        finally:
            probe.release.set()
        request.result(timeout=1)
    assert services.close() is True
    assert closed == [True]
    probe.clock[0] = 200
    probe.health.get(live=True)
    assert probe.calls == [True]


def test_status_api_accepts_background_check_without_blocking_and_protects_it(probe, tmp_path):
    from fastapi.testclient import TestClient
    from xihevideo_causal_qa.app.api import create_app

    probe.clock[0] = 100
    repo = AppRepository(tmp_path / 'health.sqlite')
    jobs = JobManager(repo, lambda *args: {}, lambda *args: {})
    app = create_app(probe.settings, repo, jobs, FileSystemObjectStore(tmp_path / 'objects'),
                     status=probe.health.get)
    with TestClient(app, base_url='http://127.0.0.1') as client:
        assert client.post('/api/status/check').status_code == 401
        assert not probe.calls
        headers = {'Authorization': 'Bearer test-token'}
        assert client.post('/api/status/check', headers={**headers, 'Origin': 'https://other.invalid'}).status_code == 403
        assert not probe.calls
        with ThreadPoolExecutor(max_workers=1) as pool:
            request = pool.submit(client.post, '/api/status/check', headers=headers)
            try:
                assert probe.started.wait(.5)
                response = request.result(timeout=.5)
                assert response.status_code == 200
                assert response.json()['checking'] is True
                assert response.json()['live'] is False
                assert client.get('/api/status', headers=headers).json()['checking'] is True
                assert client.get('/api/jobs', headers=headers).status_code == 200
            finally:
                probe.release.set()
        completed(probe.health)
        value = client.get('/api/status', headers=headers).json()
        assert value['checking'] is False and value['live'] is True
        assert value['providers'][0]['status'] == 'unchecked'


def test_status_api_does_not_invent_live_results_or_expose_check_errors(tmp_path):
    from fastapi.testclient import TestClient
    from xihevideo_causal_qa.app.api import create_app

    settings = Settings(data_dir=tmp_path)
    repo = AppRepository(tmp_path / 'health.sqlite')
    jobs = JobManager(repo, lambda *args: {}, lambda *args: {})
    health = {'status': 'unchecked', 'providers': [], 'checking': True,
              'check_error': 'provider-secret https://private.example'}
    app = create_app(settings, repo, jobs, FileSystemObjectStore(tmp_path / 'objects'),
                     status=lambda **kwargs: health)
    with TestClient(app, base_url='http://127.0.0.1') as client:
        response = client.post('/api/status/check')
        assert response.json()['live'] is False
        assert response.json()['checking'] is True
        assert response.json().get('check_error') is None
        assert 'provider-secret' not in response.text
        health['check_error'] = 'health_check_failed'
        assert client.get('/api/status').json()['check_error'] == 'health_check_failed'
