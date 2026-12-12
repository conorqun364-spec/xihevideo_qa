from types import SimpleNamespace

import pytest


def test_dependency_status_does_not_claim_remote_inference_without_check(monkeypatch, tmp_path):
    from xihevideo_causal_qa.app.bootstrap import check_dependencies
    from xihevideo_causal_qa.app.settings import Settings
    settings = Settings(data_dir=tmp_path, model_base_url='https://models.invalid', model_api_key='secret')
    result = check_dependencies(settings, live=False)
    assert result['status'] == 'unchecked'
    assert 'secret' not in str(result)
    providers = {item['service']: item for item in result['providers']}
    assert providers['vlm']['status'] == 'configured'
    assert providers['sqlite_vec']['status'] == 'unchecked'
    assert 'milvus' not in providers
    assert not (tmp_path / 'vectors.sqlite3').exists()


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
            assert active.result(timeout=.2)['checking'] is True
        finally:
            release.set()
        assert health.close(timeout=1)
        assert health.get()['status'] == 'ok'


def test_service_shutdown_keeps_models_open_until_workers_drain():
    from xihevideo_causal_qa.app.bootstrap import ApplicationServices
    from xihevideo_causal_qa.app.settings import Settings
    calls = []
    services = ApplicationServices(Settings(), None, None,
        SimpleNamespace(close=lambda: calls.append('closed')), None,
        SimpleNamespace(close=lambda **kw: False), None)
    assert services.close() is False
    assert not calls


def test_live_health_reuses_inference_client_and_requires_agent(monkeypatch, tmp_path):
    import sys
    from xihevideo_causal_qa.app.bootstrap import check_dependencies
    from xihevideo_causal_qa.app.settings import Settings
    monkeypatch.setattr('shutil.which', lambda _: 'available')
    monkeypatch.setitem(sys.modules, 'pymilvus', None)
    models = SimpleNamespace(health=lambda: [
        {'service': name, 'status': 'unavailable' if name == 'agent' else 'available',
         'inference_status': 'unavailable' if name == 'agent' else 'available'}
        for name in ('vlm', 'agent', 'embedding', 'asr')])
    result = check_dependencies(Settings(data_dir=tmp_path, model_base_url='https://model.invalid'), live=True, models=models)
    assert result['status'] == 'degraded'
    assert next(p for p in result['providers'] if p['service'] == 'agent')['inference_status'] == 'unavailable'


def test_catalog_only_health_is_unchecked(monkeypatch, tmp_path):
    import sys
    from xihevideo_causal_qa.app.bootstrap import check_dependencies
    from xihevideo_causal_qa.app.settings import Settings
    monkeypatch.setattr('shutil.which', lambda _: 'available')
    monkeypatch.setitem(sys.modules, 'pymilvus', None)
    models = SimpleNamespace(health=lambda: [
        {'service': name, 'status': 'unchecked', 'catalog_status': 'available'}
        for name in ('vlm', 'agent', 'embedding', 'asr')])
    result = check_dependencies(Settings(data_dir=tmp_path, model_base_url='https://model.invalid'), live=True, models=models)
    assert result['status'] == 'unchecked'


@pytest.fixture
def available_models(monkeypatch):
    monkeypatch.setattr('shutil.which', lambda _: 'available')
    return SimpleNamespace(health=lambda: [
        {'service': name, 'status': 'available'}
        for name in ('vlm', 'agent', 'embedding', 'asr')])


def test_live_sqlite_health_checks_real_database_without_importing_milvus(
        monkeypatch, tmp_path, available_models):
    import builtins
    from xihevideo_causal_qa.app.bootstrap import check_dependencies
    from xihevideo_causal_qa.app.settings import Settings

    imported = []
    original_import = builtins.__import__

    def no_milvus(name, *args, **kwargs):
        if name == 'pymilvus' or name.startswith('pymilvus.'):
            imported.append(name)
            raise ImportError('Milvus must not be imported for local vectors')
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', no_milvus)
    settings = Settings(data_dir=tmp_path, model_base_url='https://models.invalid', model_api_key='private-key')
    result = check_dependencies(settings, live=True, models=available_models)
    assert imported == []
    assert result['status'] == 'ok'
    providers = {item['service']: item for item in result['providers']}
    assert providers['sqlite_vec'] == {'service': 'sqlite_vec', 'status': 'available'}
    assert 'milvus' not in providers
    assert (tmp_path / 'vectors.sqlite3').is_file()
    assert str(tmp_path) not in str(result)
    assert 'private-key' not in str(result)


def test_live_sqlite_health_reports_corrupt_database_without_exposing_path(
        monkeypatch, tmp_path, available_models):
    import sys
    from xihevideo_causal_qa.app.bootstrap import check_dependencies
    from xihevideo_causal_qa.app.settings import Settings

    monkeypatch.setitem(sys.modules, 'pymilvus', None)
    database = tmp_path / 'vectors.sqlite3'
    database.write_bytes(b'not a sqlite database')
    result = check_dependencies(Settings(data_dir=tmp_path), live=True, models=available_models)
    providers = {item['service']: item for item in result['providers']}
    assert result['status'] == 'degraded'
    assert providers['sqlite_vec'] == {'service': 'sqlite_vec', 'status': 'unavailable',
                                       'error_code': 'local_vector_database_unavailable'}
    assert str(tmp_path) not in str(result)
    assert database.read_bytes() == b'not a sqlite database'


@pytest.mark.parametrize('metadata_override', [None, 'custom.sqlite3'])
def test_local_health_rejects_metadata_file_without_modifying_it(
        tmp_path, available_models, metadata_override):
    import sqlite3
    from contextlib import closing
    from xihevideo_causal_qa.app.bootstrap import check_dependencies
    from xihevideo_causal_qa.app.settings import Settings

    metadata = tmp_path / (metadata_override or 'application.sqlite3')
    with closing(sqlite3.connect(metadata)) as connection:
        with connection:
            connection.execute('CREATE TABLE metadata (id INTEGER PRIMARY KEY)')
    original = metadata.read_bytes()
    settings = Settings(data_dir=tmp_path, vector_database_path=metadata,
                        database_path=metadata if metadata_override else None)
    result = check_dependencies(settings, live=True, models=available_models)
    assert result['status'] == 'degraded'
    provider = next(p for p in result['providers'] if p['service'] == 'sqlite_vec')
    assert provider['error_code'] == 'local_vector_database_unavailable'
    assert str(metadata) not in str(result)
    assert metadata.read_bytes() == original


@pytest.mark.parametrize('failure', [None, 'open', 'check', 'close'])
def test_vector_health_probes_and_closes_selected_store_and_sanitizes_failures(
        monkeypatch, tmp_path, available_models, failure):
    import sys
    from xihevideo_causal_qa.app.bootstrap import check_dependencies
    from xihevideo_causal_qa.app.settings import Settings

    calls = []
    vector_path = tmp_path / 'private-vectors' / 'index.sqlite3'

    def step(name):
        calls.append(name)
        if failure == name:
            raise OSError(f'private-key {vector_path}')

    class Store:
        def __init__(self, path, timeout=10):
            assert path == vector_path
            step('open')

        def check_available(self):
            step('check')

        def close(self):
            step('close')

    monkeypatch.setitem(sys.modules, 'xihevideo_causal_qa.retrieval.sqlite_store',
                        SimpleNamespace(SQLiteVectorStore=Store))
    monkeypatch.setitem(sys.modules, 'pymilvus', None)
    settings = Settings(data_dir=tmp_path, vector_database_path=vector_path)
    initial = check_dependencies(settings)
    assert calls == []
    assert next(p for p in initial['providers'] if p['service'] == 'sqlite_vec')['status'] == 'unchecked'
    result = check_dependencies(settings, live=True, models=available_models)
    provider = next(p for p in result['providers'] if p['service'] == 'sqlite_vec')
    assert calls == (['open'] if failure == 'open' else ['open', 'check', 'close'])
    assert provider['status'] == ('unavailable' if failure else 'available')
    assert result['status'] == ('degraded' if failure else 'ok')
    if failure:
        assert provider['error_code'] == 'local_vector_database_unavailable'
    assert str(vector_path) not in str(result)
    assert 'private-key' not in str(result)


def test_explicit_legacy_backend_checks_only_milvus(monkeypatch, tmp_path, available_models):
    import sys
    from xihevideo_causal_qa.app.bootstrap import check_dependencies
    from xihevideo_causal_qa.app.settings import Settings

    calls = []
    monkeypatch.setitem(sys.modules, 'xihevideo_causal_qa.retrieval.sqlite_store', None)
    monkeypatch.setitem(sys.modules, 'pymilvus', SimpleNamespace(MilvusClient=lambda **_: SimpleNamespace(
        list_collections=lambda **_: calls.append('check'), close=lambda: calls.append('close'))))
    settings = Settings(data_dir=tmp_path, vector_backend='milvus')
    initial = check_dependencies(settings)
    assert calls == []
    assert next(p for p in initial['providers'] if p['service'] == 'milvus')['status'] == 'unchecked'
    result = check_dependencies(settings, live=True, models=available_models)
    providers = {item['service']: item for item in result['providers']}
    assert providers['milvus']['status'] == 'available'
    assert 'sqlite_vec' not in providers
    assert result['status'] == 'ok'
    assert calls == ['check', 'close']


@pytest.mark.parametrize('arguments,backend,start_milvus', [
    ('', 'sqlite', False),
    ('-VectorBackend milvus', 'milvus', True),
    ('-VectorBackend milvus -SkipMilvus', 'milvus', False),
])
def test_start_script_selects_backend_without_default_docker_or_milvus_extra(
        arguments, backend, start_milvus):
    import os
    from pathlib import Path
    import shutil
    import subprocess

    shell = shutil.which('pwsh') or shutil.which('powershell')
    if shell is None:
        pytest.skip('PowerShell is required for the Windows startup script')
    script = Path(__file__).resolve().parents[2] / 'scripts' / 'start.ps1'
    command = """
function Get-NetTCPConnection { }
function New-Item { }
function Test-Path { return $false }
$global:dockerCalls = 0
function docker { $global:dockerCalls += 1; $global:LASTEXITCODE = 0 }
function uv {
    Write-Output ('UV ' + ($args -join ' '))
    Write-Output ('BACKEND ' + $env:XIHE_VECTOR_BACKEND)
    Write-Output ('DOCKER_CALLS ' + $global:dockerCalls)
    $global:LASTEXITCODE = 0
}
""" + "& '" + str(script).replace("'", "''") + "' " + arguments
    environment = {key: value for key, value in os.environ.items() if not key.startswith('XIHE')}
    result = subprocess.run([shell, '-NoProfile', '-NonInteractive', '-Command', command],
                            capture_output=True, text=True, env=environment, timeout=30)
    assert result.returncode == 0, result.stderr
    docker_counts = [int(line.split()[1]) for line in result.stdout.splitlines()
                     if line.startswith('DOCKER_CALLS ')]
    assert docker_counts and all((count > 0) is start_milvus for count in docker_counts)
    assert ('--extra milvus' in result.stdout) is (backend == 'milvus')
    assert f'BACKEND {backend}' in result.stdout
    assert 'UV run --no-sync xihevideo serve --port 8765' in result.stdout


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


@pytest.mark.parametrize("database_override,objects_override", [
    (False, False), (True, False), (False, True), (True, True),
])
def test_build_services_uses_independent_paths_without_moving_existing_data(
        tmp_path, database_override, objects_override):
    from xihevideo_causal_qa.app.bootstrap import build_services
    from xihevideo_causal_qa.app.repository import AppRepository
    from xihevideo_causal_qa.app.settings import Settings

    data_dir = tmp_path / "media"
    existing = AppRepository(data_dir / "application.sqlite3")
    existing.create_video(video_id="old", name="old", storage_key="old", checksum="old", size_bytes=1)
    old_objects = data_dir / "objects"
    old_objects.mkdir()
    (old_objects / "original").write_bytes(b"original")
    database = tmp_path / "metadata" / "app.sqlite3" if database_override else None
    objects = tmp_path / "audit" / "objects" if objects_override else None
    services = build_services(Settings(data_dir=data_dir, database_path=database, objects_dir=objects))
    try:
        assert services.repository.database_path == (database or existing.database_path).resolve()
        assert services.objects.root == (objects or old_objects).resolve()
        assert services.settings.data_dir == data_dir
        assert services.jobs.repository is services.repository
        assert (services.repository.get_video("old") is None) is database_override
        assert existing.get_video("old")["name"] == "old"
        assert (old_objects / "original").read_bytes() == b"original"
        assert not services.jobs._threads
        services.jobs._acquire_lease()
        lock_path = services.repository.database_path.with_suffix(".sqlite3.jobs.lock")
        assert lock_path.is_file()
    finally:
        services.jobs._release_lease()
        services.close()


def test_s3_cache_uses_objects_override(tmp_path, monkeypatch):
    from xihevideo_causal_qa.app.bootstrap import build_services
    from xihevideo_causal_qa.app.settings import Settings
    from xihevideo_causal_qa.storage import s3_store

    remote = SimpleNamespace()
    monkeypatch.setattr(s3_store, "S3ObjectStore", lambda **kwargs: remote)
    services = build_services(Settings(data_dir=tmp_path / "media", object_store="s3",
                                       objects_dir=tmp_path / "cache"))
    try:
        assert services.objects.root == (tmp_path / "cache").resolve()
        assert services.objects.remote is remote
        assert services.repository.database_path == (tmp_path / "media" / "application.sqlite3").resolve()
    finally:
        services.close()
