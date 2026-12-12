from threading import Event

from fastapi.testclient import TestClient

from xihevideo_causal_qa.app.api import create_app
from xihevideo_causal_qa.app.jobs import JobManager
from xihevideo_causal_qa.app.repository import AppRepository
from xihevideo_causal_qa.app.settings import Settings
from xihevideo_causal_qa.app.telemetry import CURRENT_TELEMETRY, read_telemetry
from xihevideo_causal_qa.storage.filesystem_store import FileSystemObjectStore
from tests.app.test_jobs import wait_for


def test_media_process_time_is_measured_without_recording_arguments(tmp_path):
    import sys
    from xihevideo_causal_qa.app.preprocessing_adapter import run_process
    from xihevideo_causal_qa.app.telemetry import QueryTelemetry
    with QueryTelemetry('job-media', tmp_path) as metrics:
        result = run_process([sys.executable, '-c', 'print(123)'], timeout=5, cancel_event=Event())
    assert result.returncode == 0
    stages = {row['name']: row for row in metrics.snapshot()['stages']}
    assert stages['media.process']['count'] == 1
    assert stages['media.process']['total_ms'] > 0
    assert sys.executable not in str(metrics.snapshot())


def test_analysis_live_and_completed_diagnostics_survive_restart(tmp_path):
    repository = AppRepository(tmp_path / 'app.sqlite')
    repository.create_video(video_id='v', name='clip.mp4', storage_key='clip', checksum='abc', size_bytes=1)
    entered, release = Event(), Event()
    contexts = []

    def analyze(video_id, job_id, cancel):
        metrics = CURRENT_TELEMETRY.get()
        contexts.append(metrics)
        entered.set()
        if metrics:
            metrics.stage('captions')
            with metrics.measure('ingestion.captions'):
                release.wait(3)
        return {'status': 'ready'}

    jobs = JobManager(repository, analyze, lambda *args: {}, max_workers=1)
    settings = Settings(data_dir=tmp_path)
    app = create_app(settings, repository=repository, jobs=jobs,
                     objects=FileSystemObjectStore(tmp_path / 'objects'),
                     status=lambda **kwargs: {'status': 'ok'})
    try:
        with TestClient(app, base_url='http://127.0.0.1') as client:
            job = client.post('/api/videos/v/analyze').json()
            assert entered.wait(2)
            assert contexts[0] is not None
            shown = client.get('/api/jobs').json()['items'][0]
            assert shown['diagnostics']['stage'] == 'captions'
            assert shown['diagnostics']['complete'] is False
            release.set()
            wait_for(lambda: repository.get_job(job['id'])['status'] == 'completed')
            wait_for(lambda: read_telemetry(tmp_path / 'analysis-metrics', job['id'])['complete'])
            saved = client.get('/api/jobs').json()['items'][0]['diagnostics']
            assert saved['complete']
            assert {'ingestion.captions', 'ingestion.total'} <= {r['name'] for r in saved['stages']}
            assert str(tmp_path) not in str(saved)
        assert read_telemetry(tmp_path / 'analysis-metrics', job['id']) == saved
    finally:
        release.set()
        jobs.close()


def test_shutdown_freezes_and_persists_queued_analysis_metrics(tmp_path):
    repository = AppRepository(tmp_path / 'app.sqlite')
    for video_id in ('running', 'queued'):
        repository.create_video(video_id=video_id, name='clip.mp4', storage_key=video_id, checksum='abc', size_bytes=1)
    entered, release = Event(), Event()
    def analyze(*args):
        entered.set()
        release.wait(5)
        return {'status': 'ready'}
    jobs = JobManager(repository, analyze, lambda *args: {}, max_workers=1)
    try:
        running = jobs.submit_analysis('running')
        assert entered.wait(2)
        queued = jobs.submit_analysis('queued')
        assert not jobs.close(timeout=0)
        assert repository.get_job(queued['id'])['status'] == 'cancelled'
        directory = tmp_path / 'analysis-metrics'
        snapshot = read_telemetry(directory, queued['id'])
        assert snapshot['complete'] and snapshot['stage'] == 'cancelled'
        assert queued['id'] not in jobs._query_metrics
        assert (directory / (queued['id'] + '.json')).is_file()
        assert not read_telemetry(directory, running['id'])['complete']
        release.set()
        assert jobs.close(timeout=3)
        assert read_telemetry(directory, queued['id']) == snapshot
        import json
        assert json.loads((directory / (queued['id'] + '.json')).read_text()) == snapshot
    finally:
        release.set()
        jobs.close()
