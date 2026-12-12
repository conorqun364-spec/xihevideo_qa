from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from xihevideo_causal_qa.app.jobs import JobManager
from xihevideo_causal_qa.app.repository import AppRepository
from xihevideo_causal_qa.batch.contracts import BatchRequest, SchedulerLimits
from xihevideo_causal_qa.batch.repository import BatchRepository
from xihevideo_causal_qa.services.revision_contracts import ScopeContext
from tests.runtime.test_batch_contracts import item
from xihevideo_causal_qa.app.ingestion_recovery import recover_abandoned_ingestion


def scheduler_snapshot(app):
    with closing(app.connection()) as conn:
        tables = [row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name LIKE 'scheduler_%' ORDER BY name")]
        return {table: [tuple(row) for row in conn.execute(f'SELECT * FROM {table} ORDER BY rowid')]
                for table in tables}


@pytest.fixture
def abandoned(tmp_path):
    app = AppRepository(tmp_path / 'app.sqlite')
    app.create_video(video_id='video', name='clip.mp4', storage_key='clip', checksum='abc', size_bytes=1)
    job = app.create_job(video_id='video', kind='analysis')
    app.update_job(job['id'], status='failed', error='database_unavailable')
    now = datetime.now(timezone.utc)
    limits = SchedulerLimits(max_running=2, max_per_tenant=2, max_per_video=1, capacities={'cpu': 2})
    with closing(app.connection()) as conn:
        queue = BatchRepository(conn, limits)
        work = replace(item(video='video', batch='ingest-' + job['id'],
                       scope=ScopeContext('local', 'local', 'video', 'sha256:source', 'revision',
                                          'timeline', ('application:ingestion:v1',))),
                       stage='preprocessing', stage_version='application-v1', deadline=now + timedelta(hours=1))
        queue.submit_batch(BatchRequest(work.batch_id, (work,)), now=now)
        claim = queue.claim_next('dead-worker', now=now)
        assert claim is not None
    return app, job, work, limits


def test_startup_releases_abandoned_work_even_when_app_job_already_failed(abandoned):
    app, job, work, limits = abandoned
    manager = JobManager(app, lambda *args: {'status': 'ready'}, lambda *args: {})
    try:
        manager.start()
        with closing(app.connection()) as conn:
            queue = BatchRepository(conn, limits)
            assert queue.get_work(work.work_id).status.value == 'cancelled'
            assert queue.resource_usage() == {'cpu': 0}
            assert queue.connection.execute('SELECT count(*) FROM scheduler_lease_cleanup WHERE state=?',
                                            ('confirmed',)).fetchone()[0] == 1
        assert app.get_job(job['id'])['status'] == 'failed'
    finally:
        manager.close()


def test_startup_preserves_independent_scheduler_work(abandoned):
    app, _, _, limits = abandoned
    with closing(app.connection()) as conn:
        queue = BatchRepository(conn, limits)
        other = replace(item(video='independent', batch='other-batch'),
                        deadline=datetime.now(timezone.utc) + timedelta(hours=1))
        queue.submit_batch(BatchRequest(other.batch_id, (other,)))
        assert queue.claim_next('independent-worker', batch_id=other.batch_id)
    manager = JobManager(app, lambda *args: {}, lambda *args: {})
    try:
        manager.start()
        with closing(app.connection()) as conn:
            queue = BatchRepository(conn, limits)
            assert queue.get_work(other.work_id).status.value == 'running'
            assert queue.resource_usage() == {'cpu': 1}
    finally:
        manager.close()


def test_live_application_owner_cannot_be_recovered_by_second_manager(abandoned):
    app, _, _, _ = abandoned
    owner = JobManager(app, lambda *args: {}, lambda *args: {})
    other = JobManager(app, lambda *args: {}, lambda *args: {})
    try:
        owner.start()
        with pytest.raises(RuntimeError, match='already owned'):
            other.start()
    finally:
        owner.close()


def test_unverified_media_children_keep_lease_reserved(abandoned, monkeypatch):
    from xihevideo_causal_qa.app import ingestion_recovery
    app, _, work, limits = abandoned
    monkeypatch.setattr(ingestion_recovery, 'media_processes_stopped', lambda last_activity: False)
    with closing(app.connection()) as conn, conn:
        payload = conn.execute('SELECT payload FROM scheduler_work WHERE work_id=?', (work.work_id,)).fetchone()[0]
        # Simulate a historical media-stage resource, without spawning a child.
        import json
        value = json.loads(payload)
        value['resources'] = {'ffmpeg': 1}
        conn.execute('UPDATE scheduler_work SET payload=? WHERE work_id=?', (json.dumps(value), work.work_id))
    manager = JobManager(app, lambda *args: {}, lambda *args: {})
    before = scheduler_snapshot(app)
    with pytest.raises(RuntimeError, match='media_termination_unverified'):
        manager.start()
    assert scheduler_snapshot(app) == before
    with closing(app.connection()) as conn:
        assert conn.execute('SELECT status FROM scheduler_work WHERE work_id=?', (work.work_id,)).fetchone()[0] == 'running'
        assert conn.execute('SELECT release_reason FROM scheduler_leases WHERE work_id=?', (work.work_id,)).fetchone()[0] is None
    assert manager._lease is None


def test_mixed_batch_is_rejected_without_mutation(abandoned):
    app, _, work, limits = abandoned
    with closing(app.connection()) as conn:
        queue = BatchRepository(conn, limits)
        other = replace(item(video='foreign', batch='foreign-batch'),
                        deadline=datetime.now(timezone.utc) + timedelta(hours=1))
        queue.submit_batch(BatchRequest(other.batch_id, (other,)))
        with conn:
            conn.execute('INSERT INTO scheduler_batch_items VALUES(?,?)', (work.batch_id, other.work_id))
    before = scheduler_snapshot(app)
    with pytest.raises(RuntimeError, match='mixed_ownership'):
        recover_abandoned_ingestion(app, owns_application=lambda: True)
    assert scheduler_snapshot(app) == before


def test_postgres_requires_prior_executor_termination_proof(abandoned):
    from types import SimpleNamespace
    app, _, _, _ = abandoned
    postgres = SimpleNamespace(connection=app.connection, uses_postgres=True)
    before = scheduler_snapshot(app)
    with pytest.raises(RuntimeError, match='prior_executor_proof_required'):
        recover_abandoned_ingestion(postgres, owns_application=lambda: True)
    assert scheduler_snapshot(app) == before


@pytest.mark.parametrize('existing_cleanup', [False, True])
def test_foreign_expired_lease_and_cleanup_are_unchanged(abandoned, existing_cleanup):
    app, _, _, limits = abandoned
    with closing(app.connection()) as conn:
        queue = BatchRepository(conn, limits)
        other = replace(item(video='foreign', batch='foreign-batch'),
                        deadline=datetime.now(timezone.utc) + timedelta(hours=1))
        queue.submit_batch(BatchRequest(other.batch_id, (other,)))
        claim = queue.claim_next('independent-worker', batch_id=other.batch_id)
        assert claim
        if existing_cleanup:
            queue.begin_cleanup(claim, now=datetime.now(timezone.utc) - timedelta(hours=1))
        with conn:
            conn.execute('UPDATE scheduler_leases SET expires_at=0 WHERE work_id=?', (other.work_id,))
        before = tuple(conn.execute('SELECT * FROM scheduler_work WHERE work_id=?', (other.work_id,)).fetchone())
        leases = [tuple(row) for row in conn.execute('SELECT * FROM scheduler_leases WHERE work_id=?', (other.work_id,))]
        cleanup = [tuple(row) for row in conn.execute('SELECT * FROM scheduler_lease_cleanup WHERE lease_id=?', (claim.leases[0].lease_id,))]
    recover_abandoned_ingestion(app, owns_application=lambda: True)
    with closing(app.connection()) as conn:
        assert tuple(conn.execute('SELECT * FROM scheduler_work WHERE work_id=?', (other.work_id,)).fetchone()) == before
        assert [tuple(row) for row in conn.execute('SELECT * FROM scheduler_leases WHERE work_id=?', (other.work_id,))] == leases
        assert [tuple(row) for row in conn.execute('SELECT * FROM scheduler_lease_cleanup WHERE lease_id=?', (claim.leases[0].lease_id,))] == cleanup


def test_startup_preserves_prior_cancellation_reason_and_is_idempotent(abandoned):
    app, _, work, limits = abandoned
    with closing(app.connection()) as conn:
        BatchRepository(conn, limits).request_cancel(work.batch_id, 'user_requested_stop')
    assert recover_abandoned_ingestion(app, owns_application=lambda: True) == 1
    with closing(app.connection()) as conn:
        assert tuple(conn.execute('SELECT status,reason,cancel_reason FROM scheduler_work WHERE work_id=?',
                                 (work.work_id,)).fetchone()) == ('cancelled', 'user_requested_stop', 'user_requested_stop')
        assert conn.execute('SELECT cancel_reason FROM scheduler_batches WHERE batch_id=?', (work.batch_id,)).fetchone()[0] == 'user_requested_stop'
    before = scheduler_snapshot(app)
    assert recover_abandoned_ingestion(app, owns_application=lambda: True) == 0
    assert scheduler_snapshot(app) == before


def test_media_recovery_requires_later_boot_not_process_name_enumeration(monkeypatch):
    import subprocess
    from xihevideo_causal_qa.app import ingestion_recovery
    if ingestion_recovery.os.name != 'nt':
        pytest.skip('Windows host boot probe')
    commands = []
    def probe(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, '1000', '')
    monkeypatch.setattr(ingestion_recovery.subprocess, 'run', probe)
    assert ingestion_recovery.media_processes_stopped(999)
    assert not ingestion_recovery.media_processes_stopped(1000)
    assert not ingestion_recovery.media_processes_stopped(1001)
    assert all('LastBootUpTime' in command[-1] and 'Win32_Process' not in command[-1] for command in commands)


def test_running_work_without_resource_leases_is_terminalized(abandoned):
    app, _, work, limits = abandoned
    with closing(app.connection()) as conn, conn:
        conn.execute('DELETE FROM scheduler_leases WHERE work_id=?', (work.work_id,))
    assert recover_abandoned_ingestion(app, owns_application=lambda: True) == 1
    with closing(app.connection()) as conn:
        assert BatchRepository(conn, limits).get_work(work.work_id).status.value == 'cancelled'
    assert recover_abandoned_ingestion(app, owns_application=lambda: True) == 0


@pytest.mark.parametrize('latest_field', ['created_at', 'work_expiry', 'lease_expiry'])
@pytest.mark.parametrize('boot', [1999, 2000, 2001])
def test_media_recovery_uses_latest_activity_and_strict_later_boot(abandoned, monkeypatch, latest_field, boot):
    import json
    import subprocess
    from xihevideo_causal_qa.app import ingestion_recovery
    if ingestion_recovery.os.name != 'nt':
        pytest.skip('Windows host boot probe')
    app, _, work, _ = abandoned
    with closing(app.connection()) as conn, conn:
        payload = json.loads(conn.execute('SELECT payload FROM scheduler_work WHERE work_id=?', (work.work_id,)).fetchone()[0])
        payload['resources'] = {'ffmpeg': 1}
        conn.execute('UPDATE scheduler_work SET payload=?,created_at=?,expires_at=? WHERE work_id=?',
                     (json.dumps(payload), 2000 if latest_field == 'created_at' else 1000,
                      2000 if latest_field == 'work_expiry' else 1000, work.work_id))
        conn.execute('UPDATE scheduler_leases SET expires_at=? WHERE work_id=?',
                     (2000 if latest_field == 'lease_expiry' else 1000, work.work_id))
    monkeypatch.setattr(ingestion_recovery.subprocess, 'run',
                        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, str(boot), ''))
    before = scheduler_snapshot(app)
    manager = JobManager(app, lambda *args: {}, lambda *args: {})
    try:
        if boot <= 2000:
            with pytest.raises(RuntimeError, match='media_termination_unverified'):
                manager.start()
            assert scheduler_snapshot(app) == before
            assert manager._lease is None
        else:
            manager.start()
            with closing(app.connection()) as conn:
                assert conn.execute('SELECT status FROM scheduler_work WHERE work_id=?', (work.work_id,)).fetchone()[0] == 'cancelled'
                assert conn.execute('SELECT count(*) FROM scheduler_leases WHERE release_reason IS NULL').fetchone()[0] == 0
            recovered = scheduler_snapshot(app)
            assert recover_abandoned_ingestion(app, owns_application=lambda: True) == 0
            assert scheduler_snapshot(app) == recovered
    finally:
        manager.close()
