"""Recover only this single-process application's abandoned ingestion work."""
from contextlib import closing
from datetime import datetime, timezone
import json
import os
import subprocess
from pathlib import Path

from xihevideo_causal_qa.batch.contracts import SchedulerLimits
from xihevideo_causal_qa.batch.lease import RevocationConfirmation
from xihevideo_causal_qa.batch.repository import BatchRepository, decode_work
from xihevideo_causal_qa.runtime.errors import ExecutionStatus


def media_processes_stopped(last_activity):
    """Legacy launches lack process receipts: only a later host boot is proof.

    Process-name enumeration cannot establish termination of renamed binaries.
    Unknown or same-boot media reservations must remain reserved.
    """
    if os.name == 'nt':
        command = ['powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
                   "([DateTimeOffset](Get-CimInstance Win32_OperatingSystem -ErrorAction Stop).LastBootUpTime).ToUnixTimeSeconds()"]
    try:
        if os.name == 'nt':
            result = subprocess.run(command, capture_output=True, text=True, timeout=10,
                                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            if result.returncode:
                return False
            boot = int(result.stdout.strip())
        else:
            boot = next(int(line.split()[1]) for line in Path('/proc/stat').read_text().splitlines()
                        if line.startswith('btime '))
        return 0 < last_activity < boot <= datetime.now(timezone.utc).timestamp()
    except (OSError, ValueError, StopIteration, subprocess.SubprocessError):
        return False


def _is_application_work(work, job_id, video_id):
    return (work.batch_id == 'ingest-' + job_id and work.video_id == video_id
            and work.scope.tenant_id == 'local' and work.scope.organization_id == 'local'
            and 'application:ingestion:v1' in work.scope.provenance
            and work.stage_version == 'application-v1'
            and work.stage in {'preprocessing', 'captions', 'transcription', 'indexing'})


def _validate_batch(connection, batch_id, job_id, video_id):
    rows = connection.execute(
        'SELECT w.work_id,w.payload FROM scheduler_work w '
        'JOIN scheduler_batch_items b USING(work_id) WHERE b.batch_id=?', (batch_id,)).fetchall()
    for work_id, payload in rows:
        if (not _is_application_work(decode_work(payload), job_id, video_id)
                or connection.execute('SELECT 1 FROM scheduler_batch_items WHERE work_id=? AND batch_id<>?',
                                      (work_id, batch_id)).fetchone()):
            raise RuntimeError('ingestion_recovery_mixed_ownership')


def recover_abandoned_ingestion(repository, *, owns_application):
    """Call before workers start, while holding the exclusive application lock.

    A local SQLite file lock proves the prior application executor exited.
    PostgreSQL advisory ownership cannot prove prior-host termination, so that
    backend fails closed when recovery is required. Historical media children
    require a later host reboot. Lease age alone is never termination proof.
    """
    if not owns_application():
        raise RuntimeError('ingestion_recovery_requires_exclusive_owner')
    with closing(repository.connection()) as connection:
        rows = connection.execute(
            "SELECT DISTINCT w.work_id,w.payload,j.id,j.video_id FROM scheduler_work w "
            "JOIN scheduler_batch_items b ON b.work_id=w.work_id "
            "JOIN app_jobs j ON b.batch_id='ingest-' || j.id "
            "WHERE j.kind='analysis' AND (w.status IN ('pending','running','failed_retryable') "
            "OR EXISTS (SELECT 1 FROM scheduler_leases l WHERE l.work_id=w.work_id "
            "AND l.release_reason IS NULL))").fetchall()
        owned, batches = set(), {}
        needs_media_check = False
        for work_id, payload, job_id, video_id in rows:
            work = decode_work(payload)
            if not _is_application_work(work, job_id, video_id):
                continue
            owned.add(work_id)
            batches[work.batch_id] = (job_id, video_id)
            needs_media_check |= 'ffmpeg' in work.resources
        if not owned:
            return 0
        if repository.uses_postgres:
            raise RuntimeError('ingestion_recovery_prior_executor_proof_required')
        for batch_id, (job_id, video_id) in batches.items():
            _validate_batch(connection, batch_id, job_id, video_id)
        if needs_media_check:
            activity = []
            for work_id in owned:
                row = connection.execute('SELECT created_at,expires_at FROM scheduler_work WHERE work_id=?', (work_id,)).fetchone()
                activity.extend(value for value in row if value is not None)
                activity.extend(row[0] for row in connection.execute(
                    'SELECT expires_at FROM scheduler_leases WHERE work_id=?', (work_id,)))
            if not activity or not media_processes_stopped(max(activity)):
                raise RuntimeError('ingestion_recovery_media_termination_unverified')
        if not owns_application():
            raise RuntimeError('ingestion_recovery_owner_lost')
        config = connection.execute('SELECT payload FROM scheduler_config WHERE singleton=1').fetchone()
        queue = BatchRepository(connection, SchedulerLimits(**json.loads(config[0])))

        class StoppedApplication:
            def confirm_revocation(self, lease):
                if lease.work_id not in owned or not owns_application():
                    return None
                return RevocationConfirmation(lease.lease_id, lease.owner, lease.fence,
                    'exclusive-application-startup',
                    'application-lock-and-later-host-boot' if needs_media_check else 'application-lock',
                    datetime.now(timezone.utc))

        authority = StoppedApplication()
        now = datetime.now(timezone.utc)
        with queue.transaction():
            if not owns_application():
                raise RuntimeError('ingestion_recovery_owner_lost')
            for batch_id, (job_id, video_id) in batches.items():
                _validate_batch(connection, batch_id, job_id, video_id)
                connection.execute(
                    "UPDATE scheduler_batches SET cancel_reason=coalesce(nullif(cancel_reason,''),?) WHERE batch_id=?",
                    ('application_restarted', batch_id))
            for work_id in sorted(owned):
                row = connection.execute('SELECT * FROM scheduler_work WHERE work_id=?', (work_id,)).fetchone()
                batch_id = decode_work(row['payload']).batch_id
                reason = row['cancel_reason'] or connection.execute(
                    'SELECT cancel_reason FROM scheduler_batches WHERE batch_id=?', (batch_id,)).fetchone()[0]
                connection.execute(
                    "UPDATE scheduler_work SET cancel_reason=?,version=version+1 WHERE work_id=? "
                    "AND status IN ('pending','running','failed_retryable')", (reason, work_id))
                connection.execute(
                    "UPDATE scheduler_work SET status='cancelled',reason=? WHERE work_id=? "
                    "AND status IN ('pending','failed_retryable')", (reason, work_id))
                # Reserve only verified application leases, including old fences.
                connection.execute(
                    "INSERT OR IGNORE INTO scheduler_lease_cleanup(lease_id,state,started_at,heartbeat_at) "
                    "SELECT lease_id,'revocation_pending',?,? FROM scheduler_leases "
                    "WHERE work_id=? AND release_reason IS NULL", (now.timestamp(), now.timestamp(), work_id))
        for reservation in queue.cleanup_reservations():
            if reservation.lease.work_id in owned:
                if not queue.confirm_lease_revocation(reservation.lease, authority=authority):
                    raise RuntimeError('ingestion_recovery_owner_lost')
        # Historical damaged claims can be running even without lease rows.
        for work_id in sorted(owned):
            row = connection.execute('SELECT * FROM scheduler_work WHERE work_id=?', (work_id,)).fetchone()
            if row['status'] == 'running':
                if not owns_application():
                    raise RuntimeError('ingestion_recovery_owner_lost')
                if connection.execute('SELECT 1 FROM scheduler_leases WHERE work_id=? AND release_reason IS NULL',
                                      (work_id,)).fetchone():
                    raise RuntimeError('ingestion_recovery_unreleased_lease')
                queue.acknowledge_termination(queue._claim_from_row(row), ExecutionStatus.CANCELLED, row['cancel_reason'])
        return len(owned)
