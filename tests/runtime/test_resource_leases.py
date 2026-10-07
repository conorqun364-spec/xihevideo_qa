from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from threading import Barrier

import pytest

from xihevideo_causal_qa.runtime.errors import ContractError, ExecutionStatus
from tests.runtime.test_batch_contracts import NOW, api, item, repository, submit


def confirm_stopped_resources(repo, *, now):
    """Test resource manager: the simulated process was terminated externally."""
    class TerminatedProcessAuthority:
        def confirm_revocation(self, lease):
            assert not repo.connection.in_transaction
            return api("lease").RevocationConfirmation(
                lease.lease_id, lease.owner, lease.fence, "test-process-manager", "process-exit-receipt", now)
    for reservation in repo.cleanup_reservations():
        assert repo.confirm_lease_revocation(reservation.lease, authority=TerminatedProcessAuthority(), now=now)


def test_two_connections_cannot_overclaim_global_or_resource_capacity(tmp_path):
    path = tmp_path / "queue.db"
    first = repository(path, max_running=2, capacities={"cpu": 1})
    second = repository(path, max_running=2, capacities={"cpu": 1})
    submit(first, item(shard="one"), item(shard="two"))
    barrier = Barrier(2)

    def claim(repo, owner):
        barrier.wait()
        return repo.claim_next(owner, now=NOW)

    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(claim, first, "a"), pool.submit(claim, second, "b")]
        claims = [future.result() for future in futures]
    assert sum(claim is not None for claim in claims) == 1
    assert first.resource_usage() == {"cpu": 1}


@pytest.mark.parametrize("resource", ["gpu", "cpu", "io", "ffmpeg", "asr", "vlm"])
def test_resource_leases_owner_fence_heartbeat_and_repeated_release(resource):
    repo = repository(capacities={resource: 1})
    pool = api("resource_pool").ResourcePool(repo)
    request = api("lease").LeaseRequest(owner="a", capacity=1, deadline=NOW + timedelta(seconds=20))
    lease = pool.acquire_lease(resource, request, now=NOW)
    assert lease is not None
    assert pool.acquire_lease(resource, replace(request, owner="b"), now=NOW) is None
    with pytest.raises(ContractError):
        pool.heartbeat_lease(replace(lease, owner="b"), now=NOW)
    renewed = pool.heartbeat_lease(lease, now=NOW + timedelta(seconds=1))
    assert renewed.expires_at <= request.deadline
    pool.release_lease(lease, "done", now=NOW + timedelta(seconds=2))
    pool.release_lease(lease, "done", now=NOW + timedelta(seconds=2))
    assert repo.resource_usage()[resource] == 0


def test_expired_worker_cannot_checkpoint_complete_or_renew_new_attempt():
    repo = repository(lease_seconds=2)
    work = item()
    submit(repo, work)
    stale = repo.claim_next("old", now=NOW)
    recovered = repo.reclaim_expired_leases(now=NOW + timedelta(seconds=3))
    assert recovered
    assert repo.claim_next("new", now=NOW + timedelta(seconds=3)) is None
    confirm_stopped_resources(repo, now=NOW + timedelta(seconds=3))
    fresh = repo.claim_next("new", now=NOW + timedelta(seconds=3))
    assert fresh.fence > stale.fence
    for operation in (
        lambda: repo.heartbeat(stale, now=NOW + timedelta(seconds=3)),
        lambda: repo.complete(stale, api("checkpoint").StageResult(output_digest="x"), now=NOW + timedelta(seconds=3)),
        lambda: repo.checkpoint_stage(stale, {"cursor": 2}, now=NOW + timedelta(seconds=3)),
    ):
        with pytest.raises(ContractError):
            operation()
    assert repo.get_work(work.work_id).attempt == 2
    assert repo.resource_usage() == {"cpu": 1}


def test_deadline_and_unsafe_crash_do_not_silently_retry():
    repo = repository(lease_seconds=1)
    work = item(retry_safe=False)
    submit(repo, work)
    repo.claim_next("dead", now=NOW)
    repo.reclaim_expired_leases(now=NOW + timedelta(seconds=2))
    confirm_stopped_resources(repo, now=NOW + timedelta(seconds=2))
    assert repo.get_work(work.work_id).status is ExecutionStatus.ORPHANED
    assert repo.get_work(work.work_id).reason == "manual_reconcile"
    assert repo.claim_next("new", now=NOW + timedelta(seconds=2)) is None
    deadline_work = item(batch="deadline", deadline=NOW + timedelta(seconds=1), shard="deadline")
    submit(repo, deadline_work)
    assert repo.claim_next("new", now=NOW + timedelta(seconds=2)) is None
    assert repo.get_work(deadline_work.work_id).status is ExecutionStatus.DEADLINE_EXCEEDED


def test_mismatching_shared_limits_and_nested_transactions_are_rejected(tmp_path):
    path = tmp_path / "queue.db"
    repo = repository(path)
    with pytest.raises(ContractError):
        repository(path, max_running=9)
    repo.connection.execute("BEGIN")
    with pytest.raises(ContractError):
        submit(repo, item())
    assert repo.connection.in_transaction
    repo.connection.rollback()


def test_forged_claim_cannot_skip_original_attempt_budget():
    repo = repository()
    submit(repo, item(max_attempts=1))
    claim = repo.claim_next("owner", now=NOW)
    with pytest.raises(ContractError):
        repo.fail(replace(claim, attempt=0), api("retry").WorkFailure("retry", retryable=True), now=NOW)


def test_heartbeat_keeps_claim_alive_and_deadline_bounds_every_lease():
    repo = repository(lease_seconds=2)
    work = item(deadline=NOW + timedelta(seconds=4))
    submit(repo, work)
    claim = repo.claim_next("owner", now=NOW)
    refreshed = repo.heartbeat(claim, now=NOW + timedelta(seconds=1))
    assert all(lease.heartbeat_at == NOW + timedelta(seconds=1) for lease in refreshed.leases)
    assert not repo.reclaim_expired_leases(now=NOW + timedelta(seconds=2))
    refreshed = repo.heartbeat(claim, now=NOW + timedelta(seconds=2))
    assert all(lease.expires_at == work.deadline for lease in refreshed.leases)


def test_expired_or_quarantined_owner_requires_authoritative_revocation(tmp_path):
    path = tmp_path / "revocation.db"
    repo = repository(path, lease_seconds=1, capacities={"cpu": 1})
    submit(repo, item())
    submit(repo, item(batch="next", video="next"))
    old = repo.claim_next("old", now=NOW, batch_id="batch")
    repo.quarantine(old, now=NOW)
    repo.connection.close()
    repo = repository(path, lease_seconds=1, capacities={"cpu": 1})
    later = NOW + timedelta(seconds=20)
    repo.reclaim_expired_leases(now=later)
    assert repo.resource_usage() == {"cpu": 1}
    assert repo.claim_next("new", now=later, batch_id="next") is None
    class Unconfirmed:
        def confirm_revocation(self, lease):
            return None
    assert not repo.confirm_lease_revocation(old.leases[0], authority=Unconfirmed(), now=later)
    assert repo.resource_usage() == {"cpu": 1}
    class Confirmed:
        def confirm_revocation(self, lease):
            return api("lease").RevocationConfirmation(
                lease.lease_id, lease.owner, lease.fence, "test-resource-manager", "terminated:process-1", later)
    assert repo.confirm_lease_revocation(old.leases[0], authority=Confirmed(), now=later)
    assert repo.resource_usage() == {"cpu": 0}
    assert repo.claim_next("new", now=later, batch_id="next") is not None


def test_expiry_alone_does_not_free_running_or_standalone_resources():
    repo = repository(lease_seconds=1, capacities={"cpu": 1, "gpu": 1})
    submit(repo, item())
    claim = repo.claim_next("old", now=NOW)
    lease = api("resource_pool").ResourcePool(repo).acquire_lease("gpu", api("lease").LeaseRequest(
        owner="provider", capacity=1, deadline=NOW + timedelta(seconds=4)), now=NOW)
    later = NOW + timedelta(seconds=5)
    repo.reclaim_expired_leases(now=later)
    assert repo.resource_usage() == {"cpu": 1, "gpu": 1}
    with pytest.raises(ContractError):
        repo.complete(claim, api("checkpoint").StageResult(output_digest="stale"), now=later)
    assert lease is not None


def test_revocation_receipt_must_bind_exact_lease_owner_fence_and_time():
    repo = repository(lease_seconds=1, capacities={"cpu": 1})
    submit(repo, item())
    old = repo.claim_next("owner", now=NOW)
    later = NOW + timedelta(seconds=3)
    repo.reclaim_expired_leases(now=later)
    for change in (dict(owner="other"), dict(fence=old.fence + 1),
                   dict(lease_id="other"), dict(confirmed_at=NOW)):
        class WrongReceipt:
            def confirm_revocation(self, lease):
                proof = api("lease").RevocationConfirmation(
                    lease.lease_id, lease.owner, lease.fence, "manager", "exit", later)
                return replace(proof, **change)
        with pytest.raises(ContractError):
            repo.confirm_lease_revocation(old.leases[0], authority=WrongReceipt(), now=later)
        assert repo.resource_usage()["cpu"] == 1
    confirm_stopped_resources(repo, now=later)
    new = repo.claim_next("new", now=later)
    assert new is not None and new.fence > old.fence
    assert repo.confirm_lease_revocation(old.leases[0], authority=WrongReceipt(), now=later)
    assert repo.resource_usage()["cpu"] == 1


def test_revocation_of_all_resources_required_before_retry():
    repo = repository(lease_seconds=1, capacities={"cpu": 1, "gpu": 1})
    submit(repo, item(resources={"cpu": 1, "gpu": 1}))
    old = repo.claim_next("owner", now=NOW)
    later = NOW + timedelta(seconds=3)
    repo.reclaim_expired_leases(now=later)
    class Authority:
        def confirm_revocation(self, lease):
            return api("lease").RevocationConfirmation(lease.lease_id, lease.owner, lease.fence, "manager", "exit", later)
    repo.confirm_lease_revocation(old.leases[0], authority=Authority(), now=later)
    assert repo.get_work(old.item.work_id).status is ExecutionStatus.RUNNING
    assert repo.claim_next("new", now=later) is None
    repo.confirm_lease_revocation(old.leases[1], authority=Authority(), now=later)
    assert repo.claim_next("new", now=later).attempt == 2


@pytest.mark.parametrize("limit", ["max_running", "max_per_tenant", "max_per_video", "max_per_shard"])
def test_quarantined_work_keeps_hierarchical_slot_until_revoked(limit):
    repo = repository(capacities={"cpu": 1, "gpu": 1}, **{limit: 1})
    first = item(stage="scan", resources={"cpu": 1})
    submit(repo, first)
    old = repo.claim_next("owner", now=NOW)
    repo.quarantine(old, now=NOW)
    submit(repo, item(batch="other", stage="frame", resources={"gpu": 1}))
    assert repo.claim_next("new", now=NOW, batch_id="other") is None
    confirm_stopped_resources(repo, now=NOW)
    assert repo.claim_next("new", now=NOW, batch_id="other") is not None


def test_owner_can_acknowledge_completed_cancellation_after_deadline():
    repo = repository(lease_seconds=1)
    work = item(deadline=NOW + timedelta(seconds=1))
    submit(repo, work)
    claim = repo.claim_next("owner", now=NOW)
    repo.request_cancel("batch", now=NOW)
    later = NOW + timedelta(seconds=3)
    repo.reclaim_expired_leases(now=later)
    with pytest.raises(ContractError):
        repo.finish_cancel(replace(claim, owner="wrong"), now=later)
    assert repo.resource_usage()["cpu"] == 1
    repo.finish_cancel(claim, now=later)
    assert repo.get_batch("batch").status is ExecutionStatus.CANCELLED
    assert repo.resource_usage()["cpu"] == 0


def test_revocation_receipt_uses_time_after_external_confirmation(monkeypatch):
    repo = repository(lease_seconds=1)
    submit(repo, item())
    claim = repo.claim_next("owner", now=NOW)
    before = NOW + timedelta(seconds=3)
    after = before + timedelta(milliseconds=50)
    repo.reclaim_expired_leases(now=before)
    clock = [before]
    monkeypatch.setattr(api("repository"), "utcnow", lambda: clock[0])
    class Authority:
        def confirm_revocation(self, lease):
            clock[0] = after
            return api("lease").RevocationConfirmation(
                lease.lease_id, lease.owner, lease.fence, "manager", "process-exit", after)
    assert repo.confirm_lease_revocation(claim.leases[0], authority=Authority())
    assert repo.resource_usage()["cpu"] == 0
