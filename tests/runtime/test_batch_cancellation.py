import asyncio
from datetime import timedelta

import pytest

from xihevideo_causal_qa.runtime.errors import ExecutionStatus
from tests.runtime.test_batch_contracts import NOW, api, item, repository, submit
from tests.runtime.test_batch_scheduler import scheduler


@pytest.mark.parametrize("cancel_runner", [False, True])
def test_cancellation_awaits_children_before_releasing_capacity(cancel_runner):
    async def scenario():
        repo = repository()
        started = asyncio.Event()
        cleaned = asyncio.Event()
        release = asyncio.Event()

        async def child():
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await release.wait()
                assert repo.resource_usage()["cpu"] == 1
                cleaned.set()

        async def handler(context):
            context.spawn(child())
            await asyncio.Event().wait()

        submit(repo, item(), item(shard="queued"))
        runner = scheduler(repo, handler, max_workers=1)
        running = asyncio.create_task(runner.run_batch("batch"))
        await started.wait()
        if cancel_runner:
            running.cancel()
            cancelled = running
        else:
            cancelled = asyncio.create_task(runner.cancel_batch("batch", "user_cancel"))
        await asyncio.sleep(.01)
        assert not cancelled.done() and not cleaned.is_set()
        release.set()
        if cancel_runner:
            with pytest.raises(asyncio.CancelledError):
                await cancelled
        else:
            await asyncio.wait_for(cancelled, 2)
            await running
        assert cleaned.is_set() and repo.resource_usage()["cpu"] == 0
        assert repo.get_batch("batch").status is ExecutionStatus.CANCELLED
        assert runner.active_count == 0
    asyncio.run(scenario())


def test_real_deadline_aborts_child_and_marks_deadline_exceeded():
    async def scenario():
        from xihevideo_causal_qa.batch.repository import utcnow
        now = utcnow()
        repo = repository(lease_seconds=1)
        work = item(deadline=now + timedelta(seconds=10))
        repo.submit_batch(api().BatchRequest("batch", (work,)), now=now)
        cleaned = []
        started = asyncio.Event()
        clock_value = [now]
        async def handler(context):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaned.append(True)
        runner = scheduler(repo, handler)
        runner.clock = lambda: clock_value[0]
        running = asyncio.create_task(runner.run_batch("batch"))
        await asyncio.wait_for(started.wait(), 2)
        clock_value[0] = work.deadline
        result = await asyncio.wait_for(running, 2)
        assert result.counts["deadline_exceeded"] == 1
        assert cleaned and repo.resource_usage()["cpu"] == 0
    asyncio.run(scenario())


def test_other_scheduler_cancellation_is_observed_before_heartbeat(tmp_path):
    async def scenario():
        path = tmp_path / "queue.db"
        repo, other = repository(path), repository(path)
        started = asyncio.Event()
        async def handler(context):
            started.set()
            await asyncio.Event().wait()
        submit(repo, item())
        runner = scheduler(repo, handler)
        running = asyncio.create_task(runner.run_batch("batch"))
        await started.wait()
        other.request_cancel("batch")
        await asyncio.wait_for(running, 1)
        assert repo.resource_usage()["cpu"] == 0
    asyncio.run(scenario())


def test_cleanup_failure_quarantines_lease_until_supervisor_confirms_revocation():
    async def scenario():
        repo = repository(lease_seconds=1)
        started = asyncio.Event()
        async def handler(context):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                raise OSError("provider abort unconfirmed")
        submit(repo, item())
        runner = scheduler(repo, handler)
        running = asyncio.create_task(runner.run_batch("batch"))
        await started.wait()
        result = await runner.cancel_batch("batch")
        await running
        assert result.status is ExecutionStatus.ORPHANED
        assert repo.resource_usage()["cpu"] == 1
        assert repo.get_work(item().work_id).reason == "cleanup_failed"
        repo.reclaim_expired_leases(now=NOW + timedelta(seconds=2))
        assert repo.resource_usage()["cpu"] == 1
        from tests.runtime.test_resource_leases import confirm_stopped_resources
        confirm_stopped_resources(repo, now=NOW + timedelta(seconds=2))
        assert repo.resource_usage()["cpu"] == 0
    asyncio.run(scenario())


def test_child_failure_cancels_siblings_and_stage_without_deadlock():
    async def scenario():
        repo = repository()
        cleaned = []
        async def failed():
            await asyncio.sleep(.01)
            raise ValueError("child failed")
        async def sibling():
            try:
                await asyncio.Event().wait()
            finally:
                cleaned.append(True)
        async def handler(context):
            context.spawn(sibling())
            context.spawn(failed())
            await asyncio.Event().wait()
        submit(repo, item())
        result = await asyncio.wait_for(scheduler(repo, handler).run_batch("batch"), 2)
        assert result.status is ExecutionStatus.FAILED_TERMINAL
        assert cleaned and repo.resource_usage()["cpu"] == 0
    asyncio.run(scenario())


def test_runtime_deadline_and_budget_are_not_reset_on_retry():
    async def scenario():
        from xihevideo_causal_qa.runtime.cancellation import CancellationToken
        repo = repository()
        token = CancellationToken(run_id="run", deadline=NOW + timedelta(seconds=30),
                                  budget={"tool_calls": 1, "tokens": 10}, created_at=NOW)
        calls = []
        class Port:
            supports_idempotency = True
            async def execute(self, **kwargs):
                calls.append(kwargs["idempotency_key"])
                raise api("retry").WorkFailure("retryable", retryable=True)
        async def handler(context):
            await context.call_tool("provider", Port(), {})
        submit(repo, item())
        runner = scheduler(repo, handler, token_for=lambda work: token)
        current = [NOW]
        runner.clock = lambda: current[0]
        task = asyncio.create_task(runner.run_batch("batch"))
        while not calls:
            await asyncio.sleep(.001)
        current[0] = NOW + timedelta(seconds=2)
        result = await asyncio.wait_for(task, 2)
        assert result.status is ExecutionStatus.FAILED_TERMINAL
        assert len(calls) == 1 and token.budget_remaining["tool_calls"] == 0
    asyncio.run(scenario())


def test_one_worker_self_cancellation_does_not_cancel_other_videos():
    async def scenario():
        repo = repository(max_running=1)
        works = (item(video="one"), item(video="two"))
        submit(repo, *works)
        calls = []
        async def handler(context):
            calls.append(context.item.work_id)
            if len(calls) == 1:
                raise asyncio.CancelledError()
            return api("checkpoint").StageResult(output_digest="done")
        result = await scheduler(repo, handler).run_batch("batch")
        assert result.status is ExecutionStatus.FAILED_TERMINAL
        assert result.counts == {"cancelled": 1, "succeeded": 1}
        assert len(calls) == 2 and repo.resource_usage()["cpu"] == 0
    asyncio.run(scenario())


@pytest.mark.parametrize("termination", ["cancel", "deadline"])
def test_live_cleanup_holds_capacity_across_expiry_and_another_scheduler(tmp_path, termination):
    async def scenario():
        path = tmp_path / "cleanup.db"
        limits = dict(lease_seconds=1, capacities={"cpu": 1})
        repo, other = repository(path, **limits), repository(path, **limits)
        started, cleaning, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
        now = [NOW]
        work = item(deadline=NOW + timedelta(seconds=2))
        submit(repo, work)
        submit(other, item(batch="other", video="other"))
        claims = []
        async def handler(context):
            claims.append(context.claim)
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaning.set()
                await release.wait()
        runner = scheduler(repo, handler, max_workers=1)
        runner.clock = lambda: now[0]
        run = asyncio.create_task(runner.run_batch("batch"))
        await started.wait()
        if termination == "cancel":
            repo.request_cancel("batch", "user_cancel", now=now[0])
        else:
            now[0] = work.deadline
        await asyncio.wait_for(cleaning.wait(), 2)
        now[0] = NOW + timedelta(seconds=10)
        try:
            assert other.claim_next("another-scheduler", now=now[0], batch_id="other") is None
            assert repo.resource_usage() == {"cpu": 1}
            assert repo.get_batch("batch").status is ExecutionStatus.RUNNING
            assert not run.done()
            for _ in range(100):
                reservations = other.cleanup_reservations()
                if reservations and reservations[0].heartbeat_at == now[0]:
                    break
                await asyncio.sleep(.001)
            assert reservations[0].heartbeat_at == now[0]
            assert repo.get_work(work.work_id).item.deadline == work.deadline
            assert claims[0].leases[0].deadline == work.deadline
            assert other.claim_next("another-scheduler", now=now[0], batch_id="other") is None
        finally:
            release.set()
            await asyncio.wait_for(run, 2)
        expected = "cancelled" if termination == "cancel" else "deadline_exceeded"
        assert repo.get_batch("batch").counts == {expected: 1}
        assert repo.resource_usage() == {"cpu": 0}
        assert other.claim_next("another-scheduler", now=now[0], batch_id="other") is not None
    asyncio.run(scenario())


def test_cleanup_heartbeat_storage_failure_still_awaits_finalizer():
    async def scenario():
        repo = repository()
        started, cleaning, release, done = (asyncio.Event() for _ in range(4))
        async def handler(context):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cleaning.set()
                await release.wait()
                done.set()
        submit(repo, item())
        runner = scheduler(repo, handler)
        run = asyncio.create_task(runner.run_batch("batch"))
        await started.wait()
        heartbeat = repo.heartbeat_cleanup
        calls = []
        def transient_failure(*args, **kwargs):
            calls.append(True)
            if len(calls) == 1:
                raise OSError("temporary heartbeat storage outage")
            return heartbeat(*args, **kwargs)
        repo.heartbeat_cleanup = transient_failure
        cancel = asyncio.create_task(runner.cancel_batch("batch"))
        await cleaning.wait()
        while not calls:
            await asyncio.sleep(.001)
        await asyncio.sleep(.005)
        try:
            assert not done.is_set() and not cancel.done()
            assert repo.resource_usage()["cpu"] == 1
        finally:
            release.set()
            await asyncio.wait_for(cancel, 2)
            await run
        assert done.is_set()
    asyncio.run(scenario())
