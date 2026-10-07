import asyncio
from collections import Counter
from dataclasses import replace
from datetime import timedelta
import time

import pytest

from xihevideo_causal_qa.runtime.errors import ExecutionStatus
from tests.runtime.test_batch_contracts import NOW, api, item, repository, submit


def scheduler(repo, handler, **kwargs):
    from xihevideo_causal_qa.workers.video_worker import VideoWorker, StageHandler
    worker = VideoWorker({stage: StageHandler(handler, retry_safe=True) for stage in
                         ("scan", "segment", "frame", "provider", "index_projection")})
    return api("scheduler").VideoBatchScheduler(repo, worker, clock=lambda: NOW,
                                               poll_interval=.001, **kwargs)


def test_bounded_pool_dag_failure_isolation_and_progress():
    async def scenario():
        repo = repository(max_running=3, max_per_video=2, capacities={"cpu": 3})
        running = 0
        peak = 0
        completed = set()
        calls = Counter()

        async def handler(context):
            nonlocal running, peak
            work = context.item
            assert set(work.dependencies) <= completed
            calls[work.work_id] += 1
            running += 1
            peak = max(peak, running)
            try:
                await asyncio.sleep(.001)
                if work.video_id == "broken":
                    raise MemoryError("injected GPU OOM")
                completed.add(work.work_id)
                return api("checkpoint").StageResult(output_digest=work.work_id)
            finally:
                running -= 1

        works = []
        for i in range(30):
            scan = item(video=f"video-{i}", stage="scan")
            frame = item(video=f"video-{i}", stage="frame", dependencies=(scan.work_id,))
            works.extend((scan, frame))
        broken = item(video="broken")
        blocked = item(video="broken", stage="frame", dependencies=(broken.work_id,))
        works.extend((broken, blocked))
        submit(repo, *works)
        runner = scheduler(repo, handler, max_workers=3)
        result = await asyncio.wait_for(runner.run_batch("batch"), 5)
        assert result.status is ExecutionStatus.FAILED_TERMINAL
        assert result.counts["succeeded"] == 60
        assert repo.get_work(blocked.work_id).reason == "dependency_failed"
        assert 1 < peak <= 3 and running == 0
        assert max(calls.values()) == 1
        assert len(repo.progress("batch")) == 62
        assert repo.resource_usage() == {"cpu": 0}
        assert runner.active_count == 0
    asyncio.run(scenario())


def test_two_schedulers_share_hard_caps_and_terminal_replay(tmp_path):
    async def scenario():
        path = tmp_path / "queue.db"
        limits = dict(max_running=2, max_per_video=2, capacities={"cpu": 2})
        first, second = repository(path, **limits), repository(path, **limits)
        submit(first, *(item(shard=str(i)) for i in range(24)))
        calls = Counter()
        running = peak = 0

        async def handler(context):
            nonlocal running, peak
            calls[context.item.work_id] += 1
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(.002)
            running -= 1
            return api("checkpoint").StageResult(output_digest="done")

        a, b = scheduler(first, handler, max_workers=8), scheduler(second, handler, max_workers=8)
        results = await asyncio.wait_for(asyncio.gather(a.run_batch("batch"), b.run_batch("batch")), 5)
        assert all(result.status is ExecutionStatus.SUCCEEDED for result in results)
        assert peak <= 2 and max(calls.values()) == 1 and len(calls) == 24
        await a.run_batch("batch")
        assert max(calls.values()) == 1
    asyncio.run(scenario())


def test_retry_resume_uses_original_provider_idempotency_port(tmp_path):
    async def scenario():
        repo = repository()
        calls = []
        effects = {}

        class Provider:
            supports_idempotency = True

            async def execute(self, *, idempotency_key, scope, fence, payload):
                calls.append(idempotency_key)
                effects.setdefault(idempotency_key, {"billing": 1, "occurrence": 1, "embedding": 1})
                if len(calls) == 1:
                    raise api("retry").WorkFailure("network_timeout", retryable=True, uncertain=True)
                return "receipt"

        provider = Provider()
        async def handler(context):
            await context.call_tool("extract", provider, {"frames": [1]})
            return api("checkpoint").StageResult(output_digest="done")

        submit(repo, item())
        runner = scheduler(repo, handler)
        runner.clock = lambda: NOW + timedelta(seconds=time.monotonic() - start)
        start = time.monotonic()
        result = await asyncio.wait_for(runner.run_batch("batch"), 4)
        assert result.status is ExecutionStatus.SUCCEEDED
        assert len(calls) == 2 and calls[0] == calls[1]
        assert len(effects) == 1 and next(iter(effects.values()))["billing"] == 1
    asyncio.run(scenario())


def test_missing_handler_or_missing_provider_idempotency_fails_closed():
    async def scenario():
        class UnsafeProvider:
            supports_idempotency = False
            async def execute(self, **kwargs):
                pytest.fail("unsafe provider must not be called")

        async def handler(context):
            await context.call_tool("provider", UnsafeProvider(), {})
        repo = repository()
        submit(repo, item())
        result = await scheduler(repo, handler).run_batch("batch")
        assert result.status is ExecutionStatus.FAILED_TERMINAL
    asyncio.run(scenario())


def test_mixed_resource_stress_exports_durable_rollout_metrics(tmp_path):
    async def scenario():
        from xihevideo_causal_qa.batch.backpressure import QueueDecision, QueueDecisionKind
        limits = dict(max_running=6, max_per_tenant=3, max_per_video=2, queue_capacity=300,
                      capacities={"cpu": 3, "gpu": 2, "io": 2, "ffmpeg": 1, "asr": 2, "vlm": 1})
        repo = repository(tmp_path / "stress.db", **limits)
        resources = tuple(limits["capacities"])
        works = tuple(item(tenant=f"t{i % 3}", video=f"v{i % 6}", shard=f"s{i}",
                           resources={resources[i % len(resources)]: 1}) for i in range(180))
        submit(repo, *works)
        pressure = [True]
        seen = Counter()
        peak = 0
        async def handler(context):
            nonlocal peak
            usage = repo.resource_usage()
            assert all(usage[key] <= value for key, value in limits["capacities"].items())
            peak = max(peak, sum(usage.values()))
            seen[context.item.work_id] += 1
            await asyncio.sleep(.001)
            return api("checkpoint").StageResult(output_digest="done")
        def admission(work):
            if pressure[0] and "gpu" in work.resources:
                return QueueDecision(QueueDecisionKind.DEFER, "disk_high_watermark")
            return QueueDecision(QueueDecisionKind.ADMIT, "ready")
        runner = scheduler(repo, handler, max_workers=6, admission=admission)
        task = asyncio.create_task(runner.run_batch("batch"))
        while len(seen) < 4:
            await asyncio.sleep(.001)
        pressure[0] = False
        result = await asyncio.wait_for(task, 15)
        assert result.counts == {"succeeded": 180}
        assert 2 <= peak <= 6 and max(seen.values()) == 1
        report = repo.operational_report("batch", now=NOW)
        assert report["success_rate"] == 1.0
        assert report["attempts"] == 180
        assert report["queue_wait_ms"]["count"] == 180
        assert report["tenant_dispatches"] == {"t0": 60, "t1": 60, "t2": 60}
        assert all(value == 0 for value in report["resource_utilization"].values())
        assert runner.metrics().counters["scheduler.defer.disk_high_watermark"] > 0
    asyncio.run(scenario())


def test_scheduler_local_queue_wraps_durable_repository():
    repo = repository()
    queue = api("queue").DurableWorkQueue(repo)
    queue.submit_batch(api().BatchRequest("batch", (item(),)), now=NOW)
    assert queue.depth == 1
    assert queue.claim_next("owner", now=NOW).item == item()


def test_scheduler_hook_fault_preserves_queued_work_and_drains_own_children():
    async def scenario():
        repo = repository(max_running=1)
        works = (item(shard="one"), item(shard="two"))
        submit(repo, *works)
        entered = []
        async def handler(context):
            entered.append(context.item.work_id)
            try:
                await asyncio.Event().wait()
            finally:
                entered.remove(context.item.work_id)
        def broken_hook(event):
            raise OSError("ledger unavailable")
        runner = scheduler(repo, handler, max_workers=1, event_hook=broken_hook)
        with pytest.raises(OSError, match="ledger unavailable"):
            await asyncio.wait_for(runner.run_batch("batch"), 2)
        assert not entered and runner.active_count == 0
        statuses = [repo.get_work(work.work_id).status for work in works]
        assert ExecutionStatus.PENDING in statuses
        assert ExecutionStatus.CANCELLED not in statuses
        assert repo.resource_usage()["cpu"] == 0
        assert repo.pending_events()
    asyncio.run(scenario())
