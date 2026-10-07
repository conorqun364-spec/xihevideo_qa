from __future__ import annotations

import asyncio
from uuid import uuid4

from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode, ExecutionStatus as Status
from xihevideo_causal_qa.runtime.telemetry import RuntimeTelemetry
from xihevideo_causal_qa.workers.video_worker import WorkContext
from .backpressure import QueueDecisionKind
from .contracts import ACTIVE, require
from .repository import utcnow
from .queue import DurableWorkQueue
from .retry import WorkFailure


class VideoBatchScheduler:
    def __init__(self, repository, worker, *, owner=None, max_workers=4, poll_interval=.05,
                 clock=utcnow, admission=None, publication_port=None, event_hook=None,
                 token_for=None, telemetry=None):
        require(isinstance(max_workers, int) and max_workers > 0 and poll_interval > 0, "invalid worker limits")
        self.repository = repository
        self.queue = DurableWorkQueue(repository)
        self.worker = worker
        self.owner = owner or "scheduler-" + uuid4().hex
        self.max_workers = min(max_workers, repository.limits.max_running)
        self.poll_interval = poll_interval
        self.clock = clock
        self.admission = admission
        self.publication_port = publication_port
        self.event_hook = event_hook
        self.token_for = token_for
        self.telemetry = telemetry or RuntimeTelemetry(clock=clock)
        self._active = {}
        self._running_batches = set()
        self._stopping_batches = set()

    @property
    def active_count(self):
        return len(self._active)

    def submit_batch(self, request):
        return self.queue.submit_batch(request, now=self.clock())

    def resume_batch(self, batch_id):
        return self.repository.resume_batch(batch_id, now=self.clock())

    def _admit(self, work):
        if self.admission is None:
            return True
        decision = self.admission(work)
        admitted = decision.kind is QueueDecisionKind.ADMIT
        if not admitted:
            self.telemetry.increment("scheduler.defer." + decision.reason)
        return admitted

    def schedule_next(self, now=None, *, batch_id=None):
        now = now or self.clock()
        self._reap()
        claims = []
        while len(self._active) < self.max_workers:
            claim = self.queue.claim_next(self.owner, now=now, batch_id=batch_id,
                                          admission=self._admit if self.admission else None)
            if claim is None:
                break
            task = asyncio.create_task(self._execute(claim), name=claim.attempt_id)
            self._active[claim.item.work_id] = (claim, task)
            claims.append(claim)
        return claims

    def _reap(self):
        for work_id, (_, task) in tuple(self._active.items()):
            if task.done():
                del self._active[work_id]
                task.result()

    async def _stop_child(self, claim, child):
        if child.done():
            if not child.cancelled():
                error = child.exception()
                if isinstance(error, WorkFailure) and error.reason == "cleanup_failed":
                    raise error
            return
        try:
            self.repository.begin_cleanup(claim, now=self.clock())
        except ContractError as exc:
            if exc.code is not ErrorCode.CAS_CONFLICT:
                raise
        if not child.cancelling():
            child.cancel()
        interval = min(self.poll_interval, self.repository.limits.lease_seconds / 3)
        while not child.done():
            try:
                await asyncio.wait({child}, timeout=interval)
            except asyncio.CancelledError:
                # Repeated parent cancellation must not interrupt child finalizers.
                continue
            if not child.done():
                try:
                    self.repository.heartbeat_cleanup(claim, now=self.clock())
                except ContractError as exc:
                    if exc.code is not ErrorCode.CAS_CONFLICT:
                        self.telemetry.increment("scheduler.cleanup_heartbeat_failed")
                except Exception:
                    # The durable reservation cannot expire into free capacity.
                    # Keep draining even if liveness storage is unavailable.
                    self.telemetry.increment("scheduler.cleanup_heartbeat_failed")
        try:
            child.result()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            raise WorkFailure("cleanup_failed", uncertain=True) from exc

    async def _execute(self, claim):
        child = None
        try:
            token = self.token_for(claim.item) if self.token_for is not None else None
            context = WorkContext(self.repository, claim, clock=self.clock, token=token)
            child = asyncio.create_task(self.worker.execute(context))
            heartbeat_at = self.clock()
            interval = min(self.poll_interval, self.repository.limits.lease_seconds / 3)
            while not child.done():
                await asyncio.wait({child}, timeout=interval)
                context.raise_child_failure()
                now = self.clock()
                if claim.item.batch_id in self._stopping_batches:
                    await self._stop_child(claim, child)
                    self.repository.begin_cleanup(claim, now=self.clock())
                    self.repository.finish_cleanup(claim, WorkFailure("scheduler_interrupted", retryable=True, uncertain=True), now=self.clock())
                    return
                if self.repository.is_cancel_requested(claim):
                    await self._stop_child(claim, child)
                    self.repository.acknowledge_termination(claim, Status.CANCELLED, "cancelled", now=self.clock())
                    return
                if now >= claim.item.deadline:
                    await self._stop_child(claim, child)
                    self.repository.acknowledge_termination(claim, Status.DEADLINE_EXCEEDED, "deadline_exceeded", now=self.clock())
                    return
                if self.repository.revocation_requested(claim):
                    await self._stop_child(claim, child)
                    self.repository.finish_cleanup(claim, WorkFailure("lease_expired", retryable=True, uncertain=True), now=self.clock())
                    return
                if token is not None:
                    token.guard_new_work(now=now)
                if (now - heartbeat_at).total_seconds() >= self.repository.limits.lease_seconds / 3:
                    self.repository.heartbeat(claim, now=now)
                    heartbeat_at = now
            result = child.result()
            self.repository.complete(claim, result, now=self.clock())
            self.telemetry.increment("scheduler.succeeded" if result.coverage == 1 and result.next_state == "complete" else "scheduler.partial")
        except asyncio.CancelledError:
            if child is not None:
                try:
                    await self._stop_child(claim, child)
                except WorkFailure:
                    self.repository.quarantine(claim, now=self.clock())
                    return
            self.repository.acknowledge_termination(claim, Status.CANCELLED, "cancelled", now=self.clock())
            # A provider cancelling its own work must not cancel sibling videos.
            return
        except Exception as exc:
            if child is not None and not child.done():
                try:
                    await self._stop_child(claim, child)
                except WorkFailure as cleanup_failure:
                    exc = cleanup_failure
            if isinstance(exc, WorkFailure) and exc.reason == "cleanup_failed":
                self.repository.quarantine(claim, now=self.clock())
                self.telemetry.increment("scheduler.cleanup_failed")
                return
            if isinstance(exc, ContractError) and exc.code in (ErrorCode.CANCELLED, ErrorCode.DEADLINE_EXCEEDED):
                status = Status.CANCELLED if exc.code is ErrorCode.CANCELLED else Status.DEADLINE_EXCEEDED
                self.repository.acknowledge_termination(claim, status, exc.code.value, now=self.clock())
            else:
                failure = exc if isinstance(exc, WorkFailure) else WorkFailure(
                    exc.code.value if isinstance(exc, ContractError) else type(exc).__name__)
                try:
                    if self.repository.revocation_requested(claim):
                        self.repository.finish_cleanup(claim, failure, now=self.clock())
                    else:
                        self.repository.fail(claim, failure, now=self.clock())
                except ContractError as fence_error:
                    if fence_error.code is not ErrorCode.CAS_CONFLICT:
                        raise
                    self.telemetry.increment("scheduler.fence_rejected")
                self.telemetry.increment("scheduler.failed")

    def flush_events(self):
        if self.event_hook is None:
            return
        for event in self.repository.pending_events():
            self.event_hook(event)
            self.repository.acknowledge_event(event["sequence"])

    def publish_ready(self, batch_id):
        from .publication import publish_ready
        return publish_ready(self.repository, batch_id, self.publication_port, telemetry=self.telemetry)

    async def run_batch(self, batch_id):
        require(batch_id not in self._running_batches, "batch loop already running on this scheduler")
        self._running_batches.add(batch_id)
        try:
            self.resume_batch(batch_id)
            while True:
                self.schedule_next(batch_id=batch_id)
                self.flush_events()
                self.publish_ready(batch_id)
                self._reap()
                result = self.repository.get_batch(batch_id)
                self.telemetry.set_gauge("scheduler.active", self.active_count)
                self.telemetry.set_gauge("scheduler.queue_depth", self.repository.queue_depth())
                if result.status not in ACTIVE:
                    return result
                await asyncio.sleep(self.poll_interval)
        except asyncio.CancelledError:
            await self.cancel_batch(batch_id, "scheduler_interrupted")
            raise
        except Exception:
            self._stopping_batches.add(batch_id)
            try:
                for claim, task in tuple(self._active.values()):
                    if claim.item.batch_id == batch_id:
                        await asyncio.shield(task)
                self._reap()
            finally:
                self._stopping_batches.discard(batch_id)
            raise
        finally:
            self._running_batches.discard(batch_id)

    async def cancel_batch(self, batch_id, reason="cancelled"):
        self.repository.request_cancel(batch_id, reason, now=self.clock())
        # Signal through durable state. Cancelling the monitor itself a second time
        # would interrupt async finalizers while they still own resources.
        tasks = [task for claim, task in self._active.values() if claim.item.batch_id == batch_id]
        for task in tasks:
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                await asyncio.shield(task)
        self._reap()
        while self.repository.get_batch(batch_id).counts.get("running", 0):
            self.repository.reclaim_expired_leases(now=self.clock())
            await asyncio.sleep(self.poll_interval)
        self.flush_events()
        return self.repository.get_batch(batch_id)

    def metrics(self):
        return self.telemetry.snapshot(captured_at=self.clock())
