from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Awaitable, Callable, Protocol

from xihevideo_causal_qa.contracts import sha256_digest
from xihevideo_causal_qa.runtime.errors import ContractError, ErrorCode
from xihevideo_causal_qa.batch.artifact_scope import artifact_scope_for
from xihevideo_causal_qa.batch.checkpoint import StageResult
from xihevideo_causal_qa.batch.contracts import require
from xihevideo_causal_qa.batch.retry import WorkFailure


class IdempotentToolPort(Protocol):
    supports_idempotency: bool

    async def execute(self, *, idempotency_key, scope, fence, payload): ...


@dataclass(frozen=True, slots=True)
class StageHandler:
    execute: Callable[["WorkContext"], Awaitable[StageResult]]
    retry_safe: bool = False


class WorkContext:
    def __init__(self, repository, claim, *, clock, token=None, max_children=4):
        self.repository = repository
        self.claim = claim
        self.item = claim.item
        self.clock = clock
        self.token = token
        self.max_children = max_children
        self.children = set()
        self._tool_lock = asyncio.Lock()
        self.artifact_scope = artifact_scope_for(self.item, claim.attempt_id)
        self.checkpoint = repository.load_checkpoint(claim)

    def guard(self):
        if self.token is not None:
            self.token.guard_new_work(now=self.clock())
        require(not self.repository.is_cancel_requested(self.claim), "cancelled", ErrorCode.CANCELLED)
        require(self.clock() < self.item.deadline, "deadline exceeded", ErrorCode.DEADLINE_EXCEEDED)
        # This also verifies ownership immediately before a provider operation.
        self.repository.heartbeat(self.claim, now=self.clock())

    def checkpoint_stage(self, state, artifacts=(), *, coverage=0, next_state="resume"):
        self.guard()
        return self.repository.checkpoint_stage(self.claim, state, artifacts, coverage=coverage,
                                                next_state=next_state, now=self.clock())

    def spawn(self, coroutine):
        try:
            self.guard()
            require(len(self.children) < self.max_children, "child task capacity exceeded", ErrorCode.BUDGET_EXHAUSTED)
        except BaseException:
            coroutine.close()
            raise
        child = asyncio.create_task(coroutine)
        self.children.add(child)
        return child

    def raise_child_failure(self):
        for task in tuple(self.children):
            if task.done() and not task.cancelled() and task.exception() is not None:
                self.children.remove(task)
                raise task.exception()

    async def join_children(self, *, cancel=False):
        tasks = tuple(self.children)
        if cancel:
            for task in tasks:
                if not task.done():
                    task.cancel()
        failure = None
        for task in tasks:
            try:
                await task
            except asyncio.CancelledError:
                if not cancel:
                    failure = failure or WorkFailure("child_cancelled")
            except Exception as exc:
                failure = failure or (WorkFailure("cleanup_failed", uncertain=True) if cancel else exc)
            finally:
                self.children.discard(task)
        if failure is not None:
            raise failure

    async def call_tool(self, name: str, port: IdempotentToolPort, payload):
        # One leased stage does not implicitly authorize an unbounded provider fanout.
        async with self._tool_lock:
            self.guard()
            if self.item.retry_safe and getattr(port, "supports_idempotency", False) is not True:
                raise WorkFailure("provider_idempotency_unavailable")
            key = sha256_digest({"work": self.item.idempotency_key, "tool": name, "input": payload})
            if self.token is not None:
                self.token.consume_budget({"tool_calls": 1}, now=self.clock())
            try:
                return await port.execute(idempotency_key=key, scope=self.item.scope,
                                          fence=self.claim.fence, payload=payload)
            except (TimeoutError, ConnectionError) as exc:
                raise WorkFailure(type(exc).__name__, retryable=True, uncertain=True) from exc


class VideoWorker:
    def __init__(self, handlers: dict[str, StageHandler]):
        require(bool(handlers) and all(isinstance(h, StageHandler) and callable(h.execute)
                                     for h in handlers.values()), "stage handlers are required")
        self.handlers = dict(handlers)

    async def execute(self, context: WorkContext):
        handler = self.handlers.get(context.item.stage)
        if handler is None:
            raise WorkFailure("stage_handler_unavailable")
        if context.item.retry_safe and not handler.retry_safe:
            raise WorkFailure("handler_idempotency_unavailable")
        try:
            context.guard()
            result = await handler.execute(context)
            await context.join_children()
            require(isinstance(result, StageResult), "stage returned no typed result")
            return result
        finally:
            await context.join_children(cancel=True)
