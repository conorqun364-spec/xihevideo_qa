"""Async cleanup bridge; never pass async callbacks to the synchronous runtime."""
from __future__ import annotations

import asyncio

from xihevideo_causal_qa.runtime.cancellation import CancellationToken


async def cancel_and_drain(tasks):
    """The input is the scheduler's bounded active set, not the durable queue."""
    tasks = tuple(tasks)
    for task in tasks:
        if not task.done():
            task.cancel()
    for task in tasks:
        try:
            await task
        except asyncio.CancelledError:
            pass


class CancellationBridge:
    def __init__(self, scheduler, token: CancellationToken):
        self.scheduler = scheduler
        self.token = token

    async def cancel_batch(self, batch_id, reason="cancelled"):
        self.token.request_cancel(reason)
        return await self.scheduler.cancel_batch(batch_id, reason)
