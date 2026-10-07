from __future__ import annotations

class DurableWorkQueue:
    """The public queue shares the repository's durable admission and quotas."""

    def __init__(self, repository):
        self.repository = repository

    def submit_batch(self, request, *, now=None):
        return self.repository.submit_batch(request, now=now)

    def claim_next(self, owner, *, now=None, batch_id=None, admission=None):
        return self.repository.claim_next(owner, now=now, batch_id=batch_id, admission=admission)

    @property
    def depth(self):
        return self.repository.queue_depth()
