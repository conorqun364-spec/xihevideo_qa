from __future__ import annotations

from datetime import datetime, timedelta

from .contracts import ResourceClass
from .lease import LeaseRequest, ResourceLease


class ResourcePool:
    """A durable resource pool. The repository is the synchronization authority."""

    def __init__(self, repository):
        self.repository = repository

    def acquire_lease(self, resource: str | ResourceClass, request: LeaseRequest, *, now: datetime | None = None,
                      work_id: str | None = None) -> ResourceLease | None:
        return self.repository.acquire_resource_lease(ResourceClass(resource).value, request, now=now, work_id=work_id)

    def heartbeat_lease(self, lease: ResourceLease, *, now: datetime | None = None) -> ResourceLease:
        return self.repository.heartbeat_lease(lease, now=now)

    def release_lease(self, lease: ResourceLease, reason: str, *, now: datetime | None = None) -> None:
        self.repository.release_resource_lease(lease, reason, now=now)

    def reclaim_expired_leases(self, *, now: datetime | None = None) -> list[ResourceLease]:
        return self.repository.reclaim_expired_leases(now=now)
